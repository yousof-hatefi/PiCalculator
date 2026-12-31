"""Crash-safe file output: write to a temporary file in the same directory, flush,
fsync, then atomically replace the destination (os.replace is atomic on POSIX and
on Windows/NTFS for same-volume renames). The previous destination file stays intact
until the new one is completely on disk."""
import hashlib
import json
import os
import time

OUTPUT_CHUNK_CHARS = 1 << 20       # 1 MiB of digits per encoded chunk


class OutputCancelled(Exception):
    """Raised when an output write is cancelled before commit; destinations are unchanged."""


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise OutputCancelled()


def fsync_dir(path):
    """Persist a rename on POSIX. Directories cannot be opened on Windows; there the
    NTFS journal makes the rename durable and this is a no-op."""
    if os.name == "nt":
        return
    try:
        fd = os.open(os.path.dirname(os.path.abspath(path)) or ".", os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path, chunks):
    """Atomically write an iterable of bytes chunks to `path`. Returns sha256 hexdigest.

    ``chunks`` is consumed lazily, so huge outputs never need one giant bytes object.
    """
    tmp = f"{path}.tmp-{os.getpid()}"
    h = hashlib.sha256()
    try:
        with open(tmp, "wb", buffering=1 << 20) as f:
            for c in chunks:
                h.update(c)
                f.write(c)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fsync_dir(path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return h.hexdigest()


def cleanup_temp_files(path, pid):
    """Remove temporary files left behind when a writer process is killed mid-write.

    ``pid=None`` removes leftovers for every writer pid of this exact output path
    (used when the whole worker tree has been force-closed); other outputs' temp
    files are never touched.
    """
    if pid is None:
        directory = os.path.dirname(os.path.abspath(path))
        base = os.path.basename(path)
        prefixes = (base + ".tmp-", base + ".meta.json.tmp-")
        try:
            names = os.listdir(directory)
        except OSError:
            return
        for name in names:
            if name.startswith(prefixes):
                try:
                    os.remove(os.path.join(directory, name))
                except OSError:
                    pass
        return
    for p in (f"{path}.tmp-{pid}", f"{path}.meta.json.tmp-{pid}"):
        try:
            os.remove(p)
        except OSError:
            pass


def _digit_chunks(digits, chunk_size=OUTPUT_CHUNK_CHARS):
    """Yield '3.xxxx' as ASCII byte chunks without duplicating the whole string."""
    yield (digits[0] + ".").encode("ascii")
    for i in range(1, len(digits), chunk_size):
        yield digits[i:i + chunk_size].encode("ascii")


def _stage_chunks(tmp, chunks, cancel=None):
    """Stream chunks into ``tmp``, fsync and return the SHA-256 hex digest."""
    h = hashlib.sha256()
    _check_cancel(cancel)
    with open(tmp, "wb", buffering=1 << 20) as f:
        for c in chunks:
            _check_cancel(cancel)
            h.update(c)
            f.write(c)
        _check_cancel(cancel)
        f.flush()
        os.fsync(f.fileno())
    return h.hexdigest()


def write_pi_output(path, digits, meta, cancel=None):
    """Atomically write '3.xxxx' and '<path>.meta.json' as one transactional pair.

    Both temporary files are fully written and fsynced before either destination is
    touched.  Metadata is committed first and the output second; if the output rename
    fails, the previous metadata is restored (or the new metadata is removed if there
    was none), so the old output + metadata pair stays consistent.  An optional
    ``cancel()`` callback is polled while staging and before commit; cancellation
    raises ``OutputCancelled`` and leaves both destinations unchanged.

    Returns the SHA-256 hex digest of the output file.
    """
    n = len(digits) - 1
    pid = os.getpid()
    tmp_body = f"{path}.tmp-{pid}"
    meta_path = path + ".meta.json"
    tmp_meta = f"{meta_path}.tmp-{pid}"
    old_meta = None
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            old_meta = f.read()
    meta_installed = False
    body_installed = False
    try:
        sha = _stage_chunks(tmp_body, _digit_chunks(digits), cancel)
        meta = dict(meta, digits_saved=n, sha256=sha, bytes=len(digits) + 1,
                    saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        payload = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")
        _stage_chunks(tmp_meta, [payload], cancel)
        _check_cancel(cancel)                 # last cancellation point before commit
        os.replace(tmp_meta, meta_path)       # metadata first (small, atomic)
        meta_installed = True
        fsync_dir(meta_path)
        os.replace(tmp_body, path)            # then the big output file
        body_installed = True
        fsync_dir(path)
    except BaseException:
        for t in (tmp_body, tmp_meta):
            try:
                os.remove(t)
            except OSError:
                pass
        if meta_installed and not body_installed:
            # Roll back metadata so it never describes a file that was not installed.
            try:
                if old_meta is not None:
                    with open(tmp_meta, "wb", buffering=1 << 20) as f:
                        f.write(old_meta)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp_meta, meta_path)
                    fsync_dir(meta_path)
                    try:
                        os.remove(tmp_meta)
                    except OSError:
                        pass
                else:
                    os.remove(meta_path)
            except OSError:
                pass
        raise
    return sha
