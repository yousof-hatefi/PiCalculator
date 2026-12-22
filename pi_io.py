"""Crash-safe file output: write to a temporary file in the same directory, flush,
fsync, then atomically replace the destination (os.replace is atomic on POSIX and
on Windows/NTFS for same-volume renames). The previous destination file stays intact
until the new one is completely on disk."""
import hashlib
import json
import os
import time

OUTPUT_CHUNK_CHARS = 1 << 20       # 1 MiB of digits per encoded chunk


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
    """Remove temporary files left behind when a writer process is killed mid-write."""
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


def write_pi_output(path, digits, meta):
    """digits = '3' + decimals. Writes '3.xxxx' atomically, then '<path>.meta.json'
    atomically (with the sha256 of the output file)."""
    n = len(digits) - 1
    sha = atomic_write_bytes(path, _digit_chunks(digits))
    meta = dict(meta, digits_saved=n, sha256=sha, bytes=len(digits) + 1,
                saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_write_bytes(path + ".meta.json",
                       [json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")])
    return sha
