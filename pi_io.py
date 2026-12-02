"""Crash-safe file output: write to a temporary file in the same directory, flush,
fsync, then atomically replace the destination (os.replace is atomic on POSIX and
on Windows/NTFS for same-volume renames). The previous destination file stays intact
until the new one is completely on disk."""
import hashlib
import json
import os
import time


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
    """Atomically write an iterable of bytes chunks to `path`. Returns sha256 hexdigest."""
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


def write_pi_output(path, digits, meta):
    """digits = '3' + decimals. Writes '3.xxxx' atomically, then '<path>.meta.json'
    atomically (with the sha256 of the output file)."""
    n = len(digits) - 1
    data = (digits[0] + "." + digits[1:]).encode("ascii")
    sha = atomic_write_bytes(path, [data])
    meta = dict(meta, digits_saved=n, sha256=sha, bytes=len(data),
                saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_write_bytes(path + ".meta.json",
                       [json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")])
    return sha
