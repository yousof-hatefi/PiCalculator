"""Versioned, validated, crash-resistant checkpoints.

File layout (little endian):
    MAGIC (8) | header_len u32 | header JSON (utf-8) | payload | SHA-256 of all previous bytes (32)

Header: format, algorithm, target, block_terms, k, active_seconds, created, entries
        [{a, b, nbytes_p, nbytes_q, nbytes_t}] -- contiguous ranges [0,k) of partial
        Chudnovsky results. Payload: for every entry, signed little-endian bytes of P, Q, T.

Durability: new data is written to <path>.tmp, fsync'ed, the current file is rotated to
<path>.prev, then the tmp is renamed to <path>. At every instant at least one complete,
checksummed generation exists on disk; load() picks the valid one with the largest k.
Corrupt files are never deleted: they are renamed to *.corrupt-<time> for inspection.
No pickle is used for new files. A restricted reader imports the legacy pickle format.
"""
import datetime
import hashlib
import json
import math
import os
import pickle
import re
import struct
import time

from gmpy2 import mpz, from_binary

from pi_io import fsync_dir

MAGIC = b"PICKPT01"
FORMAT_VERSION = 1
ALGORITHM = "chudnovsky-bs-stack-v1"
MAX_HEADER_BYTES = 64 * 1024 * 1024      # sanity bound for a corrupt header length
MAX_BLOCK_TERMS = 16384                  # same upper bound the engine accepts
_CREATED_FORMAT = "%Y-%m-%d %H:%M:%S"
_CREATED_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\Z")


class CheckpointError(Exception):
    pass


def path_for(directory, target):
    """One checkpoint file per target so that changing the target never destroys
    another target's progress."""
    return os.path.join(directory, f"progress_{'max' if target is None else target}.ckpt")


def _byte_len(x):
    x = mpz(x)
    return (x.bit_length() + 8) // 8


def _to_bytes(x):
    x = mpz(x)
    return x.to_bytes((x.bit_length() + 8) // 8, "little", signed=True)


def _from_bytes(b):
    return mpz.from_bytes(b, "little", signed=True)


def save(path, target, entries, active_seconds, block_terms):
    """entries: list of (a, b, P, Q, T), contiguous from 0. Returns bytes written.

    Integers are serialized one at a time while streaming to the temporary file, so
    the checkpoint never holds an extra in-memory copy of every P/Q/T at once.
    """
    if isinstance(block_terms, bool) or not isinstance(block_terms, int) or not (
            1 <= block_terms <= MAX_BLOCK_TERMS):
        raise CheckpointError("bad block_terms")
    if not entries or entries[0][0] != 0 or any(
            entries[i][1] != entries[i + 1][0] for i in range(len(entries) - 1)):
        raise CheckpointError("entries must be non-empty and contiguous from 0")
    hdr_entries, payload_len = [], 0
    for a, b, P, Q, T in entries:
        lens = (_byte_len(P), _byte_len(Q), _byte_len(T))
        hdr_entries.append({"a": int(a), "b": int(b), "np": lens[0], "nq": lens[1],
                            "nt": lens[2]})
        payload_len += sum(lens)
    header = json.dumps({
        "format": FORMAT_VERSION, "algorithm": ALGORITHM, "target": target,
        "block_terms": int(block_terms), "k": int(entries[-1][1]),
        "active_seconds": float(active_seconds),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "entries": hdr_entries,
    }).encode("utf-8")
    head = MAGIC + struct.pack("<I", len(header)) + header
    h = hashlib.sha256()
    h.update(head)
    tmp, prev = path + ".tmp", path + ".prev"
    total = len(head) + payload_len + 32
    with open(tmp, "wb", buffering=1 << 20) as f:
        f.write(head)
        for _, _, P, Q, T in entries:
            for val in (P, Q, T):
                blob = _to_bytes(val)
                h.update(blob)
                f.write(blob)
                del blob
        f.write(h.digest())
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.replace(path, prev)
    os.replace(tmp, path)
    fsync_dir(path)
    return total


def _req_int(d, key, positive=False):
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, int):
        raise CheckpointError(f"bad or missing header field: {key}")
    if positive and v <= 0:
        raise CheckpointError(f"header field {key} must be positive")
    return v


def _valid_created(value):
    if not isinstance(value, str) or not _CREATED_RE.match(value):
        return False
    try:
        datetime.datetime.strptime(value, _CREATED_FORMAT)
    except ValueError:
        return False
    return True


def _parse(path, target):
    """Return dict(entries, k, active_seconds, block_terms) or raise CheckpointError.

    The file is streamed: checksum verification reads fixed-size chunks and each
    integer payload is read individually, so parsing never loads a whole checkpoint
    (or all of its integers) into memory at once.
    """
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        min_size = len(MAGIC) + 4 + 2 + 32
        if size < min_size:
            raise CheckpointError("bad magic or too short")
        prefix = f.read(len(MAGIC) + 4)
        if len(prefix) != len(MAGIC) + 4 or prefix[:len(MAGIC)] != MAGIC:
            raise CheckpointError("bad magic or too short")
        # Pass 1: SHA-256 over everything except the trailing 32-byte digest.
        f.seek(0)
        h = hashlib.sha256()
        remaining = size - 32
        while remaining > 0:
            chunk = f.read(min(1 << 20, remaining))
            if not chunk:
                raise CheckpointError("bad magic or too short")
            h.update(chunk)
            remaining -= len(chunk)
        stored = f.read(32)
        if len(stored) != 32 or h.digest() != stored:
            raise CheckpointError("checksum mismatch")
        (hl,) = struct.unpack_from("<I", prefix, len(MAGIC))
        body_end = size - 32
        if hl < 2 or hl > MAX_HEADER_BYTES or len(MAGIC) + 4 + hl > body_end:
            raise CheckpointError("bad header length")
        # Pass 2: bounded reads of the header and each entry payload.
        f.seek(len(MAGIC) + 4)
        raw_hdr = f.read(hl)
        if len(raw_hdr) != hl:
            raise CheckpointError("bad header length")
        try:
            hdr = json.loads(raw_hdr.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as e:
            raise CheckpointError(f"bad header: {e}") from e
        del raw_hdr
        if not isinstance(hdr, dict):
            raise CheckpointError("bad header: not an object")
        fmt = hdr.get("format")
        if (isinstance(fmt, bool) or fmt != FORMAT_VERSION
                or hdr.get("algorithm") != ALGORITHM):
            raise CheckpointError(f"unsupported format {fmt}/{hdr.get('algorithm')}")
        stored_target = hdr.get("target")
        if stored_target is not None and (
                isinstance(stored_target, bool) or not isinstance(stored_target, int)):
            raise CheckpointError("bad target field")
        if (stored_target is None) != (target is None) or (
                stored_target is not None and stored_target != target):
            raise CheckpointError("target mismatch")
        k = _req_int(hdr, "k", positive=True)
        active = hdr.get("active_seconds")
        if (isinstance(active, bool) or not isinstance(active, (int, float))
                or not math.isfinite(active) or active < 0):
            raise CheckpointError("bad active_seconds")
        if not _valid_created(hdr.get("created")):
            raise CheckpointError("bad created timestamp")
        block_terms = hdr.get("block_terms")
        if block_terms is not None:
            if (isinstance(block_terms, bool) or not isinstance(block_terms, int)
                    or not (1 <= block_terms <= MAX_BLOCK_TERMS)):
                raise CheckpointError("bad block_terms")
        raw_entries = hdr.get("entries")
        if not isinstance(raw_entries, list) or not raw_entries:
            raise CheckpointError("bad entries list")
        pos, entries, prev_b = 12 + hl, [], 0
        try:
            for e in raw_entries:
                if not isinstance(e, dict):
                    raise CheckpointError("bad entry")
                a = _req_int(e, "a")
                b = _req_int(e, "b")
                if a != prev_b or b <= a:
                    raise CheckpointError("non-contiguous entries")
                vals = []
                for key in ("np", "nq", "nt"):
                    n = _req_int(e, key, positive=True)
                    if n > body_end - pos:
                        raise CheckpointError("payload too short")
                    blob = f.read(n)
                    if len(blob) != n:
                        raise CheckpointError("payload too short")
                    vals.append(_from_bytes(blob))
                    del blob
                    pos += n
                entries.append((a, b, *vals))
                prev_b = b
        except CheckpointError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError, struct.error) as e:
            raise CheckpointError(f"bad entry data: {e}") from e
        if pos != body_end or not entries or k != prev_b:
            raise CheckpointError("size/k inconsistency")
    return {"entries": entries, "k": k, "active_seconds": float(active),
            "block_terms": block_terms}


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("globals are forbidden in legacy checkpoints")


def _parse_legacy(path, target):
    """Original pickle format {'target','k','P','Q','T'} (gmpy2 binary). A pickle holding
    only dict/int/bytes needs no globals, so any global reference is rejected."""
    with open(path, "rb") as f:
        d = _NoGlobals(f).load()
    if not isinstance(d, dict) or d.get("target") != target:
        raise CheckpointError("legacy checkpoint does not match target")
    k = d.get("k")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise CheckpointError("bad legacy k")
    blobs = [d.get(x) for x in ("P", "Q", "T")]
    if not all(isinstance(x, (bytes, bytearray)) for x in blobs):
        raise CheckpointError("bad legacy payload")
    P, Q, T = (from_binary(x) for x in blobs)
    return {"entries": [(0, k, mpz(P), mpz(Q), mpz(T))], "k": k,
            "active_seconds": 0.0, "block_terms": None, "legacy": True}


def _quarantine(path):
    base = f"{path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
    dst, i = base, 1
    while os.path.exists(dst):              # never overwrite an earlier corrupt copy
        dst = f"{base}-{i}"
        i += 1
    try:
        os.replace(path, dst)
        return dst
    except OSError:
        return None


def load(path, target, legacy_path=None):
    """Return (state_or_None, notes). Never raises for bad files; never deletes them."""
    notes, best = [], None
    for cand in (path, path + ".tmp", path + ".prev"):
        if not os.path.exists(cand):
            continue
        try:
            st = _parse(cand, target)
        except CheckpointError as e:
            if cand.endswith(".tmp"):          # uncommitted partial write, never valid
                try:
                    os.remove(cand)
                except OSError:
                    pass
                notes.append(f"removed incomplete temp checkpoint ({e})")
            elif str(e) == "target mismatch":
                notes.append(f"{os.path.basename(cand)}: belongs to another target, ignored")
            else:
                q = _quarantine(cand)
                notes.append(f"checkpoint {os.path.basename(cand)} invalid ({e}); "
                             f"moved to {os.path.basename(q) if q else '?'}")
            continue
        except OSError as e:
            notes.append(f"cannot read {cand}: {e}")
            continue
        st["source"] = cand
        if best is None or st["k"] > best["k"]:
            best = st
    if best is None and legacy_path and os.path.exists(legacy_path):
        try:
            best = _parse_legacy(legacy_path, target)
            best["source"] = legacy_path
            notes.append("imported legacy checkpoint (original file left untouched)")
        except Exception as e:   # noqa: BLE001 - any failure means "not usable"
            notes.append(f"legacy checkpoint not usable ({type(e).__name__}); left untouched")
    if best is not None and best["source"] != path and not best.get("legacy"):
        notes.append(f"recovered from {os.path.basename(best['source'])} (k={best['k']:,})")
    return best, notes


def remove_all(path):
    for p in (path, path + ".tmp", path + ".prev"):
        try:
            os.remove(p)
        except OSError:
            pass
