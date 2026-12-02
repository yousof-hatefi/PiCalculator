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
import hashlib
import json
import os
import pickle
import struct
import time

from gmpy2 import mpz, from_binary

from pi_io import fsync_dir

MAGIC = b"PICKPT01"
FORMAT_VERSION = 1
ALGORITHM = "chudnovsky-bs-stack-v1"


class CheckpointError(Exception):
    pass


def path_for(directory, target):
    """One checkpoint file per target so that changing the target never destroys
    another target's progress."""
    return os.path.join(directory, f"progress_{'max' if target is None else target}.ckpt")


def _to_bytes(x):
    x = mpz(x)
    return x.to_bytes((x.bit_length() + 8) // 8, "little", signed=True)


def _from_bytes(b):
    return mpz.from_bytes(b, "little", signed=True)


def save(path, target, entries, active_seconds, block_terms):
    """entries: list of (a, b, P, Q, T), contiguous from 0. Returns bytes written."""
    if not entries or entries[0][0] != 0 or any(
            entries[i][1] != entries[i + 1][0] for i in range(len(entries) - 1)):
        raise CheckpointError("entries must be non-empty and contiguous from 0")
    blobs, hdr_entries = [], []
    for a, b, P, Q, T in entries:
        bp, bq, bt = _to_bytes(P), _to_bytes(Q), _to_bytes(T)
        hdr_entries.append({"a": a, "b": b, "np": len(bp), "nq": len(bq), "nt": len(bt)})
        blobs.extend((bp, bq, bt))
    header = json.dumps({
        "format": FORMAT_VERSION, "algorithm": ALGORITHM, "target": target,
        "block_terms": block_terms, "k": entries[-1][1],
        "active_seconds": active_seconds,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "entries": hdr_entries,
    }).encode("utf-8")
    head = MAGIC + struct.pack("<I", len(header)) + header
    h = hashlib.sha256(head)
    tmp, prev = path + ".tmp", path + ".prev"
    total = len(head) + 32
    with open(tmp, "wb", buffering=1 << 20) as f:
        f.write(head)
        for b in blobs:
            h.update(b)
            f.write(b)
            total += len(b)
        f.write(h.digest())
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.replace(path, prev)
    os.replace(tmp, path)
    fsync_dir(path)
    return total


def _parse(path, target):
    """Return dict(entries, k, active_seconds, block_terms) or raise CheckpointError."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < len(MAGIC) + 4 + 32 or data[:8] != MAGIC:
        raise CheckpointError("bad magic or too short")
    if hashlib.sha256(memoryview(data)[:-32]).digest() != data[-32:]:
        raise CheckpointError("checksum mismatch")
    (hl,) = struct.unpack_from("<I", data, 8)
    try:
        hdr = json.loads(data[12:12 + hl].decode("utf-8"))
    except ValueError as e:
        raise CheckpointError(f"bad header: {e}")
    if hdr.get("format") != FORMAT_VERSION or hdr.get("algorithm") != ALGORITHM:
        raise CheckpointError(f"unsupported format {hdr.get('format')}/{hdr.get('algorithm')}")
    if hdr.get("target") != target:
        raise CheckpointError("target mismatch")
    pos, entries, prev_b = 12 + hl, [], 0
    for e in hdr["entries"]:
        if e["a"] != prev_b or e["b"] <= e["a"]:
            raise CheckpointError("non-contiguous entries")
        vals = []
        for key in ("np", "nq", "nt"):
            n = e[key]
            if pos + n > len(data) - 32:
                raise CheckpointError("payload too short")
            vals.append(_from_bytes(data[pos:pos + n]))
            pos += n
        entries.append((e["a"], e["b"], *vals))
        prev_b = e["b"]
    if pos != len(data) - 32 or not entries or hdr["k"] != prev_b:
        raise CheckpointError("size/k inconsistency")
    return {"entries": entries, "k": hdr["k"], "active_seconds": hdr["active_seconds"],
            "block_terms": hdr["block_terms"]}


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("globals are forbidden in legacy checkpoints")


def _parse_legacy(path, target):
    """Original pickle format {'target','k','P','Q','T'} (gmpy2 binary). A pickle holding
    only dict/int/bytes needs no globals, so any global reference is rejected."""
    with open(path, "rb") as f:
        d = _NoGlobals(f).load()
    if not isinstance(d, dict) or d.get("target") != target or not isinstance(d.get("k"), int):
        raise CheckpointError("legacy checkpoint does not match target")
    P, Q, T = (from_binary(d[x]) for x in ("P", "Q", "T"))
    return {"entries": [(0, d["k"], mpz(P), mpz(Q), mpz(T))], "k": d["k"],
            "active_seconds": 0.0, "block_terms": None, "legacy": True}


def _quarantine(path):
    dst = f"{path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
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
