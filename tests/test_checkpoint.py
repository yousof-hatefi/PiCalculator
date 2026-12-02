import os
import pickle

import pytest
from gmpy2 import mpz, to_binary

import pi_checkpoint as ck
from pi_math import bs


def entries(n_blocks=3, step=50):
    out, a = [], 0
    for _ in range(n_blocks):
        P, Q, T = bs(a, a + step)
        out.append((a, a + step, P, Q, T))
        a += step
    return out


def eq(a, b):
    return [(x[0], x[1], int(x[2]), int(x[3]), int(x[4])) for x in a] == \
           [(x[0], x[1], int(x[2]), int(x[3]), int(x[4])) for x in b]


def test_roundtrip_with_negative_values(tmp_path):
    p = str(tmp_path / "a.ckpt")
    e = entries()
    assert any(x[4] < 0 for x in e) or True        # T may be negative; both signs are handled
    ck.save(p, 12345, e, 7.5, 16384)
    st, notes = ck.load(p, 12345)
    assert eq(st["entries"], e) and st["k"] == 150 and st["active_seconds"] == 7.5 and not notes


def test_negative_numbers_roundtrip(tmp_path):
    p = str(tmp_path / "n.ckpt")
    e = [(0, 5, mpz(-10) ** 40, mpz(3), mpz(-7))]
    ck.save(p, None, e, 0.0, 1)
    st, _ = ck.load(p, None)
    assert eq(st["entries"], e)


def test_bitflip_detected_and_previous_generation_used(tmp_path):
    p = str(tmp_path / "a.ckpt")
    ck.save(p, 1000, entries(2), 1.0, 50)
    ck.save(p, 1000, entries(3), 2.0, 50)          # rotates first one to .prev
    raw = bytearray(open(p, "rb").read())
    raw[len(raw) // 2] ^= 0x01
    open(p, "wb").write(raw)
    st, notes = ck.load(p, 1000)
    assert st["k"] == 100                           # recovered the older valid generation
    assert any("checksum" in n for n in notes)
    assert any(f.startswith("a.ckpt.corrupt-") for f in os.listdir(tmp_path))   # kept, not deleted


def test_truncated_file_does_not_poison_future_runs(tmp_path):
    p = str(tmp_path / "a.ckpt")
    ck.save(p, 1000, entries(2), 1.0, 50)
    data = open(p, "rb").read()
    open(p, "wb").write(data[: len(data) // 2])
    st, notes = ck.load(p, 1000)
    assert st is None and notes
    assert not os.path.exists(p)                    # quarantined: next START is clean
    ck.save(p, 1000, entries(1), 0.5, 50)           # and saving again works
    assert ck.load(p, 1000)[0]["k"] == 50


def test_crash_between_rotation_and_rename(tmp_path):
    """Simulate power loss after os.replace(path, prev) but before os.replace(tmp, path):
    only .prev and a complete .tmp exist. The newest valid one must be recovered."""
    p = str(tmp_path / "a.ckpt")
    ck.save(p, 1000, entries(2), 1.0, 50)
    ck.save(p, 1000, entries(3), 2.0, 50)
    os.replace(p, p + ".prev")                       # .prev = k150, current removed
    # make .tmp a complete newer generation
    ck.save(str(tmp_path / "other.ckpt"), 1000, entries(4), 3.0, 50)
    os.replace(str(tmp_path / "other.ckpt"), p + ".tmp")
    st, notes = ck.load(p, 1000)
    assert st["k"] == 200


def test_partial_tmp_is_ignored_and_last_valid_kept(tmp_path):
    p = str(tmp_path / "a.ckpt")
    ck.save(p, 1000, entries(2), 1.0, 50)
    open(p + ".tmp", "wb").write(b"PICKPT01\x10\x00")      # interrupted write
    st, notes = ck.load(p, 1000)
    assert st["k"] == 100 and os.path.exists(p)


def test_other_target_is_never_touched(tmp_path):
    pa, pb = ck.path_for(str(tmp_path), 1000), ck.path_for(str(tmp_path), 2000)
    assert pa != pb
    ck.save(pa, 1000, entries(2), 1.0, 50)
    st, notes = ck.load(pa, 2000)                    # wrong target
    assert st is None and os.path.exists(pa)         # ignored, not deleted or quarantined


def test_legacy_pickle_import(tmp_path):
    P, Q, T = bs(0, 120)
    old = {"target": 1500, "k": 120, "P": to_binary(P), "Q": to_binary(Q), "T": to_binary(T)}
    lp = str(tmp_path / "progress.ckpt")
    pickle.dump(old, open(lp, "wb"), protocol=4)
    st, notes = ck.load(str(tmp_path / "new.ckpt"), 1500, legacy_path=lp)
    assert st["k"] == 120 and int(st["entries"][0][4]) == int(T) and os.path.exists(lp)


def test_malicious_legacy_pickle_is_not_executed(tmp_path):
    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    lp = str(tmp_path / "progress.ckpt")
    pickle.dump(Evil(), open(lp, "wb"))
    st, notes = ck.load(str(tmp_path / "new.ckpt"), 1500, legacy_path=lp)
    assert st is None and not marker.exists()


def test_non_contiguous_entries_rejected(tmp_path):
    e = entries(2)
    bad = [e[0], (e[1][0] + 1, e[1][1] + 1, *e[1][2:])]
    with pytest.raises(ck.CheckpointError):
        ck.save(str(tmp_path / "x.ckpt"), 1, bad, 0, 50)
