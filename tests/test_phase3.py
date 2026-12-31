"""Tests for the phase-3 engine/math/io/checkpoint/hardware improvements.

Covers new pure helpers (block planning, owned digit extraction with stage callbacks,
ETA estimator, resource estimates, chunked atomic output, cleanup of temp files,
checkpoint schema hardening, hardware parsing, gmpy2 runtime hook) without spawning
long computations (end-to-end engine tests live in test_engine.py).
"""
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import struct
import subprocess

import pytest
from gmpy2 import mpz

import hardware
import pi_checkpoint as ck
import pi_engine
import pi_io
from conftest import REF_PATH
from pi_math import (bs, pi_digits, pi_digits_owned, plan_block_size, safe_digits,
                     terms_needed)

with open(REF_PATH, encoding="ascii") as _f:
    REF = "3" + _f.read().strip()[2:]        # '3' + decimals, same shape as pi_digits


# ============================================================ math / digit extraction
def test_plan_block_size_properties():
    assert plan_block_size(0) == 16384
    assert plan_block_size(-5) == 16384
    assert plan_block_size(1) == 1
    assert plan_block_size(16384) == 16384
    assert plan_block_size(16385) == 8193
    assert plan_block_size(100, max_block_terms=10) == 7
    assert plan_block_size(161, max_block_terms=10) == 6       # ceil(161/10)=17 -> pow2=32

    # Blocks are capped and cover the whole term range.  The block count is
    # deliberately NOT promised to be a power of two (see the 5-billion target).
    for n in (1_000_000, 10_000_000, 100_000_000, 1_000_000_000, 12_345_678,
              5_000_000_000, 10_000_000_000, 100_000_000_000):
        terms = terms_needed(n)
        b = plan_block_size(terms)
        assert 1 <= b <= 16384
        nblocks = (terms + b - 1) // b
        assert (nblocks - 1) * b < terms <= nblocks * b
        for a in range(0, terms, b):
            assert 1 <= min(a + b, terms) - a <= 16384
    terms = terms_needed(5_000_000_000)
    b = plan_block_size(terms)
    assert (terms + b - 1) // b == 32767 and 32767 & 32766 != 0


def test_plan_block_size_small_max_exact_values():
    # max=10, terms=101 -> ceil(101/10)=11 -> pow2=16 -> block=ceil(101/16)=7
    # (the resulting plan has 15 blocks, not 16; only the cap is guaranteed)
    assert plan_block_size(101, max_block_terms=10) == 7
    # max=10, terms=100 -> nblocks=10 -> pow2=16 -> block=7
    assert plan_block_size(100, max_block_terms=10) == 7
    # max=1 -> block always 1
    assert plan_block_size(37, max_block_terms=1) == 1


def test_pi_digits_owned_reports_stages_and_releases_holder():
    n = 5000
    k = terms_needed(n)
    _P, Q, T = bs(0, k, need_p=False)
    holder = [Q, T]
    stages = []
    got = pi_digits_owned(holder, n, k, stage_cb=stages.append)
    assert holder == []                         # released the big ints
    assert stages == ["sqrt", "div", "decimal"]
    assert got == REF[: n + 1]


def test_pi_digits_wrapper_supports_stage_callback():
    n = 1000
    k = terms_needed(n)
    _P, Q, T = bs(0, k, need_p=False)
    stages = []
    got = pi_digits(Q, T, n, k, stage_cb=stages.append)
    assert stages == ["sqrt", "div", "decimal"]
    assert got == REF[: n + 1]
    # and without a callback
    assert pi_digits(Q, T, n, k) == REF[: n + 1]


def test_pi_digits_owned_validates_before_touching_holder():
    k = terms_needed(100)
    _P, Q, T = bs(0, k, need_p=False)
    with pytest.raises(ValueError):
        pi_digits_owned([Q, T], 0, k)
    holder = [Q, T]
    with pytest.raises(ValueError):
        pi_digits_owned(holder, safe_digits(k) + 1, k)
    assert len(holder) == 2                    # left intact when rejected


# ============================================================ pi_io
def test_atomic_write_bytes_returns_sha256_and_joins_chunks(tmp_path):
    p = str(tmp_path / "out.bin")
    chunks = [b"abc", b"defg", b"", b"hij"]
    sha = pi_io.atomic_write_bytes(p, chunks)
    assert open(p, "rb").read() == b"abcdefghij"
    assert sha == hashlib.sha256(b"abcdefghij").hexdigest()
    assert os.listdir(tmp_path) == ["out.bin"]


def test_digit_chunks_layout():
    assert list(pi_io._digit_chunks("31415926", chunk_size=3)) == \
        [b"3.", b"141", b"592", b"6"]
    assert list(pi_io._digit_chunks("37", chunk_size=100)) == [b"3.", b"7"]
    joined = b"".join(pi_io._digit_chunks("3" + "1415926535" * 10, chunk_size=7))
    assert joined == b"3." + b"1415926535" * 10
    with pytest.raises(IndexError):
        list(pi_io._digit_chunks(""))


def test_cleanup_temp_files_removes_only_own_pid(tmp_path):
    out = str(tmp_path / "pi.txt")
    for name in (f"pi.txt.tmp-{os.getpid()}", f"pi.txt.meta.json.tmp-{os.getpid()}",
                 "pi.txt.tmp-999999", "pi.txt.meta.json.tmp-999999"):
        open(os.path.join(tmp_path, name), "w").write("x")
    pi_io.cleanup_temp_files(out, os.getpid())
    left = sorted(os.listdir(tmp_path))
    assert left == ["pi.txt.meta.json.tmp-999999", "pi.txt.tmp-999999"]
    pi_io.cleanup_temp_files(out, 999999)      # removes remaining; missing files are fine
    assert os.listdir(tmp_path) == []
    pi_io.cleanup_temp_files(out, 123)         # no error when nothing exists


def test_cleanup_temp_files_all_pids_only_matches_exact_output(tmp_path):
    out = str(tmp_path / "pi.txt")
    other = str(tmp_path / "other.txt")
    for p in (out, other):
        for pid in (11, 22):
            open(f"{p}.tmp-{pid}", "w").write("x")
            open(f"{p}.meta.json.tmp-{pid}", "w").write("x")
    pi_io.cleanup_temp_files(out, None)
    left = sorted(os.listdir(tmp_path))
    expected = sorted([f"{os.path.basename(other)}.tmp-{pid}" for pid in (11, 22)] +
                      [f"{os.path.basename(other)}.meta.json.tmp-{pid}" for pid in (11, 22)])
    assert left == expected


def test_write_pi_output_meta_and_cleanup_of_failed_meta(tmp_path, monkeypatch):
    p = str(tmp_path / "pi.txt")
    sha = pi_io.write_pi_output(p, "3" + REF[1:101], {"target": 100})
    meta = json.load(open(p + ".meta.json", encoding="utf-8"))
    assert open(p, encoding="ascii").read() == "3." + REF[1:101]
    assert meta["digits_saved"] == 100 and meta["sha256"] == sha and meta["target"] == 100
    assert meta["bytes"] == len(open(p, "rb").read())

    # A failure while preparing the metadata must leave BOTH previous files intact.
    old_body, old_meta = open(p, "rb").read(), open(p + ".meta.json", "rb").read()
    real_open = open
    pid = os.getpid()

    def fail_meta_writer(file, mode="r", *a, **kw):
        if "w" in mode and str(file).endswith(f".meta.json.tmp-{pid}"):
            raise OSError(28, "simulated disk full while writing meta")
        return real_open(file, mode, *a, **kw)

    monkeypatch.setattr("builtins.open", fail_meta_writer)
    with pytest.raises(OSError):
        pi_io.write_pi_output(p, "3" + REF[1:201], {"target": 200})
    monkeypatch.undo()
    assert open(p, "rb").read() == old_body
    assert open(p + ".meta.json", "rb").read() == old_meta
    assert sorted(os.listdir(tmp_path)) == ["pi.txt", "pi.txt.meta.json"]


def test_write_pi_output_rolls_back_if_meta_replace_fails(tmp_path, monkeypatch):
    p = str(tmp_path / "pi.txt")
    pi_io.write_pi_output(p, "3" + REF[1:101], {"target": 100})
    old_body, old_meta = open(p, "rb").read(), open(p + ".meta.json", "rb").read()
    real_replace = os.replace

    def fail_meta_replace(src, dst):
        if str(dst).endswith(".meta.json"):
            raise OSError(5, "simulated meta rename failure")
        return real_replace(src, dst)

    monkeypatch.setattr(pi_io.os, "replace", fail_meta_replace)
    with pytest.raises(OSError):
        pi_io.write_pi_output(p, "3" + REF[1:201], {"target": 200})
    monkeypatch.undo()
    assert open(p, "rb").read() == old_body
    assert open(p + ".meta.json", "rb").read() == old_meta
    assert sorted(os.listdir(tmp_path)) == ["pi.txt", "pi.txt.meta.json"]


def test_write_pi_output_cancel_is_atomic(tmp_path):
    p = str(tmp_path / "pi.txt")
    digits = "3" + "1" * (pi_io.OUTPUT_CHUNK_CHARS + 100)
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] >= 2

    with pytest.raises(pi_io.OutputCancelled):
        pi_io.write_pi_output(p, digits, {"target": len(digits) - 1}, cancel=cancel)
    assert calls["n"] >= 2
    assert os.listdir(tmp_path) == []


# ============================================================ pi_checkpoint schema
def _mutate_ckpt(path, mutate_header=None, mutate_payload=None, *, fix_checksum=True,
                 header_len=None, magic=None):
    data = open(path, "rb").read()
    magic_b = data[:8]
    (hl,) = struct.unpack_from("<I", data, 8)
    hdr = json.loads(data[12:12 + hl].decode("utf-8"))
    payload = data[12 + hl:-32]
    if mutate_header:
        mutate_header(hdr)
    if mutate_payload:
        payload = mutate_payload(payload)
    new_hdr = json.dumps(hdr, allow_nan=True).encode("utf-8")
    if magic is not None:
        magic_b = magic
    if header_len is None:
        header_len = len(new_hdr)
    body = magic_b + struct.pack("<I", header_len) + new_hdr + payload
    if fix_checksum:
        body += hashlib.sha256(body).digest()
    open(path, "wb").write(body)


def _sample_entries(n_blocks=2, step=40):
    out, a = [], 0
    for _ in range(n_blocks):
        P, Q, T = bs(a, a + step)
        out.append((a, a + step, P, Q, T))
        a += step
    return out


def _fresh(tmp_path, name="a.ckpt", target=1000):
    p = str(tmp_path / name)
    ck.save(p, target, _sample_entries(), 1.5, 40)
    return p


def test_checkpoint_valid_header_fields_accepted(tmp_path):
    p = _fresh(tmp_path, target=None, name="max.ckpt")
    st, _ = ck.load(p, None)
    assert st is not None and st["k"] == 80 and st["active_seconds"] == 1.5
    # block_terms may be absent/None for legacy imports; re-save check with zero active
    p2 = str(tmp_path / "zero.ckpt")
    ck.save(p2, 1000, _sample_entries(1), 0.0, 1)
    st2, _ = ck.load(p2, 1000)
    assert st2["active_seconds"] == 0.0 and st2["block_terms"] == 1


@pytest.mark.parametrize("mutate", [
    lambda h: h.update(active_seconds=-1),
    lambda h: h.update(active_seconds=-0.001),
    lambda h: h.update(active_seconds="1.5"),
    lambda h: h.update(active_seconds=True),
    lambda h: h.update(active_seconds=float("nan")),
    lambda h: h.update(active_seconds=float("inf")),
    lambda h: h.update(block_terms=0),
    lambda h: h.update(block_terms=-5),
    lambda h: h.update(block_terms=True),
    lambda h: h.update(block_terms="40"),
    lambda h: h.update(k=0),
    lambda h: h.update(k=-80),
    lambda h: h.update(k=True),
    lambda h: h.update(k=79),
    lambda h: h.update(k="80"),
    lambda h: h.update(format=2),
    lambda h: h.update(format=True),
    lambda h: h.update(algorithm="other"),
    lambda h: h.pop("entries"),
    lambda h: h.update(entries=[]),
    lambda h: h.update(target=True),
    lambda h: h.update(target=1000.0),
    lambda h: h.update(target="1000"),
    lambda h: h["entries"][0].update(a=1),
    lambda h: h["entries"][1].update(a=h["entries"][1]["a"] + 1),
    lambda h: h["entries"][0].update(b=h["entries"][0]["a"]),
    lambda h: h["entries"][0].update(np=0),
    lambda h: h["entries"][0].update(np=True),
    lambda h: h["entries"][0].pop("nq"),
])
def test_checkpoint_rejects_bad_header_even_with_valid_checksum(tmp_path, mutate):
    p = _fresh(tmp_path)
    _mutate_ckpt(p, mutate_header=mutate)
    with pytest.raises(ck.CheckpointError):
        ck._parse(p, 1000)


def test_checkpoint_checksum_magic_header_length_and_payload_errors(tmp_path):
    p = _fresh(tmp_path, "check.ckpt")
    data = bytearray(open(p, "rb").read())
    data[len(data) // 2] ^= 0x40
    open(p, "wb").write(data)
    with pytest.raises(ck.CheckpointError, match="checksum"):
        ck._parse(p, 1000)

    p = _fresh(tmp_path, "magic.ckpt")
    _mutate_ckpt(p, magic=b"BADMAGIC")
    with pytest.raises(ck.CheckpointError, match="magic"):
        ck._parse(p, 1000)

    p = _fresh(tmp_path, "short.ckpt")
    open(p, "wb").write(b"PICKPT01" + b"\x00" * 10)
    with pytest.raises(ck.CheckpointError):
        ck._parse(p, 1000)

    p = _fresh(tmp_path, "hlen.ckpt")
    _mutate_ckpt(p, header_len=0xFFFFFFFF)
    with pytest.raises(ck.CheckpointError, match="header length"):
        ck._parse(p, 1000)

    p = _fresh(tmp_path, "shortpayload.ckpt")
    _mutate_ckpt(p, mutate_payload=lambda b: b[:-1])
    with pytest.raises(ck.CheckpointError, match="payload too short"):
        ck._parse(p, 1000)

    p = _fresh(tmp_path, "extrapayload.ckpt")
    _mutate_ckpt(p, mutate_payload=lambda b: b + b"\x00")
    with pytest.raises(ck.CheckpointError, match="inconsistency"):
        ck._parse(p, 1000)


def test_checkpoint_quarantines_schema_corruption_but_not_target_mismatch(tmp_path):
    p = _fresh(tmp_path, "badactive.ckpt")
    _mutate_ckpt(p, mutate_header=lambda h: h.update(active_seconds=-5))
    st, notes = ck.load(p, 1000)
    assert st is None and not os.path.exists(p)
    assert any(".corrupt-" in n for n in os.listdir(tmp_path))
    assert any("invalid" in n for n in notes)

    q = str(tmp_path / "other.ckpt")
    ck.save(q, 500, _sample_entries(), 1.0, 40)
    st, notes = ck.load(q, 1000)
    assert st is None and os.path.exists(q)        # another target's file is left alone
    assert any("another target" in n for n in notes)


@pytest.mark.parametrize("mutate", [
    lambda h: h.pop("created"),
    lambda h: h.update(created=None),
    lambda h: h.update(created=""),
    lambda h: h.update(created=123),
    lambda h: h.update(created="not-a-date"),
    lambda h: h.update(created="2026-13-45 99:99:99"),
    lambda h: h.update(created="\u06f2\u06f0\u06f2\u06f6-\u06f1\u06f2-\u06f3\u06f1 \u06f1\u06f2:\u06f0\u06f0:\u06f0\u06f0"),
    lambda h: h.update(block_terms=16385),
    lambda h: h.update(block_terms=1_000_000),
])
def test_checkpoint_rejects_bad_created_and_huge_block_terms(tmp_path, mutate):
    p = _fresh(tmp_path)
    _mutate_ckpt(p, mutate_header=mutate)
    with pytest.raises(ck.CheckpointError):
        ck._parse(p, 1000)


def test_checkpoint_accepts_max_block_terms_boundary(tmp_path):
    p = str(tmp_path / "maxblock.ckpt")
    ck.save(p, 1000, _sample_entries(), 1.0, ck.MAX_BLOCK_TERMS)
    st, notes = ck.load(p, 1000)
    assert ck.MAX_BLOCK_TERMS == 16384
    assert st is not None and st["block_terms"] == ck.MAX_BLOCK_TERMS and not notes


@pytest.mark.parametrize("bad", [0, -1, 16385, True, "40", 40.0])
def test_checkpoint_save_rejects_invalid_block_terms(tmp_path, bad):
    p = str(tmp_path / "badblock.ckpt")
    with pytest.raises(ck.CheckpointError):
        ck.save(p, 1000, _sample_entries(), 1.0, bad)
    assert not os.path.exists(p)


def test_checkpoint_parse_does_not_read_whole_file_into_memory(tmp_path, monkeypatch):
    p = _fresh(tmp_path, "stream.ckpt")
    real_open = open

    class NoUnboundedRead:
        def __init__(self, f):
            self._f = f
        def read(self, n=-1):
            if n is None or n < 0:
                raise AssertionError("checkpoint parser issued an unbounded read")
            return self._f.read(n)
        def __getattr__(self, name):
            return getattr(self._f, name)
        def __enter__(self):
            self._f.__enter__()
            return self
        def __exit__(self, *a):
            return self._f.__exit__(*a)

    def guarded_open(file, *a, **kw):
        f = real_open(file, *a, **kw)
        return NoUnboundedRead(f) if str(file) == p else f

    monkeypatch.setattr("builtins.open", guarded_open)
    st, notes = ck.load(p, 1000)
    assert st is not None and st["k"] == 80 and not notes


def test_checkpoint_quarantine_never_overwrites_an_earlier_corrupt_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(ck.time, "strftime", lambda fmt: "20260101-000000")
    p = _fresh(tmp_path, "same.ckpt")
    data = bytearray(open(p, "rb").read())
    data[100] ^= 0xFF
    open(p, "wb").write(data)
    first_bytes = bytes(data)
    st, notes = ck.load(p, 1000)
    assert st is None
    first = f"{p}.corrupt-20260101-000000"
    assert os.path.exists(first) and open(first, "rb").read() == first_bytes

    # a second corrupt file at the same path within the same second must get a new name
    data[150] ^= 0xFF
    open(p, "wb").write(data)
    second_bytes = bytes(data)
    st, notes = ck.load(p, 1000)
    assert st is None
    quarantined = sorted(n for n in os.listdir(tmp_path) if n.startswith("same.ckpt.corrupt-"))
    assert len(quarantined) == 2
    assert open(first, "rb").read() == first_bytes          # old evidence untouched
    second = [n for n in quarantined if n != os.path.basename(first)][0]
    assert open(str(tmp_path / second), "rb").read() == second_bytes
    assert os.path.basename(second) in notes[0]


def test_checkpoint_remove_all_and_recovery_from_prev(tmp_path):
    p = _fresh(tmp_path, "r.ckpt")
    ck.save(p, 1000, _sample_entries(3), 2.0, 40)
    assert os.path.exists(p + ".prev")
    ck.remove_all(p)
    assert not any(os.path.exists(x) for x in (p, p + ".prev", p + ".tmp"))
    ck.remove_all(p)                               # idempotent
    assert ck.path_for(str(tmp_path), None).endswith("progress_max.ckpt")
    assert ck.path_for(str(tmp_path), 123).endswith("progress_123.ckpt")


# ============================================================ engine pure helpers
def test_resource_estimates_follow_documented_formulas():
    assert pi_engine.estimate_ram_bytes(None) is None
    assert pi_engine.estimate_checkpoint_bytes(None) is None
    assert pi_engine.estimate_disk_bytes(None) is None
    assert pi_engine.estimate_resources(None) is None
    t = 10_000_000
    base = 160 * 2**20
    assert pi_engine.estimate_ram_bytes(t) == int(base + t * 13)
    assert pi_engine.estimate_ram_bytes(0) == base
    assert pi_engine.estimate_ram_bytes(-100) == base
    assert pi_engine.estimate_checkpoint_bytes(t) == int(t * 3)
    assert pi_engine.estimate_checkpoint_bytes(0) == 3
    assert pi_engine.estimate_disk_bytes(t) == int(t * 1.15 + 3 * t * 3 + 4 * 2**20)
    old_bytes = 5_000_000
    assert pi_engine.estimate_disk_bytes(t, existing_bytes=old_bytes) == \
        int(t * 1.15 + 3 * t * 3 + 4 * 2**20) + old_bytes
    est = pi_engine.estimate_resources(t)
    assert est["ram_gb"] == pytest.approx(pi_engine.estimate_ram_bytes(t) / 2**30)
    assert est["disk_gb"] == pytest.approx(pi_engine.estimate_disk_bytes(t) / 2**30)
    assert est["checkpoint_gb"] == pytest.approx(pi_engine.estimate_checkpoint_bytes(t) / 2**30)
    assert est["disk_gb"] > est["checkpoint_gb"] > 0
    est_old = pi_engine.estimate_resources(t, existing_bytes=old_bytes)
    assert est_old["disk_gb"] == pytest.approx(est["disk_gb"] + old_bytes / 2**30)
    assert pi_engine.estimate_disk_bytes(t, existing_bytes=-5) == pi_engine.estimate_disk_bytes(t)


def test_auto_workers_thresholds(monkeypatch):
    monkeypatch.setattr(pi_engine, "physical_cores", lambda: 6)
    assert pi_engine.auto_workers(None) == 6
    assert pi_engine.auto_workers(999_999) == 1
    assert pi_engine.auto_workers(1_999_999) == 1
    assert pi_engine.auto_workers(2_000_000) == 2
    assert pi_engine.auto_workers(5_999_999) == 2
    assert pi_engine.auto_workers(6_000_000) == 4
    assert pi_engine.auto_workers(24_999_999) == 4
    assert pi_engine.auto_workers(25_000_000) == 6
    assert pi_engine.auto_workers(10**9) == 6

    monkeypatch.setattr(pi_engine, "physical_cores", lambda: 16)
    assert pi_engine.auto_workers(None) == 8
    assert pi_engine.auto_workers(6_000_000) == 4
    assert pi_engine.auto_workers(25_000_000) == 8

    monkeypatch.setattr(pi_engine, "physical_cores", lambda: 2)
    assert pi_engine.auto_workers(3_000_000) == 2
    assert pi_engine.auto_workers(10_000_000) == 2
    assert pi_engine.auto_workers(100_000_000) == 2


def test_resolve_workers(monkeypatch):
    monkeypatch.setattr(pi_engine, "auto_workers", lambda target: 5)

    class FakePsutil:
        @staticmethod
        def cpu_count(logical=True):
            return 8

    monkeypatch.setattr(pi_engine, "_psutil_mod", lambda: FakePsutil)
    for req in (0, None, "auto", "Auto", "خودکار"):
        assert pi_engine.resolve_workers(10**8, req) == 5
    assert pi_engine.resolve_workers(10**8, 3) == 3
    assert pi_engine.resolve_workers(10**8, "4") == 4
    assert pi_engine.resolve_workers(10**8, 99) == 8       # capped to logical CPUs
    assert pi_engine.resolve_workers(10**8, -2) == 1
    assert pi_engine.resolve_workers(10**8, "junk") == 5   # falls back to auto
    assert pi_engine.resolve_workers(None, 6) == 6


def test_active_clock_excludes_paused_time(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(pi_engine.time, "monotonic", lambda: now[0])
    clk = pi_engine.ActiveClock()
    assert clk.now() == 0.0                    # not started yet
    clk.start()
    now[0] = 102.0
    clk.start()                                # double start is a no-op
    now[0] = 104.0
    assert clk.now() == pytest.approx(4.0)
    clk.stop()                                 # paused
    now[0] = 200.0
    assert clk.now() == pytest.approx(4.0)
    clk.stop()                                 # double stop is a no-op
    clk.start()                                # resume
    now[0] = 203.0
    assert clk.now() == pytest.approx(7.0)
    clk2 = pi_engine.ActiveClock(base=50.0)
    clk2.start()
    now[0] = 205.0
    assert clk2.now() == pytest.approx(52.0)


def test_eta_estimator_compute_and_final_phases():
    cost_total = pi_engine._work(1000)
    cost_half = pi_engine._work(500)
    est = pi_engine.EtaEstimator(1000, final_seconds=5.0)
    assert est.remaining(0, 0.0) is None
    assert est.remaining(500, 0.0) is None
    assert est.final_remaining(10.0) == 5.0
    assert est.remaining(0, 1.0) is None       # k=0 guard even with active time
    r = est.remaining(500, 10.0)
    assert r == pytest.approx(10.0 * cost_total / cost_half - 10.0 + 5.0)
    est.finish_compute(30.0)
    assert est.compute_end == 30.0
    assert est.final_remaining(31.0) == pytest.approx(4.0)
    assert est.final_remaining(100.0) == 0.0
    assert est.remaining(500, 31.0) == pytest.approx(4.0)    # final mode ignores k
    unlimited = pi_engine.EtaEstimator(None, final_seconds=-3.0)
    assert unlimited.final_seconds == 0.0 and unlimited.remaining(500, 5.0) is None
    assert pi_engine._work(10) < pi_engine._work(100) < pi_engine._work(1000)


def test_fold_matches_direct_binary_splitting_and_does_not_mutate():
    e1 = (0, 300, *bs(0, 300))
    e2 = (300, 777, *bs(300, 777))
    entries = [e1, e2]
    snapshot = list(entries)
    Q, T = pi_engine._fold(entries)
    assert entries == snapshot
    _P, Q0, T0 = bs(0, 777, need_p=False)
    assert Q == Q0 and T == T0
    # single entry: fold just returns Q, T
    Q1, T1 = pi_engine._fold([e1])
    assert Q1 == e1[3] and T1 == e1[4]


def test_rss_tree_and_parent_alive():
    assert pi_engine._rss_tree() > 0
    assert pi_engine._parent_alive() is True


# ============================================================ hardware.py
def test_parse_gpu_output():
    txt = "NVIDIA GeForce RTX 5050, 8192, 1200, 12\nignored, second line"
    assert hardware.parse_gpu_output(txt) == {
        "name": "NVIDIA GeForce RTX 5050", "vram_total_mb": 8192,
        "vram_used_mb": 1200, "util": 12}
    assert hardware.parse_gpu_output("  Tesla T4 , 15360 , 0 , 0 ") == {
        "name": "Tesla T4", "vram_total_mb": 15360, "vram_used_mb": 0, "util": 0}
    for bad in (None, "", "   ", "NVIDIA, 8192, 1200", "NVIDIA, x, 1, 2",
                "NVIDIA, 1, 2, [N/A]", "a, 1, 2, 3, 4"):
        assert hardware.parse_gpu_output(bad) is None


def test_gpu_helpers_use_shutil_and_timeout(monkeypatch):
    monkeypatch.setattr(hardware.shutil, "which", lambda name: None)
    assert hardware.gpu_executable() is None
    assert hardware._gpu() is None

    monkeypatch.setattr(hardware.shutil, "which", lambda name: r"C:\tools\nvidia-smi.exe")
    assert hardware.gpu_executable() == r"C:\tools\nvidia-smi.exe"
    calls = {}

    class Res:
        stdout = "RTX 5050, 8192, 100, 5\n"

    def fake_run(args, **kw):
        calls["args"], calls["kw"] = args, kw
        return Res()

    monkeypatch.setattr(hardware.subprocess, "run", fake_run)
    g = hardware._gpu()
    assert g["name"] == "RTX 5050" and calls["args"][0].endswith("nvidia-smi.exe")
    assert "--query-gpu=name,memory.total,memory.used,utilization.gpu" in calls["args"]
    assert "--format=csv,noheader,nounits" in calls["args"]
    assert calls["kw"]["timeout"] == 5
    assert calls["kw"]["creationflags"] == getattr(hardware.subprocess, "CREATE_NO_WINDOW", 0)

    def boom(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5)

    monkeypatch.setattr(hardware.subprocess, "run", boom)
    assert hardware._gpu() is None


def test_detect_returns_expected_structure(monkeypatch):
    monkeypatch.setattr(hardware, "_gpu", lambda: None)
    monkeypatch.setattr(hardware, "_cpu_flags", lambda: ["AVX2", "FMA"])
    info = hardware.detect()
    for key in ("os", "arch", "cpu", "cores_physical", "cores_logical", "mhz",
                "ram_total_gb", "cpu_flags", "gpu"):
        assert key in info
    assert info["cores_physical"] >= 1 and info["cores_logical"] >= info["cores_physical"]
    assert info["ram_total_gb"] > 0 and info["gpu"] is None
    assert info["cpu_flags"] == ["AVX2", "FMA"]


# ============================================================ rthook_gmpy2.py
def test_rthook_gmpy2_uses_real_metadata_or_fallback():
    import gmpy2
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "rthook_gmpy2.py")
    orig_version = importlib.metadata.version
    spec = importlib.util.spec_from_file_location("rthook_gmpy2_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        # patched global version(): real metadata wins for gmpy2, others unchanged
        real = mod._version("gmpy2")
        assert isinstance(real, str) and real
        try:
            expected = orig_version("gmpy2")
        except importlib.metadata.PackageNotFoundError:
            expected = getattr(gmpy2, "__version__", "0.0.0") or "0.0.0"
        assert real == expected
        # other package names delegate and raise normally
        with pytest.raises(importlib.metadata.PackageNotFoundError):
            mod._version("definitely-not-an-installed-distribution-xyz")

        # metadata missing for gmpy2 -> gmpy2.__version__
        def missing(name, *a, **kw):
            raise importlib.metadata.PackageNotFoundError(name)

        saved_orig = mod._orig_version
        mod._orig_version = missing
        try:
            monkey = pytest.MonkeyPatch()
            monkey.setattr(gmpy2, "__version__", "9.8.7")
            try:
                assert mod._version("gmpy2") == "9.8.7"
            finally:
                monkey.undo()
            assert mod._version("gmpy2") == getattr(gmpy2, "__version__", "0.0.0")
            with pytest.raises(importlib.metadata.PackageNotFoundError):
                mod._version("something-else")
        finally:
            mod._orig_version = saved_orig
    finally:
        importlib.metadata.version = orig_version
    # after cleanup normal metadata lookup is restored
    assert importlib.metadata.version is orig_version
