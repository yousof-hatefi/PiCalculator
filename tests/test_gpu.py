"""Tests for the CUDA/CuPy GPU backend (pi_gpu.py).

Skipped automatically when CUDA / CuPy is not available, so the CPU-only test
suite (and the frozen exe build environment) keeps passing without a GPU.
"""
import json
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import time

import gmpy2
import pytest

import pi_gpu as G
import pi_io
import pi_math

REF_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "reference", "pi_1000000.txt")


@pytest.fixture(scope="module")
def cuda():
    ok, info = G.availability()
    if not ok:
        pytest.skip("CUDA/CuPy unavailable: " + str(info.get("error")))
    yield info
    G._release_pool()


@pytest.fixture(scope="module")
def ref():
    with open(REF_PATH, encoding="ascii") as f:
        text = f.read().strip()
    return text if text.startswith("3.") else "3." + text


def test_availability_info(cuda):
    assert cuda["name"]
    assert cuda["total_gb"] > 0 and cuda["free_gb"] >= 0
    assert cuda["cupy"]
    est = G.estimate_resources(10_000_000)
    assert est["ram_gb"] > 0 and est["vram_gb"] > 0 and est["disk_gb"] > 0
    assert G.estimate_resources(0)["ram_gb"] > 0


def test_bigint_layer_matches_python(cuda, monkeypatch):
    # CPU-only path stays exact too (thresholds untouched -> small operands use gmpy2)
    assert int(G.bmul(7, 9)) == 63
    monkeypatch.setattr(G, "GPU_MIN_BYTES", 1)
    monkeypatch.setattr(G, "UNBALANCED_MIN", 1)
    import random
    rng = random.Random(20261220)
    for bits in (64, 1000, 4096, 30000):
        x = rng.getrandbits(bits) | 1
        y = rng.getrandbits(max(8, bits - 17)) | 1
        gx, gy = G._togpu(x), G._togpu(y)
        assert G._toint(G.bmul(gx, gy)) == x * y
        assert G._toint(G.bmul(gx, x)) == x * x          # CPU operand + GPU operand
        assert G._toint(G.badd(gx, gy)) == x + y
        hi, lo = (x, y) if x >= y else (y, x)
        assert G._toint(G.bsub(G._togpu(hi), G._togpu(lo))) == hi - lo
        assert G._toint(G.bshl(gx, 13)) == x << 13
        assert G._toint(G.bshr(gx, 13)) == x >> 13
        assert G._toint(G.bmul_small(gx, 426880)) == x * 426880
        assert G.bmul(G._togpu(0), gy) == 0


def test_normalize_adversarial_carry_chain(cuda):
    # 0xFF... operands create huge carry chains across the base-256 limbs; the
    # normaliser must still terminate (CPU fallback) and be exact.
    n = 1500
    x = (1 << (n * 8)) - 1
    y = (1 << (n * 8)) - 7
    r = G._gpu_mul(G._togpu(x), G._togpu(y))
    assert G._toint(r) == x * y
    # subtraction with a long borrow chain
    a = G._togpu(1 << (800 * 8))
    b = G._togpu(1)
    assert G._toint(G.bsub(a, b)) == (1 << (800 * 8)) - 1


def test_chunked_overlap_add_is_exact(cuda, monkeypatch):
    old = G._max_fft_log2
    G._max_fft_log2 = 12                            # 4096-point max, chunk = 2048 bytes
    monkeypatch.setattr(G, "GPU_MIN_BYTES", 1)
    monkeypatch.setattr(G, "UNBALANCED_MIN", 1)
    try:
        x = (1 << (9000 * 8)) - 123456789
        y = (1 << (7300 * 8)) - 987654321
        r = G._gpu_mul(G._togpu(x), G._togpu(y))
        assert G._toint(r) == x * y
        # force the public bmul to take the chunked GPU path as well
        bx, by = G._togpu(x), G._togpu(y)
        assert G._toint(G.bmul(bx, by)) == x * y
    finally:
        G._max_fft_log2 = old
        G._release_pool()


def test_compute_small_digits_exact(cuda, ref):
    stages = []

    def prog(stage, frac):
        stages.append((stage, frac))

    for d in (1, 100, 500, 1000, 2500):
        s = G.compute_pi_digits(d, progress=prog)
        assert s == "3" + ref[2:2 + d], d
    assert G.compute_pi_string(300) == ref[:302]
    names = [st for st, _ in stages]
    for st in ("split", "sqrt", "div", "decimal"):
        assert st in names
    assert all(0.0 <= f <= 1.0 for _, f in stages)
    assert stages[-1] == ("decimal", 1.0)


def test_compute_medium_100k_exact_and_cancellable(cuda, ref):
    s = G.compute_pi_digits(100_000)
    assert s == "3" + ref[2:100_002]

    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 3

    with pytest.raises(G.Cancelled):
        G.compute_pi_digits(100_000, cancel=cancel)


def test_worker_protocol_in_process(cuda, tmp_path, ref):
    out = tmp_path / "pi_2000.txt"
    cmd_q, evt_q = queue.Queue(), queue.Queue()
    G.worker(2000, None, str(out), cmd_q, evt_q, 1, False,
             {"target_digits": 2000, "app": "pytest"})
    events = []
    while True:
        try:
            events.append(evt_q.get_nowait())
        except queue.Empty:
            break
    kinds = [e[0] for e in events]
    assert "init" in kinds and "done" in kinds and "error" not in kinds
    init = events[0][1]
    assert init["backend"] == "gpu" and init["workers"] == 1
    assert any(e[0] == "progress" and len(e) == 5 and 0.0 <= e[4] <= 1.0 for e in events)
    assert any(e[0] == "stage" and e[1] == "split" for e in events)
    assert events[-1][0] == "done"
    path, n, active, stats = events[-1][1:5]
    assert path == str(out) and n == 2000 and active > 0
    assert stats["backend"] == "gpu" and stats["device"] == cuda["name"]
    assert out.read_text(encoding="ascii") == ref[:2002]
    meta = json.loads((tmp_path / "pi_2000.txt.meta.json").read_text(encoding="utf-8"))
    assert meta["backend"] == "gpu" and meta["digits_saved"] == 2000
    assert meta["certified"] is True and meta["sha256"]


def test_worker_rejects_save_only_and_unlimited(cuda, tmp_path):
    for kw in ({"save_only": True}, {"target": None}):
        cmd_q, evt_q = queue.Queue(), queue.Queue()
        args = dict(target=1000, ckpt=None, out_path=str(tmp_path / "x.txt"),
                    cmd_q=cmd_q, evt_q=evt_q, workers=1, save_only=False, meta={})
        args.update(kw)
        G.worker(**args)
        evt = evt_q.get_nowait()
        assert evt[0] == "error"
    assert not (tmp_path / "x.txt").exists()


def test_worker_warns_on_unsupported_commands_and_stops(cuda, tmp_path):
    cmd_q, evt_q = queue.Queue(), queue.Queue()
    cmd_q.put(("pause",))
    cmd_q.put(("save",))
    cmd_q.put(("resume",))
    G.worker(3000, None, str(tmp_path / "y.txt"), cmd_q, evt_q, 1, False, {})
    events = []
    while True:
        try:
            events.append(evt_q.get_nowait())
        except queue.Empty:
            break
    assert any(e[0] == "warning" and "توقف موقت" in e[1] for e in events)
    assert any(e[0] == "warning" and "میانی" in e[1] for e in events)
    assert events[-1][0] == "done"

    # A pre-queued stop cancels the run and emits 'stopped' (no output file).
    out = tmp_path / "z.txt"
    cmd_q, evt_q = queue.Queue(), queue.Queue()
    cmd_q.put(("stop",))
    G.worker(200_000, None, str(out), cmd_q, evt_q, 1, False, {})
    events = []
    while True:
        try:
            events.append(evt_q.get_nowait())
        except queue.Empty:
            break
    assert events[-1][0] == "stopped"
    assert not out.exists()


def test_worker_in_spawned_process(cuda, tmp_path, ref):
    ctx = mp.get_context("spawn")
    out = tmp_path / "pi_1500.txt"
    cmd_q, evt_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=G.worker,
                       args=(1500, None, str(out), cmd_q, evt_q, 1, False, {"x": 1}))
    proc.start()
    proc.join(90)
    assert proc.exitcode == 0
    events = []
    while True:
        try:
            events.append(evt_q.get_nowait())
        except queue.Empty:
            break
    assert events[-1][0] == "done"
    assert out.read_text(encoding="ascii") == ref[:1502]


def test_worker_stop_in_spawned_process(cuda, tmp_path):
    ctx = mp.get_context("spawn")
    out = tmp_path / "pi_stopped.txt"
    cmd_q, evt_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=G.worker,
                       args=(10_000_000, None, str(out), cmd_q, evt_q, 1, False, {}))
    proc.start()
    deadline = time.monotonic() + 60
    seen_init = seen_progress = False
    while time.monotonic() < deadline and not (seen_init and seen_progress):
        try:
            msg = evt_q.get(timeout=0.2)
        except queue.Empty:
            if not proc.is_alive():
                break
            continue
        seen_init = seen_init or msg[0] == "init"
        seen_progress = seen_progress or msg[0] == "progress"
    assert seen_init and seen_progress, "worker did not start"
    cmd_q.put(("stop",))
    proc.join(60)
    assert not proc.is_alive(), "GPU worker ignored stop"
    events = []
    while True:
        try:
            events.append(evt_q.get_nowait())
        except queue.Empty:
            break
    assert events[-1][0] == "stopped", events[-3:]
    assert not out.exists() and not (tmp_path / "pi_stopped.txt.meta.json").exists()


def test_self_test_gpu_entry_point(cuda):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, os.path.join(root, "pi_app.py"),
                        "--self-test-gpu", "2000"],
                       cwd=root, env=env, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "SELF-TEST OK" in r.stdout and "2000 digits" in r.stdout and "(gpu)" in r.stdout


def test_estimate_box_and_preflight_gpu(monkeypatch):
    import app_controller as ac
    import pi_gpu
    est = pi_gpu.estimate_resources(10_000_000)
    issues = ac.preflight_run(10_000_000, backend="gpu", vram_total_gb=8.0,
                              total_ram_gb=32.0, available_ram_gb=24.0, free_disk_gb=50.0)
    assert issues == []
    issues = ac.preflight_run(10_000_000, backend="gpu", vram_total_gb=est["vram_gb"] * 0.5,
                              total_ram_gb=32.0, available_ram_gb=24.0, free_disk_gb=50.0)
    assert issues and issues[0][0] == "error" and "VRAM" in issues[0][1]


def test_gpu_disk_estimate_and_preflight_count_existing_destination():
    import app_controller as ac
    t = 100_000_000
    base = G.estimate_resources(t)["disk_gb"]
    old_bytes = 120_000_000                       # an existing 100M-digit output
    est = G.estimate_resources(t, existing_bytes=old_bytes)
    assert est["disk_gb"] == pytest.approx(base + old_bytes / 2**30)
    assert G.estimate_resources(t, existing_bytes=-1)["disk_gb"] == pytest.approx(base)
    free_gb = base * 1.05                         # enough for new output only, not old+new
    common = dict(available_ram_gb=1e6, total_ram_gb=1e6, free_disk_gb=free_gb,
                  backend="gpu", vram_total_gb=8.0)
    assert ac.preflight_run(t, **common) == []
    issues = ac.preflight_run(t, existing_output_bytes=old_bytes, **common)
    assert issues and issues[0][0] == "error" and "دیسک" in issues[0][1]


# ------------------------------------------------------------------ regressions
@pytest.mark.parametrize("terms", [6, 7, 12, 30, 75])
@pytest.mark.parametrize("leaf_terms", [1, 3, 5])
def test_binary_split_with_odd_leaf_terms_matches_cpu(terms, leaf_terms):
    """Splitting is purely additive: odd leaf sizes must give exactly the same Q, T."""
    _P, Q, T = pi_math.bs(0, terms, need_p=False)
    Qg, Tg = G._binary_split(terms, leaf_terms=leaf_terms)
    assert G._toint(Qg) == int(Q)
    assert G._toint(Tg) == int(T)


def test_binary_split_odd_leaves_produce_correct_pi_digits(ref):
    n = 100
    k = pi_math.terms_needed(n)
    Q, T = G._binary_split(k, leaf_terms=3)
    assert pi_math.pi_digits(Q, T, n, k) == "3" + ref[2:2 + n]


def test_bmul_rejects_negative_operands():
    with pytest.raises(ValueError):
        G.bmul(10, -3)
    with pytest.raises(ValueError):
        G.bmul(-10, 3)


def test_compute_odd_leaf_terms_matches_reference(cuda, ref):
    got = G.compute_pi_digits(200, leaf_terms=3)
    assert got == "3" + ref[2:202]


@pytest.mark.parametrize("args,kwargs", [
    ((0,), {}),
    ((-5,), {}),
    ((100,), {"leaf_terms": 0}),
    ((100,), {"leaf_terms": -1}),
    ((G.MAX_TARGET + 1,), {}),
])
def test_compute_validates_inputs_before_touching_cuda(monkeypatch, args, kwargs):
    def forbidden():
        raise AssertionError("CUDA must not be loaded for invalid input")
    monkeypatch.setattr(G, "_load_cupy", forbidden)
    with pytest.raises(ValueError):
        G.compute_pi_digits(*args, **kwargs)


def test_binary_split_rejects_nonpositive_arguments():
    for bad in (0, -1, -99):
        with pytest.raises(ValueError):
            G._binary_split(6, leaf_terms=bad)
        with pytest.raises(ValueError):
            G._binary_split(bad, leaf_terms=2)


@pytest.mark.parametrize("argv", [
    ["0"],
    ["-5"],
    [str(G.MAX_TARGET + 1)],
    ["100", "--leaf-terms", "0"],
    ["100", "--leaf-terms", "-2"],
])
def test_cli_rejects_invalid_arguments_without_computing(monkeypatch, argv):
    def forbidden(*args, **kwargs):
        raise AssertionError("compute_pi_digits must not run for invalid CLI input")
    monkeypatch.setattr(G, "compute_pi_digits", forbidden)
    with pytest.raises(SystemExit) as ei:
        G._cli(argv)
    assert ei.value.code != 0


def test_cli_preview_places_decimal_after_first_digit(monkeypatch, capsys):
    digits = "314159265358979323846" + "0" * 80
    monkeypatch.setattr(G, "compute_pi_digits", lambda *a, **k: digits)
    assert G._cli(["100", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "3.1415926535..." in out
    assert "31.415" not in out


@pytest.mark.parametrize("target", [0, -1, G.MAX_TARGET + 1])
def test_worker_rejects_invalid_targets_before_cuda(monkeypatch, tmp_path, target):
    calls = []
    def availability():
        calls.append(1)
        return False, {"error": "should not be reached"}
    monkeypatch.setattr(G, "availability", availability)
    cmd_q, evt_q = queue.Queue(), queue.Queue()
    G.worker(target, None, str(tmp_path / "bad.txt"), cmd_q, evt_q, 1, False, {})
    assert not calls
    evt = evt_q.get_nowait()
    assert evt[0] == "error" and "ارقام" in evt[1]
    assert not (tmp_path / "bad.txt").exists()


def test_worker_stop_during_output_write_cleans_up(monkeypatch, tmp_path):
    """STOP arriving while the GPU result is being written must abort and leave no files."""
    monkeypatch.setattr(G, "availability", lambda: (True, {"name": "fake-gpu"}))
    monkeypatch.setattr(G, "_max_fft", lambda: 18)
    digits = "3" + "1" * (pi_io.OUTPUT_CHUNK_CHARS + 100)
    monkeypatch.setattr(G, "compute_pi_digits", lambda *a, **k: digits)

    cmd_q, evt_q = queue.Queue(), queue.Queue()
    real_chunks = pi_io._digit_chunks

    def chunks_with_stop(text, *a, **kw):
        cmd_q.put(("stop",))
        yield from real_chunks(text, *a, **kw)

    monkeypatch.setattr(pi_io, "_digit_chunks", chunks_with_stop)
    out = tmp_path / "stopped_write.txt"
    G.worker(1000, None, str(out), cmd_q, evt_q, 1, False, {})
    events = []
    while True:
        try:
            events.append(evt_q.get_nowait())
        except queue.Empty:
            break
    assert events[-1][0] == "stopped", events[-3:]
    assert not out.exists() and not os.path.exists(str(out) + ".meta.json")
    assert not [f for f in os.listdir(tmp_path) if ".tmp-" in f]


def test_load_cupy_retries_after_transient_failure(monkeypatch):
    class FakeRuntime:
        def __init__(self):
            self.ready = False
        def getDeviceCount(self):
            if not self.ready:
                raise RuntimeError("driver still starting")
            return 1

    class FakeCuda:
        def __init__(self):
            self.runtime = FakeRuntime()

    class FakeCupy:
        __version__ = "0.0-test"
        def __init__(self):
            self.cuda = FakeCuda()
        def zeros(self, n):
            return [0] * n

    fake = FakeCupy()
    monkeypatch.setattr(G, "_cp", None)
    monkeypatch.setattr(G, "_import_error", None)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    assert G._load_cupy() is None
    assert G._import_error is not None
    fake.cuda.runtime.ready = True
    assert G._load_cupy() is fake
    assert G._import_error is None


def test_max_fft_env_override_is_not_cached_stale(monkeypatch):
    monkeypatch.setattr(G, "_max_fft_log2", None)
    monkeypatch.setenv("PI_GPU_MAX_FFT_LOG2", "20")
    assert G._max_fft() == 20
    monkeypatch.setenv("PI_GPU_MAX_FFT_LOG2", "22")
    assert G._max_fft() == 22
