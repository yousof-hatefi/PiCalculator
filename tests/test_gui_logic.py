"""Headless tests of the pure UI logic in app_controller.py (no Qt / display needed).

Covers Persian/Arabic digit parsing, number formatting, preflight checks with the
engine's cost model, and every state-machine transition driven by engine events.
"""
import pytest

import app_controller as ac
import pi_engine


# ----------------------------------------------------------------- digit / number parsing
def test_to_fa_digits_and_formatters():
    assert ac.to_fa_digits("0123456789") == "۰۱۲۳۴۵۶۷۸۹"
    assert ac.to_fa_digits("abc") == "abc"
    assert ac.fa_num(1234567) == "۱٬۲۳۴٬۵۶۷"
    assert ac.fa_num(0) == "۰"
    assert ac.fa_decimal(12.345, 2) == "۱۲٫۳۵"
    assert ac.fa_decimal(0, 1) == "۰٫۰"
    assert ac.fa_percent(0.426) == "۴۳٪"
    assert ac.fa_percent(0) == "۰٪"
    assert ac.fa_percent(1) == "۱۰۰٪"
    assert ac.fa_percent(5) == "۱۰۰٪"          # clamped
    assert ac.fa_percent(-1) == "۰٪"
    assert ac.fa_percent("bad") == "۰٪"


@pytest.mark.parametrize("text,expected", [
    ("1,234,567", "1234567"),
    ("۱۲۳٬۴۵۶", "123456"),
    ("١٢٣٤٥٦", "123456"),
    ("1 000\u00a0200", "1000200"),
    ("1_000", "1000"),
    ("\u200e۱۲۳\u200f", "123"),
])
def test_normalize_digits(text, expected):
    assert ac.normalize_digits(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("1000000", 1_000_000),
    ("۱۰۰٬۰۰۰٬۰۰۰", 100_000_000),
    ("١٢٣٤", 1234),
    ("1,234", 1234),
    ("1", 1),
    ("00000000000005", 5),
    ("۰۰۰۰۱۲۳", 123),
    ("\uff15", 5),                    # fullwidth digits stay accepted
    ("\u096b", 5),                    # Devanagari decimal digit (int() accepts it)
    (str(ac.MAX_TARGET), ac.MAX_TARGET),
])
def test_parse_digits_accepts_persian_arabic_and_separators(text, expected):
    assert ac.parse_digits(text) == expected


@pytest.mark.parametrize("text", [
    "", "   ", "abc", "12.5", "0", "0000", "-5", "۱۲۳abc", "1e6", str(ac.MAX_TARGET + 1),
    "9" * 20, "\u00b2", "\u2460",          # superscript 2 / circled 1: isdigit() but not int()-able
])
def test_parse_digits_rejects_invalid(text):
    with pytest.raises(ValueError) as ei:
        ac.parse_digits(text)
    assert "تعداد ارقام" in str(ei.value), str(ei.value)


def test_parse_digits_nondecimal_unicode_gets_persian_message():
    for text in ("\u00b2", "\u2460"):
        with pytest.raises(ValueError, match="تعداد ارقام"):
            ac.parse_digits(text)


def test_preflight_counts_existing_destination_when_overwriting():
    t = 100_000_000
    est = pi_engine.estimate_resources(t)
    old_gb = 2.0
    free_gb = est["disk_gb"] + 0.5                  # fits the new file, not old + new
    assert ac.preflight_run(t, available_ram_gb=1e6, total_ram_gb=1e6,
                            free_disk_gb=free_gb) == []
    issues = ac.preflight_run(t, available_ram_gb=1e6, total_ram_gb=1e6,
                              free_disk_gb=free_gb, existing_output_bytes=int(old_gb * 2**30))
    assert issues and issues[0][0] == "error" and "دیسک" in issues[0][1]


def test_parse_digits_messages_are_persian():
    with pytest.raises(ValueError, match="حداقل"):
        ac.parse_digits("0")
    with pytest.raises(ValueError, match="حداقل"):
        ac.parse_digits("0000")
    with pytest.raises(ValueError, match="بزرگ"):
        ac.parse_digits("9" * 14)
    with pytest.raises(ValueError, match="پشتیبانی"):
        ac.parse_digits(str(ac.MAX_TARGET + 1))


@pytest.mark.parametrize("text,expected", [
    ("", 0.0), ("   ", 0.0), ("۰", 0.0), ("0", 0.0), ("2", 2.0),
    ("۲٫۵", 2.5), ("2.5", 2.5), ("2,5", 2.5), ("1,234.5", 1234.5),
    ("1٬234", 1234.0), ("0.125", 0.125), ("۱۲۳۴", 1234.0), ("1000000", 1_000_000.0),
])
def test_parse_memory_gb(text, expected):
    assert ac.parse_memory_gb(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", [
    "abc", "-1", "-0.5", "1.2.3", "1,2,3", "nan", "inf", "1e3", "1000001", "۲٫۵٫۱",
])
def test_parse_memory_gb_rejects_invalid(text):
    with pytest.raises(ValueError):
        ac.parse_memory_gb(text)


def test_fmt_time_and_eta():
    assert ac.fmt_time(None) == "—"
    assert ac.fmt_time(0) == "۰۰:۰۰:۰۰"
    assert ac.fmt_time(3661) == "۰۱:۰۱:۰۱"
    assert ac.fmt_time(59.9) == "۰۰:۰۰:۵۹"
    assert ac.fmt_time("bad") == "—"
    assert ac.fmt_eta(None) == "—"
    assert ac.fmt_eta(0) == "۰ ثانیه"
    assert ac.fmt_eta(42) == "۴۲ ثانیه"
    assert ac.fmt_eta(125) == "۲ دقیقه و ۵ ثانیه"
    assert ac.fmt_eta(3600 + 125) == "۱ ساعت و ۲ دقیقه"
    assert ac.fmt_eta(-10) == "۰ ثانیه"
    assert ac.fmt_eta("bad") == "—"


# ----------------------------------------------------------------- preflight
def test_preflight_unlimited_and_comfortable_targets():
    assert ac.preflight_run(None) == []
    t = 1_000_000
    est = pi_engine.estimate_resources(t)
    issues = ac.preflight_run(t, 0.0, available_ram_gb=est["ram_gb"] * 10,
                              total_ram_gb=est["ram_gb"] * 20,
                              free_disk_gb=est["disk_gb"] * 10)
    assert issues == []


def test_preflight_disk_error():
    t = 10**9
    est = pi_engine.estimate_resources(t)
    issues = ac.preflight_run(t, 0.0, available_ram_gb=1e6, total_ram_gb=1e6,
                              free_disk_gb=est["disk_gb"] / 2)
    levels = [lvl for lvl, _ in issues]
    assert "error" in levels
    disk_msg = [m for lvl, m in issues if lvl == "error" and "دیسک" in m]
    assert disk_msg and ac.fa_decimal(est["disk_gb"], 2) in disk_msg[0]


def test_preflight_total_ram_error_and_no_available_warning():
    t = 10**9
    est = pi_engine.estimate_resources(t)
    issues = ac.preflight_run(t, 0.0, available_ram_gb=0.0,
                              total_ram_gb=est["ram_gb"] / 2,
                              free_disk_gb=est["disk_gb"] * 10)
    errs = [m for lvl, m in issues if lvl == "error"]
    warns = [m for lvl, m in issues if lvl == "warn"]
    assert any("RAM کل" in m for m in errs)
    assert warns == []                            # the stronger error replaces the warning


def test_preflight_low_available_memory_warns():
    t = 100_000_000
    est = pi_engine.estimate_resources(t)
    issues = ac.preflight_run(t, 0.0, available_ram_gb=est["ram_gb"] * 0.5,
                              total_ram_gb=est["ram_gb"] * 10,
                              free_disk_gb=est["disk_gb"] * 10)
    assert [lvl for lvl, _ in issues] == ["warn"]
    assert "RAM آزاد" in issues[0][1]


def test_preflight_memory_limit_warning():
    t = 10_000_000
    est = pi_engine.estimate_resources(t)
    issues = ac.preflight_run(t, mem_gb=est["ram_gb"] / 2,
                              available_ram_gb=est["ram_gb"] * 10,
                              total_ram_gb=est["ram_gb"] * 20,
                              free_disk_gb=est["disk_gb"] * 10)
    assert [lvl for lvl, _ in issues] == ["warn"]
    assert "سقف حافظه" in issues[0][1]


def test_preflight_available_threshold_boundary():
    t = 10_000_000
    est = pi_engine.estimate_resources(t)
    # exactly at 0.95 * available -> allowed (condition is strict >)
    ok = ac.preflight_run(t, 0.0, available_ram_gb=est["ram_gb"] / 0.95 + 1e-6,
                          total_ram_gb=est["ram_gb"] * 10, free_disk_gb=None)
    assert ok == []
    warn = ac.preflight_run(t, 0.0, available_ram_gb=est["ram_gb"] / 0.95 - 1e-6,
                            total_ram_gb=est["ram_gb"] * 10, free_disk_gb=None)
    assert [lvl for lvl, _ in warn] == ["warn"]


# ----------------------------------------------------------------- state machine
class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_begin_and_reset_preview_clear_previous_run():
    c = ac.AppController()
    c.begin(2_000_000)
    assert (c.state, c.target, c.digits, c.phase, c.resumed, c.save_only) == \
        ("running", 2_000_000, 0, "compute", False, False)
    c.on_init({"workers": 2, "block_size": 1000, "k": 500, "resumed": True})
    c.on_progress(600_000, 3.0)
    c.on_eta(12.0, 0.3)
    c.on_phase("finalizing", 5.0)
    c.on_done("out.txt", 2_000_000, 42.0, {"compute_s": 30.0})
    assert c.state == "done" and c.stats["compute_s"] == 30.0
    c.reset_preview(12345)
    assert c.state == "idle" and c.target == 12345 and c.digits == 0
    assert c.active == 0.0 and c.eta is None and c.phase == "compute"
    assert c.stage is None and c.resumed is False and c.actual_workers is None
    assert c.block_size is None and c.out_path is None and c.stats is None
    assert c.error is None and c.save_only is False


def test_progress_pause_resume_and_no_flicker():
    clk = FakeClock()
    c = ac.AppController(clock=clk)
    c.begin(1_000_000)
    c.on_init({"workers": 4, "block_size": 250, "k": 0, "resumed": False})
    assert c.actual_workers == 4 and c.block_size == 250 and c.resumed is False
    c.on_init({"resumed": True, "k": 777})
    assert c.resumed is True and c.digits == 0     # certified digits come with progress
    c.on_progress(100_000, 2.0, "running")
    assert (c.digits, c.active, c.state) == (100_000, 2.0, "running")

    c.mark_pause_requested()
    assert c.state == "pausing"
    # a block finishing after the click reports "running": keep "pausing"
    c.on_progress(110_000, 2.2, "running")
    assert c.state == "pausing"
    c.on_progress(110_000, 2.2, "paused")
    assert c.state == "paused"
    c.mark_resume_requested()
    assert c.state == "running"
    c.on_progress(120_000, 2.4, "running")
    assert c.state == "running" and c.digits == 120_000
    # if a delayed "paused" report still arrives, trust the engine and show paused
    c.on_progress(120_000, 2.4, "paused")
    assert c.state == "paused"


def test_stop_request_blocks_progress_state_overrides():
    c = ac.AppController()
    c.begin(5_000_000)
    c.on_progress(10_000, 1.0)
    c.mark_stop_requested()
    assert c.state == "stopping"
    c.on_progress(20_000, 1.2, "running")
    c.on_progress(20_000, 1.2, "paused")
    assert c.state == "stopping"
    c.on_stopped(20_000)
    assert c.state == "idle" and c.phase == "compute" and c.stage is None
    assert c.eta is None and c.frac is None and c.digits == 20_000
    c.on_stopped(5_000)                            # digits never go backwards
    assert c.digits == 20_000
    c.on_stopped("bad")
    assert c.digits == 20_000


def test_eta_countdown_and_snapshot_fields():
    clk = FakeClock(500.0)
    c = ac.AppController(clock=clk)
    c.begin(1_000_000, now=500.0)
    c.on_progress(250_000, 5.0)
    c.on_eta(20.0, 0.25, "compute", now=500.0)
    snap = c.snapshot(now=505.0)
    assert snap["eta"] == pytest.approx(15.0)
    assert snap["speed"] == pytest.approx(50_000.0)
    assert snap["progress"] == pytest.approx(0.25)
    assert snap["target"] == 1_000_000 and snap["state"] == "running"
    assert c.snapshot(now=600.0)["eta"] == 0.0     # never negative
    c.mark_pause_requested()
    assert c.snapshot(now=505.0)["eta"] == pytest.approx(15.0)  # pausing still shows ETA
    c.on_progress(250_000, 5.0, "paused")
    assert c.state == "paused" and c.snapshot(now=506.0)["eta"] is None


def test_progress_is_clamped_and_none_for_unlimited():
    c = ac.AppController()
    c.begin(1000)
    c.on_progress(1500, 1.0)
    assert c.snapshot()["progress"] == 1.0
    c.begin(None)
    c.on_progress(10_000, 1.0)
    snap = c.snapshot()
    assert snap["progress"] is None and snap["target"] is None
    assert snap["speed"] == pytest.approx(10_000.0)
    c.on_progress(0, 0.0)
    assert c.snapshot()["speed"] == 0.0


def test_final_phase_stage_and_eta_flow():
    clk = FakeClock(10.0)
    c = ac.AppController(clock=clk)
    c.begin(100_000)
    c.on_progress(100_000, 8.0)
    c.on_phase("finalizing", 6.0, now=10.0)
    assert (c.state, c.phase, c.stage, c.frac) == ("finalizing", "final", "fold", None)
    snap = c.snapshot(now=12.0)
    assert snap["eta"] == pytest.approx(4.0)
    c.on_stage("sqrt", 3.5, now=12.5)
    assert c.stage == "sqrt" and c.snapshot(now=13.0)["eta"] == pytest.approx(3.0)
    c.on_phase("finalizing")                        # without remaining keeps prior ETA
    assert c.stage == "fold"
    c.on_stage("write")                             # without remaining keeps ETA too
    assert c.stage == "write"


def test_saved_save_only_and_live_save():
    c = ac.AppController()
    c.begin(5000)
    c.on_progress(1000, 1.0)
    c.on_saved("live.txt", 1000)                   # live save during a run
    assert c.state == "running" and c.digits == 1000 and c.save_only is False

    c.begin_save_only(5000)
    assert c.state == "saving" and c.save_only is True and c.eta is None and c.error is None
    c.on_saved("partial.txt", 1234)
    assert c.state == "idle" and c.save_only is False and c.digits == 1234
    assert c.eta is None


def test_done_and_error_states():
    c = ac.AppController()
    c.begin(2000)
    c.on_done("C:/out/pi.txt", 2000, 12.5, {"compute_s": 8.0, "extract_s": 4.0, "write_s": 0.5})
    assert c.state == "done" and c.phase == "final" and c.stage == "write"
    assert c.digits == 2000 and c.active == 12.5
    assert c.eta == 0.0 and c.frac == 1.0 and c.out_path == "C:/out/pi.txt"
    assert c.stats["extract_s"] == 4.0 and c.save_only is False
    snap = c.snapshot()
    assert snap["progress"] == 1.0 and snap["speed"] == pytest.approx(160.0)

    c.on_error("boom")
    assert c.state == "error" and c.error == "boom" and c.eta is None
    assert c.save_only is False
    snap = c.snapshot()
    assert snap["state"] == "error" and snap["error"] == "boom"


def test_mark_methods_ignore_invalid_transitions():
    c = ac.AppController()
    c.mark_pause_requested()
    c.mark_resume_requested()
    c.mark_stop_requested()
    assert c.state == "idle"                        # none of them apply while idle
    c.begin(10)
    c.mark_pause_requested()
    c.mark_stop_requested()                         # allowed from pausing
    assert c.state == "stopping"
    c.mark_resume_requested()
    assert c.state == "stopping"
    c.begin_save_only(10)
    c.mark_stop_requested()
    assert c.state == "saving"
    c.on_done("x", 10, 1.0)
    c.mark_stop_requested()
    assert c.state == "done"


# ----------------------------------------------------------------- GPU backend
def test_gpu_backend_work_fraction_progress_and_snapshot():
    c = ac.AppController()
    assert c.backend == "cpu" and c.work_frac is None
    c.begin(10_000_000, backend="gpu")
    assert c.backend == "gpu" and c.work_frac is None
    c.on_init({"workers": 1, "block_size": 0, "k": 0, "resumed": False, "backend": "gpu"})
    assert c.backend == "gpu" and c.actual_workers == 1 and c.block_size == 0
    # GPU reports no certified digits while running: the 5th progress field drives the ring
    c.on_progress(0, 2.0, "running", frac=0.42)
    assert c.digits == 0 and c.work_frac == pytest.approx(0.42)
    snap = c.snapshot()
    assert snap["backend"] == "gpu" and snap["work_frac"] == pytest.approx(0.42)
    assert snap["progress"] == pytest.approx(0.42)   # not digits/target (which would be 0)
    assert snap["speed"] == 0.0                      # no per-digit throughput in GPU mode
    # out-of-range / malformed fractions are clamped or ignored
    c.on_progress(0, 2.0, "running", frac=5)
    assert c.snapshot()["progress"] == 1.0
    c.on_progress(0, 2.0, "running", frac="bad")
    assert c.work_frac == 1.0
    c.on_progress(0, 2.0, "running", frac=-0.5)
    assert c.snapshot()["progress"] == 0.0
    # stop request blocks progress state overrides (same as CPU)
    c.mark_stop_requested()
    c.on_progress(0, 2.0, "running", frac=0.6)
    assert c.state == "stopping"
    c.on_stopped(0)
    assert c.state == "idle" and c.work_frac is None and c.stage is None
    # a second GPU run completes: fixed target progress and work fraction both reach 1
    c.begin(5000, backend="gpu")
    c.on_progress(0, 1.0, "running", frac=0.86)
    c.on_done("out.txt", 5000, 3.0, {"backend": "gpu", "compute_s": 2.5, "write_s": 0.1})
    snap = c.snapshot()
    assert snap["state"] == "done" and snap["progress"] == 1.0 and snap["work_frac"] == 1.0
    assert snap["stage"] == "write" and snap["backend"] == "gpu"
    # error clears the work fraction; reset_preview returns to the CPU default
    c.begin(5000, backend="gpu")
    c.on_error("boom")
    assert c.state == "error" and c.work_frac is None
    c.reset_preview(1000)
    assert c.backend == "cpu" and c.work_frac is None
    c.begin_save_only(1000)
    assert c.backend == "cpu" and c.work_frac is None


def test_preflight_gpu_uses_gpu_estimates_and_vram_check(monkeypatch):
    import pi_gpu
    est = {"ram_gb": 1.5, "vram_gb": 3.0, "disk_gb": 0.1}
    monkeypatch.setattr(pi_gpu, "estimate_resources",
                        lambda t, existing_bytes=0: dict(est))
    # comfortable GPU run; mem_gb is ignored in GPU mode (no checkpoint/memory cap)
    issues = ac.preflight_run(10_000_000, mem_gb=0.05, available_ram_gb=24.0,
                              total_ram_gb=32.0, free_disk_gb=10.0,
                              backend="gpu", vram_total_gb=8.0)
    assert issues == []
    # VRAM error when the estimate exceeds 90% of the card's VRAM
    issues = ac.preflight_run(10_000_000, available_ram_gb=24.0, total_ram_gb=32.0,
                              free_disk_gb=10.0, backend="gpu", vram_total_gb=3.2)
    assert [lvl for lvl, _ in issues] == ["error"]
    assert "VRAM" in issues[0][1] or "کارت گرافیک" in issues[0][1]
    # exactly at 90% is allowed (strict >)
    assert ac.preflight_run(10_000_000, available_ram_gb=24.0, total_ram_gb=32.0,
                            free_disk_gb=10.0, backend="gpu", vram_total_gb=3.0 / 0.9) == []
    # RAM and disk errors still apply in GPU mode
    issues = ac.preflight_run(10_000_000, available_ram_gb=0.5, total_ram_gb=1.0,
                              free_disk_gb=0.01, backend="gpu", vram_total_gb=8.0)
    errs = [m for lvl, m in issues if lvl == "error"]
    assert any("دیسک" in m for m in errs) and any("RAM" in m for m in errs)
    # low free RAM warns
    issues = ac.preflight_run(10_000_000, available_ram_gb=1.0, total_ram_gb=32.0,
                              free_disk_gb=10.0, backend="gpu", vram_total_gb=8.0)
    assert [lvl for lvl, _ in issues] == ["warn"] and "RAM آزاد" in issues[0][1]


def test_frozen_gpu_error_message():
    import ui_services
    err = ui_services.frozen_gpu_error()
    assert err["ok"] is False and err["frozen"] is True and err["info"] is None
    assert "exe" in err["error"] and "requirements-gpu.txt" in err["error"]
    assert err["error"] == ui_services.FROZEN_GPU_ERROR


def test_probe_gpu_backend_short_circuits_when_frozen(monkeypatch):
    import ui_services
    monkeypatch.setattr(ui_services.sys, "frozen", True, raising=False)
    res = ui_services.probe_gpu_backend(timeout=0.1)
    assert res == ui_services.frozen_gpu_error()        # no child process is spawned


def _fake_probe_context(events, *, timeout_child=True, start_error=None, recv_payload=None):
    """Build a fake multiprocessing context for probe_gpu_backend termination tests."""
    class FakeRecv:
        def __init__(self):
            self.closed = False
            self.reads = 0
        def poll(self, timeout):
            events.append("poll")
            if recv_payload is not None:
                self.reads += 1
                return self.reads >= 2
            return False
        def recv(self):
            events.append("recv")
            return recv_payload
        def close(self):
            self.closed = True
            events.append("recv.close")

    class FakeSend:
        def __init__(self):
            self.closed = False
        def close(self):
            self.closed = True
            events.append("send.close")

    class FakeProc:
        def __init__(self, target=None, args=(), name=None, daemon=None):
            self.pid = 424242
            self.terminated = 0
            self.killed = 0
            self.joins = []
            self.alive = True
        def start(self):
            events.append("start")
            if start_error:
                raise RuntimeError(start_error)
        def is_alive(self):
            return self.alive
        def terminate(self):
            self.terminated += 1
            events.append("terminate")
            if not timeout_child:
                self.alive = False
        def kill(self):
            self.killed += 1
            events.append("kill")
            self.alive = False
        def join(self, timeout=None):
            self.joins.append(timeout)
            events.append(("join", timeout))

    recv, send = FakeRecv(), FakeSend()
    proc = FakeProc()

    class FakeCtx:
        def Pipe(self, duplex=False):
            return recv, send
        def Process(self, **kw):
            return proc

    class FakeMP:
        @staticmethod
        def get_context(name):
            return FakeCtx()

    return FakeMP, proc, recv, send


def test_probe_gpu_backend_kills_stubborn_child_and_closes_pipes(monkeypatch):
    import ui_services
    events = []
    FakeMP, proc, recv, send = _fake_probe_context(events)
    monkeypatch.setattr(ui_services, "mp", FakeMP)
    res = ui_services.probe_gpu_backend(timeout=0.01)
    assert res["ok"] is False and res["frozen"] is False
    assert "زمان" in res["error"] or "ناموفق" in res["error"]
    assert proc.terminated == 1 and proc.killed == 1 and not proc.alive
    assert len(proc.joins) >= 2
    assert recv.closed and send.closed
    assert events.count("kill") == 1


def test_probe_gpu_backend_closes_pipes_when_spawn_fails(monkeypatch):
    import ui_services
    events = []
    FakeMP, proc, recv, send = _fake_probe_context(events, start_error="cannot spawn")
    monkeypatch.setattr(ui_services, "mp", FakeMP)
    res = ui_services.probe_gpu_backend(timeout=0.01)
    assert res["ok"] is False and "cannot spawn" in res["error"]
    assert recv.closed and send.closed and proc.killed == 0


def test_probe_gpu_backend_reaps_child_even_after_valid_result(monkeypatch):
    import ui_services
    events = []
    payload = {"ok": True, "frozen": False, "info": {"name": "fake"}, "error": ""}
    FakeMP, proc, recv, send = _fake_probe_context(events, recv_payload=payload)
    monkeypatch.setattr(ui_services, "mp", FakeMP)
    res = ui_services.probe_gpu_backend(timeout=0.5)
    assert res == payload
    assert proc.terminated == 1 and proc.killed == 1 and not proc.alive
    assert recv.closed and send.closed


def test_gpu_probe_service_stop_signals_and_joins_worker(monkeypatch):
    import threading
    import ui_services
    started = threading.Event()
    seen = {}

    def fake_probe(timeout=30.0, stop_event=None):
        seen["stop_event"] = stop_event
        started.set()
        stopped = bool(stop_event and stop_event.wait(2.0))
        seen["stopped"] = stopped
        return {"ok": False, "frozen": False, "info": None, "error": "cancelled"}

    monkeypatch.setattr(ui_services, "probe_gpu_backend", fake_probe)
    svc = ui_services.GpuProbeService()
    svc.start()
    assert started.wait(2.0)
    svc.stop()
    assert seen.get("stopped") is True
    assert svc._thread is not None and not svc._thread.is_alive()
