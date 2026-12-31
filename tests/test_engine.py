"""End-to-end tests of the engine process: PAUSE / RESUME / STOP, crash recovery,
corrupt checkpoints, memory limit, partial SAVE, exactness against the reference file."""
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time

import psutil
import pytest

import pi_checkpoint as ck
import pi_engine
import pi_math
from conftest import REF_PATH

with open(REF_PATH, encoding="ascii") as _f:
    REF = _f.read().strip()


class Run:
    def __init__(self, target, ckpt, out, workers=1, save_only=False, **kw):
        self.cmd, self.evt = mp.Queue(), mp.Queue()
        self.events = []
        self.p = mp.Process(target=pi_engine.worker, args=(
            target, ckpt, out, self.cmd, self.evt, workers, save_only, {},
            kw.get("mem"), kw.get("block", pi_engine.BLOCK_TERMS)))
        self.p.start()

    def pump(self, timeout=0.05):
        try:
            m = self.evt.get(timeout=timeout)
            self.events.append((time.monotonic(), m))
            return m
        except Exception:
            return None

    def wait_for(self, kinds, timeout=120):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            m = self.pump()
            if m and m[0] in kinds:
                return m
        raise AssertionError(f"timeout waiting for {kinds}; events={[e[1][0] for e in self.events][-5:]}")

    def finish(self):
        self.p.join(60)
        assert not self.p.is_alive()

    def kinds(self):
        return [e[1][0] for e in self.events]


def read(path):
    return open(path, encoding="ascii").read()


@pytest.fixture
def d(tmp_path):
    return str(tmp_path)


def test_complete_run_exact_one_and_two_workers(d):
    for w in (1, 2):
        out = os.path.join(d, f"o{w}.txt")
        r = Run(1_000_000, ck.path_for(d, 1_000_000), out, workers=w)
        m = r.wait_for({"done", "error"})
        r.finish()
        assert m[0] == "done", m
        assert read(out) == REF                      # all 1,000,000 decimals identical
        assert not os.path.exists(ck.path_for(d, 1_000_000))   # removed only after output exists
        assert not [f for f in os.listdir(d) if ".tmp" in f]


def test_active_time_covers_whole_run(d):
    out = os.path.join(d, "o.txt")
    t0 = time.monotonic()
    r = Run(1_000_000, ck.path_for(d, 1_000_000), out)
    m = r.wait_for({"done"})
    wall = time.monotonic() - t0
    r.finish()
    # original engine reported ~66% of wall time; require >= 90% (startup excluded)
    assert m[3] >= 0.90 * (wall - 0.2), (m[3], wall)
    assert set(m[4]) == {"compute_s", "extract_s", "write_s"}


def test_pause_writes_checkpoint_once_and_is_idle_then_resume_matches(d):
    n = 2_000_000
    base = Run(n, ck.path_for(d, "base"), os.path.join(d, "base.txt"))
    base.wait_for({"done"}); base.finish()

    ckp, out = ck.path_for(d, n), os.path.join(d, "p.txt")
    r = Run(n, ckp, out)
    while True:
        m = r.wait_for({"progress"})
        if m[1] > 200_000:
            break
    r.cmd.put(("pause",))
    t_end = time.monotonic() + 0.4
    paused = False
    while time.monotonic() < t_end or not paused:
        m = r.pump()
        if m and m[0] == "progress" and m[3] == "paused":
            paused = True
        assert time.monotonic() < t_end + 20
    mt = {os.stat(ckp).st_mtime_ns}
    t_end = time.monotonic() + 3.0                    # old engine rewrote it ~every 0.5 s
    while time.monotonic() < t_end:
        r.pump(0.1)
        mt.add(os.stat(ckp).st_mtime_ns)
    assert len(mt) == 1, f"checkpoint rewritten {len(mt) - 1} times while paused"
    cpu = None
    try:
        import psutil
        pr = psutil.Process(r.p.pid)
        cpu = pr.cpu_percent(interval=0.5)
    except Exception:
        pass
    if cpu is not None:
        assert cpu < 20, f"paused worker burns {cpu}% CPU"
    r.cmd.put(("resume",))
    m = r.wait_for({"done", "error"})
    r.finish()
    assert m[0] == "done"
    assert read(out) == read(os.path.join(d, "base.txt"))


def test_stop_is_prompt_saves_checkpoint_and_restart_continues(d):
    n = 3_000_000
    ckp, out = ck.path_for(d, n), os.path.join(d, "s.txt")
    r = Run(n, ckp, out)
    while r.wait_for({"progress"})[1] < 300_000:
        pass
    t = time.monotonic()
    r.cmd.put(("stop",))
    m = r.wait_for({"stopped", "error"})
    latency = time.monotonic() - t
    r.finish()
    assert m[0] == "stopped" and latency < 2.0, latency
    st, _ = ck.load(ckp, n)
    assert st and st["k"] > 0 and st["active_seconds"] > 0
    k_before, active_before = st["k"], st["active_seconds"]

    r2 = Run(n, ckp, out)
    first = r2.wait_for({"progress"})
    assert first[2] >= active_before - 1e-6            # elapsed time continues across sessions
    m = r2.wait_for({"done", "error"})
    r2.finish()
    assert m[0] == "done" and m[3] > active_before
    assert read(out)[:1_000_002] == REF
    assert len(read(out)) == n + 2


def test_corrupt_checkpoint_recovers_without_manual_cleanup(d):
    n = 2_000_000
    ckp, out = ck.path_for(d, n), os.path.join(d, "c.txt")
    r = Run(n, ckp, out)
    while r.wait_for({"progress"})[1] < 200_000:
        pass
    r.cmd.put(("stop",)); r.wait_for({"stopped"}); r.finish()
    data = bytearray(open(ckp, "rb").read())
    data[100] ^= 0xFF
    open(ckp, "wb").write(data)
    r2 = Run(n, ckp, out)
    m = r2.wait_for({"done", "error"})
    r2.finish()
    assert m[0] == "done"
    assert "warning" in r2.kinds()
    assert read(out)[:1_000_002] == REF
    assert any(".corrupt-" in f for f in os.listdir(d))        # evidence preserved


def test_changing_target_does_not_destroy_other_checkpoint(d):
    big = 3_000_000
    kb = ck.path_for(d, big)
    r = Run(big, kb, os.path.join(d, "big.txt"))
    while r.wait_for({"progress"})[1] < 300_000:
        pass
    r.cmd.put(("stop",)); r.wait_for({"stopped"}); r.finish()
    k_saved = ck.load(kb, big)[0]["k"]
    small = 100_000
    r2 = Run(small, ck.path_for(d, small), os.path.join(d, "small.txt"))
    assert r2.wait_for({"done", "error"})[0] == "done"
    r2.finish()
    assert ck.load(kb, big)[0]["k"] == k_saved


def test_memory_limit_stops_cleanly_with_checkpoint_then_resumes(d):
    n = 1_000_000
    ckp, out = ck.path_for(d, n), os.path.join(d, "m.txt")
    r = Run(n, ckp, out, mem=1)                         # 1 byte: exceeded at once
    m = r.wait_for({"error", "done"})
    r.finish()
    assert m[0] == "error" and "حافظه" in m[1]
    st, _ = ck.load(ckp, n)
    assert st and st["k"] > 0
    r2 = Run(n, ckp, out)
    assert r2.wait_for({"done", "error"})[0] == "done"
    r2.finish()
    assert read(out) == REF


def test_save_partial_while_running_and_after_restart(d):
    n = 3_000_000
    ckp, out = ck.path_for(d, n), os.path.join(d, "x.txt")
    part1, part2 = os.path.join(d, "part1.txt"), os.path.join(d, "part2.txt")
    r = Run(n, ckp, out)
    while r.wait_for({"progress"})[1] < 400_000:
        pass
    r.cmd.put(("save", part1))
    m = r.wait_for({"saved", "error"})
    assert m[0] == "saved"
    s1 = read(part1)
    assert len(s1) == m[2] + 2 and s1 == REF[: len(s1)]      # every saved digit is correct
    r.cmd.put(("stop",)); r.wait_for({"stopped"}); r.finish()
    # fresh process, GUI-restart scenario: target given explicitly
    r2 = Run(n, ckp, part2, save_only=True)
    m2 = r2.wait_for({"saved", "error"}); r2.finish()
    assert m2[0] == "saved"
    s2 = read(part2)
    assert len(s2) >= len(s1) and s2 == REF[: len(s2)]


def test_live_save_before_any_block_is_nonfatal_and_run_continues(d):
    """A SAVE command that arrives before the first block is ready must be a
    non-fatal warning, not a terminal error that freezes the GUI."""
    n = 500_000
    ckp, out = ck.path_for(d, n), os.path.join(d, "early.txt")
    part = os.path.join(d, "early_part.txt")
    r = Run(n, ckp, out)
    r.cmd.put(("save", part))                 # queued before the worker computes anything
    m = r.wait_for({"warning", "error"})
    assert m[0] == "warning" and "ذخیره" in m[1]
    assert not os.path.exists(part) and "error" not in r.kinds()
    while r.wait_for({"progress"})[1] < 100_000:
        pass
    r.cmd.put(("save", part))                 # the run is still alive and can save later
    m = r.wait_for({"saved", "error"})
    assert m[0] == "saved"
    s = read(part)
    assert len(s) == m[2] + 2 and s == REF[: len(s)]
    m = r.wait_for({"done", "error"})
    r.finish()
    assert m[0] == "done" and "error" not in r.kinds()
    assert read(out) == REF[: n + 2]


def test_save_only_without_checkpoint_reports_fatal_error(d):
    n = 100_000
    out = os.path.join(d, "none.txt")
    r = Run(n, ck.path_for(d, n), out, save_only=True)
    m = r.wait_for({"error", "saved"})
    r.finish()
    assert m[0] == "error" and "پیدا نشد" in m[1]
    assert not os.path.exists(out)


def test_unlimited_mode_save_after_stop(d):
    ckp, out = ck.path_for(d, None), os.path.join(d, "u.txt")
    r = Run(None, ckp, out)
    while r.wait_for({"progress"})[1] < 100_000:
        pass
    r.cmd.put(("stop",)); r.wait_for({"stopped"}); r.finish()
    part = os.path.join(d, "part.txt")
    r2 = Run(None, ckp, part, save_only=True)
    m = r2.wait_for({"saved", "error"}); r2.finish()
    assert m[0] == "saved"
    s = read(part)
    assert len(s) > 100_000 and s == REF[: len(s)]


def test_stop_while_paused_saves_checkpoint(d):
    n = 2_000_000
    ckp = ck.path_for(d, n)
    r = Run(n, ckp, os.path.join(d, "z.txt"))
    while r.wait_for({"progress"})[1] < 100_000:
        pass
    r.cmd.put(("pause",))
    while True:
        m = r.wait_for({"progress"})
        if m[3] == "paused":
            break
    r.cmd.put(("stop",))
    m = r.wait_for({"stopped"}); r.finish()
    assert ck.load(ckp, n)[0] is not None


# ------------------------------------------------------------ worker lifecycle / planning
@pytest.mark.parametrize("requested,expected", [(100, 89), (200, 178), (16384, 710)])
def test_fresh_worker_plans_blocks_with_requested_block_terms(d, requested, expected):
    """The block_terms argument must size the initial plan (not only resumed checkpoints)."""
    n = 10_000
    out = os.path.join(d, f"blk{requested}.txt")
    r = Run(n, ck.path_for(d, f"blk{requested}"), out, block=requested)
    m = r.wait_for({"init"})
    assert m[1]["block_size"] == expected, m
    m = r.wait_for({"done", "error"})
    r.finish()
    assert m[0] == "done", m
    assert read(out) == REF[:n + 2]


@pytest.mark.parametrize("bad", [0, -5, 16385, True, "100"])
def test_worker_rejects_invalid_block_terms(d, bad):
    out = os.path.join(d, "badblock.txt")
    cmd, evt = mp.Queue(), mp.Queue()
    p = mp.Process(target=pi_engine.worker, args=(
        1000, ck.path_for(d, 1000), out, cmd, evt, 1, False, {}, None, bad))
    p.start()
    p.join(30)
    assert not p.is_alive()
    events = []
    while True:
        try:
            events.append(evt.get_nowait())
        except Exception:
            break
    assert events and events[-1][0] == "error", events[-3:]
    assert not os.path.exists(out)


@pytest.mark.parametrize("bad", [0, -2, 16385, True, "100", 12.5])
def test_plan_block_size_rejects_non_positive_or_non_integer_max(bad):
    with pytest.raises((TypeError, ValueError)):
        pi_math.plan_block_size(1000, bad)


_ORPHAN_LAUNCHER = r"""
import multiprocessing as mp
import sys
import time
import pi_engine

ckpt, out, block = sys.argv[1], sys.argv[2], int(sys.argv[3])
ctx = mp.get_context("spawn")
cmd_q, evt_q = ctx.Queue(), ctx.Queue()
p = ctx.Process(target=pi_engine.worker,
                args=(None, ckpt, out, cmd_q, evt_q, 1, False, {}, None, block))
p.start()
print("PID", p.pid, flush=True)
while True:
    m = evt_q.get()
    if m[0] == "progress" and m[1] > 0:
        print("PROGRESS", flush=True)
        break
time.sleep(3600)
"""


def _kill_tree(pid):
    try:
        p = psutil.Process(pid)
        for c in p.children(recursive=True):
            try:
                c.kill()
            except psutil.Error:
                pass
        p.kill()
    except psutil.Error:
        pass


def test_sync_worker_exits_when_parent_dies_without_orphan(d):
    """A single-worker unlimited run must notice a dead parent and persist its checkpoint."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt, out = ck.path_for(d, None), os.path.join(d, "orphan.txt")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    launcher = subprocess.Popen(
        [sys.executable, "-B", "-c", _ORPHAN_LAUNCHER, ckpt, out, "64"],
        cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    watchdog = threading.Timer(30.0, launcher.kill)
    watchdog.start()
    worker_pid = None
    try:
        line = launcher.stdout.readline()
        assert line.startswith("PID "), (line, launcher.stderr.read())
        worker_pid = int(line.split()[1])
        line = launcher.stdout.readline()
        assert line.strip() == "PROGRESS", (line, worker_pid, launcher.stderr.read())
        assert psutil.pid_exists(worker_pid)
        launcher.kill()
        launcher.wait(10)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                psutil.Process(worker_pid)
            except psutil.NoSuchProcess:
                break
            time.sleep(0.05)
        else:
            pytest.fail("CPU worker stayed alive after its parent was killed (orphan)")
    finally:
        watchdog.cancel()
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait(5)
        if worker_pid:
            _kill_tree(worker_pid)
    st, _ = ck.load(ckpt, None)
    assert st is not None and st["k"] > 0


def test_save_only_worker_polls_stop_and_leaves_no_output(d):
    """Save-only extraction must honour STOP instead of ignoring the command queue."""
    n = 2000
    ckpt = ck.path_for(d, n)
    k = pi_math.terms_needed(n)
    P, Q, T = pi_math.bs(0, k)
    ck.save(ckpt, n, [(0, k, P, Q, T)], 1.0, 40)
    out = os.path.join(d, "save_stopped.txt")
    r = Run(n, ckpt, out, save_only=True)
    r.cmd.put(("stop",))
    m = r.wait_for({"saved", "stopped", "error"})
    r.finish()
    assert m[0] == "stopped", m
    assert not os.path.exists(out) and not os.path.exists(out + ".meta.json")
    assert not [f for f in os.listdir(d) if ".tmp-" in f]


def test_pause_terminates_pool_and_paused_worker_is_idle(d):
    """With workers > 1, PAUSE must stop prefetched pool work and free pool processes."""
    n = 1_000_000
    ckp, out = ck.path_for(d, n), os.path.join(d, "pool_pause.txt")
    r = Run(n, ckp, out, workers=2, block=512)
    try:
        m = r.wait_for({"init"})
        assert m[1]["workers"] == 2
        wp = psutil.Process(r.p.pid)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not wp.children(recursive=True):
            time.sleep(0.01)
        assert wp.children(recursive=True), "pool never started"
        r.cmd.put(("pause",))
        while True:
            m = r.wait_for({"progress"})
            if m[3] == "paused":
                break
        assert wp.children(recursive=True) == [], "pool processes still alive while paused"
        cpu0 = wp.cpu_times()
        time.sleep(0.7)
        assert wp.children(recursive=True) == [], "pool restarted while paused"
        cpu1 = wp.cpu_times()
        assert (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system) < 0.2
        r.cmd.put(("resume",))
        m = r.wait_for({"done", "error"}, timeout=180)
        r.finish()
        assert m[0] == "done", m
        assert read(out) == REF[:n + 2]
    finally:
        if r.p.is_alive():
            _kill_tree(r.p.pid)
            r.p.join(5)
