"""Offscreen PySide6 tests for the Pi Studio dashboard.

These tests run with QT_QPA_PLATFORM=offscreen, render the real widgets with
QPainter, drive the window with synthetic engine events, and (in two integration
tests) run real worker processes end to end through the GUI controls.
"""
import json
import os
import queue
import subprocess
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

HW = {
    "os": "Windows 11 (10.0.26100)", "arch": "AMD64",
    "cpu": "12th Gen Intel(R) Core(TM) i5-12400F",
    "cores_physical": 6, "cores_logical": 12, "mhz": 2500,
    "ram_total_gb": 23.8, "cpu_flags": ["AVX2", "AVX512F", "FMA"],
    "gpu": {"name": "NVIDIA GeForce RTX 5050", "vram_total_mb": 8192,
            "vram_used_mb": 1229, "util": 12},
}
HW_NO_GPU = {k: v for k, v in HW.items() if k != "gpu"}


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    import ui_theme as T
    app = QApplication.instance() or QApplication([])
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    T.load_fonts()
    T.apply_theme(app)
    yield app


def make_window(hw=HW, **kw):
    import pi_app
    return pi_app.PiStudioWindow(persist=False, auto_services=False,
                                 hardware_info=hw, **kw)


def pump(app, ms=40):
    """Process Qt events for roughly `ms` milliseconds."""
    end = time.monotonic() + ms / 1000.0
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


@pytest.fixture
def win(qapp):
    w = make_window()
    yield w
    w._allow_close = True
    w._stop_services()
    w.close()
    w.deleteLater()
    qapp.processEvents()


# ============================================================ custom widgets
def test_brand_assets_and_icons(qapp):
    import ui_widgets as W
    pix = W.make_brand_pixmap(64)
    assert not pix.isNull() and pix.width() == 64 and pix.height() == 64
    assert not W.make_brand_icon().isNull()
    for name in ("play", "pause", "stop", "save", "folder", "open", "browse", "check", "trash"):
        assert not W.make_icon(name).isNull(), name
    assert not W.make_icon("play", "#ff0000", 24).isNull()
    assert not W.make_icon("unknown-icon").isNull()     # falls back to an empty pixmap icon


def test_custom_widgets_paint_and_behavior(qapp, tmp_path):
    import ui_widgets as W

    bg = W.AuroraBackground()
    bg.resize(420, 300)
    assert not bg.grab().isNull()

    card = W.GlassCard(radius=20, padding=12, accent="#22d3ee")
    card.layout().addWidget(W.QLabel("سلام"))
    card.resize(260, 120)
    assert not card.grab().isNull()
    card.set_accent(None)
    assert not card.grab().isNull()

    tile = W.MetricTile("عنوان", "۱۰", "زیر", accent="#34d399")
    tile.set_value("۲۰", "زیرنویس")
    assert tile.value_text() == "۲۰" and tile.lbl_sub.text() == "زیرنویس"
    tile.set_value("۲۰")                                # unchanged text, no crash
    assert tile.value_text() == "۲۰" and tile.lbl_sub.text() == "زیرنویس"
    tile.set_value("۳۰")                                # sub stays when omitted
    assert tile.value_text() == "۳۰" and tile.lbl_sub.text() == "زیرنویس"
    tile.resize(220, 74)
    assert not tile.grab().isNull()

    chip = W.make_chip("متن", "HeaderChip")
    assert chip.text() == "متن"
    line = W.add_hline(card.layout())
    assert line.height() == 1

    mark = W.BrandMark(size=48)
    assert not mark.grab().isNull()


def test_progress_ring_states(qapp):
    import ui_widgets as W
    ring = W.ProgressRing(size=220)
    ring.set_state(0.42, caption="پیشرفت")
    ring.finish_animation()
    assert ring.target_value == pytest.approx(0.42)
    assert ring._value == pytest.approx(0.42)
    assert not ring.grab().isNull()

    ring.set_state(2.5)                                 # clamps to 1.0
    ring.finish_animation()
    assert ring.target_value == 1.0
    ring.set_state("bad")                               # invalid -> 0.0
    ring.finish_animation()
    assert ring.target_value == 0.0

    ring.set_state(0.0, center_text="∞", caption="تا توقف", indeterminate=True, busy=True)
    assert ring._indeterminate and ring._busy and ring._center_text == "∞"
    ring.show()
    qapp.processEvents()
    assert ring._spin.isActive()                        # busy spinner timer runs when shown
    assert not ring.grab().isNull()
    ring.set_state(0.0, center_text="∞", caption="متوقف موقت", indeterminate=True, busy=False)
    qapp.processEvents()
    assert not ring._spin.isActive()
    assert not ring.grab().isNull()
    ring.hide()

    ring.set_state(0.5, center_text="نهایی", caption="جمع‌بندی", indeterminate=True, busy=False)
    assert not ring.grab().isNull()
    ring.set_state(0.75, center_text=None, caption="پیشرفت کل", indeterminate=False)
    ring.finish_animation()
    assert not ring.grab().isNull()


def test_sparkline_values_and_paint(qapp):
    import ui_widgets as W
    sp = W.Sparkline(max_points=5)
    sp.resize(320, 60)
    assert sp.values() == []
    assert not sp.grab().isNull()                       # empty placeholder state
    for v in (10, 20, "bad", -3, 30, 40, 50, 60):
        sp.add_value(v)
    assert sp.values() == [0.0, 30.0, 40.0, 50.0, 60.0]  # -3 clamped, 'bad' ignored
    assert not sp.grab().isNull()
    sp.add_value(70)
    assert sp.values() == [30.0, 40.0, 50.0, 60.0, 70.0]
    sp.clear()
    assert sp.values() == []
    two = W.Sparkline()
    two.resize(300, 50)
    two.add_value(1)
    two.add_value(2)
    assert not two.grab().isNull()                      # 2-point straight line path
    flat = W.Sparkline()
    flat.resize(300, 50)
    flat.add_value(0)
    flat.add_value(0)
    assert not flat.grab().isNull()                     # all-zero -> placeholder


def test_stage_timeline_thinbar_toggle_statuspill(qapp):
    import ui_widgets as W
    tl = W.StageTimeline()
    tl.resize(520, 58)
    assert tl.active_index() == -1
    assert not tl.grab().isNull()                       # all pending
    for idx in (0, 1, 2, 3, 4, -1):
        tl.set_state(idx)
        assert tl.active_index() == idx
        assert not tl.grab().isNull()
    tl.set_state(2, "paused")
    assert not tl.grab().isNull()
    tl.set_state(2, "error")
    assert not tl.grab().isNull()
    tl.set_state("bad")
    assert tl.active_index() == -1
    tl.set_state(99)
    assert tl.active_index() == 4                       # clamped to n (all done)
    empty = W.StageTimeline(stages=[])
    empty.resize(200, 50)
    assert not empty.grab().isNull()

    bar = W.ThinBar(color_from="#22d3ee", color_to="#8b5cf6", height=8)
    bar.resize(200, 8)
    bar.set_value(0.42)
    assert bar.value() == pytest.approx(0.42)
    bar.set_value(5)
    assert bar.value() == 1.0
    bar.set_value(-1)
    assert bar.value() == 0.0
    bar.set_value("bad")
    assert bar.value() == 0.0
    assert not bar.grab().isNull()
    bar.set_value(0.6)
    assert not bar.grab().isNull()

    sw = W.ToggleSwitch(False)
    seen = []
    sw.toggled.connect(seen.append)
    sw.setChecked(True)
    assert sw.isChecked() and seen == [True]
    sw.setChecked(True)
    assert seen == [True]                               # no duplicate signal
    sw.setChecked(False, animate=True)
    assert seen == [True, False]
    sw.toggle()
    assert sw.isChecked() and seen == [True, False, True]
    sw.resize(46, 26)
    assert not sw.grab().isNull()
    sw.setEnabled(False)
    sw.toggle()                                         # disabled: no change
    assert sw.isChecked() and seen == [True, False, True]
    assert not sw.grab().isNull()
    sw.setEnabled(True)
    sw.setChecked(False)

    pill = W.StatusPill()
    for st in ("idle", "running", "pausing", "paused", "finalizing", "stopping",
               "saving", "done", "error", "weird"):
        pill.set_state(st)
        assert not pill.grab().isNull()
        assert pill.text().startswith("●")
    assert pill.state_name() == "weird"
    pill.set_state("running")
    assert "در حال محاسبه" in pill.text()
    assert pill.state_name() == "running"


# ============================================================ window: initial state & inputs
def test_window_initial_state_hardware_and_controls(win):
    import app_controller as ac
    import pi_app
    import pi_engine
    assert win.edit_target.text() == "۱۰۰٬۰۰۰٬۰۰۰"
    assert win._preset_buttons[100_000_000].isChecked()
    for v in (10**6, 10**7, 10**9):
        assert not win._preset_buttons[v].isChecked()
    assert win.edit_out.text() == os.path.join(pi_app.APP_DIR, "pi_100000000.txt")
    est_text = win.lbl_estimate.text()
    assert "RAM" in est_text and "worker" in est_text and "checkpoint" in est_text
    auto_w = pi_engine.auto_workers(100_000_000)
    assert f"خودکار ({ac.fa_num(auto_w)})" in est_text
    assert win.lbl_worker_auto.text() == f"خودکار: {ac.fa_num(auto_w)}"

    assert win.btn_start.isEnabled()
    assert not win.btn_pause.isEnabled()
    assert not win.btn_stop.isEnabled()
    assert win.btn_save.isEnabled()
    assert win.btn_browse.isEnabled()
    assert not win.btn_open_dir.isEnabled()
    assert win.edit_target.isEnabled() and win.combo_workers.isEnabled()
    assert win.sw_unlimited.isEnabled() and win.edit_mem.isEnabled()

    assert win.pill_status.state_name() == "idle"
    assert win._snap["state"] == "idle" and win._snap["target"] == 100_000_000
    assert win.lbl_headline.text() == "آماده برای شروع"
    assert "۱۰۰٬۰۰۰٬۰۰۰" in win.lbl_subline.text()
    assert win.ring.target_value == pytest.approx(0.0)
    assert win.ring._center_text is None
    assert win.m_digits.value_text() == "۰"
    assert win.m_digits.lbl_sub.text() == "از ۱۰۰٬۰۰۰٬۰۰۰ رقم"
    assert win.m_eta.value_text() == "—"
    assert win.timeline.active_index() == -1
    assert not win.lbl_resume_chip.isVisibleTo(win)

    assert "RTX 5050" in win.chip_hw.text() and "۶ هسته" in win.chip_hw.text()
    assert "i5-12400F" in win.lbl_hw_cpu.text()
    assert "۶ هسته‌ی فیزیکی" in win.lbl_hw_meta.text() and "۱۲" in win.lbl_hw_meta.text()
    assert "Windows 11" in win.lbl_hw_os.text()
    assert "۱۲٪" in win.lbl_gpu_value.text() and "VRAM" in win.lbl_gpu_value.text()
    assert win.bar_gpu.value() == pytest.approx(0.12)
    assert win.bar_cpu.value() == pytest.approx(0.0)
    assert win.bar_ram.value() == pytest.approx(0.0)
    assert win.log_view.toPlainText().strip() != ""


def test_window_without_gpu_and_unknown_hardware(qapp):
    w = make_window(hw=HW_NO_GPU)
    try:
        assert "بدون GPU NVIDIA" in w.chip_hw.text()
        assert w.lbl_gpu_value.text() == "در دسترس نیست"
        assert w.bar_gpu.value() == 0.0
    finally:
        w._allow_close = True
        w.close()
    w2 = make_window(hw=None)
    try:
        assert "در حال شناسایی" in w2.chip_hw.text()
        assert w2._hw_detected is False
        assert w2.lbl_gpu_value.text() == "—"          # before detection completes
        w2._refresh_gpu_row()                          # detection finished without NVIDIA
        assert w2.lbl_gpu_value.text() == "در دسترس نیست"
    finally:
        w2._allow_close = True
        w2.close()


def test_target_editing_presets_and_validation(win):
    import pi_app
    win.edit_target.setText("۲۰۰۰۰")                    # user-style edit with Persian digits
    assert win.controller.target == 20000
    assert win._planned_target == 20000
    assert win.edit_out.text() == os.path.join(pi_app.APP_DIR, "pi_20000.txt")
    assert not any(b.isChecked() for b in win._preset_buttons.values())
    assert win.m_digits.lbl_sub.text() == "از ۲۰٬۰۰۰ رقم"
    assert "۲۰٬۰۰۰" in win.lbl_subline.text()

    win.edit_target.setText("abc")
    assert win._planned_ok is False and win.controller.target is None
    assert "نامعتبر" in win.lbl_estimate.text()
    assert win.m_digits.lbl_sub.text() == "هدف نامعتبر است"
    assert win.ring._center_text == "—" and win.ring._caption == "هدف نامعتبر"
    assert win.edit_out.text() == os.path.join(pi_app.APP_DIR, "pi_output.txt")
    assert "عدد صحیح مثبت" in win.lbl_subline.text()   # specific parse error is shown

    win.edit_target.setText("10000000")
    assert win._planned_ok and win._planned_target == 10_000_000
    assert win._preset_buttons[10_000_000].isChecked()
    assert win.edit_out.text() == os.path.join(pi_app.APP_DIR, "pi_10000000.txt")

    win._apply_preset(10**6)
    assert win.edit_target.text() == "۱٬۰۰۰٬۰۰۰"
    assert win._preset_buttons[10**6].isChecked()
    assert win.controller.target == 10**6
    assert win._planned_target == 1_000_000
    assert "۱٬۰۰۰٬۰۰۰" in win.lbl_estimate.text() or "worker" in win.lbl_estimate.text()
    assert win.edit_out.text() == os.path.join(pi_app.APP_DIR, "pi_1000000.txt")


def test_unlimited_toggle_and_resource_controls(win):
    import app_controller as ac
    import pi_app
    import pi_engine
    win.sw_unlimited.setChecked(True)
    assert win._planned_unlimited is True
    assert not win.edit_target.isEnabled()
    assert not any(b.isEnabled() for b in win._preset_buttons.values())
    assert win.edit_out.text() == os.path.join(pi_app.APP_DIR, "pi_max.txt")
    assert "نامحدود" in win.lbl_estimate.text()
    assert win.ring._indeterminate is True and win.ring._center_text == "∞"
    assert win.ring._caption == "آماده برای شروع"
    assert win.m_eta.lbl_sub.text() == "حالت نامحدود (تا توقف)"
    assert "نامحدود" in win.lbl_subline.text()
    assert win.controller.target is None
    assert win.timeline.active_index() == -1

    win.sw_unlimited.setChecked(False)
    assert win.edit_target.isEnabled()
    assert win._planned_unlimited is False
    assert win._planned_target == 100_000_000
    assert win.ring._indeterminate is False and win.ring._center_text is None
    assert win.edit_out.text() == os.path.join(pi_app.APP_DIR, "pi_100000000.txt")

    win.edit_mem.setText("۲٫۵")
    assert "سقف: ۲٫۵۰" in win.lbl_estimate.text()
    win.edit_mem.setText("abc")
    assert "سقف RAM نامعتبر" in win.lbl_estimate.text()
    win.edit_mem.setText("۰")
    assert "سقف RAM نامعتبر" not in win.lbl_estimate.text()

    idx4 = win.combo_workers.findData(4)
    assert idx4 > 0
    win.combo_workers.setCurrentIndex(idx4)
    assert win.lbl_worker_auto.text() == "انتخاب دستی"
    assert "worker: ۴" in win.lbl_estimate.text()
    win.combo_workers.setCurrentIndex(0)
    auto_w = pi_engine.auto_workers(100_000_000)
    assert win.lbl_worker_auto.text() == f"خودکار: {ac.fa_num(auto_w)}"
    assert f"خودکار ({ac.fa_num(auto_w)})" in win.lbl_estimate.text()


def test_quiet_logs_and_helpers(win):
    import pi_app
    assert pi_app._ltr("C:\\x") == "\u202aC:\\x\u202c"
    win._log("سلام <دنیا>", "warn")
    text = win.log_view.toPlainText()
    assert "سلام <دنیا>" in text                       # escaped HTML shown literally
    win._handle_event(("warning", "پیام هشدار"))
    win._handle_event(("unknown-kind", 1))
    win._handle_event(())
    win._handle_event("garbage")
    log = win.log_view.toPlainText()
    assert "هشدار: پیام هشدار" in log and "پیام ناشناخته" in log and "پیام نامعتبر" in log
    assert win._fmt_sec(1.25) == "۱٫۲ ثانیه" or win._fmt_sec(1.25).endswith("ثانیه")
    assert win._fmt_sec(None) == "—"


# ============================================================ window: event-driven states
def test_engine_events_drive_dashboard(win, qapp, tmp_path):
    import app_controller as ac

    class FakeProc:
        pid = 0
        def is_alive(self):
            return True

    c = win.controller
    c.begin(1_000_000)
    win._handle_event(("init", {"workers": 4, "block_size": 250, "k": 0, "resumed": False}))
    win._handle_event(("progress", 250_000, 5.0, "running"))
    win._handle_event(("eta", 20.0, 0.25, "compute"))
    win._proc = FakeProc()                              # simulate the live worker process
    win._refresh_view()

    assert win.pill_status.state_name() == "running"
    assert win.lbl_headline.text() == "در حال محاسبه‌ی π"
    sub = win.lbl_subline.text()
    assert "۴ worker" in sub and "۲۵۰ ترمی" in sub
    assert win.ring._indeterminate is False
    assert win.ring.target_value == pytest.approx(0.25)
    win.ring.finish_animation()
    assert win.timeline.active_index() == 0
    assert win.m_digits.value_text() == "۲۵۰٬۰۰۰"
    assert win.m_digits.lbl_sub.text() == "از ۱٬۰۰۰٬۰۰۰ رقم"
    assert win.m_speed.value_text() == "۵۰٬۰۰۰"
    assert win.m_speed.lbl_sub.text() == "رقم بر ثانیه"
    assert win.m_elapsed.value_text() == "۰۰:۰۰:۰۵"
    assert win.m_eta.value_text().endswith("ثانیه") and win.m_eta.lbl_sub.text() == "تخمین زنده"
    # inputs locked, buttons reflect running state
    for w in (win.edit_target, win.combo_workers, win.edit_mem, win.edit_out,
              win.btn_browse, win.sw_unlimited, win.btn_start):
        assert not w.isEnabled()
    assert all(not b.isEnabled() for b in win._preset_buttons.values())
    assert win.btn_pause.isEnabled() and win.btn_pause.text() == "توقف موقت"
    assert win.btn_stop.isEnabled() and win.btn_stop.text() == "توقف و ذخیره"
    assert win.btn_save.isEnabled()
    log = win.log_view.toPlainText()
    assert "موتور محاسبه آماده شد" in log and "۴ worker" in log and "۲۵۰ ترمی" in log

    # ---- pausing
    c.mark_pause_requested()
    win._refresh_view()
    assert win.pill_status.state_name() == "pausing"
    assert win.lbl_headline.text() == "در حال توقف موقت…"
    assert not win.btn_pause.isEnabled() and win.btn_pause.text() == "در حال توقف…"
    assert win.timeline._tone == "paused"

    # a block finishing while pausing must not flip the UI back to running
    win._handle_event(("progress", 260_000, 5.2, "running"))
    win._refresh_view()
    assert c.state == "pausing" and win.pill_status.state_name() == "pausing"

    win._handle_event(("progress", 260_000, 5.2, "paused"))
    win._refresh_view()
    assert win.pill_status.state_name() == "paused"
    assert win.lbl_headline.text() == "محاسبه متوقف شده است"
    assert win.btn_pause.isEnabled() and win.btn_pause.text() == "  ادامه‌ی محاسبه"
    assert win.m_eta.value_text() == "متوقف"
    assert win.ring._caption == "متوقف موقت"
    assert win.m_digits.value_text() == "۲۶۰٬۰۰۰"

    # resume
    win._handle_event(("progress", 260_000, 5.2, "running"))
    win._refresh_view()
    assert win.pill_status.state_name() == "running"
    assert win.btn_pause.text() == "توقف موقت"

    # ---- final phase
    win._handle_event(("progress", 1_000_000, 20.0, "running"))
    win._handle_event(("phase", "finalizing", 12.0))
    win._refresh_view()
    assert c.state == "finalizing" and c.phase == "final"
    assert win.pill_status.state_name() == "finalizing"
    assert win.lbl_headline.text() == "مرحله‌ی نهایی در حال اجراست"
    assert "جمع‌بندی" in win.lbl_subline.text()
    assert win.timeline.active_index() == 1
    assert win.ring._indeterminate is True
    assert win.ring._center_text == "نهایی" and win.ring._caption == "جمع‌بندی"
    assert not win.btn_pause.isEnabled()
    assert win.btn_stop.isEnabled()
    assert not win.btn_save.isEnabled() and not win.btn_start.isEnabled()
    assert win.m_eta.lbl_sub.text() == "تخمین (شامل مرحله‌ی نهایی)"
    assert win.m_digits.value_text() == "۱٬۰۰۰٬۰۰۰"
    assert "مرحله‌ی نهایی" in win.log_view.toPlainText()

    win._handle_event(("stage", "fold", 11.0))
    win._handle_event(("stage", "sqrt", 9.0))
    win._refresh_view()
    assert c.stage == "sqrt" and win.timeline.active_index() == 2
    assert win.ring._caption == "محاسبه‌ی جذر"
    assert "جذر دقیق" in win.lbl_subline.text()
    win._handle_event(("stage", "div", 8.0))
    win._refresh_view()
    assert win.timeline.active_index() == 2 and win.ring._caption == "استخراج π"
    win._handle_event(("stage", "decimal", 7.0))
    win._refresh_view()
    assert win.ring._caption == "تبدیل به ارقام"
    win._handle_event(("stage", "write", 1.0))
    win._refresh_view()
    assert win.timeline.active_index() == 3 and win.ring._caption == "ذخیره‌ی فایل"
    log = win.log_view.toPlainText()
    for label in ("جمع‌بندی نتایج میانی", "محاسبه‌ی جذر ۱۰۰۰۵",
                  "تقسیم و استخراج مقدار π", "تبدیل به ارقام اعشار",
                  "نوشتن ایمن فایل خروجی"):
        assert label in log

    # ---- done (worker process has exited)
    win._proc = None
    out = str(tmp_path / "pi_1000000.txt")
    open(out, "w").write("3.14")
    win._handle_event(("done", out, 1_000_000, 23.0,
                       {"compute_s": 18.0, "extract_s": 4.0, "write_s": 0.25}))
    win._refresh_view()
    assert win.pill_status.state_name() == "done"
    assert win.lbl_headline.text() == "محاسبه با موفقیت کامل شد"
    assert "۱٬۰۰۰٬۰۰۰" in win.lbl_subline.text()
    assert win.timeline.active_index() == 4
    assert win.ring._indeterminate is False and win.ring.target_value == pytest.approx(1.0)
    win.ring.finish_animation()
    assert win.m_eta.value_text() == "پایان"
    assert win.m_digits.value_text() == "۱٬۰۰۰٬۰۰۰"
    assert win.btn_start.isEnabled() and win.btn_save.isEnabled()
    assert win.btn_pause.isEnabled() is False and win.btn_stop.isEnabled() is False
    assert win.btn_open_dir.isEnabled()
    assert win.edit_target.isEnabled()
    log = win.log_view.toPlainText()
    assert "محاسبه کامل شد" in log and "۱٬۰۰۰٬۰۰۰" in log
    assert "SHA-256" in log

    # editing the target after a finished run resets the dashboard preview
    win.edit_target.setText("۵۰۰۰")
    assert c.state == "idle" and c.digits == 0 and c.target == 5000
    assert win.pill_status.state_name() == "idle"
    assert win.lbl_headline.text() == "آماده برای شروع"
    assert win.m_digits.value_text() == "۰"
    assert win.spark.values() == []
    assert not win.btn_open_dir.isEnabled()
    assert win.timeline.active_index() == -1

    # ---- error state
    c.begin(5000)
    win._handle_event(("init", {"workers": 1, "block_size": 500, "k": 0, "resumed": False}))
    win._handle_event(("progress", 500, 0.5, "running"))
    win._handle_event(("error", "خطای آزمایشی"))
    win._refresh_view()
    assert win.pill_status.state_name() == "error"
    assert win.lbl_headline.text() == "خطا در اجرای محاسبه"
    assert win.lbl_subline.text() == "خطای آزمایشی"
    assert win.timeline.active_index() == 0 and win.timeline._tone == "error"
    assert win.ring._caption == "خطا"
    assert win.btn_start.isEnabled() and win.edit_target.isEnabled()
    assert "خطای آزمایشی" in win.log_view.toPlainText()


def test_button_commands_and_stop_flow_with_fake_worker(win):
    class FakeProc:
        pid = 0
        def is_alive(self):
            return True

    c = win.controller
    c.begin(10_000_000)
    win._handle_event(("init", {"workers": 2, "block_size": 1000, "k": 0, "resumed": False}))
    win._handle_event(("progress", 500_000, 2.0, "running"))
    win._proc = FakeProc()
    win._cmd_q = queue.Queue()
    win._refresh_view()
    assert win.btn_stop.isEnabled() and win.btn_pause.isEnabled()

    win._pause_clicked()
    assert win._cmd_q.get_nowait() == ("pause",)
    assert c.state == "pausing" and win.pill_status.state_name() == "pausing"
    win._pause_clicked()                                # disabled while pausing: no-op
    assert win._cmd_q.empty()

    win._handle_event(("progress", 500_000, 2.0, "paused"))
    win._refresh_view()
    assert c.state == "paused"
    assert win.btn_pause.isEnabled() and win.btn_save.isEnabled()
    assert win.btn_stop.isEnabled()
    win._pause_clicked()
    assert win._cmd_q.get_nowait() == ("resume",)
    assert c.state == "running" and win.pill_status.state_name() == "running"

    win._pause_clicked()
    assert win._cmd_q.get_nowait() == ("pause",)
    c.on_progress(500_000, 2.0, "paused")
    win._stop_clicked()
    assert win._cmd_q.get_nowait() == ("stop",)
    assert c.state == "stopping" and win.pill_status.state_name() == "stopping"
    assert win.btn_stop.text() == "در حال توقف…" and not win.btn_stop.isEnabled()
    assert not win.btn_pause.isEnabled() and not win.btn_save.isEnabled()
    win._stop_clicked()                                 # stopping: no duplicate command
    assert win._cmd_q.empty()

    # stopping during the final phase is explained in the log
    c.begin(1000)
    c.on_phase("finalizing", 1.0)
    win._cmd_q = queue.Queue()
    win._proc = FakeProc()
    win._refresh_view()
    win._stop_clicked()
    assert win._cmd_q.get_nowait() == ("stop",)
    assert c.state == "stopping"
    assert "مرحله‌ی نهایی درخواست شد" in win.log_view.toPlainText()
    assert win.lbl_headline.text() == "در حال توقف مرحله‌ی نهایی…"
    win._refresh_view()
    assert win.timeline._tone == "paused"

    # save button while a worker is alive but finalizing must not open a dialog
    win._proc = FakeProc()
    win._save_clicked()
    assert "ذخیره‌ی خروجی میانی ممکن نیست" in win.log_view.toPlainText()

    win._proc = None
    win._cmd_q = None
    c.on_stopped(500_000)
    win._refresh_view()
    assert c.state == "idle"
    assert win.lbl_headline.text() == "متوقف شد — آماده‌ی ادامه"
    assert win.pill_status.state_name() == "idle"
    assert win.btn_start.isEnabled() and win.edit_target.isEnabled()
    assert win.ring._caption == "آماده برای ادامه"
    assert win.m_eta.lbl_sub.text() == "برای ادامه از checkpoint"


def test_resumed_chip_warning_and_save_only_flow(win, tmp_path):
    c = win.controller
    out = str(tmp_path / "saved.txt")
    c.begin(5000)
    win._handle_event(("init", {"workers": 1, "block_size": 360, "k": 360, "resumed": True}))
    win._handle_event(("progress", 1500, 1.0, "running"))
    win._refresh_view()
    assert win._resume_visible is True
    assert not win.lbl_resume_chip.isHidden()
    assert "ادامه از checkpoint" in win.lbl_subline.text()

    win._handle_event(("warning", "هشدار تست"))
    assert "هشدار: هشدار تست" in win.log_view.toPlainText()

    # save-only run
    c.begin_save_only(5000)
    win._save_only_run = True
    win._run_finished = False
    win._refresh_view()
    assert win.pill_status.state_name() == "saving"
    assert win.lbl_headline.text() == "ذخیره‌ی خروجی میانی"
    assert win.ring._center_text == "ذخیره" and win.ring._indeterminate is True
    assert win.timeline.active_index() == 2
    assert win.m_digits.value_text() == "—"
    assert win.m_eta.lbl_sub.text() == "استخراج خروجی میانی"
    assert not win.btn_start.isEnabled() and not win.btn_save.isEnabled()
    assert not win.btn_pause.isEnabled() and not win.btn_stop.isEnabled()

    open(out, "w").write("3.14")
    win._handle_event(("saved", out, 4200))
    win._refresh_view()
    assert c.state == "idle" and c.save_only is False
    assert win._save_only_run is False and win._run_finished is True
    assert win._last_output == out
    assert win.lbl_headline.text() == "متوقف شد — آماده‌ی ادامه"
    assert win.ring._caption == "آماده برای ادامه"
    assert win.btn_open_dir.isEnabled() and win.btn_start.isEnabled()
    assert "خروجی میانی ذخیره شد" in win.log_view.toPlainText()
    assert "۴٬۲۰۰" in win.log_view.toPlainText()


def test_handle_event_tolerates_short_messages(win):
    c = win.controller
    c.begin(1000)
    for msg in (("init",), ("init", "not-a-dict"), ("progress", 1), ("eta", 1),
                ("phase",), ("stage",), ("saved", "p"), ("done",), ("error",)):
        win._handle_event(msg)
    win._refresh_view()
    assert c.state in ("error", "running")
    # a present but malformed init must not crash and keeps the old values
    c.begin(1000)
    win._handle_event(("init", "not-a-dict"))
    assert c.actual_workers is None and c.block_size is None


# ============================================================ GPU backend in the UI
def test_backend_selector_switches_gpu_controls(win):
    import ui_services
    gpu_idx = win.combo_backend.findData("gpu")
    assert gpu_idx > 0 and win.combo_backend.findData("cpu") >= 0
    assert win._selected_backend() == "cpu"
    assert win.sw_unlimited.isEnabled() and win.combo_workers.isEnabled()
    assert win.edit_mem.isEnabled()
    assert win.btn_save.isEnabled()

    win.sw_unlimited.setChecked(True)                   # unlimited is CPU-only
    assert win._planned_unlimited is True
    win.combo_backend.setCurrentIndex(gpu_idx)
    win._refresh_view()
    assert win._selected_backend() == "gpu"
    assert win._planned_unlimited is False              # switching to GPU turns it off
    assert not win.sw_unlimited.isChecked()
    assert not win.sw_unlimited.isEnabled()
    assert not win.combo_workers.isEnabled()
    assert not win.edit_mem.isEnabled()
    assert win.lbl_worker_auto.text() == "در حالت GPU: ۱ فرایند"
    est = win.lbl_estimate.text()
    assert "موتور GPU" in est and "VRAM" in est and "بدون checkpoint" in est
    assert not win.btn_pause.isEnabled() and "GPU" in win.btn_pause.toolTip()
    assert not win.btn_save.isEnabled() and "GPU" in win.btn_save.toolTip()
    assert win.btn_stop.text() == "توقف محاسبه"
    assert "GPU" in win.lbl_subline.text()
    assert "requirements-gpu.txt" in win.lbl_backend_info.text()
    win._save_clicked()                                 # no checkpoint in GPU mode
    assert "حالت GPU هیچ checkpoint ذخیره نمی‌کند" in win.log_view.toPlainText()

    # back to CPU restores every control
    win.combo_backend.setCurrentIndex(win.combo_backend.findData("cpu"))
    win._refresh_view()
    assert win._selected_backend() == "cpu"
    assert win.sw_unlimited.isEnabled() and win.combo_workers.isEnabled()
    assert win.edit_mem.isEnabled()
    assert win.btn_pause.text() == "توقف موقت"
    assert win.btn_stop.text() == "توقف و ذخیره"
    assert "worker" in win.lbl_estimate.text()


def test_gpu_events_drive_ring_timeline_stop_and_done(win, qapp, tmp_path):
    class FakeProc:
        pid = 0
        def is_alive(self):
            return True

    win.combo_backend.setCurrentIndex(win.combo_backend.findData("gpu"))
    c = win.controller
    c.begin(10_000_000, backend="gpu")
    win._handle_event(("init", {"workers": 1, "block_size": 0, "k": 0, "resumed": False,
                                "backend": "gpu", "device": "NVIDIA GeForce RTX 5050",
                                "max_fft_log2": 26}))
    win._proc = FakeProc()
    win._handle_event(("stage", "split"))
    win._handle_event(("progress", 0, 1.2, "running", 0.42))
    win._refresh_view()
    log = win.log_view.toPlainText()
    assert "موتور GPU آماده شد" in log and "RTX 5050" in log and "۲^۲۶" in log
    assert "مرحله‌ی محاسبه" in log and "محاسبه‌ی سری" in log
    assert win.pill_status.state_name() == "running"
    assert win.lbl_headline.text() == "در حال محاسبه‌ی π روی GPU"
    assert "checkpoint" in win.lbl_subline.text()
    assert win.ring.target_value == pytest.approx(0.42)
    win.ring.finish_animation()
    assert win.ring._indeterminate is False and win.ring._caption == "محاسبه‌ی سری"
    assert win.timeline.active_index() == 1
    assert win.m_digits.value_text() == "—"
    assert "تأیید در پایان" in win.m_digits.lbl_sub.text()
    assert win.m_speed.value_text() == "—" and "GPU" in win.m_speed.lbl_sub.text()
    assert win.btn_pause.isEnabled() is False and win.btn_save.isEnabled() is False
    assert win.btn_stop.isEnabled() and win.btn_stop.text() == "توقف محاسبه"
    win._pause_clicked()                                # GPU pause is unsupported
    assert "توقف موقت در حالت GPU پشتیبانی نمی‌شود" in win.log_view.toPlainText()

    # sqrt stage: same GPU progress fraction, timeline advances
    win._handle_event(("stage", "sqrt"))
    win._handle_event(("progress", 0, 1.4, "running", 0.62))
    win._refresh_view()
    assert win.ring._caption == "محاسبه‌ی جذر"
    assert win.timeline.active_index() == 2
    win._handle_event(("stage", "decimal"))
    win._handle_event(("progress", 0, 2.0, "running", 0.9))
    win._refresh_view()
    assert win.timeline.active_index() == 2 and win.ring._caption == "تبدیل به ارقام"

    # stop: full stop, no checkpoint, no duplicate command
    win._cmd_q = queue.Queue()
    win._stop_clicked()
    assert win._cmd_q.get_nowait() == ("stop",)
    assert c.state == "stopping" and win.pill_status.state_name() == "stopping"
    assert win.btn_stop.text() == "در حال توقف…" and not win.btn_stop.isEnabled()
    assert win.ring._caption == "در حال توقف"
    assert "توقف محاسبه‌ی GPU ثبت شد" in win.log_view.toPlainText()
    win._stop_clicked()
    assert win._cmd_q.empty()

    win._proc = None
    win._cmd_q = None
    win._handle_event(("stopped", 0))
    win._refresh_view()
    log = win.log_view.toPlainText()
    assert c.state == "idle" and c.backend == "gpu"
    assert "محاسبه‌ی GPU متوقف شد" in log and "پیشرفت ذخیره نشد" in log
    assert win.lbl_headline.text() == "آماده برای شروع"
    assert win.ring._caption == "آماده برای شروع"
    assert win.timeline.active_index() == -1
    assert win.m_digits.value_text() == "۰"

    # successful GPU completion
    out = str(tmp_path / "pi_gpu.txt")
    open(out, "w").write("3.14")
    c.begin(2000, backend="gpu")
    win._proc = FakeProc()
    win._handle_event(("progress", 0, 1.0, "running", 0.99))
    win._handle_event(("done", out, 2000, 3.25,
                       {"compute_s": 3.0, "write_s": 0.1, "backend": "gpu",
                        "device": "NVIDIA GeForce RTX 5050"}))
    win._proc = None
    win._refresh_view()
    log = win.log_view.toPlainText()
    assert c.state == "done" and c.backend == "gpu"
    assert "محاسبه‌ی GPU کامل شد" in log and "RTX 5050" in log
    assert win.lbl_headline.text() == "محاسبه با موفقیت کامل شد"
    assert win.m_digits.value_text() == "۲٬۰۰۰"
    assert win.ring.target_value == pytest.approx(1.0)
    win.ring.finish_animation()
    assert win.timeline.active_index() == 4
    assert win.btn_start.isEnabled() and win.btn_open_dir.isEnabled()


def test_backend_settings_persistence_and_frozen_hint(win, monkeypatch):
    import sys as _sys
    import ui_services

    class FakeSettings:
        def __init__(self, data=None):
            self.data = dict(data or {})

        def value(self, key, default=None):
            return self.data.get(key, default)

        def setValue(self, key, value):
            self.data[key] = value

        def sync(self):
            pass

    fake = FakeSettings({"backend": "gpu", "unlimited": True,
                         "target_text": "۱٬۰۰۰٬۰۰۰", "mem_text": "۰"})
    win._settings = fake
    win._restore_settings()
    assert win._selected_backend() == "gpu"
    assert win._planned_unlimited is False              # GPU forces unlimited off
    assert win.edit_target.text() == "۱٬۰۰۰٬۰۰۰"

    win._save_settings()
    assert fake.data["backend"] == "gpu" and fake.data["unlimited"] is False
    assert "target_text" in fake.data and "geometry" in fake.data

    # frozen exe: no CUDA libs, the UI explains why and blocks the backend
    win._backend_info = None
    monkeypatch.setattr(_sys, "frozen", True, raising=False)
    win._refresh_backend_info()
    assert "exe" in win.lbl_backend_info.text()
    assert ui_services.FROZEN_GPU_ERROR in win.lbl_backend_info.toolTip()


# ============================================================ painting / layout
def test_window_renders_at_default_and_minimum_sizes(qapp, win):
    win.show()
    pump(qapp, 60)
    assert not win.grab().isNull()
    # control card content must fit without vertical clipping at default size
    card = win.control_card
    assert card.sizeHint().height() <= card.height(), (card.sizeHint().height(), card.height())
    assert win.hero_card.sizeHint().height() <= win.hero_card.height()
    for btn in (win.btn_start, win.btn_pause, win.btn_stop, win.btn_save, win.edit_out):
        bottom = btn.mapTo(card, btn.rect().bottomLeft()).y()
        assert 0 <= bottom <= card.height(), (btn, bottom, card.height())
        assert btn.width() > 40 and btn.height() >= 28

    win.resize(1120, 790)
    pump(qapp, 60)
    assert win.width() == 1120 and win.height() == 790
    assert not win.grab().isNull()
    card = win.control_card
    assert card.sizeHint().height() <= card.height(), (card.sizeHint().height(), card.height())
    for btn in (win.btn_start, win.btn_save, win.edit_out):
        bottom = btn.mapTo(card, btn.rect().bottomLeft()).y()
        assert 0 <= bottom <= card.height(), (btn, bottom, card.height())
    # no horizontal overflow of the main columns
    assert win.control_card.geometry().right() <= win.centralWidget().width()
    win.hide()


def test_tick_updates_resources_and_sparkline(qapp, win):
    c = win.controller
    c.begin(100_000)
    c.on_progress(50_000, 1.0)
    win._last_speed_active = -1.0
    win._tick()
    pump(qapp, 20)
    # first _tick ran psutil.cpu_percent(None) without a prior warm-up; must not crash
    assert win.lbl_cpu_value.text().endswith("٪")
    assert "گیگ" in win.lbl_ram_value.text()
    assert win.spark.values() == [50_000.0]
    win._tick()                                         # < 0.5 s of active time later: no new sample
    assert win.spark.values() == [50_000.0]
    assert win._rss_bytes > 0
    assert "گیگ" in win.lbl_ram_value.text()


# ============================================================ services / entry point
def test_start_preflight_counts_existing_output_size(win, tmp_path, monkeypatch):
    import pi_app
    out = str(tmp_path / "overwrite.txt")
    open(out, "wb").write(b"x" * 1234)
    open(out + ".meta.json", "wb").write(b"{}")
    captured = {}

    def fake_preflight(target, mem_gb=0.0, **kw):
        captured.update(kw)
        return [("error", "توقف تست")]

    monkeypatch.setattr(pi_app.ac, "preflight_run", fake_preflight)
    monkeypatch.setattr(win, "_show_error", lambda *a, **k: None)
    win.edit_target.setText("5000")
    win.edit_mem.setText("0")
    win.edit_out.setText(out)
    win._start()
    assert captured["existing_output_bytes"] == 1234 + 2
    assert win._proc is None and win.controller.state == "idle"


def test_spawn_worker_closes_queues_when_start_fails(win, tmp_path, monkeypatch):
    import pi_app
    closed = []

    class FakeQueue:
        def close(self):
            closed.append(True)

    class BoomProcess:
        def __init__(self, *a, **kw):
            pass
        def start(self):
            raise RuntimeError("spawn failed")

    monkeypatch.setattr(pi_app, "APP_DIR", str(tmp_path))
    monkeypatch.setattr(pi_app.mp, "Queue", lambda: FakeQueue())
    monkeypatch.setattr(pi_app.mp, "Process", BoomProcess)
    with pytest.raises(RuntimeError, match="spawn failed"):
        win._spawn_worker(1000, str(tmp_path / "o.txt"), 1, False, 0.0)
    assert len(closed) == 2
    assert win._cmd_q is None and win._evt_q is None and win._proc is None


def test_close_during_save_only_sends_stop_command(win, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    class FakeProc:
        pid = 0
        def is_alive(self):
            return True

    class FakeEvent:
        def __init__(self):
            self.ignored = self.accepted = False
        def ignore(self):
            self.ignored = True
        def accept(self):
            self.accepted = True

    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    win.controller.begin_save_only(1000)
    win._save_only_run = True
    win._proc = FakeProc()
    win._cmd_q = queue.Queue()
    ev = FakeEvent()
    win.closeEvent(ev)
    assert ev.ignored and not ev.accepted and win._closing is True
    assert win._cmd_q.get_nowait() == ("stop",)
    # reset closing flags so the window fixture can tear down normally
    win._closing = False
    win._closing_done = False
    win._allow_close = False
    win._proc = None
    win._cmd_q = None


def test_force_close_kills_tree_and_removes_temp_files(win, tmp_path, monkeypatch):
    import pi_app
    out = str(tmp_path / "forced.txt")
    state = {"parent_killed": False, "child_killed": False}

    class FakeChild:
        pid = 424242
        def kill(self):
            state["child_killed"] = True

    class FakeParent:
        pid = 424241
        def children(self, recursive=False):
            return [FakeChild()]
        def kill(self):
            state["parent_killed"] = True

    class FakeProc:
        pid = 424241
        def is_alive(self):
            return not state["parent_killed"]
        def kill(self):
            state["parent_killed"] = True
        def join(self, timeout=None):
            pass

    monkeypatch.setattr(pi_app.psutil, "Process", lambda pid: FakeParent())
    win._proc = FakeProc()
    win._active_out_path = out
    win.controller.begin_save_only(1000)
    for p in (f"{out}.tmp-424241", f"{out}.meta.json.tmp-424241",
              f"{out}.tmp-424242", f"{out}.meta.json.tmp-424242"):
        open(p, "w").write("x")
    win._force_close()
    assert state["parent_killed"] and state["child_killed"]
    assert os.listdir(tmp_path) == []
    assert win._proc is None


def test_hardware_service_emits_detected_off_thread(qapp, monkeypatch):
    import ui_services
    got = []
    monkeypatch.setattr(ui_services.hardware, "detect", lambda: dict(HW_NO_GPU))
    svc = ui_services.HardwareService(refresh_seconds=0.05)
    svc.detected.connect(got.append)
    svc.start()
    deadline = time.monotonic() + 3.0
    while not got and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    svc.stop()
    assert got and got[0]["cpu"].startswith("12th Gen")
    assert svc._thread is not None and svc._thread.daemon


def test_hardware_service_fallback_on_detect_failure(qapp, monkeypatch):
    import ui_services
    got = []

    def boom():
        raise RuntimeError("no wmi")

    monkeypatch.setattr(ui_services.hardware, "detect", boom)
    svc = ui_services.HardwareService(refresh_seconds=0.05)
    svc.detected.connect(got.append)
    svc.start()
    deadline = time.monotonic() + 3.0
    while not got and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    svc.stop()
    assert got and got[0]["cores_logical"] >= 1 and got[0]["ram_total_gb"] > 0
    assert "os" in got[0] and got[0]["gpu"] is None
    assert ui_services.process_tree_rss() > 0


def test_empty_and_fallback_hw_shapes():
    import ui_services
    e = ui_services.empty_hw()
    assert e["gpu"] is None and e["cpu_flags"] == [] and e["cores_physical"] == 0
    f = ui_services.fallback_hw()
    assert f["cores_logical"] >= 1 and f["ram_total_gb"] > 0


def test_smoke_test_entry_point_exits_cleanly(qapp):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    r = subprocess.run([sys.executable, os.path.join(root, "pi_app.py"), "--smoke-test"],
                       cwd=root, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


def test_self_test_entry_point_runs_engine_end_to_end(qapp):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, os.path.join(root, "pi_app.py"), "--self-test", "2000"],
                       cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "SELF-TEST OK" in r.stdout and "2000 digits" in r.stdout


# ============================================================ end-to-end through the GUI
def _finish(win):
    try:
        if win._alive():
            win._force_close()
        else:
            win._allow_close = True
            win._stop_services()
            win.close()
    finally:
        win.deleteLater()


def test_gui_end_to_end_finite_run(tmp_path, qapp, monkeypatch):
    import pi_app
    import pi_checkpoint
    from conftest import REF_PATH

    raw_ref = open(REF_PATH, encoding="ascii").read().strip()
    monkeypatch.setattr(pi_app, "APP_DIR", str(tmp_path))
    monkeypatch.setattr(pi_app, "LEGACY_CKPT", str(tmp_path / "progress.ckpt"))
    win = make_window()
    try:
        win.edit_target.setText("۵۰۰۰")
        win.edit_mem.setText("۰")
        idx = win.combo_workers.findData(1)
        win.combo_workers.setCurrentIndex(idx)
        win._start()
        assert win.controller.state == "running"
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            win._poll_events()
            qapp.processEvents()
            if win.controller.state in ("done", "error") and win._proc is None:
                break
            time.sleep(0.02)
        log = win.log_view.toPlainText()
        assert win.controller.state == "done", (win.controller.state, win.controller.error, log[-500:])
        assert win._proc is None
        out = str(tmp_path / "pi_5000.txt")
        assert win.controller.out_path == out
        assert os.path.exists(out)
        assert open(out, encoding="ascii").read() == raw_ref[:5002]
        meta = json.load(open(out + ".meta.json", encoding="utf-8"))
        assert meta["digits_saved"] == 5000 and len(meta["sha256"]) == 64
        assert not os.path.exists(pi_checkpoint.path_for(str(tmp_path), 5000))
        assert win.pill_status.state_name() == "done"
        assert win.lbl_headline.text() == "محاسبه با موفقیت کامل شد"
        assert win.m_digits.value_text() == "۵٬۰۰۰"
        assert win.btn_start.isEnabled() and win.btn_open_dir.isEnabled()
        assert "محاسبه کامل شد" in log and "مرحله‌ی نهایی" in log
        assert win.edit_out.text() == out
    finally:
        _finish(win)
    pump(qapp, 50)


def test_gui_end_to_end_unlimited_stop_then_save_only(tmp_path, qapp, monkeypatch):
    import pi_app
    import pi_checkpoint
    from conftest import REF_PATH

    raw_ref = open(REF_PATH, encoding="ascii").read().strip()
    monkeypatch.setattr(pi_app, "APP_DIR", str(tmp_path))
    monkeypatch.setattr(pi_app, "LEGACY_CKPT", str(tmp_path / "progress.ckpt"))
    win = make_window()
    try:
        win.sw_unlimited.setChecked(True)
        win.edit_mem.setText("۰")
        idx = win.combo_workers.findData(1)
        win.combo_workers.setCurrentIndex(idx)
        win._start()
        assert win.controller.state == "running" and win.controller.target is None
        assert win.edit_out.text() == str(tmp_path / "pi_max.txt")

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not (win.controller.digits > 0):
            win._poll_events()
            qapp.processEvents()
            time.sleep(0.02)
        assert win.controller.digits > 0, win.log_view.toPlainText()[-500:]
        win._poll_events()
        win._refresh_view()
        assert win.pill_status.state_name() == "running"
        assert win.ring._center_text == "∞" and win.ring._indeterminate is True
        assert win.m_eta.value_text() == "—"
        assert win.m_eta.lbl_sub.text() == "حالت نامحدود (تا توقف)"

        win._stop_clicked()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            win._poll_events()
            qapp.processEvents()
            if win.controller.state == "idle" and win._proc is None:
                break
            time.sleep(0.02)
        ckpt_file = pi_checkpoint.path_for(str(tmp_path), None)
        assert win.controller.state == "idle", win.log_view.toPlainText()[-500:]
        assert win._proc is None and os.path.exists(ckpt_file)
        assert win.lbl_headline.text() == "متوقف شد — آماده‌ی ادامه"
        assert win.pill_status.state_name() == "idle"
        stopped_digits = win.controller.digits
        assert stopped_digits > 100_000

        # save-only through the GUI: no path dialog (patched), worker extracts from checkpoint
        save_out = str(tmp_path / "partial.txt")
        win._ask_save_path = lambda default_name: save_out
        win._confirm_overwrite = lambda path: True
        win._save_clicked()
        assert win.controller.state == "saving" and win._save_only_run is True
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            win._poll_events()
            qapp.processEvents()
            if win.controller.state == "idle" and win._proc is None and not win._save_only_run:
                break
            time.sleep(0.02)
        log = win.log_view.toPlainText()
        assert win.controller.state == "idle" and win._proc is None, log[-500:]
        assert win._save_only_run is False and win._last_output == save_out
        assert os.path.exists(save_out)
        saved = open(save_out, encoding="ascii").read()
        assert len(saved) > 100_002 and saved == raw_ref[:len(saved)]
        meta = json.load(open(save_out + ".meta.json", encoding="utf-8"))
        assert meta["digits_saved"] == len(saved) - 2 and meta["certified"] is True
        assert win.btn_open_dir.isEnabled() and win.btn_start.isEnabled()
        assert "خروجی میانی ذخیره شد" in log
        # the checkpoint is kept after save-only so the user can resume/stop again
        assert os.path.exists(ckpt_file)
    finally:
        _finish(win)
    pump(qapp, 50)
