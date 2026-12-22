"""Custom-painted widgets for the Pi Studio dashboard (pure QPainter, no QtCharts).

Widgets in this module are deliberately self-contained and safe to render offscreen,
which lets the test-suite exercise them without a display server.
"""
import math

from PySide6.QtCore import (QEasingCurve, QPointF, QRectF, QSize, Qt, QTimer,
                            QVariantAnimation, Signal)
from PySide6.QtGui import (QBrush, QColor, QFont, QIcon, QLinearGradient, QPainter,
                           QPainterPath, QPen, QPixmap, QPolygonF, QRadialGradient)
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

import ui_theme as T
from app_controller import fa_percent


def _mix(c1, c2, t):
    t = max(0.0, min(1.0, float(t)))
    return QColor(
        int(c1.red() + (c2.red() - c1.red()) * t),
        int(c1.green() + (c2.green() - c1.green()) * t),
        int(c1.blue() + (c2.blue() - c1.blue()) * t),
        int(c1.alpha() + (c2.alpha() - c1.alpha()) * t),
    )


def _font(family, px, weight=QFont.Weight.Normal):
    f = QFont(family)
    f.setPixelSize(int(px))
    f.setWeight(weight)
    return f


# --------------------------------------------------------------------------- background
class AuroraBackground(QWidget):
    """Deep-navy gradient canvas with soft cyan/violet aurora glows."""

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = max(1, self.width()), max(1, self.height())
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0.0, QColor(T.BG_TOP))
        g.setColorAt(0.55, QColor("#081027"))
        g.setColorAt(1.0, QColor(T.BG_BOTTOM))
        p.fillRect(self.rect(), g)

        rg = QRadialGradient(QPointF(w * 0.83, h * 0.02), max(w, h) * 0.46)
        rg.setColorAt(0.0, QColor(34, 211, 238, 34))
        rg.setColorAt(0.45, QColor(34, 211, 238, 9))
        rg.setColorAt(1.0, QColor(34, 211, 238, 0))
        p.fillRect(self.rect(), rg)

        rg2 = QRadialGradient(QPointF(w * 0.04, h * 0.98), max(w, h) * 0.55)
        rg2.setColorAt(0.0, QColor(139, 92, 246, 40))
        rg2.setColorAt(0.5, QColor(139, 92, 246, 10))
        rg2.setColorAt(1.0, QColor(139, 92, 246, 0))
        p.fillRect(self.rect(), rg2)

        rg3 = QRadialGradient(QPointF(w * 0.42, h * 0.42), max(w, h) * 0.36)
        rg3.setColorAt(0.0, QColor(59, 130, 246, 12))
        rg3.setColorAt(1.0, QColor(59, 130, 246, 0))
        p.fillRect(self.rect(), rg3)
        p.end()


# --------------------------------------------------------------------------- glass card
class GlassCard(QWidget):
    """Rounded translucent card with gradient fill, fine border and optional accent glow."""

    def __init__(self, parent=None, radius=22, padding=18, spacing=10, accent=None):
        super().__init__(parent)
        self._radius = float(radius)
        self._accent = QColor(accent) if accent else None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(padding, padding, padding, padding)
        self._layout.setSpacing(spacing)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def layout(self):
        return self._layout

    def set_accent(self, color):
        self._accent = QColor(color) if color else None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        path = QPainterPath()
        path.addRoundedRect(r, self._radius, self._radius)

        fill = QLinearGradient(r.topLeft(), r.bottomRight())
        fill.setColorAt(0.0, T.CARD_TOP)
        fill.setColorAt(0.5, QColor(16, 27, 54, 235))
        fill.setColorAt(1.0, T.CARD_BOTTOM)
        p.fillPath(path, QBrush(fill))

        if self._accent is not None:
            p.save()
            p.setClipPath(path)
            glow = QRadialGradient(QPointF(r.right() - 30, r.top() + 10), max(170.0, r.width() * 0.55))
            c0 = QColor(self._accent)
            c0.setAlpha(30)
            c1 = QColor(self._accent)
            c1.setAlpha(0)
            glow.setColorAt(0.0, c0)
            glow.setColorAt(1.0, c1)
            p.fillRect(r, glow)
            p.restore()

        border = QLinearGradient(r.topLeft(), r.bottomRight())
        border.setColorAt(0.0, QColor(255, 255, 255, 60))
        border.setColorAt(0.45, QColor(148, 163, 255, 36))
        border.setColorAt(1.0, QColor(120, 140, 255, 28))
        p.setPen(QPen(QBrush(border), 1.15))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.end()


# --------------------------------------------------------------------------- metric tile
class MetricTile(QWidget):
    """Small translucent tile used inside the hero card for live metrics."""

    def __init__(self, title, value="—", sub="", accent=T.CYAN, parent=None):
        super().__init__(parent)
        self._accent = QColor(accent)
        self.setMinimumHeight(58)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 16, 6)
        lay.setSpacing(0)
        self.lbl_title = QLabel(title)
        self.lbl_title.setObjectName("MetricTitle")
        self.lbl_value = QLabel(value)
        self.lbl_value.setObjectName("MetricValue")
        self.lbl_value.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.lbl_sub = QLabel(sub)
        self.lbl_sub.setObjectName("MetricSub")
        for lbl in (self.lbl_title, self.lbl_value, self.lbl_sub):
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            lbl.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
            lay.addWidget(lbl)
        self._title = title

    def set_value(self, value, sub=None):
        value = str(value)
        if self.lbl_value.text() != value:
            self.lbl_value.setText(value)
        if sub is not None and self.lbl_sub.text() != str(sub):
            self.lbl_sub.setText(str(sub))

    def value_text(self):
        return self.lbl_value.text()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(r, 13, 13)
        g = QLinearGradient(r.topLeft(), r.bottomRight())
        g.setColorAt(0.0, QColor(255, 255, 255, 14))
        g.setColorAt(1.0, QColor(255, 255, 255, 5))
        p.fillPath(path, QBrush(g))
        p.setPen(QPen(QColor(148, 163, 255, 30), 1.0))
        p.drawPath(path)
        # tiny accent bar on the right edge (RTL start side)
        bar = QRectF(r.right() - 4.5, r.top() + 10, 3.0, max(16.0, r.height() - 20))
        bar_path = QPainterPath()
        bar_path.addRoundedRect(bar, 1.5, 1.5)
        bar_col = QColor(self._accent)
        bar_col.setAlpha(215)
        p.fillPath(bar_path, QBrush(bar_col))
        p.end()


# --------------------------------------------------------------------------- progress ring
class ProgressRing(QWidget):
    """Circular 270-degree gauge with gradient arc, glow and smooth value animation.

    In ``indeterminate`` + ``busy`` mode a glowing comet rotates around the track
    (used for unlimited runs and for the serial final phase).  When paused, the
    animation freezes, giving an immediate visual cue that no CPU is being spent.
    """

    def __init__(self, parent=None, size=238):
        super().__init__(parent)
        self._value = 0.0
        self._target = 0.0
        self._center_text = None
        self._caption = "پیشرفت کل"
        self._indeterminate = False
        self._busy = False
        self._phase = 0.0
        self.setFixedSize(size, size)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(520)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)

        self._spin = QTimer(self)
        self._spin.setInterval(30)
        self._spin.timeout.connect(self._on_spin)

    # -- public API ----------------------------------------------------------
    def set_state(self, value=0.0, center_text=None, caption=None,
                  indeterminate=False, busy=False):
        try:
            target = max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            target = 0.0
        ind = bool(indeterminate)
        busy = bool(busy)
        mode_changed = (ind != self._indeterminate) or (busy != self._busy)
        self._indeterminate, self._busy = ind, busy
        self._center_text = center_text
        self._caption = caption if caption is not None else "پیشرفت کل"
        if mode_changed:
            self._sync_spin()
        if ind:
            if abs(target - self._target) > 1e-9:
                self._target = target
                self._value = target
            self.update()
            return
        if abs(target - self._target) > 1e-5:
            self._target = target
            if self.isVisible():
                self._anim.stop()
                self._anim.setStartValue(float(self._value))
                self._anim.setEndValue(float(target))
                self._anim.start()
            else:
                self._value = target
                self.update()
        else:
            self._target = target
            self.update()

    def finish_animation(self):
        """Jump to the target value immediately (mostly useful in tests)."""
        self._anim.stop()
        self._value = self._target
        self.update()

    @property
    def target_value(self):
        return self._target

    # -- internals -----------------------------------------------------------
    def _on_anim_value(self, value):
        try:
            self._value = max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return
        self.update()

    def _on_spin(self):
        self._phase = (self._phase + 6.5) % 360.0
        self.update()

    def _sync_spin(self):
        if self._indeterminate and self._busy and self.isVisible():
            if not self._spin.isActive():
                self._spin.start()
        else:
            self._spin.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_spin()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._spin.stop()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setLayoutDirection(self.layoutDirection())
        w = float(min(self.width(), self.height()))
        cx, cy = self.width() / 2.0, self.height() / 2.0
        thickness = max(10.0, w * 0.058)
        radius = w / 2.0 - 17.0 - thickness / 2.0
        rect = QRectF(cx - radius, cy - radius, 2 * radius, 2 * radius)

        # soft halo behind the gauge
        halo = QRadialGradient(QPointF(cx, cy), radius + thickness)
        halo.setColorAt(0.55, QColor(34, 211, 238, 0))
        halo.setColorAt(0.86, QColor(56, 189, 248, 20))
        halo.setColorAt(1.0, QColor(139, 92, 246, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(QRectF(cx - radius - thickness, cy - radius - thickness,
                             2 * (radius + thickness), 2 * (radius + thickness)))

        start_deg, span_deg = 225.0, -270.0
        # track
        pen = QPen(QColor(148, 163, 255, 30), thickness)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(rect, int(start_deg * 16), int(span_deg * 16))

        grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QColor(T.CYAN))
        grad.setColorAt(0.5, QColor("#38bdf8"))
        grad.setColorAt(1.0, QColor("#a855f7"))
        arc_pen = QPen(QBrush(grad), thickness)
        arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)

        if self._indeterminate and self._busy:
            spin_col = QColor(T.CYAN)
            arc_pen.setColor(spin_col)
            arc_pen.setBrush(QBrush(spin_col))
            sweep = 96.0
            a_start = start_deg - self._phase
            glow = QPen(QColor(34, 211, 238, 34), thickness + 10)
            glow.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(glow)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawArc(rect, int(a_start * 16), int(-sweep * 16))
            p.setPen(arc_pen)
            p.drawArc(rect, int(a_start * 16), int(-sweep * 16))
        elif (not self._indeterminate) and self._value > 0.001:
            span = span_deg * self._value
            glow = QPen(QColor(34, 211, 238, 38), thickness + 10)
            glow.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(glow)
            p.drawArc(rect, int(start_deg * 16), int(span * 16))
            p.setPen(arc_pen)
            p.drawArc(rect, int(start_deg * 16), int(span * 16))
            # bright dot at the leading edge of the arc
            theta = math.radians(start_deg + span)
            dx = cx + radius * math.cos(theta)
            dy = cy - radius * math.sin(theta)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(34, 211, 238, 55))
            p.drawEllipse(QPointF(dx, dy), thickness * 0.62, thickness * 0.62)
            p.setBrush(QColor("#f8fbff"))
            p.drawEllipse(QPointF(dx, dy), thickness * 0.27, thickness * 0.27)

        # centre texts
        family = T.font_family()
        main = self._center_text
        if main is None:
            main = fa_percent(self._value)
        main_font = _font(family, w * 0.155, QFont.Weight.Bold)
        p.setFont(main_font)
        p.setPen(QColor("#f8fbff"))
        main_rect = QRectF(cx - radius, cy - w * 0.185, 2 * radius, w * 0.23)
        p.drawText(main_rect, int(Qt.AlignmentFlag.AlignCenter), main)

        cap_font = _font(family, max(10.0, w * 0.049), QFont.Weight.DemiBold)
        p.setFont(cap_font)
        p.setPen(QColor(T.MUTED))
        cap_rect = QRectF(cx - radius, cy + w * 0.062, 2 * radius, w * 0.10)
        p.drawText(cap_rect, int(Qt.AlignmentFlag.AlignCenter), self._caption)
        p.end()


# --------------------------------------------------------------------------- sparkline
class Sparkline(QWidget):
    """Smooth glowing line chart of recent throughput samples."""

    def __init__(self, parent=None, max_points=90, color=T.CYAN):
        super().__init__(parent)
        self._values = []
        self._max_points = int(max_points)
        self._color = QColor(color)
        self.setMinimumHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def clear(self):
        self._values.clear()
        self.update()

    def add_value(self, value):
        try:
            v = max(0.0, float(value))
        except (TypeError, ValueError):
            return
        self._values.append(v)
        if len(self._values) > self._max_points:
            del self._values[: len(self._values) - self._max_points]
        self.update()

    def values(self):
        return list(self._values)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(2, 3, -2, -3)
        vals = self._values
        if len(vals) < 2 or max(vals) <= 0:
            p.setPen(QColor(T.DIM))
            p.setLayoutDirection(self.layoutDirection())
            p.setFont(_font(T.font_family(), 10))
            p.drawText(r.adjusted(0, 0, -4, 0),
                       int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                       "در حال جمع‌آوری داده‌های سرعت…")
            p.end()
            return
        # grid
        grid_pen = QPen(QColor(148, 163, 255, 22), 1.0)
        grid_pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(grid_pen)
        for frac in (0.25, 0.5, 0.75, 1.0):
            y = r.top() + r.height() * frac
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))

        vmax = max(vals)
        n = len(vals)
        pts = []
        denom = max(1, n - 1)
        for i, v in enumerate(vals):
            x = r.left() + r.width() * i / denom
            y = r.bottom() - (v / vmax) * (r.height() - 4)
            pts.append(QPointF(x, y))

        # smooth cubic path
        path = QPainterPath()
        path.moveTo(pts[0])
        if n == 2:
            path.lineTo(pts[1])
        else:
            for i in range(n - 1):
                p0 = pts[i - 1] if i > 0 else pts[i]
                p1 = pts[i]
                p2 = pts[i + 1]
                p3 = pts[i + 2] if i + 2 < n else p2
                c1 = QPointF(p1.x() + (p2.x() - p0.x()) / 6.0,
                             p1.y() + (p2.y() - p0.y()) / 6.0)
                c2 = QPointF(p2.x() - (p3.x() - p1.x()) / 6.0,
                             p2.y() - (p3.y() - p1.y()) / 6.0)
                path.cubicTo(c1, c2, p2)

        # area fill under the curve
        area = QPainterPath(path)
        area.lineTo(pts[-1].x(), r.bottom())
        area.lineTo(pts[0].x(), r.bottom())
        area.closeSubpath()
        fill = QLinearGradient(0, r.top(), 0, r.bottom())
        top = QColor(self._color)
        top.setAlpha(68)
        bottom = QColor(self._color)
        bottom.setAlpha(0)
        fill.setColorAt(0.0, top)
        fill.setColorAt(1.0, bottom)
        p.fillPath(area, QBrush(fill))

        # glow + line
        glow_pen = QPen(QColor(self._color.red(), self._color.green(), self._color.blue(), 55), 4.5)
        glow_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        glow_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(glow_pen)
        p.drawPath(path)
        pen = QPen(self._color, 1.9)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        last = pts[-1]
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self._color.red(), self._color.green(), self._color.blue(), 70))
        p.drawEllipse(last, 5.0, 5.0)
        p.setBrush(QColor("#f8fbff"))
        p.drawEllipse(last, 2.1, 2.1)
        p.end()


# --------------------------------------------------------------------------- stage timeline
class StageTimeline(QWidget):
    """Horizontal RTL stepper: compute -> fold -> extract -> write."""

    DEFAULT_STAGES = [
        ("compute", "محاسبه‌ی موازی"),
        ("fold", "جمع‌بندی"),
        ("extract", "استخراج ارقام"),
        ("write", "ذخیره‌ی فایل"),
    ]

    def __init__(self, stages=None, parent=None):
        super().__init__(parent)
        self._stages = list(stages or self.DEFAULT_STAGES)
        self._active = -1
        self._tone = "normal"
        self.setMinimumHeight(52)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_state(self, active, tone="normal"):
        n = len(self._stages)
        try:
            active = int(active)
        except (TypeError, ValueError):
            active = -1
        active = max(-1, min(n, active))
        if active != self._active or tone != self._tone:
            self._active, self._tone = active, tone
            self.update()

    def active_index(self):
        return self._active

    def _accent(self):
        if self._tone == "paused":
            return QColor(T.AMBER)
        if self._tone == "error":
            return QColor(T.ROSE)
        return QColor(T.CYAN)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setLayoutDirection(self.layoutDirection())
        n = len(self._stages)
        if n == 0:
            p.end()
            return
        w = float(self.width())
        margin = 46.0 if n > 1 else w / 2.0
        span = max(1.0, w - 2 * margin)
        cy = 15.0
        xs = [w - margin - (span * i / (n - 1)) if n > 1 else w / 2.0 for i in range(n)]
        accent = self._accent()
        active = self._active
        done_all = active >= n

        # base connector
        if n > 1:
            p.setPen(QPen(QColor(148, 163, 255, 42), 2.0))
            p.drawLine(QPointF(xs[0], cy), QPointF(xs[-1], cy))
            # completed connectors (RTL: from right to left)
            completed_to = n - 1 if done_all else max(0, min(active, n - 1))
            if completed_to > 0:
                g = QLinearGradient(xs[0], 0, xs[completed_to], 0)
                g.setColorAt(0.0, QColor(T.CYAN))
                g.setColorAt(1.0, QColor("#818cf8"))
                pen = QPen(QBrush(g), 2.4)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(QPointF(xs[0], cy), QPointF(xs[completed_to], cy))

        family = T.font_family()
        label_font = _font(family, 10.5, QFont.Weight.DemiBold)
        active_font = _font(family, 10.5, QFont.Weight.Bold)
        for i, (_, label) in enumerate(self._stages):
            x = xs[i]
            completed = done_all or i < active
            is_active = (i == active) and not done_all
            if is_active:
                glow = QRadialGradient(QPointF(x, cy), 21.0)
                glow.setColorAt(0.0, QColor(accent.red(), accent.green(), accent.blue(), 95))
                glow.setColorAt(0.55, QColor(accent.red(), accent.green(), accent.blue(), 30))
                glow.setColorAt(1.0, QColor(accent.red(), accent.green(), accent.blue(), 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(glow))
                p.drawEllipse(QPointF(x, cy), 21.0, 21.0)
                p.setBrush(QColor("#0b1430"))
                p.setPen(QPen(accent, 2.5))
                p.drawEllipse(QPointF(x, cy), 8.8, 8.8)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(accent)
                p.drawEllipse(QPointF(x, cy), 3.2, 3.2)
            elif completed:
                g = QLinearGradient(x - 9, cy - 9, x + 9, cy + 9)
                g.setColorAt(0.0, QColor(T.CYAN))
                g.setColorAt(1.0, QColor(T.VIOLET))
                p.setPen(QPen(QColor(255, 255, 255, 70), 1.0))
                p.setBrush(QBrush(g))
                p.drawEllipse(QPointF(x, cy), 8.6, 8.6)
                check = QPainterPath()
                check.moveTo(x - 3.6, cy + 0.2)
                check.lineTo(x - 0.9, cy + 2.9)
                check.lineTo(x + 3.9, cy - 2.7)
                cp = QPen(QColor("#041323"), 1.8)
                cp.setCapStyle(Qt.PenCapStyle.RoundCap)
                cp.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.setPen(cp)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(check)
            else:
                p.setPen(QPen(QColor(148, 163, 255, 80), 1.7))
                p.setBrush(QColor(13, 22, 46))
                p.drawEllipse(QPointF(x, cy), 8.0, 8.0)

            p.setFont(active_font if is_active else label_font)
            if is_active:
                p.setPen(QColor("#f8fbff"))
            elif completed:
                p.setPen(QColor("#9fb2e6"))
            else:
                p.setPen(QColor(T.DIM))
            label_rect = QRectF(x - 68.0, cy + 12.0, 136.0, 22.0)
            p.drawText(label_rect, int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop), label)
        p.end()


# --------------------------------------------------------------------------- thin bar
class ThinBar(QWidget):
    """Rounded resource meter; fills from right to left (RTL)."""

    def __init__(self, parent=None, color_from=T.CYAN, color_to=T.VIOLET, height=8):
        super().__init__(parent)
        self._value = 0.0
        self._c1 = QColor(color_from)
        self._c2 = QColor(color_to)
        self.setFixedHeight(int(height))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_value(self, value):
        try:
            v = max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            v = 0.0
        if abs(v - self._value) > 1e-4:
            self._value = v
            self.update()

    def value(self):
        return self._value

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect())
        h = r.height()
        track = QPainterPath()
        track.addRoundedRect(r, h / 2.0, h / 2.0)
        p.fillPath(track, QColor(148, 163, 255, 28))
        if self._value > 0.002:
            w = max(h, r.width() * self._value)
            fill_rect = QRectF(r.right() - w, r.top(), w, h)
            path = QPainterPath()
            path.addRoundedRect(fill_rect, h / 2.0, h / 2.0)
            g = QLinearGradient(fill_rect.topLeft(), fill_rect.topRight())
            g.setColorAt(0.0, self._c2)
            g.setColorAt(1.0, self._c1)
            p.fillPath(path, QBrush(g))
        p.end()


# --------------------------------------------------------------------------- toggle switch
class ToggleSwitch(QWidget):
    """Animated iOS-style toggle used instead of a stock checkbox."""

    toggled = Signal(bool)

    def __init__(self, checked=False, parent=None):
        super().__init__(parent)
        self._checked = bool(checked)
        self._pos = 1.0 if checked else 0.0
        self.setFixedSize(46, 26)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)

    def isChecked(self):
        return self._checked

    def setChecked(self, checked, animate=False):
        checked = bool(checked)
        if checked == self._checked:
            return
        self._checked = checked
        if animate and self.isVisible():
            self._anim.stop()
            self._anim.setStartValue(float(self._pos))
            self._anim.setEndValue(1.0 if checked else 0.0)
            self._anim.start()
        else:
            self._anim.stop()
            self._pos = 1.0 if checked else 0.0
            self.update()
        self.toggled.emit(self._checked)

    def toggle(self):
        if self.isEnabled():
            self.setChecked(not self._checked, animate=True)

    def _on_anim(self, value):
        try:
            self._pos = max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.toggle()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.toggle()
            event.accept()
            return
        super().keyPressEvent(event)

    def sizeHint(self):
        return QSize(46, 26)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(1, 1, self.width() - 2, self.height() - 2)
        path = QPainterPath()
        path.addRoundedRect(r, r.height() / 2.0, r.height() / 2.0)
        off = QColor(38, 52, 92, 220)
        on = QColor(T.CYAN)
        track = _mix(off, on, self._pos)
        if not self.isEnabled():
            track.setAlpha(110)
        g = QLinearGradient(r.topLeft(), r.topRight())
        g.setColorAt(0.0, track)
        on2 = QColor(T.VIOLET)
        on2.setAlpha(track.alpha())
        g.setColorAt(1.0, _mix(track, on2, self._pos))
        p.fillPath(path, QBrush(g))
        border = QColor(255, 255, 255, 22 + int(40 * self._pos))
        p.setPen(QPen(border, 1.0))
        p.drawPath(path)

        knob_r = r.height() / 2.0 - 3.0
        cx = 1 + 3 + knob_r + self._pos * (self.width() - 2 - 6 - 2 * knob_r)
        cy = self.height() / 2.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 55))
        p.drawEllipse(QPointF(cx, cy + 1.0), knob_r, knob_r)
        p.setBrush(QColor("#f8fbff") if self._pos > 0.5 else QColor("#c4d0ec"))
        p.drawEllipse(QPointF(cx, cy), knob_r, knob_r)
        p.end()


# --------------------------------------------------------------------------- status pill
class StatusPill(QLabel):
    """Colored state badge for the header."""

    STYLES = {
        "idle": ("آماده", "#b8c7e8", "rgba(148,163,255,0.10)", "rgba(148,163,255,0.28)"),
        "running": ("در حال محاسبه", "#a5f3fc", "rgba(34,211,238,0.14)", "rgba(34,211,238,0.55)"),
        "pausing": ("توقف موقت", "#fde68a", "rgba(251,191,36,0.13)", "rgba(251,191,36,0.5)"),
        "paused": ("متوقف موقت", "#fde68a", "rgba(251,191,36,0.16)", "rgba(251,191,36,0.6)"),
        "finalizing": ("مرحله‌ی نهایی", "#ddd6fe", "rgba(139,92,246,0.18)", "rgba(167,139,250,0.6)"),
        "stopping": ("در حال توقف", "#fecdd3", "rgba(251,113,133,0.14)", "rgba(251,113,133,0.5)"),
        "saving": ("ذخیره‌ی خروجی", "#bfdbfe", "rgba(96,165,250,0.14)", "rgba(96,165,250,0.5)"),
        "done": ("تکمیل شد", "#a7f3d0", "rgba(52,211,153,0.15)", "rgba(52,211,153,0.55)"),
        "error": ("خطا", "#fecdd3", "rgba(251,113,133,0.16)", "rgba(251,113,133,0.6)"),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(108)
        self.set_state("idle")

    def set_state(self, state):
        if getattr(self, "_state", None) == state:
            return
        self._state = state
        label, fg, bg, border = self.STYLES.get(state, self.STYLES["idle"])
        self.setText("●  " + label)
        self.setStyleSheet(
            f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {border}; "
            "border-radius: 15px; padding: 6px 14px; font-size: 11px; font-weight: 700; }"
        )

    def state_name(self):
        return getattr(self, "_state", "idle")


# --------------------------------------------------------------------------- brand
def make_brand_pixmap(size=96):
    """Rounded gradient app tile with a white π glyph (used for header and app icon)."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    s = float(size)
    r = QRectF(s * 0.06, s * 0.06, s * 0.88, s * 0.88)
    path = QPainterPath()
    path.addRoundedRect(r, s * 0.24, s * 0.24)
    g = QLinearGradient(r.topLeft(), r.bottomRight())
    g.setColorAt(0.0, QColor("#22d3ee"))
    g.setColorAt(0.52, QColor("#3b82f6"))
    g.setColorAt(1.0, QColor("#8b5cf6"))
    p.fillPath(path, QBrush(g))
    p.setPen(QPen(QColor(255, 255, 255, 80), max(1.0, s * 0.018)))
    p.drawPath(path)
    # inner top highlight
    hl = QLinearGradient(r.topLeft(), r.bottomLeft())
    hl.setColorAt(0.0, QColor(255, 255, 255, 55))
    hl.setColorAt(0.45, QColor(255, 255, 255, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(hl))
    p.drawPath(path)
    font = QFont(T.font_family())
    font.setPixelSize(int(s * 0.52))
    font.setWeight(QFont.Weight.Bold)
    p.setFont(font)
    p.setPen(QColor("#ffffff"))
    p.drawText(QRectF(0, -s * 0.01, s, s), int(Qt.AlignmentFlag.AlignCenter), "π")
    p.end()
    return pix


def make_brand_icon():
    icon = QIcon()
    for px in (24, 32, 48, 64, 128):
        icon.addPixmap(make_brand_pixmap(px))
    return icon


class BrandMark(QWidget):
    def __init__(self, parent=None, size=52):
        super().__init__(parent)
        self._logical = size
        self.setFixedSize(size, size)
        self._pix = make_brand_pixmap(size * 2)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        s = float(self._logical)
        glow = QRadialGradient(QPointF(s / 2, s / 2), s * 0.72)
        glow.setColorAt(0.0, QColor(34, 211, 238, 60))
        glow.setColorAt(0.65, QColor(139, 92, 246, 24))
        glow.setColorAt(1.0, QColor(139, 92, 246, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(glow))
        p.drawEllipse(QRectF(0, 0, s, s))
        p.drawPixmap(QRectF(0, 0, s, s), self._pix, QRectF(0, 0, self._pix.width(), self._pix.height()))
        p.end()


# --------------------------------------------------------------------------- icons
def make_icon(name, color="#e7eeff", size=18):
    """Build a small vector-style icon with QPainter; returns a QIcon with 2x resolution."""
    dpr = 2
    pix = QPixmap(size * dpr, size * dpr)
    pix.fill(Qt.GlobalColor.transparent)
    pix.setDevicePixelRatio(dpr)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.scale(size / 24.0, size / 24.0)
    col = QColor(color)
    pen = QPen(col, 2.2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    if name == "play":
        p.setPen(QPen(col, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                      Qt.PenJoinStyle.RoundJoin))
        p.setBrush(QBrush(col))
        poly = QPolygonF([QPointF(8.0, 5.0), QPointF(19.2, 12.0), QPointF(8.0, 19.0)])
        p.drawPolygon(poly)
    elif name == "pause":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        p.drawRoundedRect(QRectF(6.3, 5.0, 4.2, 14.0), 1.4, 1.4)
        p.drawRoundedRect(QRectF(13.5, 5.0, 4.2, 14.0), 1.4, 1.4)
    elif name == "stop":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        p.drawRoundedRect(QRectF(6.2, 6.2, 11.6, 11.6), 2.2, 2.2)
    elif name == "save":
        p.drawLine(QPointF(12, 4), QPointF(12, 14.8))
        p.drawPolyline(QPolygonF([QPointF(7.6, 10.6), QPointF(12, 15.0), QPointF(16.4, 10.6)]))
        path = QPainterPath()
        path.moveTo(5.0, 16.3)
        path.lineTo(5.0, 19.0)
        path.lineTo(19.0, 19.0)
        path.lineTo(19.0, 16.3)
        p.drawPath(path)
    elif name in ("folder", "open"):
        path = QPainterPath()
        path.moveTo(3.5, 18.6)
        path.lineTo(3.5, 6.3)
        path.lineTo(9.6, 6.3)
        path.lineTo(11.7, 8.8)
        path.lineTo(20.5, 8.8)
        path.lineTo(20.5, 18.6)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "browse":
        p.drawEllipse(QRectF(4.0, 4.0, 16.0, 16.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        for dx, dy in ((8.3, 12.0), (12.0, 12.0), (15.7, 12.0)):
            p.drawEllipse(QPointF(dx, dy), 1.25, 1.25)
    elif name == "check":
        p.drawPolyline(QPolygonF([QPointF(5.0, 12.5), QPointF(10.0, 17.4), QPointF(19.2, 7.0)]))
    elif name == "trash":
        p.drawLine(QPointF(4.5, 6.5), QPointF(19.5, 6.5))
        p.drawLine(QPointF(9.5, 6.5), QPointF(10.2, 4.2))
        p.drawLine(QPointF(10.2, 4.2), QPointF(13.8, 4.2))
        p.drawLine(QPointF(13.8, 4.2), QPointF(14.5, 6.5))
        path = QPainterPath()
        path.moveTo(6.4, 6.5)
        path.lineTo(7.3, 19.6)
        path.lineTo(16.7, 19.6)
        path.lineTo(17.6, 6.5)
        p.drawPath(path)
        p.drawLine(QPointF(10.2, 10.0), QPointF(10.5, 16.2))
        p.drawLine(QPointF(13.8, 10.0), QPointF(13.5, 16.2))
    p.end()
    return QIcon(pix)


def add_hline(layout, alpha=30):
    """Append a subtle 1px separator line to a layout."""
    line = QWidget()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background-color: rgba(148, 163, 255, {int(alpha)}); border: none;")
    layout.addWidget(line)
    return line


def make_chip(text="", object_name="HeaderChip"):
    lbl = QLabel(text)
    lbl.setObjectName(object_name)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return lbl
