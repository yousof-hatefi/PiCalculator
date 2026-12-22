"""Visual theme for the PySide6 dashboard: palette, fonts and the global stylesheet.

All colours live here so the custom-painted widgets (ui_widgets) and the standard
Qt controls look like one coherent product.  Vazirmatn is used automatically when
its TTF files are present in assets/fonts; otherwise the app falls back to Segoe UI
(Windows) / Tahoma, which ship with the OS and render Persian well.
"""
import os
import sys

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

# ---- palette ---------------------------------------------------------------
BG_TOP = "#050916"
BG_BOTTOM = "#0b1228"
CARD_TOP = QColor(22, 34, 64, 232)
CARD_BOTTOM = QColor(11, 19, 41, 238)
CARD_BORDER_TOP = QColor(255, 255, 255, 58)
CARD_BORDER_BOTTOM = QColor(126, 146, 255, 26)

TEXT = "#eef4ff"
TEXT_SOFT = "#c7d4ee"
MUTED = "#8fa2c7"
DIM = "#63749a"
CYAN = "#22d3ee"
CYAN_SOFT = "#7dd3fc"
VIOLET = "#8b5cf6"
VIOLET_SOFT = "#a78bfa"
MINT = "#34d399"
AMBER = "#fbbf24"
ROSE = "#fb7185"
BLUE = "#60a5fa"

_FONT_FAMILY = "Segoe UI"


def resource_path(*parts):
    """Absolute path to a bundled resource, both in source runs and PyInstaller."""
    base = getattr(sys, "_MEIPASS", None)
    if not base:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, *parts)


def font_family():
    return _FONT_FAMILY


def load_fonts():
    """Register bundled Vazirmatn fonts (if any) and pick the UI font family."""
    global _FONT_FAMILY
    font_dir = resource_path("assets", "fonts")
    loaded = []
    if os.path.isdir(font_dir):
        for name in sorted(os.listdir(font_dir)):
            if name.lower().endswith((".ttf", ".otf")):
                fid = QFontDatabase.addApplicationFont(os.path.join(font_dir, name))
                if fid >= 0:
                    loaded.extend(QFontDatabase.applicationFontFamilies(fid))
    available = set(QFontDatabase.families())
    for cand in list(loaded) + ["Vazirmatn", "Segoe UI", "Tahoma", "Arial"]:
        if cand in available and (cand in loaded or cand != "Vazirmatn"):
            _FONT_FAMILY = cand
            break
    else:
        _FONT_FAMILY = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).family()
    return _FONT_FAMILY


def _dark_palette():
    p = QPalette()
    p.setColor(QPalette.ColorRole.Window, QColor("#070c1b"))
    p.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    p.setColor(QPalette.ColorRole.Base, QColor("#0a1124"))
    p.setColor(QPalette.ColorRole.AlternateBase, QColor("#101a34"))
    p.setColor(QPalette.ColorRole.ToolTipBase, QColor("#101a34"))
    p.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    p.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    p.setColor(QPalette.ColorRole.Button, QColor("#16213f"))
    p.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    p.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    p.setColor(QPalette.ColorRole.Highlight, QColor("#2563eb"))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    p.setColor(QPalette.ColorRole.PlaceholderText, QColor("#586a92"))
    p.setColor(QPalette.ColorRole.Link, QColor(CYAN))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText,
                 QPalette.ColorRole.WindowText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor("#4d5d80"))
    return p


def _stylesheet(family):
    fam = family.replace('"', "")
    return f"""
QWidget {{
    color: {TEXT};
    font-family: "{fam}";
    font-size: 12px;
}}
QMainWindow, QDialog, QMessageBox {{ background-color: #070c1b; }}
QLabel {{ background: transparent; }}
QToolTip {{
    background-color: #111c39; color: {TEXT}; border: 1px solid #33457d;
    border-radius: 6px; padding: 6px 8px; font-size: 11px;
}}

/* ---- typography ------------------------------------------------------- */
QLabel#TitleLabel {{ font-size: 24px; font-weight: 800; color: #f8fbff; }}
QLabel#SubtitleLabel {{ font-size: 11px; color: {MUTED}; }}
QLabel#BrandTitle {{ font-size: 21px; font-weight: 800; color: #f8fbff; }}
QLabel#BrandSub {{ font-size: 11px; color: {MUTED}; }}
QLabel#SectionTitle {{ font-size: 15px; font-weight: 700; color: #f4f7ff; }}
QLabel#SectionHint {{ font-size: 10px; color: {MUTED}; }}
QLabel#FieldLabel {{ font-size: 12px; font-weight: 600; color: #dbe5fb; }}
QLabel#FieldHint {{ font-size: 10px; color: {DIM}; }}
QLabel#EstimateBox {{
    background-color: rgba(34, 211, 238, 0.07);
    border: 1px solid rgba(34, 211, 238, 0.20);
    border-radius: 12px;
    padding: 8px 10px;
    color: #bdefff;
    font-size: 10px;
}}
QLabel#HeaderChip {{
    background-color: rgba(148, 163, 255, 0.08);
    border: 1px solid rgba(148, 163, 255, 0.18);
    border-radius: 14px;
    padding: 6px 12px;
    color: #b8c7e8;
    font-size: 11px;
}}
QLabel#ResumeChip {{
    background-color: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.35);
    border-radius: 11px;
    padding: 3px 9px;
    color: #8df0c8;
    font-size: 10px;
    font-weight: 600;
}}
QLabel#MetricTitle {{ font-size: 10px; color: {MUTED}; font-weight: 600; }}
QLabel#MetricValue {{ font-size: 17px; color: #f8fbff; font-weight: 800; }}
QLabel#MetricSub {{ font-size: 9px; color: {DIM}; }}
QLabel#SystemName {{ font-size: 11px; color: #c7d4ee; font-weight: 600; }}
QLabel#SystemValue {{ font-size: 10px; color: {MUTED}; }}
QLabel#HwLine {{ font-size: 10px; color: #8496bc; }}
QLabel#HeroHeadline {{ font-size: 18px; font-weight: 800; color: #f8fbff; }}
QLabel#HeroSubline {{ font-size: 11px; color: {MUTED}; }}
QLabel#ErrorBanner {{
    background-color: rgba(251, 113, 133, 0.12);
    border: 1px solid rgba(251, 113, 133, 0.35);
    border-radius: 12px;
    padding: 8px 12px;
    color: #ffd4da;
    font-size: 11px;
}}

/* ---- inputs ----------------------------------------------------------- */
QLineEdit, QComboBox {{
    background-color: rgba(6, 11, 25, 0.78);
    border: 1px solid rgba(148, 163, 255, 0.22);
    border-radius: 11px;
    padding: 0 12px;
    min-height: 38px;
    color: #f1f5ff;
    font-size: 13px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}}
QLineEdit:hover, QComboBox:hover {{ border-color: rgba(125, 211, 252, 0.45); }}
QLineEdit:focus, QComboBox:focus {{ border: 1px solid {CYAN}; background-color: rgba(8, 15, 33, 0.92); }}
QLineEdit:disabled, QComboBox:disabled {{
    color: #536489; background-color: rgba(8, 13, 27, 0.45);
    border-color: rgba(148, 163, 255, 0.10);
}}
QComboBox::drop-down {{ border: none; width: 28px; }}
QComboBox::down-arrow {{
    width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-top: 5px solid #93a8d0;
}}
QComboBox QAbstractItemView {{
    background-color: #0e1730; border: 1px solid #2c3e70; border-radius: 8px;
    padding: 4px; outline: 0; selection-background-color: #1d3f66; selection-color: #ffffff;
}}
QComboBox QAbstractItemView::item {{ min-height: 28px; padding: 2px 8px; }}

/* ---- buttons ---------------------------------------------------------- */
QPushButton {{
    background-color: rgba(34, 48, 88, 0.72);
    border: 1px solid rgba(148, 163, 255, 0.24);
    border-radius: 11px;
    padding: 0 14px;
    color: #e7eeff;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton:hover {{ background-color: rgba(48, 66, 120, 0.85); border-color: rgba(148, 163, 255, 0.45); }}
QPushButton:pressed {{ background-color: rgba(30, 44, 82, 0.95); }}
QPushButton:disabled {{
    background-color: rgba(20, 29, 55, 0.40);
    border-color: rgba(148, 163, 255, 0.10);
    color: #4f5f84;
}}
QPushButton#PrimaryButton {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {CYAN}, stop:1 #818cf8);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #041323;
    font-size: 14px;
    font-weight: 800;
}}
QPushButton#PrimaryButton:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #67e8f9, stop:1 #a5b4fc);
}}
QPushButton#PrimaryButton:pressed {{ background: #38bdf8; }}
QPushButton#PrimaryButton:disabled {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 rgba(34, 211, 238, 0.25), stop:1 rgba(129, 140, 248, 0.25));
    color: rgba(4, 19, 35, 0.55);
    border-color: rgba(255, 255, 255, 0.08);
}}
QPushButton#DangerButton {{
    background-color: rgba(251, 113, 133, 0.10);
    border-color: rgba(251, 113, 133, 0.32);
    color: #fecdd6;
}}
QPushButton#DangerButton:hover {{ background-color: rgba(251, 113, 133, 0.20); border-color: rgba(251, 113, 133, 0.55); }}
QPushButton#DangerButton:disabled {{ background-color: rgba(20, 29, 55, 0.35); border-color: rgba(148, 163, 255, 0.10); color: #53618a; }}
QPushButton#PresetButton {{
    background-color: rgba(20, 31, 60, 0.55);
    border: 1px solid rgba(148, 163, 255, 0.18);
    border-radius: 13px;
    padding: 0 5px;
    font-size: 10px;
    font-weight: 600;
    color: #aebfe2;
}}
QPushButton#PresetButton:hover {{ border-color: rgba(125, 211, 252, 0.5); color: #e0f2fe; }}
QPushButton#PresetButton:checked {{
    background-color: rgba(34, 211, 238, 0.15);
    border-color: rgba(34, 211, 238, 0.75);
    color: #a5f3fc;
}}
QPushButton#PresetButton:disabled {{ color: #4f5f84; border-color: rgba(148, 163, 255, 0.08); background: transparent; }}
QPushButton#IconButton {{ padding: 0; border-radius: 11px; }}
QPushButton#SmallButton {{ padding: 0 10px; font-size: 10px; border-radius: 9px; min-height: 28px; }}
QPushButton#LinkButton {{
    background: transparent; border: none; color: {CYAN}; padding: 0 4px;
    font-size: 10px; font-weight: 600;
}}
QPushButton#LinkButton:hover {{ color: #a5f3fc; }}
QPushButton#LinkButton:disabled {{ color: #4f5f84; }}

/* ---- log -------------------------------------------------------------- */
QPlainTextEdit {{
    background-color: rgba(4, 8, 19, 0.62);
    border: 1px solid rgba(148, 163, 255, 0.14);
    border-radius: 13px;
    padding: 8px 10px;
    color: #b9c8e8;
    font-size: 11px;
    selection-background-color: #1e40af;
    selection-color: #ffffff;
}}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 4px 1px 4px 1px; }}
QScrollBar::handle:vertical {{ background: rgba(148, 163, 255, 0.28); border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: rgba(148, 163, 255, 0.48); }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; background: none; border: none; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 1px 4px; }}
QScrollBar::handle:horizontal {{ background: rgba(148, 163, 255, 0.28); border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; background: none; border: none; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}

/* ---- dialogs / file dialog ------------------------------------------- */
QMessageBox {{ min-width: 380px; }}
QMessageBox QLabel {{ font-size: 12px; color: #e6edff; }}
QMessageBox QPushButton {{ min-width: 88px; min-height: 34px; }}
QDialog {{ background-color: #0a1124; }}
QFileDialog QWidget {{ background-color: #0a1124; color: {TEXT}; }}
QFileDialog QLineEdit {{ min-height: 32px; }}
QFileDialog QPushButton {{ min-height: 32px; }}
QFileDialog QTreeView, QFileDialog QListView {{
    background-color: #070d1d; alternate-background-color: #0b1329;
    border: 1px solid rgba(148, 163, 255, 0.16); border-radius: 8px;
    selection-background-color: #1d4ed8; selection-color: #ffffff;
}}
QHeaderView::section {{
    background-color: #101a35; color: #aebfe2; border: none;
    border-bottom: 1px solid rgba(148, 163, 255, 0.16); padding: 4px 8px;
}}
QToolButton {{ background: transparent; border: none; padding: 4px; border-radius: 6px; }}
QToolButton:hover {{ background-color: rgba(148, 163, 255, 0.14); }}
"""


def apply_theme(app: QApplication, family=None):
    """Apply Fusion style + dark palette + global stylesheet + UI font."""
    fam = family or load_fonts()
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())
    font = QFont(fam)
    font.setPointSize(10)
    app.setFont(font)
    app.setStyleSheet(_stylesheet(fam))
    return fam
