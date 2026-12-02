"""GUI logic smoke test WITHOUT a display: tkinter is replaced by light stubs, so this
checks event handling / state machine / ETA countdown code paths, not the real widgets
(real rendering must be verified manually on Windows)."""
import sys
import types
from unittest import mock


class Var:
    def __init__(self, value=None, **kw):
        self.v = value

    def get(self):
        return self.v

    def set(self, v):
        self.v = v


class Widget:
    """Accepts any constructor args; any method call (pack, grid, config, ...) is a no-op."""

    def __init__(self, *a, **kw):
        self.items = {}

    def __getattr__(self, name):
        return lambda *a, **kw: None

    def __setitem__(self, k, v):
        self.items[k] = v


def make_stubs():
    tk = types.ModuleType("tkinter")
    tk.StringVar = tk.IntVar = tk.BooleanVar = Var
    tk.TclError = Exception
    tk.Tk = Widget
    tk.Text = Widget
    ttk = types.ModuleType("tkinter.ttk")
    for n in ("LabelFrame", "Label", "Entry", "Button", "Frame", "Progressbar", "Checkbutton",
              "Spinbox"):
        setattr(ttk, n, Widget)
    fd, mb = mock.MagicMock(), mock.MagicMock()
    tk.ttk, tk.filedialog, tk.messagebox = ttk, fd, mb
    return {"tkinter": tk, "tkinter.ttk": ttk, "tkinter.filedialog": fd,
            "tkinter.messagebox": mb}


def test_event_handling_and_eta_countdown():
    with mock.patch.dict(sys.modules, make_stubs()):
        sys.modules.pop("pi_app", None)
        import pi_app
        root = Widget()
        app = pi_app.App(root)
        app.target = 1_000_000
        app.state = "running"
        app._handle(("progress", 500_000, 3.0, "running"))
        app._handle(("eta", 10.0, 0.25, "compute"))
        app._refresh_stats()
        assert app.stat_vars["eta"].get().startswith("≈ ")
        assert app.bar.items.get('value') == 25.0
        app._handle(("progress", 500_000, 3.0, "paused"))
        assert app.state == "paused"
        app._handle(("warning", "x"))
        app._handle(("phase", "finalizing", 4.0))
        app._handle(("saved", "p.txt", 123))
        app._handle(("stopped", 10))
        assert app.state == "idle"
        app._handle(("error", "boom"))
        assert app.state == "idle"
        sys.modules.pop("pi_app", None)
