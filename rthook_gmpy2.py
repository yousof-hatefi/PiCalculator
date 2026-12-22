# PyInstaller runtime hook: make importlib.metadata.version("gmpy2") work even if
# the frozen build is missing distribution metadata. Never hardcodes a version:
# the real metadata is preferred, then gmpy2.__version__, then a neutral fallback.
import importlib.metadata as _md

_orig_version = _md.version


def _version(name, *args, **kwargs):
    try:
        return _orig_version(name, *args, **kwargs)
    except _md.PackageNotFoundError:
        if name != "gmpy2":
            raise
        try:
            import gmpy2 as _gmpy2
            return getattr(_gmpy2, "__version__", "0.0.0") or "0.0.0"
        except Exception:
            return "0.0.0"


_md.version = _version
