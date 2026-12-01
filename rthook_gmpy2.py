# runtime hook برای PyInstaller: gmpy2 نسخه‌اش را از متادیتای نصب می‌خواند که در exe موجود نیست.
import importlib.metadata as _md

_orig_version = _md.version


def _version(name, *args, **kwargs):
    if name == "gmpy2":
        return "2.3.2"
    return _orig_version(name, *args, **kwargs)


_md.version = _version
