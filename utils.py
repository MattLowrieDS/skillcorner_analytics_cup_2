"""Shared helpers for the fatigue-model pipeline."""
from __future__ import annotations

import os
import platform
import sys
import warnings

_CONFIGURED = False


def configure_pytensor_compiler() -> None:
    """Point PyTensor at macOS's native Apple Clang on Intel Macs.

    On Intel Macs with newer macOS versions, Conda's bundled clang/linker flags
    often conflict with Apple's system linker (garbled linker errors such as
    "library imit=] is not found" during lazylinker compilation). Forcing
    ``cxx=/usr/bin/clang++`` avoids this.

    PyTensor reads ``PYTENSOR_FLAGS`` once, at import time, so this MUST be
    called before ``pymc`` or ``pytensor`` is imported. Safe to call more than
    once (``setdefault`` never overrides a user-supplied value). No-op on other
    platforms.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return  # already applied by an earlier import; nothing to warn about
    _CONFIGURED = True
    if sys.platform != "darwin" or platform.machine() != "x86_64":
        return
    if "pytensor" in sys.modules:
        warnings.warn(
            "configure_pytensor_compiler() called after pytensor was imported; "
            "PYTENSOR_FLAGS will not take effect for this process.",
            RuntimeWarning,
            stacklevel=2,
        )
    os.environ.setdefault("PYTENSOR_FLAGS", "cxx=/usr/bin/clang++")
