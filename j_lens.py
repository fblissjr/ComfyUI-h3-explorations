"""Thin backward-compatibility shim aliasing `steering.xray` (J-Lens X-Ray & WordVector synthesizer)."""

from __future__ import annotations

import sys

try:
    from ._steering_shim import ensure_steering_pkg as _ensure_steering_pkg
except ImportError:
    from _steering_shim import ensure_steering_pkg as _ensure_steering_pkg

_ensure_steering_pkg()

from steering import xray as _xray  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_xray._main())

sys.modules[__name__] = _xray
