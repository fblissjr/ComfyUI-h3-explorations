"""Thin backward-compatibility shim aliasing `steering.hooks` (`auto_1x_kv` & `block_band` hooks)."""

from __future__ import annotations

import sys

try:
    from ._steering_shim import ensure_steering_pkg as _ensure_steering_pkg
except ImportError:
    from _steering_shim import ensure_steering_pkg as _ensure_steering_pkg

_ensure_steering_pkg()

from steering import hooks as _hooks  # noqa: E402

sys.modules[__name__] = _hooks
