"""Thin backward-compatibility shim aliasing `steering.nodes` (`Option B` Zero Manifest Change)."""

from __future__ import annotations

import sys

try:
    from ._steering_shim import ensure_steering_pkg as _ensure_steering_pkg
except ImportError:
    from _steering_shim import ensure_steering_pkg as _ensure_steering_pkg

_ensure_steering_pkg()

from steering import legacy_nodes as _legacy_nodes  # noqa: E402, F401
from steering import nodes as _nodes  # noqa: E402

sys.modules[__name__] = _nodes
