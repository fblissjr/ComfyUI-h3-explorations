#!/usr/bin/env python3
"""Run every `test_*` function of `bench/test_lse_surgery.py` as a check, one case each.

`bench/run_checks.py` runs `check_*.py` and nothing else, so the CPU tests of
`steering/lse_surgery.py` ran only when somebody ran that file by hand. They are
found here by name, in the order the file defines them, so a test added there is
run here without being listed twice.

They cover the key-subset LSE merge against explicit additive-bias attention, the
clause-volume and `ARTIC_9` contracts of `MiniMaxH3ClauseVolume` and
`MiniMaxH3ArticulationRouter`, and the head-geometry refusals of
`steering/hooks.py` (`require_head_geometry`, `heads_for_call`) as the
articulation router uses them. What each test defends is in its own docstring.

No card, no model file, no server.

    <comfy venv python> bench/check_lse_surgery.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import case, finish  # noqa: E402

import test_lse_surgery  # noqa: E402  (puts ComfyUI on the path and selects the CPU itself)


def main() -> int:
    tests = [
        (name, fn)
        for name, fn in vars(test_lse_surgery).items()
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        case(name, fn)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
