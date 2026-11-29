"""SQLite-backed content-addressed DAG pipeline for 3-pass cross-modal AV relay."""
from __future__ import annotations

RECIPE_VERSION = 1

from .db import DEFAULT_DB, Refused, connect  # noqa: E402, F401
