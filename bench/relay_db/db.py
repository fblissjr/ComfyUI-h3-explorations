"""SQLite connection, schema migrations, named roots, and content-addressed file helpers.

The database lives on local storage (`data/relay.sqlite`, never in git, never on a network share).
Every tracked file is stored as `(root, relpath)` plus its `sha256` in `artifact`; roots resolve at
runtime from `h3.env` / environment variables so no absolute host path is ever committed or stored.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MIGRATIONS = HERE / "migrations"
DEFAULT_DB = REPO / "data" / "relay.sqlite"


class Refused(Exception):
    """The relay database or planner refused an invalid or unsafe operation."""


def _parse_h3_env() -> dict[str, str]:
    env_path = REPO / "h3.env"
    if not env_path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[len("export "):].strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            out[k] = v
    return out


def _env_path(var_name: str) -> Path | None:
    val = os.environ.get(var_name)
    if not val:
        val = _parse_h3_env().get(var_name)
    return Path(val).expanduser() if val else None


ROOTS: dict[str, tuple[str, Any]] = {
    "data": ("local repo data/ folder (gitignored)", lambda: REPO / "data"),
    "share_output": ("ComfyUI output directory (H3_OUTPUT_DIR)", lambda: _env_path("H3_OUTPUT_DIR")),
    "share_input": ("ComfyUI input directory (H3_INPUT_DIR)", lambda: _env_path("H3_INPUT_DIR")),
}


def root_path(name: str) -> Path:
    if name not in ROOTS:
        raise Refused(f"unknown root {name!r}; expected one of {sorted(ROOTS)}")
    found = ROOTS[name][1]()
    if found is None:
        raise Refused(f"root {name!r} is not configured: {ROOTS[name][0]}")
    return found


def migrations() -> list[tuple[int, Path]]:
    found = sorted((int(p.name.split("_")[0]), p) for p in MIGRATIONS.glob("[0-9]*.sql"))
    if [n for n, _ in found] != list(range(1, len(found) + 1)):
        raise Refused(f"migrations are not numbered 1..N with none missing: {[p.name for _, p in found]}")
    return found


def connect(path: Path | str = DEFAULT_DB, create: bool = False) -> sqlite3.Connection:
    """Open the relay SQLite DB with WAL, foreign keys, and up-to-date schema migrations."""
    path = Path(path)
    if not create and not path.is_file():
        raise Refused(f"no relay database at {path}; run `h3_relay.py init` first")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("PRAGMA busy_timeout = 10000")
    have = con.execute("PRAGMA user_version").fetchone()[0]
    all_migs = migrations()
    if have > len(all_migs):
        con.close()
        raise Refused(f"{path} is at schema {have}, newer than this code's {len(all_migs)}")
    todo = [(n, p) for n, p in all_migs if n > have]
    con.execute("PRAGMA foreign_keys = OFF")
    for n, p in todo:
        con.executescript("BEGIN;\n" + p.read_text(encoding="utf-8") + f"\nPRAGMA user_version = {n};\nCOMMIT;")
    con.execute("PRAGMA foreign_keys = ON")
    if not con.execute("PRAGMA foreign_keys").fetchone()[0]:
        con.close()
        raise Refused("this SQLite build does not enforce foreign keys")
    if todo:
        broken = con.execute("PRAGMA foreign_key_check").fetchall()
        if broken:
            con.close()
            raise Refused(f"after migrating {path} to schema {todo[-1][0]}, {len(broken)} foreign-key error(s) found")
        for name, (what, _) in ROOTS.items():
            con.execute("INSERT OR IGNORE INTO root (name, what) VALUES (?, ?)", (name, what))
        con.commit()
    return con


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_head_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _clean_relpath(relpath: str) -> str:
    norm = str(Path(relpath)).replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm.startswith("/") or norm == ".." or norm.startswith("../") or "/../" in norm:
        raise Refused(f"invalid relative path {relpath!r}")
    return norm


def ensure_artifact(con: sqlite3.Connection, sha256: str, nbytes: int) -> int:
    row = con.execute("SELECT id FROM artifact WHERE sha256 = ?", (sha256,)).fetchone()
    if row is not None:
        return int(row["id"])
    cur = con.execute("INSERT INTO artifact (sha256, bytes) VALUES (?, ?)", (sha256, int(nbytes)))
    return int(cur.lastrowid)


def register_file(
    con: sqlite3.Connection,
    root_name: str,
    relpath: str,
    abs_path: Path | None = None,
) -> tuple[int, int, str]:
    """Hash a file under `root_name/relpath` and record its `(location_id, artifact_id, sha256)`."""
    rel = _clean_relpath(relpath)
    base = root_path(root_name).resolve()
    p = (Path(abs_path) if abs_path is not None else base / rel).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        raise Refused(f"file {p} is outside root {root_name!r} ({base})") from None
    if not p.is_file():
        raise Refused(f"file not found for {root_name}:{rel} ({p})")
    sha, nbytes = hash_file(p)
    st = p.stat()
    now = utc_now()
    art_id = ensure_artifact(con, sha, nbytes)
    existing = con.execute(
        "SELECT id, artifact_id FROM location WHERE root = ? AND relpath = ?",
        (root_name, rel),
    ).fetchone()
    if existing is None:
        cur = con.execute(
            "INSERT INTO location (root, relpath, artifact_id, size, mtime, verified_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (root_name, rel, art_id, int(nbytes), float(st.st_mtime), now),
        )
        return int(cur.lastrowid), art_id, sha
    loc_id = int(existing["id"])
    # Let the SQLite `location_is_written_once` trigger fire if bytes changed at an existing location.
    con.execute(
        "UPDATE location SET artifact_id = ?, size = ?, mtime = ?, verified_at = ?, missing_at = NULL "
        "WHERE id = ?",
        (art_id, int(nbytes), float(st.st_mtime), now, loc_id),
    )
    return loc_id, art_id, sha


def normalize_to_root(path: Path | str, preferred_roots: tuple[str, ...] = ("share_output", "share_input", "data")) -> tuple[str, str]:
    """Map an existing filesystem path to `(root_name, relpath)` under one of the configured roots."""
    p = Path(path).expanduser().resolve()
    for rname in preferred_roots:
        try:
            base = root_path(rname).resolve()
        except Refused:
            continue
        try:
            rel = str(p.relative_to(base)).replace("\\", "/")
            return rname, _clean_relpath(rel)
        except ValueError:
            continue
    raise Refused(f"path {p} is not inside any configured root ({', '.join(preferred_roots)})")


def resolve_location(con: sqlite3.Connection, location_id: int) -> Path:
    row = con.execute("SELECT root, relpath FROM location WHERE id = ?", (int(location_id),)).fetchone()
    if row is None:
        raise Refused(f"location_id={location_id} not found")
    return root_path(row["root"]) / row["relpath"]


def comfy_ref(con: sqlite3.Connection, location_id: int) -> str:
    """Return a ComfyUI annotated filepath for `LoadAudio`, `LoadLatent`, or `LoadImage`."""
    row = con.execute("SELECT root, relpath FROM location WHERE id = ?", (int(location_id),)).fetchone()
    if row is None:
        raise Refused(f"location_id={location_id} not found")
    root = str(row["root"])
    rel = str(row["relpath"])
    if root == "share_output":
        return f"{rel} [output]"
    if root == "share_input":
        return rel
    raise Refused(f"location {location_id} in root {root!r} cannot be loaded directly by ComfyUI")


def verify_locations(
    con: sqlite3.Connection,
    *,
    location_ids: list[int] | None = None,
    check_hash: bool = False,
) -> dict[str, Any]:
    """Verify that tracked locations exist on disk with matching size (and optionally SHA-256)."""
    if location_ids is not None:
        if not location_ids:
            return {"checked": 0, "ok": 0, "missing": [], "mismatch": []}
        placeholders = ",".join("?" for _ in location_ids)
        rows = con.execute(
            f"SELECT l.id, l.root, l.relpath, l.size, a.sha256 "
            f"FROM location l LEFT JOIN artifact a ON a.id = l.artifact_id "
            f"WHERE l.id IN ({placeholders}) ORDER BY l.id",
            list(location_ids),
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT l.id, l.root, l.relpath, l.size, a.sha256 "
            "FROM location l LEFT JOIN artifact a ON a.id = l.artifact_id "
            "ORDER BY l.id"
        ).fetchall()
    now = utc_now()
    ok = 0
    missing: list[str] = []
    mismatch: list[str] = []
    for r in rows:
        p = root_path(r["root"]) / r["relpath"]
        label = f"{r['root']}:{r['relpath']}"
        if not p.is_file():
            missing.append(label)
            con.execute("UPDATE location SET missing_at = ? WHERE id = ?", (now, r["id"]))
            continue
        sz = p.stat().st_size
        if r["size"] is not None and int(r["size"]) != int(sz):
            mismatch.append(f"{label} (size {sz} != {r['size']})")
            continue
        if check_hash and r["sha256"]:
            got_sha, _ = hash_file(p)
            if got_sha != r["sha256"]:
                mismatch.append(f"{label} (sha256 mismatch)")
                continue
        con.execute("UPDATE location SET verified_at = ?, missing_at = NULL WHERE id = ?", (now, r["id"]))
        ok += 1
    con.commit()
    return {"checked": len(rows), "ok": ok, "missing": missing, "mismatch": mismatch}


def tables(con: sqlite3.Connection) -> list[str]:
    return [
        r[0]
        for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]


def dump(con: sqlite3.Connection, leave_out: tuple[str, ...] = ()) -> str:
    """Deterministic text dump of all tables for tests and diffs."""
    out: list[str] = []
    for t in tables(con):
        if t in leave_out:
            continue
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
        out.append(f"## {t} ({', '.join(cols)})")
        order_by = ", ".join(str(i + 1) for i in range(len(cols)))
        for row in con.execute(f"SELECT * FROM {t} ORDER BY {order_by}"):
            out.append("\t".join("" if v is None else repr(v) for v in row))
    return "\n".join(out) + "\n"
