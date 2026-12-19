"""3-way SHA-256 preset sync engine between `docs/system_prompts/` and `heylook` `/v1/presets`.

Tracks `{origin -> prefix:spec -> (preset_id, remote_name, seeded_sha256)}` in a local JSON
state file (`data/heylook_preset_sync_state.json`, gitignored) so:
- Untouched remote presets automatically update when tracked `.md` prompts advance.
- User edits made in `heylook`'s UI (and empty-prompt override boxes) are preserved
  unless `--pull` or `--overwrite` is requested.
- Renamed presets remain matched by their tracked `preset_id`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import difflib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import tomllib
from typing import Any
from urllib.parse import quote, urlsplit
import uuid

import httpx

try:
    from . import heylook_client as _hc
    from .heylook_client import VALID_PRESET_PARAM_KEYS, validate_preset_params
except ImportError:
    import heylook_client as _hc
    from heylook_client import VALID_PRESET_PARAM_KEYS, validate_preset_params

logger = logging.getLogger(__name__)

REPO: Path = Path(__file__).resolve().parent
PRESETS_MANIFEST: Path = REPO / "docs" / "system_prompts" / "presets.toml"
DEFAULT_STATE_PATH: Path = REPO / "data" / "heylook_preset_sync_state.json"
DEFAULT_PRESET_PARAMS: dict[str, Any] = {}

_FENCED_TEXT_RE = re.compile(r"```text\s*\n(.*?)```", re.DOTALL)
_THINKING_LINE_RE = re.compile(r"(?im)^\s*If you have a private thinking block,")
_PLAN_SILENTLY_RE = re.compile(r"(?im)^\s*Plan silently in your reasoning pass")
_INSERT_AT_CHOICES: tuple[str, ...] = ("top", "bottom", "after-first")
_INSERT_AT_PARA_RE = re.compile(r"^(?:paragraph:)?([1-9]\d*)$")

_ROUTES_REGISTERED = False


@dataclass(frozen=True)
class PresetSpec:
    name: str
    group: str
    rel_path: str
    description: str
    fenced_block_index: int | None = None
    params: dict[str, Any] | None = None
    system_media: list[dict[str, Any]] | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class PresetSeedRecord:
    spec_name: str
    prefix: str
    target_name: str
    preset_id: str | None
    remote_name: str
    seeded_sha256: str
    updated_utc: str = ""


@dataclass
class SyncAction:
    spec: PresetSpec
    target_name: str
    action: str  # "create" | "update" | "pull" | "unchanged" | "keep_remote" | "conflict" | "skip_existing" | "skip_pull_fenced"
    remote_id: str | None
    old_system_prompt: str
    new_system_prompt: str
    old_params: dict[str, Any]
    new_params: dict[str, Any]
    diff_text: str = ""
    old_system_media: list[dict[str, Any]] = field(default_factory=list)
    new_system_media: list[dict[str, Any]] = field(default_factory=list)
    status: str = ""  # "missing" | "in_sync" | "local_ahead" | "remote_ahead" | "conflict" | "remote_empty"
    remote_name: str = ""
    local_sha256: str = ""
    remote_sha256: str = ""
    seeded_sha256: str = ""
    renamed: bool = False
    warning: str = ""


def server_origin_key(base_url: str) -> str:
    """Normalize a heylook base URL into a canonical `scheme://host:port` state key."""
    raw = (base_url or "").strip().rstrip("/")
    if not raw:
        return "default"
    parsed = urlsplit(raw)
    if parsed.scheme and parsed.hostname:
        scheme = parsed.scheme.lower()
        host = parsed.hostname.lower()
        port = parsed.port or (443 if scheme == "https" else 80)
        return f"{scheme}://{host}:{port}"
    return raw.lower()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PresetSyncStateStore:
    """JSON-backed 3-way sync baseline store keyed by `(server_origin, prefix, spec.name)`."""

    def __init__(self, path: Path | str | None = DEFAULT_STATE_PATH) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self._data: dict[str, Any] | None = None
        self._dirty: bool = False

    @staticmethod
    def _entry_key(spec_name: str, prefix: str = "") -> str:
        return f"{(prefix or '').strip().lower()}:{(spec_name or '').strip().lower()}"

    def _ensure_loaded(self) -> dict[str, Any]:
        if self._data is not None:
            return self._data
        empty: dict[str, Any] = {"version": 1, "servers": {}}
        if self.path is None or not self.path.is_file():
            self._data = empty
            return self._data
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read preset sync state %s (%s); starting fresh.", self.path, exc)
            self._data = empty
            return self._data
        if not isinstance(raw, dict) or not isinstance(raw.get("servers"), dict):
            self._data = empty
            return self._data
        self._data = {"version": int(raw.get("version") or 1), "servers": dict(raw["servers"])}
        return self._data

    def get(
        self,
        base_url: str,
        spec_name: str,
        *,
        prefix: str = "",
    ) -> PresetSeedRecord | None:
        data = self._ensure_loaded()
        origin = server_origin_key(base_url)
        bucket = data["servers"].get(origin)
        if not isinstance(bucket, dict):
            return None
        row = bucket.get(self._entry_key(spec_name, prefix))
        if not isinstance(row, dict):
            return None
        pid_raw = str(row.get("preset_id") or "").strip()
        return PresetSeedRecord(
            spec_name=str(row.get("spec_name") or spec_name),
            prefix=str(row.get("prefix") or prefix),
            target_name=str(row.get("target_name") or ""),
            preset_id=pid_raw or None,
            remote_name=str(row.get("remote_name") or ""),
            seeded_sha256=str(row.get("seeded_sha256") or ""),
            updated_utc=str(row.get("updated_utc") or ""),
        )

    def get_preset_id(
        self,
        base_url: str,
        spec_name: str,
        *,
        prefix: str | None = "",
    ) -> str | None:
        eff_pfx = (prefix or "").strip().lower()
        if prefix is not None:
            rec = self.get(base_url, spec_name, prefix=prefix)
            if rec is not None and rec.preset_id:
                return rec.preset_id
        wanted_low = (spec_name or "").strip().lower()
        if not wanted_low:
            return None
        data = self._ensure_loaded()
        bucket = data["servers"].get(server_origin_key(base_url))
        if not isinstance(bucket, dict):
            return None
        fallback_pid: str | None = None
        spec_match_pid: str | None = None
        for row in bucket.values():
            if not isinstance(row, dict):
                continue
            pid = str(row.get("preset_id") or "").strip()
            if not pid:
                continue
            tname = str(row.get("target_name") or "").strip().lower()
            rname = str(row.get("remote_name") or "").strip().lower()
            sname = str(row.get("spec_name") or "").strip().lower()
            row_pfx = str(row.get("prefix") or "").strip().lower()
            if wanted_low in (tname, rname):
                if prefix is not None and row_pfx == eff_pfx:
                    return pid
                if fallback_pid is None:
                    fallback_pid = pid
            elif prefix is None and sname == wanted_low and spec_match_pid is None:
                spec_match_pid = pid
        return fallback_pid or spec_match_pid

    def upsert(self, base_url: str, record: PresetSeedRecord) -> None:
        data = self._ensure_loaded()
        origin = server_origin_key(base_url)
        servers = data.setdefault("servers", {})
        bucket = servers.get(origin)
        if not isinstance(bucket, dict):
            bucket = {}
            servers[origin] = bucket
        ekey = self._entry_key(record.spec_name, record.prefix)
        new_row = {
            "spec_name": record.spec_name,
            "prefix": record.prefix,
            "target_name": record.target_name,
            "preset_id": record.preset_id,
            "remote_name": record.remote_name,
            "seeded_sha256": record.seeded_sha256,
            "updated_utc": record.updated_utc or _utc_now_iso(),
        }
        prev = bucket.get(ekey)
        comparable_keys = ("spec_name", "prefix", "target_name", "preset_id", "remote_name", "seeded_sha256")
        if isinstance(prev, dict) and all(prev.get(k) == new_row[k] for k in comparable_keys):
            return
        bucket[ekey] = new_row
        self._dirty = True

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        data = self._ensure_loaded()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=".heylook_preset_state_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                fh.write(payload)
            os.chmod(tmp_path, 0o664)
            os.replace(tmp_path, self.path)
            self._dirty = False
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


def sanitize_preset_params(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Filter `params` strictly to non-null keys accepted by `/v1/presets`, validating ranges."""
    if not isinstance(raw, dict):
        return {}
    return validate_preset_params(raw, strict=True, allow_unknown=True, label="preset")


def load_preset_catalog(
    manifest_path: Path = PRESETS_MANIFEST,
    *,
    repo: Path = REPO,
) -> tuple[PresetSpec, ...]:
    """Load `PresetSpec` entries from a TOML manifest (`[[presets]]`) with manifest-relative paths."""
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        raise FileNotFoundError(f"preset manifest not found: {mpath}")
    data = tomllib.loads(mpath.read_text(encoding="utf-8"))
    raw_entries = data.get("presets")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError(f"preset manifest {mpath} must define a non-empty [[presets]] array")

    repo_root = Path(repo).resolve()
    specs: list[PresetSpec] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{mpath}: presets[{idx}] must be a table")
        name = str(entry.get("name") or "").strip()
        group = str(entry.get("group") or "").strip()
        raw_path_s = str(entry.get("path") or "").strip()
        description = str(entry.get("description") or "").strip()
        if not (name and group and raw_path_s and description):
            raise ValueError(
                f"{mpath}: presets[{idx}] requires non-empty name, group, path, and description"
            )
        low_name = name.lower()
        if low_name in seen_names:
            raise ValueError(f"{mpath}: duplicate preset name {name!r}")
        seen_names.add(low_name)

        fbi = entry.get("fenced_block_index")
        if fbi is not None and (isinstance(fbi, bool) or not isinstance(fbi, int) or fbi < 0):
            raise ValueError(
                f"{mpath}: presets[{idx}] ({name!r}) fenced_block_index must be a non-negative int, got {fbi!r}"
            )

        raw_path = Path(raw_path_s)
        if raw_path.is_absolute():
            resolved = raw_path
        else:
            cand = (mpath.parent / raw_path).resolve()
            if cand.is_file() or not (repo_root / raw_path).is_file():
                resolved = cand
            else:
                resolved = (repo_root / raw_path).resolve()
        try:
            rel_path = resolved.relative_to(repo_root).as_posix()
        except ValueError:
            rel_path = resolved.as_posix()

        raw_params = entry.get("params")
        spec_params: dict[str, Any] | None = None
        if raw_params is not None:
            if not isinstance(raw_params, dict):
                raise ValueError(f"{mpath}: presets[{idx}] ({name!r}) params must be a table")
            spec_params = validate_preset_params(
                raw_params, strict=True, label=f"{mpath}: presets[{idx}] ({name!r})"
            )

        raw_sys_media = entry.get("system_media")
        spec_sys_media: list[dict[str, Any]] | None = None
        if raw_sys_media is not None:
            if not isinstance(raw_sys_media, list) or not all(isinstance(x, dict) for x in raw_sys_media):
                raise ValueError(
                    f"{mpath}: presets[{idx}] ({name!r}) system_media must be a list of content block tables"
                )
            spec_sys_media = [dict(x) for x in raw_sys_media]

        raw_tags = entry.get("tags")
        spec_tags = (
            tuple(_hc.normalize_preset_tags(raw_tags, strict=True, label=f"{mpath}: presets[{idx}] ({name!r})"))
            if raw_tags is not None
            else ()
        )

        specs.append(
            PresetSpec(
                name=name,
                group=group,
                rel_path=rel_path,
                description=description,
                fenced_block_index=fbi,
                params=spec_params,
                system_media=spec_sys_media,
                tags=spec_tags,
            )
        )
    return tuple(specs)


PRESET_CATALOG: tuple[PresetSpec, ...] = load_preset_catalog(PRESETS_MANIFEST, repo=REPO)


def read_insert_md(path: str | Path) -> str:
    """Read and normalize a Markdown/text snippet passed via `--insert-md`."""
    fp = Path(path).expanduser()
    if not fp.is_file():
        raise FileNotFoundError(f"--insert-md file not found: {path}")
    text = fp.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError(f"--insert-md file is empty: {path}")
    return text


def parse_insert_at(value: str | int) -> tuple[str, int | None]:
    """Parse `--insert-at` placement: `top`, `bottom`, `after-first`, or 1-based paragraph `N` / `paragraph:N`."""
    if isinstance(value, bool):
        raise ValueError(
            f"invalid insert_at {value!r}; expected one of {_INSERT_AT_CHOICES} or a 1-based paragraph number >= 1"
        )
    if isinstance(value, int):
        if value < 1:
            raise ValueError(
                f"invalid insert_at {value!r}; paragraph number must be a 1-based integer >= 1"
            )
        return ("paragraph", value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _INSERT_AT_CHOICES:
            return (norm, None)
        m = _INSERT_AT_PARA_RE.match(norm)
        if m:
            return ("paragraph", int(m.group(1)))
    raise ValueError(
        f"invalid insert_at {value!r}; expected one of {_INSERT_AT_CHOICES} "
        "or a 1-based paragraph number >= 1 (e.g. '3' or 'paragraph:3')"
    )


def inject_prompt_block(
    system_prompt: str,
    insert_text: str,
    *,
    insert_marker: str | None = None,
    insert_after: str | None = None,
    insert_before: str | None = None,
    insert_at: str | int | None = None,
    insert_strict: bool = False,
) -> str:
    """Insert `insert_text` into `system_prompt` using marker/regex/position or default thinking-block anchor."""
    modes = [
        name
        for name, val in (
            ("insert_marker", insert_marker),
            ("insert_after", insert_after),
            ("insert_before", insert_before),
            ("insert_at", insert_at),
        )
        if val is not None
    ]
    if len(modes) > 1:
        raise ValueError(f"specify at most one insert placement mode; got {modes}")
    parsed_at: tuple[str, int | None] | None = parse_insert_at(insert_at) if insert_at is not None else None

    base = system_prompt.replace("\r\n", "\n").replace("\r", "\n").strip()
    block = insert_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not block:
        return base
    if not base:
        return block

    paragraphs = re.split(r"\n{2,}", base)

    if insert_marker is not None:
        if insert_marker in base:
            return base.replace(insert_marker, block)
        if insert_strict:
            raise ValueError(f"--insert-marker {insert_marker!r} not found in prompt")
        paragraphs.insert(1, block)
        return "\n\n".join(paragraphs)

    if insert_after is not None:
        pat = re.compile(insert_after, re.MULTILINE)
        idx = next((i for i, p in enumerate(paragraphs) if pat.search(p)), None)
        if idx is None:
            if insert_strict:
                raise ValueError(f"--insert-after pattern {insert_after!r} did not match prompt")
            paragraphs.insert(1, block)
        else:
            paragraphs.insert(idx + 1, block)
        return "\n\n".join(paragraphs)

    if insert_before is not None:
        pat = re.compile(insert_before, re.MULTILINE)
        idx = next((i for i, p in enumerate(paragraphs) if pat.search(p)), None)
        if idx is None:
            if insert_strict:
                raise ValueError(f"--insert-before pattern {insert_before!r} did not match prompt")
            paragraphs.insert(1, block)
        else:
            paragraphs.insert(idx, block)
        return "\n\n".join(paragraphs)

    if parsed_at is not None:
        at_mode, para_num = parsed_at
        if at_mode == "top":
            paragraphs.insert(0, block)
        elif at_mode == "bottom":
            paragraphs.append(block)
        elif at_mode == "paragraph":
            assert para_num is not None
            idx = para_num - 1
            if idx > len(paragraphs):
                if insert_strict:
                    raise ValueError(
                        f"--insert-at {insert_at!r} exceeds prompt paragraph count ({len(paragraphs)})"
                    )
                paragraphs.append(block)
            else:
                paragraphs.insert(idx, block)
        else:
            paragraphs.insert(1, block)
        return "\n\n".join(paragraphs)

    target_idx = next((i for i, p in enumerate(paragraphs) if _THINKING_LINE_RE.search(p)), None)
    if target_idx is None:
        target_idx = next((i for i, p in enumerate(paragraphs) if _PLAN_SILENTLY_RE.search(p)), None)
    if target_idx is None:
        if insert_strict:
            raise ValueError("default thinking-block anchor did not match prompt (--insert-strict)")
        target_idx = 0

    paragraphs.insert(target_idx + 1, block)
    return "\n\n".join(paragraphs)


def _resolve_spec_path(spec: PresetSpec, *, repo: Path = REPO) -> Path:
    fp = Path(spec.rel_path)
    if not fp.is_absolute():
        fp = Path(repo) / fp
    return fp


def read_preset_prompt(spec: PresetSpec, *, repo: Path = REPO) -> str:
    """Read raw prompt text from `spec.rel_path`, extracting a ```text block when indexed."""
    fp = _resolve_spec_path(spec, repo=repo)
    if not fp.is_file():
        raise FileNotFoundError(f"canonical system prompt missing for {spec.name}: {fp}")
    raw = fp.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    if spec.fenced_block_index is not None:
        blocks = [m.group(1).strip() for m in _FENCED_TEXT_RE.finditer(raw)]
        if spec.fenced_block_index >= len(blocks):
            raise ValueError(
                f"{spec.rel_path} has {len(blocks)} ```text fenced block(s); expected index {spec.fenced_block_index}"
            )
        text = blocks[spec.fenced_block_index]
    else:
        text = raw.strip()
    if not text:
        raise ValueError(f"system prompt for {spec.name} is empty: {fp}")
    return text


read_spec_text = read_preset_prompt


def write_preset_prompt(spec: PresetSpec, text: str, *, repo: Path = REPO) -> Path:
    """Write a pulled remote prompt back to a non-fenced local prompt file atomically."""
    if spec.fenced_block_index is not None:
        raise ValueError(
            f"cannot write pulled prompt for {spec.name!r}: fenced_block_index={spec.fenced_block_index} is read-only"
        )
    norm = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not norm:
        raise ValueError(f"cannot write empty system prompt for {spec.name!r}")
    fp = _resolve_spec_path(spec, repo=repo)
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(fp.parent),
            prefix=f".{fp.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(norm + "\n")
        os.chmod(tmp_path, 0o664)
        os.replace(tmp_path, fp)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return fp


def format_target_name(slug: str, prefix: str = "") -> str:
    """Format a catalog slug with an optional remote preset prefix (e.g. `h3app_`)."""
    return _hc.format_preset_target_name(slug, prefix)


def filter_catalog(
    only: list[str] | set[str] | None = None,
    *,
    repo: Path = REPO,
    catalog: tuple[PresetSpec, ...] | list[PresetSpec] | None = None,
) -> list[PresetSpec]:
    """Filter `PRESET_CATALOG` (or an explicit catalog) by preset name or group."""
    source = list(PRESET_CATALOG if catalog is None else catalog)
    if not only:
        specs = source
    else:
        tokens = {
            t.strip().lower()
            for item in (only if isinstance(only, (list, tuple, set)) else [only])
            for t in str(item).split(",")
            if t.strip()
        }
        known = {s.name.lower() for s in source} | {s.group.lower() for s in source}
        unknown = sorted(tokens - known)
        if unknown:
            raise ValueError(
                f"unknown --only selector(s) {unknown}; valid names/groups: {sorted(known)}"
            )
        specs = [
            s for s in source
            if s.name.lower() in tokens or s.group.lower() in tokens
        ]
    for s in specs:
        fp = _resolve_spec_path(s, repo=repo)
        if not fp.is_file():
            raise FileNotFoundError(f"canonical system prompt missing: {s.rel_path}")
        if s.fenced_block_index is not None:
            read_preset_prompt(s, repo=repo)
    return specs


def _find_remote_preset(remote_presets: list[dict[str, Any]], target_name: str) -> dict[str, Any] | None:
    """Match remote preset strictly by exact name (or case-insensitive exact name)."""
    for p in remote_presets:
        if p.get("name") == target_name:
            return p
    low = target_name.lower()
    for p in remote_presets:
        pname = str(p.get("name") or "").lower()
        if pname == low:
            return p
    return None


def _normalize_prompt(text: str | None) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _format_params_diff(
    old_params: dict[str, Any],
    new_params: dict[str, Any],
    *,
    target_name: str,
    rel_path: str,
) -> str:
    lines = list(
        difflib.unified_diff(
            json.dumps(old_params, indent=2, sort_keys=True).splitlines(),
            json.dumps(new_params, indent=2, sort_keys=True).splitlines(),
            fromfile=f"remote/{target_name} (params)",
            tofile=f"repo/{rel_path} (params)",
            lineterm="",
        )
    )
    if not lines:
        return ""
    return "Params:\n" + "\n".join(lines)


def _build_diff(
    *,
    old_prompt: str,
    new_prompt: str,
    old_params: dict[str, Any],
    new_params: dict[str, Any],
    remote_name: str,
    rel_path: str,
    for_pull: bool,
    include_params: bool,
) -> str:
    parts: list[str] = []
    if old_prompt != new_prompt:
        if for_pull:
            from_lines = new_prompt.splitlines()
            to_lines = old_prompt.splitlines()
            fromfile, tofile = f"repo/{rel_path}", f"remote/{remote_name}"
        else:
            from_lines = old_prompt.splitlines()
            to_lines = new_prompt.splitlines()
            fromfile, tofile = f"remote/{remote_name}", f"repo/{rel_path}"
        lines = list(
            difflib.unified_diff(from_lines, to_lines, fromfile=fromfile, tofile=tofile, lineterm="")
        )
        if lines:
            parts.append("\n".join(lines))
    if include_params:
        pdiff = _format_params_diff(old_params, new_params, target_name=remote_name, rel_path=rel_path)
        if pdiff:
            parts.append(pdiff)
    return "\n".join(parts)


def fetch_remote_presets(
    client: httpx.Client,
    base_url: str,
    *,
    api_key: str | None = None,
    allow_key: bool | None = None,
) -> list[dict[str, Any]]:
    eff_allow = _hc._client_allow_key(base_url, client=client, api_key=api_key, allow_key=allow_key)
    hdrs = _hc._req_headers(
        {"Accept": "application/json", "X-Request-ID": str(uuid.uuid4())},
        client=client,
        api_key=api_key,
        allow_key=eff_allow,
    )
    r = client.get(f"{base_url}/v1/presets", headers=hdrs, timeout=10.0)
    if r.status_code >= 400:
        raise _hc._http_error(r, base_url, "/v1/presets", sent_auth=_hc._did_send_auth(r, hdrs, client))
    payload = r.json()
    return [p for p in (payload.get("presets") or []) if isinstance(p, dict)]


def plan_sync(
    specs: list[PresetSpec] | tuple[PresetSpec, ...],
    remote_presets: list[dict[str, Any]],
    *,
    reset_params: bool = False,
    sync_params: bool = False,
    overwrite: bool = False,
    auto_update: bool = True,
    pull: bool = False,
    base_url: str = "",
    state: PresetSyncStateStore | None = None,
    prefix: str | None = None,
    insert_text: str = "",
    insert_marker: str | None = None,
    insert_after: str | None = None,
    insert_before: str | None = None,
    insert_at: str | int | None = None,
    insert_strict: bool = False,
    repo: Path = REPO,
    only: set[str] | None = None,
) -> list[SyncAction]:
    """Compute idempotent 3-way (or stateless when `state=None`) sync actions without writing."""
    if reset_params and sync_params:
        raise ValueError("reset_params and sync_params are mutually exclusive")
    if pull and overwrite:
        raise ValueError("pull and overwrite are mutually exclusive")
    if pull and insert_text:
        raise ValueError("--pull cannot be combined with --insert-md")
    eff_prefix = str(prefix if prefix is not None else _hc.resolve_heylook_preset_prefix()).strip()

    by_id: dict[str, dict[str, Any]] = {}
    for p in remote_presets:
        pid = str(p.get("id") or "").strip()
        if pid:
            by_id[pid] = p

    actions: list[SyncAction] = []
    for spec in specs:
        if only is not None and spec.name.lower() not in only and spec.group.lower() not in only:
            continue
        target_name = format_target_name(spec.name, eff_prefix)
        canonical = inject_prompt_block(
            read_preset_prompt(spec, repo=repo),
            insert_text,
            insert_marker=insert_marker,
            insert_after=insert_after,
            insert_before=insert_before,
            insert_at=insert_at,
            insert_strict=insert_strict,
        )
        new_sys = _normalize_prompt(canonical)
        local_sha = _hc.system_prompt_sha256(new_sys)

        stored = state.get(base_url, spec.name, prefix=eff_prefix) if state is not None else None
        stored_sha = stored.seeded_sha256 if stored is not None else ""

        remote = by_id.get(stored.preset_id) if (stored is not None and stored.preset_id) else None
        if remote is None:
            remote = _find_remote_preset(remote_presets, target_name)

        declared_params = (
            sanitize_preset_params(spec.params)
            if spec.params is not None
            else sanitize_preset_params(DEFAULT_PRESET_PARAMS)
        )

        if remote is None:
            new_media = [dict(x) for x in spec.system_media] if spec.system_media is not None else []
            actions.append(
                SyncAction(
                    spec=spec,
                    target_name=target_name,
                    action="create",
                    status="missing",
                    remote_id=None,
                    remote_name="",
                    old_system_prompt="",
                    new_system_prompt=new_sys,
                    old_params={},
                    new_params=sanitize_preset_params(DEFAULT_PRESET_PARAMS) if reset_params else declared_params,
                    local_sha256=local_sha,
                    remote_sha256="",
                    seeded_sha256=stored_sha,
                    diff_text=_build_diff(
                        old_prompt="",
                        new_prompt=new_sys,
                        old_params={},
                        new_params=declared_params,
                        remote_name=target_name,
                        rel_path=spec.rel_path,
                        for_pull=False,
                        include_params=bool(declared_params),
                    ),
                    old_system_media=[],
                    new_system_media=new_media,
                )
            )
            continue

        rid = str(remote.get("id") or "").strip() or None
        remote_name = str(remote.get("name") or target_name).strip()
        renamed = bool(remote_name and remote_name != target_name)

        raw_old_sys = remote.get("system_prompt")
        has_remote = isinstance(raw_old_sys, str) and raw_old_sys.strip() != ""
        old_sys_norm = _normalize_prompt(raw_old_sys) if has_remote else ""
        remote_sha = _hc.system_prompt_sha256(old_sys_norm) if has_remote else ""

        old_params_raw = remote.get("params") or {}
        old_params = (
            {k: v for k, v in old_params_raw.items() if v is not None}
            if isinstance(old_params_raw, dict)
            else {}
        )
        old_media_raw = remote.get("system_media") or []
        old_media = [dict(x) for x in old_media_raw if isinstance(x, dict)] if isinstance(old_media_raw, list) else []

        if reset_params:
            new_params = sanitize_preset_params(DEFAULT_PRESET_PARAMS)
        elif sync_params and spec.params is not None:
            new_params = declared_params
        else:
            new_params = dict(old_params)

        if spec.system_media is not None:
            new_media = [dict(x) for x in spec.system_media]
        else:
            new_media = list(old_media)

        params_changed = bool(
            (reset_params or (sync_params and spec.params is not None))
            and old_params != new_params
        )
        media_changed = bool(spec.system_media is not None and old_media != new_media)

        warning = ""
        if state is None:
            # Stateless compatibility mode (legacy dry-run / overwrite callers without store)
            prompt_changed = old_sys_norm != new_sys
            status = "in_sync" if (not prompt_changed and not params_changed and not media_changed) else (
                "remote_empty" if not has_remote else "conflict"
            )
            if not prompt_changed and not params_changed and not media_changed:
                action = "unchanged"
            elif pull:
                if not has_remote:
                    action = "skip_existing"
                    warning = f"Remote preset {remote_name!r} has an empty system_prompt; nothing to pull."
                elif spec.fenced_block_index is not None:
                    action = "skip_pull_fenced"
                    warning = (
                        f"Cannot --pull {spec.name!r} because it uses "
                        f"fenced_block_index={spec.fenced_block_index}."
                    )
                else:
                    action = "pull"
            else:
                action = "update" if overwrite else "skip_existing"
        else:
            if not has_remote:
                status = "remote_empty"
                if overwrite:
                    action = "update"
                else:
                    action = "keep_remote"
                    warning = (
                        f"Remote preset {remote_name!r} has an empty system_prompt "
                        "(override-box preserved); pass --overwrite to push."
                    )
            elif remote_sha == local_sha:
                status = "in_sync"
                if not params_changed and not media_changed:
                    action = "unchanged"
                elif overwrite:
                    action = "update"
                else:
                    action = "keep_remote"
                    warning = (
                        f"Remote params differ from canonical defaults on {remote_name!r}; "
                        "pass --overwrite with --reset-params/--sync-params to update."
                    )
            elif stored_sha and remote_sha == stored_sha and local_sha != stored_sha:
                status = "local_ahead"
                if overwrite or auto_update:
                    action = "update"
                else:
                    action = "keep_remote"
                    warning = (
                        f"Local prompt changed since last sync for {remote_name!r}, "
                        "but auto-update is disabled."
                    )
            elif stored_sha and local_sha == stored_sha and remote_sha != stored_sha:
                status = "remote_ahead"
                if pull:
                    if spec.fenced_block_index is not None:
                        action = "skip_pull_fenced"
                        warning = (
                            f"Cannot --pull {spec.name!r} because it uses "
                            f"fenced_block_index={spec.fenced_block_index}."
                        )
                    else:
                        action = "pull"
                elif overwrite:
                    action = "update"
                else:
                    action = "keep_remote"
                    warning = (
                        f"Preset {remote_name!r} was edited on heylook; keeping remote version "
                        "(use --pull to save locally or --overwrite to push)."
                    )
            else:
                status = "conflict"
                if pull:
                    if spec.fenced_block_index is not None:
                        action = "skip_pull_fenced"
                        warning = (
                            f"Cannot --pull {spec.name!r} because it uses "
                            f"fenced_block_index={spec.fenced_block_index}."
                        )
                    else:
                        action = "pull"
                elif overwrite:
                    action = "update"
                else:
                    action = "conflict"
                    if stored_sha:
                        warning = (
                            f"Both local prompt and heylook preset {remote_name!r} changed "
                            "since last sync; choose --pull or --overwrite."
                        )
                    else:
                        warning = (
                            f"Local prompt differs from heylook preset {remote_name!r} and no "
                            "sync baseline is recorded; choose --pull or --overwrite."
                        )

        diff_text = _build_diff(
            old_prompt=old_sys_norm,
            new_prompt=new_sys,
            old_params=old_params,
            new_params=new_params,
            remote_name=remote_name,
            rel_path=spec.rel_path,
            for_pull=(action == "pull"),
            include_params=params_changed,
        )

        actions.append(
            SyncAction(
                spec=spec,
                target_name=target_name,
                action=action,
                status=status,
                remote_id=rid,
                remote_name=remote_name,
                old_system_prompt=old_sys_norm,
                new_system_prompt=new_sys,
                old_params=old_params,
                new_params=new_params,
                local_sha256=local_sha,
                remote_sha256=remote_sha,
                seeded_sha256=stored_sha,
                renamed=renamed,
                warning=warning,
                diff_text=diff_text,
                old_system_media=old_media,
                new_system_media=new_media,
            )
        )

    return actions


def apply_sync(
    client: httpx.Client,
    base: str,
    actions: list[SyncAction],
    *,
    prefix: str | None = None,
    namespace: str = "h3",
    state: PresetSyncStateStore | None = None,
    sync_params: bool = False,
    reset_params: bool = False,
    repo: Path = REPO,
    api_key: str | None = None,
    allow_key: bool | None = None,
) -> list[dict[str, Any]]:
    """Execute planned sync actions against `heylook` and update `PresetSyncStateStore`."""
    eff_prefix = str(prefix if prefix is not None else _hc.resolve_heylook_preset_prefix()).strip()
    eff_allow = _hc._client_allow_key(base, client=client, api_key=api_key, allow_key=allow_key)
    results: list[dict[str, Any]] = []
    mutated = False

    def _record_seed(act: SyncAction, pid: str | None, rname: str, sha: str) -> None:
        if state is None:
            return
        state.upsert(
            base,
            PresetSeedRecord(
                spec_name=act.spec.name,
                prefix=eff_prefix,
                target_name=act.target_name,
                preset_id=pid,
                remote_name=rname or act.target_name,
                seeded_sha256=sha,
            ),
        )

    for applied_idx, act in enumerate(actions):
        write_hdrs = _hc._req_headers(
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-Request-ID": str(uuid.uuid4()),
            },
            client=client,
            api_key=api_key,
            allow_key=eff_allow,
        )
        outcome = act.action
        pid = act.remote_id
        rname = act.remote_name or act.target_name
        warn = act.warning

        if act.action == "create":
            ext_key = format_external_key(act.spec.name, namespace=namespace, prefix=eff_prefix)
            ext_mode, _clean_body = _hc.parse_extend_directive(act.new_system_prompt)
            prompt_mode = ext_mode if ext_mode in ("prepend", "append") else "replace"
            create_body: dict[str, Any] = {
                "name": act.target_name,
                "external_key": ext_key,
                "prompt_mode": prompt_mode,
                "system_prompt": act.new_system_prompt,
                "params": dict(act.new_params),
                "tags": list(act.spec.tags),
            }
            if act.new_system_media:
                create_body["system_media"] = act.new_system_media
            r = client.post(f"{base}/v1/presets", json=create_body, headers=write_hdrs, timeout=15.0)
            if r.status_code == 409:
                latest = fetch_remote_presets(client, base, api_key=api_key, allow_key=eff_allow)
                matched = _find_remote_preset(latest, act.target_name)
                if matched is None:
                    err = _hc._http_error(r, base, "/v1/presets", sent_auth=_hc._did_send_auth(r, write_hdrs, client))
                    raise RuntimeError(
                        f"failed creating preset {act.target_name!r} (after {applied_idx} prior action(s)): {err}"
                    ) from err
                pid = str(matched.get("id") or "").strip() or None
                rname = str(matched.get("name") or act.target_name).strip()
                m_prompt = _normalize_prompt(matched.get("system_prompt"))
                m_sha = _hc.system_prompt_sha256(m_prompt) if m_prompt else ""
                if pid:
                    act.remote_id = pid
                act.remote_name = rname
                if m_sha == act.local_sha256:
                    _record_seed(act, pid, rname, act.local_sha256)
                    outcome = "adopted_existing"
                else:
                    _record_seed(act, pid, rname, "")
                    outcome = "conflict_409"
                    warn = (
                        f"Preset {rname!r} already exists on heylook (HTTP 409) with different "
                        "instructions; tracked preset ID without overwriting (use --pull or --overwrite)."
                    )
                act.action = outcome
                act.warning = warn
                mutated = True
            elif r.status_code >= 400:
                err = _hc._http_error(r, base, "/v1/presets", sent_auth=_hc._did_send_auth(r, write_hdrs, client))
                raise RuntimeError(
                    f"failed creating preset {act.target_name!r} (after {applied_idx} prior action(s)): {err}"
                ) from err
            else:
                created = r.json() if r.content else {}
                if isinstance(created, dict):
                    pid = str(created.get("id") or "").strip() or None
                    rname = str(created.get("name") or act.target_name).strip()
                    if pid:
                        act.remote_id = pid
                _record_seed(act, pid, rname, act.local_sha256)
                outcome = "created"
                mutated = True

        elif act.action == "update":
            if not act.remote_id:
                raise RuntimeError(f"cannot PUT preset {act.target_name!r}: missing remote id")
            ext_key = format_external_key(act.spec.name, namespace=namespace, prefix=eff_prefix)
            ext_mode, _clean_body = _hc.parse_extend_directive(act.new_system_prompt)
            prompt_mode = ext_mode if ext_mode in ("prepend", "append") else "replace"
            put_body: dict[str, Any] = {
                "name": rname,
                "external_key": ext_key,
                "prompt_mode": prompt_mode,
                "system_prompt": act.new_system_prompt,
                "tags": list(act.spec.tags),
            }
            if reset_params or (sync_params and act.spec.params is not None):
                put_body["params"] = dict(act.new_params)
            if act.spec.system_media is not None:
                put_body["system_media"] = act.new_system_media
            quoted_id = quote(act.remote_id, safe="")
            path = f"/v1/presets/{quoted_id}"
            r = client.put(f"{base}{path}", json=put_body, headers=write_hdrs, timeout=15.0)
            if r.status_code >= 400:
                err = _hc._http_error(r, base, path, sent_auth=_hc._did_send_auth(r, write_hdrs, client))
                raise RuntimeError(
                    f"failed updating preset {act.target_name!r} (id={act.remote_id!r}, after {applied_idx} prior action(s)): {err}"
                ) from err
            updated = r.json() if r.content else {}
            if isinstance(updated, dict):
                pid = str(updated.get("id") or act.remote_id).strip() or act.remote_id
                rname = str(updated.get("name") or rname).strip()
            _record_seed(act, pid, rname, act.local_sha256)
            outcome = "updated"
            mutated = True

        elif act.action == "pull":
            write_preset_prompt(act.spec, act.old_system_prompt, repo=repo)
            _record_seed(act, pid, rname, act.remote_sha256)
            outcome = "pulled"

        elif act.action == "unchanged":
            if pid:
                _record_seed(act, pid, rname, act.local_sha256)
            outcome = "unchanged"

        elif act.action in ("keep_remote", "conflict", "skip_existing"):
            prev = state.get(base, act.spec.name, prefix=eff_prefix) if state is not None else None
            if state is not None and pid:
                if prev is None:
                    _record_seed(act, pid, rname, "")
                elif prev.remote_name != rname or prev.preset_id != pid:
                    _record_seed(act, pid, rname, prev.seeded_sha256)
            outcome = act.action

        elif act.action == "skip_pull_fenced":
            outcome = "skip_pull_fenced"

        results.append(
            {
                "name": act.target_name,
                "spec_name": act.spec.name,
                "preset_id": pid,
                "remote_name": rname,
                "status": act.status,
                "outcome": outcome,
                "renamed": act.renamed,
                "warning": warn,
            }
        )

    if mutated:
        _hc.invalidate_heylook_discovery_cache(base)
    if state is not None:
        state.save()
    return results


def execute_sync(
    base_url: str,
    specs: list[PresetSpec] | tuple[PresetSpec, ...],
    *,
    apply: bool = False,
    reset_params: bool = False,
    sync_params: bool = False,
    overwrite: bool = False,
    auto_update: bool = True,
    pull: bool = False,
    prefix: str | None = None,
    state_path: Path | str | None = None,
    insert_text: str = "",
    insert_marker: str | None = None,
    insert_after: str | None = None,
    insert_before: str | None = None,
    insert_at: str | int | None = None,
    insert_strict: bool = False,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    repo: Path = REPO,
    prefer_server_sync: bool = False,
) -> list[SyncAction]:
    """Fetch `/v1/presets`, plan changes, and optionally apply sync against `base_url`."""
    base = _hc.normalize_heylook_base_url(base_url)
    eff_prefix = str(prefix if prefix is not None else _hc.resolve_heylook_preset_prefix()).strip()
    store = PresetSyncStateStore(state_path) if state_path is not None else None

    def _run(c: httpx.Client) -> list[SyncAction]:
        if prefer_server_sync and not insert_text:
            srv = sync_via_server_endpoint(
                c,
                base,
                specs,
                prefix=eff_prefix,
                apply=apply,
                overwrite=overwrite,
                auto_update=auto_update,
                pull=pull,
                sync_params=sync_params,
                reset_params=reset_params,
                repo=repo,
                state=store,
                api_key=api_key,
            )
            if srv is not None:
                spec_by_name = {s.name: s for s in specs}
                out_actions: list[SyncAction] = []
                for row in srv.get("presets") or []:
                    spec = spec_by_name.get(str(row.get("spec_name") or ""))
                    if spec is None:
                        continue
                    raw_outcome = str(row.get("outcome") or row.get("action") or "unchanged")
                    norm_action = {"created": "create", "updated": "update", "pulled": "pull"}.get(
                        raw_outcome, raw_outcome
                    )
                    out_actions.append(
                        SyncAction(
                            spec=spec,
                            target_name=str(row.get("target_name") or ""),
                            action=norm_action,
                            remote_id=row.get("preset_id"),
                            old_system_prompt="",
                            new_system_prompt="",
                            old_params={},
                            new_params=dict(spec.params or {}) if not reset_params else {},
                            diff_text=str(row.get("diff") or ""),
                            status=str(row.get("status") or ""),
                            remote_name=str(row.get("remote_name") or ""),
                            renamed=bool(row.get("renamed")),
                            warning=str(row.get("warning") or ""),
                        )
                    )
                return out_actions
        remote_presets = fetch_remote_presets(c, base, api_key=api_key)
        actions = plan_sync(
            specs,
            remote_presets,
            reset_params=reset_params,
            sync_params=sync_params,
            overwrite=overwrite,
            auto_update=auto_update,
            pull=pull,
            base_url=base,
            state=store,
            prefix=eff_prefix,
            insert_text=insert_text,
            insert_marker=insert_marker,
            insert_after=insert_after,
            insert_before=insert_before,
            insert_at=insert_at,
            insert_strict=insert_strict,
            repo=repo,
        )
        if not apply:
            return actions
        apply_sync(
            c,
            base,
            actions,
            prefix=eff_prefix,
            state=store,
            sync_params=sync_params,
            reset_params=reset_params,
            repo=repo,
            api_key=api_key,
        )
        return actions

    if client is not None:
        return _run(client)
    with _hc.make_heylook_client(base, timeout=15.0, api_key=api_key) as own:
        return _run(own)


def format_external_key(spec_name: str, *, namespace: str = "h3", prefix: str = "") -> str:
    """Stable Track 1 `external_key` (independent of UI display-name renames)."""
    pfx = (prefix or "").strip()
    return f"{namespace}:{pfx}{spec_name}" if pfx else f"{namespace}:{spec_name}"


def sync_via_server_endpoint(
    client: httpx.Client,
    base_url: str,
    specs: list[PresetSpec] | tuple[PresetSpec, ...],
    *,
    prefix: str = "",
    namespace: str = "h3",
    apply: bool = False,
    overwrite: bool = False,
    auto_update: bool = True,
    pull: bool = False,
    sync_params: bool = False,
    reset_params: bool = False,
    only: set[str] | None = None,
    repo: Path = REPO,
    state: PresetSyncStateStore | None = None,
    api_key: str | None = None,
    allow_key: bool | None = None,
) -> dict[str, Any] | None:
    """Call Track 1 `POST /v1/presets/sync`; return `None` on `404`/`405` (pre-Track-1 server)."""
    selected = filter_catalog(only, repo=repo, catalog=specs) if only else list(specs)
    eff_allow = _hc._client_allow_key(base_url, client=client, api_key=api_key, allow_key=allow_key)
    srv_ver = _hc.fetch_heylook_server_version(
        client, base_url, api_key=api_key, allow_key=eff_allow, use_cache=False
    )
    include_tags = _hc.heylook_version_at_least(srv_ver, _hc.HEYLOOK_MIN_V2458_VERSION)
    items: list[dict[str, Any]] = []
    spec_by_key: dict[str, PresetSpec] = {}
    mode_by_key: dict[str, str] = {}
    had_extend_header: dict[str, bool] = {}

    for spec in selected:
        ext_key = format_external_key(spec.name, namespace=namespace, prefix=prefix)
        target_name = format_target_name(spec.name, prefix)
        raw_prompt = read_preset_prompt(spec, repo=repo)
        ext_mode, clean_body = _hc.parse_extend_directive(raw_prompt)
        prompt_mode = ext_mode if ext_mode in ("prepend", "append") else "replace"
        spec_by_key[ext_key] = spec
        mode_by_key[ext_key] = prompt_mode
        had_extend_header[ext_key] = ext_mode in ("prepend", "append")
        item_params: dict[str, Any] | None = (
            {}
            if reset_params
            else (
                {k: v for k, v in spec.params.items() if k != "steering"}
                if spec.params is not None
                else None
            )
        )
        item: dict[str, Any] = {
            "external_key": ext_key,
            "name": target_name,
            "prompt_mode": prompt_mode,
            "system_prompt": clean_body if ext_mode in ("prepend", "append") else raw_prompt,
            "params": item_params,
            "system_media": list(spec.system_media) if spec.system_media is not None else None,
        }
        if include_tags:
            item["tags"] = list(spec.tags)
        items.append(item)

    srv_applied = bool(apply) and not bool(pull)
    payload: dict[str, Any] = {
        "mode": "apply" if srv_applied else "dry_run",
        "overwrite": bool(overwrite),
        "auto_update": bool(auto_update),
        "sync_params": bool(sync_params),
        "reset_params": bool(reset_params),
        "presets": items,
    }
    headers = _hc._req_headers(
        {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Request-ID": str(uuid.uuid4()),
        },
        client=client,
        api_key=api_key,
        allow_key=eff_allow,
    )
    r = client.post(f"{base_url.rstrip('/')}/v1/presets/sync", headers=headers, json=payload, timeout=30.0)
    if r.status_code in (404, 405):
        return None
    if r.status_code >= 400:
        raise _hc._http_error(r, base_url, "/v1/presets/sync", sent_auth=_hc._did_send_auth(r, headers, client))
    data = r.json()
    raw_actions = data.get("actions") if isinstance(data, dict) else []
    if not isinstance(raw_actions, list):
        return None

    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    pulled_any = False

    for act in raw_actions:
        if not isinstance(act, dict):
            continue
        ext_key = str(act.get("external_key") or "")
        spec = spec_by_key.get(ext_key)
        if spec is None:
            continue
        target_name = format_target_name(spec.name, prefix)
        remote_name = str(act.get("name") or target_name)
        pid = str(act.get("preset_id") or "") or None
        srv_action = str(act.get("action") or "unchanged")
        prompt_changed = bool(act.get("prompt_changed"))
        remote_prompt = act.get("remote_system_prompt")
        prompt_sha = str(act.get("prompt_sha256") or "")
        seeded_sha = str(act.get("seeded_sha256") or "")
        warning = ""

        if pull:
            if srv_action == "skip_existing" and prompt_changed:
                if not isinstance(remote_prompt, str) or not remote_prompt.strip():
                    outcome = "skip_existing"
                    status = "remote_empty"
                    warning = f"Remote preset {remote_name!r} has an empty system_prompt; nothing to pull."
                elif spec.fenced_block_index is not None:
                    outcome = "skip_pull_fenced"
                    status = "remote_ahead"
                    warning = f"fenced_block_index={spec.fenced_block_index}: cannot --pull into multi-block doc"
                else:
                    status = "remote_ahead"
                    if apply:
                        text_to_write = remote_prompt.strip()
                        pm = mode_by_key.get(ext_key, "replace")
                        if pm in ("prepend", "append") and had_extend_header.get(ext_key) and not _hc.parse_extend_directive(text_to_write)[0]:
                            text_to_write = f"@extend:{pm}\n{text_to_write}"
                        write_preset_prompt(spec, text_to_write, repo=repo)
                        outcome = "pulled"
                        pulled_any = True
                    else:
                        outcome = "pull"
            elif srv_action == "create":
                status = "missing"
                outcome = "skip_existing"
                warning = f"Remote preset {target_name!r} does not exist yet; nothing to pull."
            elif srv_action == "update":
                status = "local_ahead"
                outcome = "skip_existing"
                warning = f"Local prompt is ahead of untouched remote preset {remote_name!r}; run without --pull to push."
            else:
                status = "in_sync"
                outcome = "unchanged"
        else:
            if srv_action == "create":
                status = "missing"
                outcome = "created" if srv_applied else "create"
            elif srv_action == "update":
                status = "local_ahead" if not overwrite else "conflict"
                outcome = "updated" if srv_applied else "update"
            elif srv_action == "skip_existing":
                status = "conflict" if (seeded_sha and prompt_sha and seeded_sha != prompt_sha) else "remote_ahead"
                outcome = "keep_remote"
            else:
                status = "in_sync"
                outcome = "unchanged"

        counts[outcome] = counts.get(outcome, 0) + 1
        if (srv_applied or outcome == "pulled") and state is not None and pid:
            state.upsert(
                base_url,
                PresetSeedRecord(
                    spec_name=spec.name,
                    prefix=prefix,
                    target_name=target_name,
                    preset_id=pid,
                    remote_name=remote_name,
                    seeded_sha256=prompt_sha or seeded_sha,
                ),
            )
        rows.append(
            {
                "spec_name": spec.name,
                "group": spec.group,
                "external_key": ext_key,
                "target_name": target_name,
                "remote_name": remote_name,
                "preset_id": pid,
                "status": status,
                "action": srv_action,
                "outcome": outcome,
                "renamed": remote_name != target_name,
                "warning": warning,
                "rel_path": spec.rel_path,
                "diff": str(act.get("prompt_diff") or ""),
            }
        )

    if apply and pulled_any:
        refresh_items = []
        for item in items:
            spec = spec_by_key[item["external_key"]]
            raw_p = read_preset_prompt(spec, repo=repo)
            em, cb = _hc.parse_extend_directive(raw_p)
            refresh_items.append({**item, "system_prompt": cb if em in ("prepend", "append") else raw_p})
        try:
            client.post(
                f"{base_url.rstrip('/')}/v1/presets/sync",
                headers=_hc._req_headers(
                    {
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                        "X-Request-ID": str(uuid.uuid4()),
                    },
                    client=client,
                    api_key=api_key,
                    allow_key=eff_allow,
                ),
                json={**payload, "mode": "apply", "overwrite": False, "auto_update": False, "presets": refresh_items},
                timeout=30.0,
            )
        except Exception:
            pass
    if apply:
        _hc.invalidate_heylook_discovery_cache(base_url)
    if apply and state is not None:
        state.save()

    return {
        "reachable": True,
        "error": None,
        "base_url": base_url,
        "prefix": prefix,
        "applied": bool(apply),
        "server_sync": True,
        "presets": rows,
        "counts": counts,
    }


def sync_presets_against_server(
    *,
    base_url: str = "",
    prefix: str | None = None,
    catalog: tuple[PresetSpec, ...] = PRESET_CATALOG,
    state_path: Path | str | None = DEFAULT_STATE_PATH,
    apply: bool = False,
    overwrite: bool = False,
    auto_update: bool = True,
    pull: bool = False,
    sync_params: bool = False,
    reset_params: bool = False,
    only: set[str] | None = None,
    repo: Path = REPO,
    api_key: str | None = None,
    raise_on_error: bool = False,
    allow_key: bool | None = None,
) -> dict[str, Any]:
    """Inspect or execute 3-way preset sync against a live `heylook` server (UI route helper).

    `allow_key=True` is for a server-configured URL only; `None` keeps the fail-closed origin check.
    """
    if pull and overwrite:
        raise ValueError("pull and overwrite are mutually exclusive")
    if sync_params and reset_params:
        raise ValueError("sync_params and reset_params are mutually exclusive")
    raw_url = (base_url or "").strip()
    eff_prefix = str(prefix if prefix is not None else _hc.resolve_heylook_preset_prefix()).strip()
    eff_base = _hc.resolve_heylook_base_url(base_url)
    allow_key = _hc._resolve_allow_key(raw_url, api_key=api_key) if allow_key is None else bool(allow_key)
    store = PresetSyncStateStore(state_path) if state_path is not None else None

    try:
        with _hc.make_heylook_client(eff_base, timeout=15.0, api_key=api_key, allow_key=allow_key) as client:
            srv_result = sync_via_server_endpoint(
                client,
                eff_base,
                catalog,
                prefix=eff_prefix,
                apply=apply,
                overwrite=overwrite,
                auto_update=auto_update,
                pull=pull,
                sync_params=sync_params,
                reset_params=reset_params,
                only=only,
                repo=repo,
                state=store,
                api_key=api_key,
                allow_key=allow_key,
            )
            if srv_result is not None:
                if not raw_url:
                    srv_result["base_url"] = ""
                return srv_result
            remote = fetch_remote_presets(client, eff_base, api_key=api_key, allow_key=allow_key)
            actions = plan_sync(
                catalog,
                remote,
                reset_params=reset_params,
                sync_params=sync_params,
                overwrite=overwrite,
                auto_update=auto_update,
                pull=pull,
                base_url=eff_base,
                state=store,
                prefix=eff_prefix,
                repo=repo,
                only=only,
            )
            results = (
                apply_sync(
                    client,
                    eff_base,
                    actions,
                    prefix=eff_prefix,
                    state=store,
                    sync_params=sync_params,
                    reset_params=reset_params,
                    repo=repo,
                    api_key=api_key,
                    allow_key=allow_key,
                )
                if apply
                else []
            )
    except Exception as exc:
        if raise_on_error:
            raise
        err_msg = f"{type(exc).__name__}: {exc}"
        if not raw_url:
            err_msg = _hc.sanitize_heylook_error(err_msg, eff_base)
        return {
            "reachable": False,
            "error": err_msg,
            "base_url": eff_base if raw_url else "",
            "prefix": eff_prefix,
            "applied": bool(apply),
            "presets": [],
            "counts": {},
        }

    by_spec = {r["spec_name"]: r for r in results}
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for act in actions:
        res_row = by_spec.get(act.spec.name)
        outcome = res_row["outcome"] if res_row is not None else act.action
        counts[outcome] = counts.get(outcome, 0) + 1
        rows.append(
            {
                "spec_name": act.spec.name,
                "group": act.spec.group,
                "target_name": act.target_name,
                "remote_name": res_row["remote_name"] if res_row is not None else act.remote_name,
                "preset_id": res_row["preset_id"] if res_row is not None else act.remote_id,
                "status": act.status,
                "action": act.action,
                "outcome": outcome,
                "renamed": act.renamed,
                "warning": res_row["warning"] if res_row is not None else act.warning,
                "rel_path": act.spec.rel_path,
                "diff": act.diff_text,
            }
        )

    return {
        "reachable": True,
        "error": None,
        "base_url": eff_base if raw_url else "",
        "prefix": eff_prefix,
        "applied": bool(apply),
        "presets": rows,
        "counts": counts,
    }


def _parse_only_filter(raw: Any) -> set[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        items = {x.strip().lower() for x in raw.split(",") if x.strip()}
        return items or None
    if isinstance(raw, (list, tuple, set)):
        items = {str(x).strip().lower() for x in raw if str(x).strip()}
        return items or None
    return None


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("1", "true", "yes", "on")


def get_heylook_presets_status(
    base_url: str = "",
    *,
    prefix: str | None = None,
    only: set[str] | None = None,
    state_path: Path | str | None = DEFAULT_STATE_PATH,
) -> dict[str, Any]:
    """Read-only 3-way inspection of `docs/system_prompts/` vs live `heylook` presets."""
    return sync_presets_against_server(
        base_url=base_url,
        prefix=prefix,
        only=only,
        state_path=state_path,
        apply=False,
        raise_on_error=False,
    )


def sync_heylook_presets_now(
    base_url: str = "",
    *,
    prefix: str | None = None,
    overwrite: bool = False,
    sync_params: bool = False,
    reset_params: bool = False,
    only: set[str] | None = None,
    state_path: Path | str | None = DEFAULT_STATE_PATH,
) -> dict[str, Any]:
    """Execute safe 3-way preset sync against live `heylook` (non-fatal when offline)."""
    return sync_presets_against_server(
        base_url=base_url,
        prefix=prefix,
        only=only,
        state_path=state_path,
        apply=True,
        overwrite=bool(overwrite),
        sync_params=bool(sync_params),
        reset_params=bool(reset_params),
        raise_on_error=False,
    )


def build_canonical_presets_map(
    base_url: str = "",
    heylook_info: dict[str, Any] | None = None,
    *,
    prefix: str | None = None,
    state_path: Path | str | None = DEFAULT_STATE_PATH,
) -> dict[str, dict[str, Any]]:
    """Map canonical pipeline/mode slugs -> live remote preset entry via tracked `preset_id` or target name."""
    info = heylook_info if heylook_info is not None else _hc.probe_heylook_server_info(base_url, fallback_env=True)
    presets = list(info.get("presets") or []) if isinstance(info, dict) else []
    by_id: dict[str, dict[str, Any]] = {}
    by_ext_key: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for row in presets:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("id") or "").strip()
        ekey = str(row.get("external_key") or "").strip()
        pname = str(row.get("name") or "").strip()
        if pid:
            by_id[pid] = row
        if ekey:
            by_ext_key[ekey.lower()] = row
        if pname:
            by_name[pname.lower()] = row

    eff_prefix = str(prefix if prefix is not None else _hc.resolve_heylook_preset_prefix()).strip()
    eff_base = _hc.resolve_heylook_base_url(base_url) if (base_url or "").strip() else _hc.resolve_heylook_base_url("")
    store = (
        PresetSyncStateStore(state_path)
        if state_path is not None and Path(state_path).is_file()
        else None
    )

    out: dict[str, dict[str, Any]] = {}
    for mode_key, slug in _hc.CANONICAL_PRESET_SLUGS.items():
        matched: dict[str, Any] | None = None
        if store is not None:
            pid = store.get_preset_id(eff_base, slug, prefix=eff_prefix)
            if pid:
                matched = by_id.get(pid)
        if matched is None:
            for cand_key in (
                format_external_key(slug, namespace="h3", prefix=eff_prefix).lower(),
                f"h3:{slug}".lower(),
                f"shrugtools:{slug}".lower(),
            ):
                matched = by_ext_key.get(cand_key)
                if matched is not None:
                    break
        if matched is None:
            target = format_target_name(slug, eff_prefix)
            matched = by_name.get(target.lower())
        if matched is not None:
            out[mode_key] = matched
    return out


def register_heylook_preset_routes() -> bool:
    """Attach `/h3_heylook/presets/status` and `/h3_heylook/presets/sync` once on ComfyUI's `PromptServer`."""
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return True
    try:
        import asyncio
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return False
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return False

    async def h3_presets_status(request: web.Request) -> web.Response:
        base_url = request.query.get("base_url", "")
        prefix = request.query.get("prefix")
        only = _parse_only_filter(request.query.get("only"))
        payload = await asyncio.to_thread(
            get_heylook_presets_status,
            base_url,
            prefix=prefix,
            only=only,
        )
        return web.json_response(payload)

    async def h3_presets_sync(request: web.Request) -> web.Response:
        body: dict[str, Any] = {}
        if request.can_read_body:
            try:
                raw_json = await request.json()
                if isinstance(raw_json, dict):
                    body = raw_json
            except Exception:
                body = {}
        base_url = str(body.get("base_url") or request.query.get("base_url") or "")
        prefix = body.get("prefix") if "prefix" in body else request.query.get("prefix")
        only = _parse_only_filter(body.get("only") if "only" in body else request.query.get("only"))
        overwrite = _as_bool(body.get("overwrite") if "overwrite" in body else request.query.get("overwrite"))
        sync_params = _as_bool(body.get("sync_params") if "sync_params" in body else request.query.get("sync_params"))
        reset_params = _as_bool(body.get("reset_params") if "reset_params" in body else request.query.get("reset_params"))
        if sync_params and reset_params:
            return web.json_response(
                {"error": "sync_params and reset_params are mutually exclusive"},
                status=400,
            )
        payload = await asyncio.to_thread(
            sync_heylook_presets_now,
            base_url,
            prefix=prefix,
            overwrite=overwrite,
            sync_params=sync_params,
            reset_params=reset_params,
            only=only,
        )
        return web.json_response(payload)

    instance.routes.get("/h3_heylook/presets/status")(h3_presets_status)
    instance.routes.post("/h3_heylook/presets/sync")(h3_presets_sync)
    _ROUTES_REGISTERED = True
    return True


__all__ = [
    "DEFAULT_PRESET_PARAMS",
    "DEFAULT_STATE_PATH",
    "PRESETS_MANIFEST",
    "PRESET_CATALOG",
    "PresetSeedRecord",
    "PresetSpec",
    "PresetSyncStateStore",
    "REPO",
    "SyncAction",
    "VALID_PRESET_PARAM_KEYS",
    "apply_sync",
    "build_canonical_presets_map",
    "execute_sync",
    "fetch_remote_presets",
    "filter_catalog",
    "format_external_key",
    "format_target_name",
    "get_heylook_presets_status",
    "inject_prompt_block",
    "parse_insert_at",
    "load_preset_catalog",
    "plan_sync",
    "read_insert_md",
    "read_preset_prompt",
    "read_spec_text",
    "register_heylook_preset_routes",
    "sanitize_preset_params",
    "server_origin_key",
    "sync_heylook_presets_now",
    "sync_presets_against_server",
    "sync_via_server_endpoint",
    "validate_preset_params",
    "write_preset_prompt",
]
