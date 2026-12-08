#!/usr/bin/env python3
"""Sync tracked `docs/system_prompts/` presets to `heylook` (insert-only by default; `--overwrite` updates existing).

Usage:
    <comfy-venv-python> bench/sync_heylook_presets.py --list
    <comfy-venv-python> bench/sync_heylook_presets.py --dry-run [--diff] [--prefix h3app_] [--insert-md path.md]
    <comfy-venv-python> bench/sync_heylook_presets.py --apply [--overwrite] [--prefix h3app_] [--only h3-video-ref2va,h3-image-edit] [--insert-md path.md] [--reset-params]

Catalog source of truth: `docs/system_prompts/presets.toml` (shared with `heylook presets sync`).

Sync guarantees:
1. By default (`overwrite=False`), `--apply` only creates missing remote presets (`POST`) and skips
   existing remote presets (`skip_existing`) even if their prompt differs remotely.
   New presets receive sparse `DEFAULT_PRESET_PARAMS` (`{}`) so they inherit each model's
   `heylook` sampler cascade.
2. Updating existing remote presets (`PUT /v1/presets/{id}`) happens only when `--overwrite`
   (`overwrite=True`) is explicitly passed: each canonical prompt under `docs/system_prompts/`
   (plus any optional `--insert-md` block) is written verbatim, while `"params"` is omitted from
   the `PUT` body so remote sampler keys (including `loop_contrast`, `layer_contrast`, and future
   knobs) stay untouched unless `--reset-params` explicitly resets them to `DEFAULT_PRESET_PARAMS`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import difflib
import json
from pathlib import Path
import re
import sys
import tomllib
from typing import Any
from urllib.parse import quote

import httpx

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import heylook_client as _hc  # noqa: E402

# Exact `/v1/presets` validated `params` key set (`heylook` `samplers.REQUEST_SAMPLER_FIELDS` + thinking keys).
VALID_PRESET_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "max_tokens",
        "repetition_penalty",
        "repetition_context_size",
        "presence_penalty",
        "loop_contrast",
        "layer_contrast",
        "enable_thinking",
        "reasoning_effort",
        "seed",
        "thinking_budget_tokens",
    }
)

# Sparse defaults so new presets and `--reset-params` inherit each model's `heylook` sampler cascade.
DEFAULT_PRESET_PARAMS: dict[str, Any] = {}

PRESETS_MANIFEST: Path = REPO / "docs" / "system_prompts" / "presets.toml"


@dataclass(frozen=True)
class PresetSpec:
    name: str
    group: str
    rel_path: str
    description: str
    fenced_block_index: int | None = None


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

        specs.append(
            PresetSpec(
                name=name,
                group=group,
                rel_path=rel_path,
                description=description,
                fenced_block_index=fbi,
            )
        )
    return tuple(specs)


PRESET_CATALOG: tuple[PresetSpec, ...] = load_preset_catalog(PRESETS_MANIFEST, repo=REPO)


@dataclass
class SyncAction:
    spec: PresetSpec
    target_name: str
    action: str  # "create" | "update" | "skip_existing" | "unchanged"
    remote_id: str | None
    old_system_prompt: str
    new_system_prompt: str
    old_params: dict[str, Any]
    new_params: dict[str, Any]
    diff_text: str = ""


_FENCED_TEXT_RE = re.compile(r"```text\s*\n(.*?)```", re.DOTALL)
_THINKING_LINE_RE = re.compile(r"(?im)^\s*If you have a private thinking block,")
_PLAN_SILENTLY_RE = re.compile(r"(?im)^\s*Plan silently in your reasoning pass")
_INSERT_AT_CHOICES: tuple[str, ...] = ("top", "bottom", "after-first")


def read_insert_md(path: str | Path) -> str:
    """Read and normalize a Markdown/text snippet passed via `--insert-md`."""
    fp = Path(path).expanduser()
    if not fp.is_file():
        raise FileNotFoundError(f"--insert-md file not found: {path}")
    text = fp.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError(f"--insert-md file is empty: {path}")
    return text


def inject_prompt_block(
    system_prompt: str,
    insert_text: str,
    *,
    insert_marker: str | None = None,
    insert_after: str | None = None,
    insert_before: str | None = None,
    insert_at: str | None = None,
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
    if insert_at is not None and insert_at not in _INSERT_AT_CHOICES:
        raise ValueError(f"invalid insert_at {insert_at!r}; expected one of {_INSERT_AT_CHOICES}")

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

    if insert_at is not None:
        if insert_at == "top":
            paragraphs.insert(0, block)
        elif insert_at == "bottom":
            paragraphs.append(block)
        else:  # "after-first"
            paragraphs.insert(1, block)
        return "\n\n".join(paragraphs)

    # Default: below the private-thinking-block paragraph (backward compatible).
    target_idx = next((i for i, p in enumerate(paragraphs) if _THINKING_LINE_RE.search(p)), None)
    if target_idx is None:
        target_idx = next((i for i, p in enumerate(paragraphs) if _PLAN_SILENTLY_RE.search(p)), None)
    if target_idx is None:
        if insert_strict:
            raise ValueError("default thinking-block anchor did not match prompt (--insert-strict)")
        target_idx = 0

    paragraphs.insert(target_idx + 1, block)
    return "\n\n".join(paragraphs)


def sanitize_preset_params(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Filter `params` strictly to non-null keys accepted by `/v1/presets`."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in VALID_PRESET_PARAM_KEYS and v is not None:
            out[k] = v
    return out


def read_spec_text(spec: PresetSpec, repo: Path = REPO) -> str:
    """Read raw prompt text from `spec.rel_path`, extracting a ```text block when indexed."""
    raw = (repo / spec.rel_path).read_text(encoding="utf-8")
    if spec.fenced_block_index is None:
        return raw.strip()
    blocks = [m.group(1).strip() for m in _FENCED_TEXT_RE.finditer(raw)]
    if spec.fenced_block_index >= len(blocks):
        raise ValueError(
            f"{spec.rel_path} has {len(blocks)} ```text fenced block(s); expected index {spec.fenced_block_index}"
        )
    return blocks[spec.fenced_block_index]


def format_target_name(slug: str, prefix: str = "") -> str:
    """Format a catalog slug with an optional remote preset prefix (e.g. `h3app_`)."""
    return _hc.format_preset_target_name(slug, prefix)


def filter_catalog(
    only: list[str] | None = None,
    *,
    repo: Path = REPO,
    catalog: tuple[PresetSpec, ...] | list[PresetSpec] | None = None,
) -> list[PresetSpec]:
    """Filter `PRESET_CATALOG` (or an explicit catalog) by preset name or group."""
    source = list(PRESET_CATALOG if catalog is None else catalog)
    if not only:
        specs = source
    else:
        tokens = {t.strip().lower() for item in only for t in item.split(",") if t.strip()}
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
        fp = repo / s.rel_path
        if not fp.is_file():
            raise FileNotFoundError(f"canonical system prompt missing: {s.rel_path}")
        if s.fenced_block_index is not None:
            read_spec_text(s, repo=repo)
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


def plan_sync(
    specs: list[PresetSpec],
    remote_presets: list[dict[str, Any]],
    *,
    reset_params: bool = False,
    overwrite: bool = False,
    prefix: str | None = None,
    insert_text: str = "",
    insert_marker: str | None = None,
    insert_after: str | None = None,
    insert_before: str | None = None,
    insert_at: str | None = None,
    insert_strict: bool = False,
    repo: Path = REPO,
) -> list[SyncAction]:
    """Compute idempotent create/update/skip_existing/unchanged sync actions without mutating the server."""
    eff_prefix = str(prefix if prefix is not None else _hc.resolve_heylook_preset_prefix()).strip()
    actions: list[SyncAction] = []

    for spec in specs:
        target_name = format_target_name(spec.name, eff_prefix)
        canonical = inject_prompt_block(
            read_spec_text(spec, repo=repo),
            insert_text,
            insert_marker=insert_marker,
            insert_after=insert_after,
            insert_before=insert_before,
            insert_at=insert_at,
            insert_strict=insert_strict,
        )
        remote = _find_remote_preset(remote_presets, target_name)

        old_sys = str((remote or {}).get("system_prompt") or "")
        old_sys_norm = old_sys.replace("\r\n", "\n").replace("\r", "\n").strip()
        old_params_raw = (remote or {}).get("params") or {}
        old_params = (
            {k: v for k, v in old_params_raw.items() if v is not None}
            if isinstance(old_params_raw, dict)
            else {}
        )
        new_sys = canonical.replace("\r\n", "\n").replace("\r", "\n").strip()

        if remote is None or reset_params:
            new_params = sanitize_preset_params(DEFAULT_PRESET_PARAMS)
        else:
            # Remote params are left untouched (`"params"` is omitted on PUT).
            new_params = dict(old_params)

        prompt_changed = old_sys_norm != new_sys
        params_changed = bool(reset_params and old_params != new_params)

        if remote is None:
            action = "create"
        elif not prompt_changed and not params_changed:
            action = "unchanged"
        else:
            action = "update" if overwrite else "skip_existing"

        diff_parts: list[str] = []
        if remote is None or prompt_changed:
            diff_lines = list(
                difflib.unified_diff(
                    old_sys.splitlines(),
                    new_sys.splitlines(),
                    fromfile=f"remote/{target_name}",
                    tofile=f"repo/{spec.rel_path}",
                    lineterm="",
                )
            )
            if diff_lines:
                diff_parts.append("\n".join(diff_lines))
        if params_changed or (remote is None and new_params):
            pdiff = _format_params_diff(
                old_params,
                new_params,
                target_name=target_name,
                rel_path=spec.rel_path,
            )
            if pdiff:
                diff_parts.append(pdiff)

        actions.append(
            SyncAction(
                spec=spec,
                target_name=target_name,
                action=action,
                remote_id=str(remote.get("id")) if remote and remote.get("id") else None,
                old_system_prompt=old_sys,
                new_system_prompt=new_sys,
                old_params=old_params,
                new_params=new_params,
                diff_text="\n".join(diff_parts),
            )
        )

    return actions


def fetch_remote_presets(
    client: httpx.Client,
    base_url: str,
    *,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    hdrs = _hc._req_headers({"Accept": "application/json"}, client=client, api_key=api_key)
    r = client.get(f"{base_url}/v1/presets", headers=hdrs, timeout=10.0)
    if r.status_code >= 400:
        raise _hc._http_error(r, base_url, "/v1/presets", sent_auth=bool(hdrs.get("x-api-key")))
    payload = r.json()
    return [p for p in (payload.get("presets") or []) if isinstance(p, dict)]


def execute_sync(
    base_url: str,
    specs: list[PresetSpec],
    *,
    apply: bool = False,
    reset_params: bool = False,
    overwrite: bool = False,
    prefix: str | None = None,
    insert_text: str = "",
    insert_marker: str | None = None,
    insert_after: str | None = None,
    insert_before: str | None = None,
    insert_at: str | None = None,
    insert_strict: bool = False,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    repo: Path = REPO,
) -> list[SyncAction]:
    """Fetch `/v1/presets`, plan changes, and optionally insert (`POST`) or overwrite (`PUT` with `overwrite=True`)."""
    base = _hc.normalize_heylook_base_url(base_url)

    def _run(c: httpx.Client) -> list[SyncAction]:
        remote_presets = fetch_remote_presets(c, base, api_key=api_key)
        actions = plan_sync(
            specs,
            remote_presets,
            reset_params=reset_params,
            overwrite=overwrite,
            prefix=prefix,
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
        write_hdrs = _hc._req_headers({"Content-Type": "application/json"}, client=c, api_key=api_key)
        for applied_idx, act in enumerate(actions):
            if act.action == "create":
                create_body: dict[str, Any] = {
                    "name": act.target_name,
                    "system_prompt": act.new_system_prompt,
                    "params": act.new_params,
                }
                r = c.post(f"{base}/v1/presets", json=create_body, headers=write_hdrs, timeout=10.0)
                if r.status_code >= 400:
                    err = _hc._http_error(r, base, "/v1/presets", sent_auth=bool(write_hdrs.get("x-api-key")))
                    raise RuntimeError(
                        f"failed creating preset {act.target_name!r} (after {applied_idx} prior action(s)): {err}"
                    ) from err
                created = r.json()
                if isinstance(created, dict) and created.get("id"):
                    act.remote_id = str(created["id"])
            elif act.action == "update" and overwrite:
                if not act.remote_id:
                    raise RuntimeError(f"cannot PUT preset {act.target_name!r}: missing remote id")
                put_body: dict[str, Any] = {
                    "name": act.target_name,
                    "system_prompt": act.new_system_prompt,
                }
                if reset_params:
                    put_body["params"] = act.new_params
                quoted_id = quote(act.remote_id, safe="")
                r = c.put(f"{base}/v1/presets/{quoted_id}", json=put_body, headers=write_hdrs, timeout=10.0)
                if r.status_code >= 400:
                    err = _hc._http_error(
                        r, base, f"/v1/presets/{quoted_id}", sent_auth=bool(write_hdrs.get("x-api-key"))
                    )
                    raise RuntimeError(
                        f"failed updating preset {act.target_name!r} (id={act.remote_id!r}, after {applied_idx} prior action(s)): {err}"
                    ) from err
        return actions

    if client is not None:
        return _run(client)
    with _hc.make_heylook_client(base, timeout=10.0, api_key=api_key) as own:
        return _run(own)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="", help="heylook server URL (defaults to H3_HEYLOOK_URL / h3.env)")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="plan only without writing (default)")
    mode_grp.add_argument("--apply", action="store_true", help="POST missing presets (and PUT updates only with --overwrite)")
    ap.add_argument("--overwrite", action="store_true", help="allow PUT updates to overwrite existing remote presets (default: insert missing presets only)")
    ap.add_argument("--diff", action="store_true", help="print unified diffs for create/update/skip_existing actions (including Params: diffs on --reset-params)")
    ap.add_argument("--only", action="append", default=[], help="filter by preset name or group (video|image|steering|auto_edit_2x|director|query_router)")
    ap.add_argument("--prefix", default=None, help="override target preset name prefix (defaults to H3_HEYLOOK_PRESET_PREFIX or none; e.g. h3app_)")
    ap.add_argument("--insert-md", default=None, help="path to a Markdown/text file to inject into each synced prompt")
    place_grp = ap.add_mutually_exclusive_group()
    place_grp.add_argument("--insert-marker", default=None, help="literal marker string in prompt to replace with --insert-md content")
    place_grp.add_argument("--insert-after", default=None, help="regex matching a paragraph to insert --insert-md after")
    place_grp.add_argument("--insert-before", default=None, help="regex matching a paragraph to insert --insert-md before")
    place_grp.add_argument("--insert-at", choices=_INSERT_AT_CHOICES, default=None, help="positional placement for --insert-md (top|bottom|after-first)")
    ap.add_argument("--insert-strict", action="store_true", help="error if --insert-marker/--insert-after/--insert-before (or default anchor) does not match")
    ap.add_argument("--reset-params", action="store_true", help="reset remote sampler params to sparse {} (inherit each model's heylook sampler cascade)")
    ap.add_argument("--list", action="store_true", help="list the tracked preset catalog offline and exit")
    args = ap.parse_args(argv)

    has_insert_opts = any(
        x is not None for x in (args.insert_marker, args.insert_after, args.insert_before, args.insert_at)
    ) or bool(args.insert_strict)
    if has_insert_opts and not args.insert_md:
        ap.error("--insert-marker/--insert-after/--insert-before/--insert-at/--insert-strict require --insert-md")

    eff_prefix = str(args.prefix if args.prefix is not None else _hc.resolve_heylook_preset_prefix()).strip()
    specs = filter_catalog(args.only or None)
    if args.list:
        for s in specs:
            tname = format_target_name(s.name, eff_prefix)
            print(f"{tname:<28} [{s.group:<12}] {s.rel_path} -- {s.description}")
        return 0

    insert_text = read_insert_md(args.insert_md) if args.insert_md else ""
    base_url = _hc.resolve_heylook_base_url(args.base_url)
    actions = execute_sync(
        base_url,
        specs,
        apply=bool(args.apply),
        reset_params=bool(args.reset_params),
        overwrite=bool(args.overwrite),
        prefix=args.prefix,
        insert_text=insert_text,
        insert_marker=args.insert_marker,
        insert_after=args.insert_after,
        insert_before=args.insert_before,
        insert_at=args.insert_at,
        insert_strict=bool(args.insert_strict),
    )

    counts = {"create": 0, "update": 0, "skip_existing": 0, "unchanged": 0}
    mode_label = "APPLIED" if args.apply else "DRY-RUN"
    for act in actions:
        counts[act.action] = counts.get(act.action, 0) + 1
        flags = [f"params={len(act.new_params)}"] if act.new_params else []
        flag_str = f" ({', '.join(flags)})" if flags else ""
        print(f"  {act.action:<13} {act.target_name:<28} <- {act.spec.rel_path}{flag_str}")
        if args.diff and act.diff_text:
            print(act.diff_text)

    print(
        f"\n[{mode_label}] create={counts['create']} update={counts['update']} "
        f"skip_existing={counts['skip_existing']} unchanged={counts['unchanged']} total={len(actions)}"
    )
    if counts["skip_existing"] > 0:
        print("  (pass --overwrite to update existing remote presets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
