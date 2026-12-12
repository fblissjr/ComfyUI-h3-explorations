#!/usr/bin/env python3
"""Sync tracked `docs/system_prompts/` presets with `heylook` `/v1/presets` (3-way SHA-256 + `preset_id`).

Usage:
    <comfy-venv-python> bench/sync_heylook_presets.py --list
    <comfy-venv-python> bench/sync_heylook_presets.py --dry-run [--diff] [--prefix h3app_] [--insert-md path.md]
    <comfy-venv-python> bench/sync_heylook_presets.py --apply [--overwrite | --pull] [--prefix h3app_] [--only h3-video-ref2va,h3-image-edit] [--insert-md path.md] [--reset-params]

Catalog source of truth: `docs/system_prompts/presets.toml`.

3-way sync guarantees:
1. Untouched `local_ahead` presets roll forward automatically when tracked `.md` prompts change
   (disable with `--no-auto-update`).
2. User edits in `heylook`'s UI (`remote_ahead`, `conflict`, or empty-prompt override boxes)
   are preserved unless `--pull` (pull remote edits into local non-fenced `.md` files) or
   `--overwrite` (push repo prompts to server) is explicitly requested.
3. Renamed remote presets remain matched via tracked `preset_id` in gitignored
   `data/heylook_preset_sync_state.json`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import heylook_client as _hc  # noqa: E402
from heylook_presets import (  # noqa: E402
    DEFAULT_PRESET_PARAMS,
    DEFAULT_STATE_PATH,
    PRESET_CATALOG,
    PRESETS_MANIFEST,
    VALID_PRESET_PARAM_KEYS,
    PresetSeedRecord,
    PresetSpec,
    PresetSyncStateStore,
    SyncAction,
    _INSERT_AT_CHOICES,
    apply_sync,
    execute_sync,
    fetch_remote_presets,
    filter_catalog,
    format_external_key,
    format_target_name,
    inject_prompt_block,
    load_preset_catalog,
    parse_insert_at,
    plan_sync,
    read_insert_md,
    read_preset_prompt,
    read_spec_text,
    sanitize_preset_params,
    server_origin_key,
    sync_presets_against_server,
    sync_via_server_endpoint,
    validate_preset_params,
    write_preset_prompt,
)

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
    "execute_sync",
    "fetch_remote_presets",
    "filter_catalog",
    "format_external_key",
    "format_target_name",
    "inject_prompt_block",
    "load_preset_catalog",
    "main",
    "parse_insert_at",
    "plan_sync",
    "read_insert_md",
    "read_preset_prompt",
    "read_spec_text",
    "sanitize_preset_params",
    "server_origin_key",
    "sync_presets_against_server",
    "sync_via_server_endpoint",
    "validate_preset_params",
    "write_preset_prompt",
]


def _validate_insert_at_arg(raw: str) -> str:
    try:
        parse_insert_at(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return raw.strip().lower()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="", help="heylook server URL (defaults to H3_HEYLOOK_URL / h3.env)")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="plan only without writing (default)")
    mode_grp.add_argument("--apply", action="store_true", help="execute planned creates/updates/pulls and save sync baseline")
    ap.add_argument("--overwrite", action="store_true", help="allow PUT updates to overwrite remote edits/conflicts")
    ap.add_argument("--pull", action="store_true", help="pull remote edits back into non-fenced local docs/system_prompts/*.md files")
    ap.add_argument("--no-auto-update", action="store_true", help="do not auto-update untouched local_ahead presets unless --overwrite is passed")
    ap.add_argument("--state-file", default=str(DEFAULT_STATE_PATH), help="path to 3-way sync baseline JSON (pass 'none' for stateless)")
    ap.add_argument("--diff", action="store_true", help="print unified diffs for changed/conflicted/pulled presets")
    ap.add_argument("--only", action="append", default=[], help="filter by preset name or group (video|image|steering|auto_edit_2x|director|query_router)")
    ap.add_argument("--prefix", default=None, help="override target preset name prefix (defaults to H3_HEYLOOK_PRESET_PREFIX or none; e.g. h3app_)")
    ap.add_argument("--insert-md", default=None, help="path to a Markdown/text file to inject into each synced prompt")
    place_grp = ap.add_mutually_exclusive_group()
    place_grp.add_argument("--insert-marker", default=None, help="literal marker string in prompt to replace with --insert-md content")
    place_grp.add_argument("--insert-after", default=None, help="regex matching a paragraph to insert --insert-md after")
    place_grp.add_argument("--insert-before", default=None, help="regex matching a paragraph to insert --insert-md before")
    place_grp.add_argument(
        "--insert-at",
        type=_validate_insert_at_arg,
        default=None,
        metavar="POS",
        help="positional placement for --insert-md: top, bottom, after-first, or 1-based paragraph N / paragraph:N (1=top, 2=after-first)",
    )
    ap.add_argument("--insert-strict", action="store_true", help="error if --insert-marker/--insert-after/--insert-before (or default anchor) does not match")
    param_grp = ap.add_mutually_exclusive_group()
    param_grp.add_argument("--reset-params", action="store_true", help="reset remote sampler params to sparse {} (inherit each model's heylook sampler cascade)")
    param_grp.add_argument("--sync-params", action="store_true", help="push TOML-declared preset params on PUT --overwrite instead of leaving remote params untouched")
    ap.add_argument("--list", action="store_true", help="list the tracked preset catalog offline and exit")
    args = ap.parse_args(argv)

    has_insert_opts = any(
        x is not None for x in (args.insert_marker, args.insert_after, args.insert_before, args.insert_at)
    ) or bool(args.insert_strict)
    if has_insert_opts and not args.insert_md:
        ap.error("--insert-marker/--insert-after/--insert-before/--insert-at/--insert-strict require --insert-md")
    if args.pull and args.overwrite:
        ap.error("--pull and --overwrite are mutually exclusive")
    if args.pull and args.insert_md:
        ap.error("--pull cannot be combined with --insert-md")

    eff_prefix = str(args.prefix if args.prefix is not None else _hc.resolve_heylook_preset_prefix()).strip()
    specs = filter_catalog(args.only or None)
    if args.list:
        for s in specs:
            tname = format_target_name(s.name, eff_prefix)
            print(f"{tname:<28} [{s.group:<12}] {s.rel_path} -- {s.description}")
        return 0

    insert_text = read_insert_md(args.insert_md) if args.insert_md else ""
    base_url = _hc.resolve_heylook_base_url(args.base_url)
    raw_state = (args.state_file or "").strip()
    eff_state: str | None = None if raw_state.lower() in ("", "none") else raw_state
    actions = execute_sync(
        base_url,
        specs,
        apply=bool(args.apply),
        reset_params=bool(args.reset_params),
        sync_params=bool(args.sync_params),
        overwrite=bool(args.overwrite),
        auto_update=not bool(args.no_auto_update),
        pull=bool(args.pull),
        prefix=args.prefix,
        state_path=eff_state,
        insert_text=insert_text,
        insert_marker=args.insert_marker,
        insert_after=args.insert_after,
        insert_before=args.insert_before,
        insert_at=args.insert_at,
        insert_strict=bool(args.insert_strict),
        prefer_server_sync=not bool(args.insert_md),
    )

    counts: dict[str, int] = {}
    mode_label = "APPLIED" if args.apply else "DRY-RUN"
    for act in actions:
        counts[act.action] = counts.get(act.action, 0) + 1
        flags = [f"params={len(act.new_params)}"] if act.new_params else []
        if act.renamed and act.remote_name:
            flags.append(f"renamed->{act.remote_name}")
        flag_str = f" ({', '.join(flags)})" if flags else ""
        print(f"  {act.action:<16} {act.target_name:<28} <- {act.spec.rel_path}{flag_str}")
        if act.warning:
            print(f"    ! {act.warning}")
        if args.diff and act.diff_text:
            print(act.diff_text)

    ordered_keys = (
        "create",
        "update",
        "adopted_existing",
        "pull",
        "keep_remote",
        "conflict",
        "conflict_409",
        "skip_existing",
        "skip_pull_fenced",
        "unchanged",
    )
    summary = " ".join(
        f"{k}={counts.get(k, 0)}"
        for k in ordered_keys
        if k in counts or k in ("create", "update", "unchanged")
    )
    print(f"\n[{mode_label}] {summary} total={len(actions)}")
    if counts.get("skip_existing", 0) > 0 or counts.get("conflict", 0) > 0:
        print("  (pass --overwrite to push or --pull to save non-fenced remote edits locally)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
