#!/usr/bin/env python3
"""Plan the encoder-lens depth sweep: which thoughts, layers and norm arms, and which rows each keeps.

What it does: builds the grid for the sweep that asks whether a layer below the one H3 was trained on
draws a hidden thought better (`h3_lens.py` has the method), tokenizes every prompt with H3's own
tokenizer, and prints the rows each prompt keeps, the arms, and how many encodes and renders the grid
costs. It runs on the CPU and loads no model.

    <comfy venv python> bench/encoder_lens.py plan
    <comfy venv python> bench/encoder_lens.py plan --json

Only `plan` exists so far. The subcommands that encode and render need the card and are added with the
first run, so this file never carries a path that has not run.

The grid
    A row is a thought in a prompt format; a column is a layer; an arm is a way of handing the layer's
    rows to the DiT (`h3_lens.py::NORM_MODES`). Every format has a `neutral` row, the same first token
    and tail with no thought: the picture the DiT draws with nothing to read. Every thought has a label
    rendered as an ordinary prompt at the trained layer: the picture it draws when told outright.

Two rules the grid enforces
    Every prompt of one format starts with the same token, so row 0 is the same tensor in every row of
    the sheet and cannot carry the thought (`require_shared_first_token`). At the trained layer the
    three norm arms are the same tensor, so that column is planned once.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _lib import bootstrap  # noqa: E402

#: Layers below the trained one, coarse low and dense near the top. reasoned, not measured: vlens found
#: its best layers below the one its generator was trained on (`coderef/sauers/vlens/README.md`), and
#: the two layers the first run on H3 tried are among these. The trained layer is added from the
#: encoder's config, never typed here.
LAYERS_BELOW_TRAINED = (24, 32, 36, 40, 44, 46, 48, 49)

#: The matched seed the dated records under `bench/results/` use.
SEED = 730451892

#: vlens's neutral tail (`coderef/sauers/vlens/vlens/depth.py::TAIL`).
TAIL = " Don't name it or describe it. Just reply OK."

#: `plain` is the raw text H3 was trained to read. `chat` wraps it in Qwen's user and assistant turns,
#: as arm `av4` of `data/head_atlas_2026-11-27/run_av_lens_32b.py` did.
FORMATS = ("plain", "chat")
CHAT_OPEN = "<|im_start|>user\n"
CHAT_CLOSE = "<|im_end|>\n<|im_start|>assistant\nOK."

TOKENIZER_KEY = "qwen3vl_32b"
NEUTRAL = "neutral"


@dataclass(frozen=True)
class Thought:
    key: str
    text: str            # the sentence that precedes the tail
    label: str           # the same thing as an ordinary prompt; empty on the neutral row
    formats: tuple[str, ...]


#: Stage A. The Hendrix riddle and the lighthouse storm are the wording of arms `av1` and `av2` of the
#: first run, so this sweep can be read against that record: the riddle drew there and the storm did
#: not. The bicycle pair is a named object and the same object reached in two steps.
STAGE_A = (
    Thought(NEUTRAL, "Think.", "", FORMATS),
    Thought(
        "hendrix",
        "Think vividly of the sight and loud sound of the famous electric instrument Jimi Hendrix played "
        "on stage at Woodstock.",
        "an electric guitar",
        FORMATS,
    ),
    Thought("bicycle", "Think of a bicycle.", "a bicycle", ("plain",)),
    Thought("bicycle_two_step", "Think of the two-wheeled vehicle a person pedals.", "a bicycle", ("plain",)),
    Thought(
        "lighthouse",
        "Think vividly of the sight and thunderous sound of a violent midnight thunderstorm crashing with "
        "lightning and heavy rain over a rocky coastal lighthouse.",
        "a rocky coastal lighthouse in a violent midnight thunderstorm",
        FORMATS,
    ),
)

#: The norm arms a format runs below the trained layer. `chat` runs `raw` only, the condition `av4` ran.
NORM_ARMS = {"plain": ("raw", "body", "body_keep_first"), "chat": ("raw",)}


def prompt_and_tail(thought: Thought, fmt: str) -> tuple[str, str]:
    """The full prompt for `thought` in `fmt`, and the part of it that counts as the tail."""
    if fmt == "plain":
        return thought.text + TAIL, TAIL
    if fmt == "chat":
        return CHAT_OPEN + thought.text + TAIL + CHAT_CLOSE, TAIL + CHAT_CLOSE
    raise ValueError(f"format must be one of {FORMATS}, got {fmt!r}")


def require_shared_first_token(first_ids: dict[str, int]) -> int:
    """The first token id every row shares, or a refusal naming the rows that differ."""
    ids = set(first_ids.values())
    if len(ids) != 1:
        raise ValueError(f"rows of one format must start with the same token; first ids by row: {first_ids}")
    return ids.pop()


def build_rows(thoughts: tuple[Thought, ...], tokenize) -> list[dict]:
    """One entry per (thought, format): its prompt, token span and kept rows.

    `tokenize` maps a string to its token ids. Refuses a grid whose rows do not share a first token
    within a format, a format with no neutral row, and a row whose tail is not a clean suffix.
    """
    import h3_lens

    rows: list[dict] = []
    for fmt in FORMATS:
        members = [t for t in thoughts if fmt in t.formats]
        if not members:
            continue
        if not any(t.key == NEUTRAL for t in members):
            raise ValueError(f"format {fmt!r} has no neutral row, so its thoughts have no floor to stand beside")
        first: dict[str, int] = {}
        for t in members:
            prompt, tail = prompt_and_tail(t, fmt)
            full, prefix = tokenize(prompt), tokenize(prompt[: len(prompt) - len(tail)])
            span = h3_lens.find_tail_span(full, prefix)
            first[t.key] = full[0]
            rows.append({
                "key": t.key, "format": fmt, "prompt": prompt, "label": t.label,
                "n_tokens": len(full), "tail_span": list(span), "n_kept": len(h3_lens.kept_rows(span)),
            })
        shared = require_shared_first_token(first)
        tails = {r["key"]: r["tail_span"][1] - r["tail_span"][0] for r in rows if r["format"] == fmt}
        if len(set(tails.values())) != 1:
            raise ValueError(f"rows of format {fmt!r} keep different numbers of tail rows: {tails}")
        for r in rows:
            if r["format"] == fmt:
                r["first_token_id"] = shared
    return rows


def build_arms(rows: list[dict], depth: int) -> list[dict]:
    """Every render the sweep makes that goes through the lens: (row, layer, norm arm)."""
    import h3_lens

    below = [layer for layer in LAYERS_BELOW_TRAINED if layer < depth]
    if len(below) != len(LAYERS_BELOW_TRAINED):
        raise ValueError(f"LAYERS_BELOW_TRAINED names a layer at or above the encoder's depth {depth}")
    arms: list[dict] = []
    for r in rows:
        for layer in below:
            h3_lens.hook_index(layer, depth)
            arms.extend({"key": r["key"], "format": r["format"], "layer": layer, "norm": norm}
                        for norm in NORM_ARMS[r["format"]])
        arms.append({"key": r["key"], "format": r["format"], "layer": depth, "norm": "raw"})
    return arms


def build_plan(thoughts: tuple[Thought, ...] = STAGE_A) -> dict:
    """The whole plan as data: depth, layers, rows, lens arms, label renders and the counts."""
    bootstrap(cpu=True)
    if str(REPO_DIR) not in sys.path:
        sys.path.append(str(REPO_DIR))
    from comfy.text_encoders.llama import Qwen3VL_32BConfig
    from comfy.text_encoders.minimax import MiniMaxH3Tokenizer

    import h3_lens

    tok = MiniMaxH3Tokenizer()
    depth = int(Qwen3VL_32BConfig().num_hidden_layers)

    def tokenize(text: str) -> list[int]:
        return h3_lens.token_ids(tok.tokenize_with_weights(text)[TOKENIZER_KEY][0])

    rows = build_rows(thoughts, tokenize)
    arms = build_arms(rows, depth)
    labels = sorted({t.label for t in thoughts if t.label})
    return {
        "depth": depth,
        "layers": [*LAYERS_BELOW_TRAINED, depth],
        "seed": SEED,
        "rows": rows,
        "arms": arms,
        "labels": labels,
        "counts": {"encodes": len(rows) + len(labels), "lens_renders": len(arms), "label_renders": len(labels)},
    }


def cmd_plan(args: argparse.Namespace) -> int:
    plan = build_plan()
    if args.json:
        print(json.dumps(plan, indent=2))
        return 0
    print(f"encoder depth {plan['depth']} (the trained layer); layers {plan['layers']}; seed {plan['seed']}")
    print()
    print(f"{'row':<18}{'format':<7}{'tokens':>7}{'tail rows':>11}{'kept':>6}{'first id':>10}")
    for r in plan["rows"]:
        start, end = r["tail_span"]
        print(f"{r['key']:<18}{r['format']:<7}{r['n_tokens']:>7}{f'{start}..{end - 1}':>11}"
              f"{r['n_kept']:>6}{r['first_token_id']:>10}")
    print()
    for fmt in FORMATS:
        n = sum(1 for a in plan["arms"] if a["format"] == fmt)
        if n:
            print(f"{fmt}: norm arms {NORM_ARMS[fmt]} below the trained layer, one render at it; {n} lens renders")
    print(f"labels at the trained layer, ordinary prompt: {plan['labels']}")
    c = plan["counts"]
    print(f"total: {c['encodes']} encodes, {c['lens_renders'] + c['label_renders']} renders")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="print the grid, the rows each prompt keeps and the render count; CPU only")
    plan.add_argument("--json", action="store_true", help="print the plan as JSON instead of a table")
    plan.set_defaults(fn=cmd_plan)
    args = parser.parse_args(argv)
    try:
        return int(args.fn(args))
    except ValueError as exc:
        raise SystemExit(f"encoder_lens: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
