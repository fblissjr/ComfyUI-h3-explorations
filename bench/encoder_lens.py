#!/usr/bin/env python3
"""Plan the encoder-lens depth sweep: which thoughts, layers and norm arms, and which rows each keeps.

What it does: builds the grid for the sweep that asks whether a layer below the one H3 was trained on
draws a hidden thought better (`h3_lens.py` has the method), tokenizes every prompt with H3's own
tokenizer, and prints the rows each prompt keeps, the arms, and how many encodes and renders the grid
costs. It runs on the CPU and loads no model.

    <comfy venv python> bench/encoder_lens.py plan
    <comfy venv python> bench/encoder_lens.py plan --json
    <comfy venv python> bench/encoder_lens.py census

`census` needs the card. It loads the encoder in this process, encodes every row once with every layer
captured, and measures what the sweep's design rests on: that the captured layers differ and the
trained one is the encoder's own output, how row 0's norm stands against the body's at each layer, that
row 0 is the same across rows of one format, and what one encode costs. It writes
`data/h3_lens_<date>/census.json` and renders nothing.

`census` has not run on the card yet (written 2026-12-03). `bench/check_h3_lens.py` runs its encoding
and measuring halves on a toy causal encoder with the real tokenizer; loading the real encoder and
taking the card are the parts no check reaches. The subcommand that renders is not written.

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
import asyncio
import datetime
import importlib
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _lib import COMFY, bootstrap, card_visible, gpu_gate, needs, server_memory_mode  # noqa: E402

#: The shipped text-to-image graph. The encoder file and its loader inputs are read from it, so the
#: lens runs the encoder the image model is shipped with.
IMAGE_GRAPH = REPO_DIR / "workflows" / "image" / "h3_image_t2i_api.json"

#: Row 0 of two prompts that share a first token is the same computation, so any difference is
#: arithmetic noise from the sequence length. reasoned: a difference this large against the row's own
#: norm would mean the encoder is not causal on this path, and the first-token rule would not hold.
ROW0_REL_TOLERANCE = 1e-2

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
    """The whole plan as data: depth, layers, rows, lens arms, label renders and the counts. CPU only."""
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


# ---------------------------------------------------------------------- on the card

def shipped_inputs(class_type: str) -> dict:
    """The inputs of the one node of `class_type` in the shipped image graph."""
    graph = json.loads(IMAGE_GRAPH.read_text())
    found = [node["inputs"] for node in graph.values() if node["class_type"] == class_type]
    if len(found) != 1:
        raise ValueError(f"{IMAGE_GRAPH.name} has {len(found)} {class_type} node(s); the lens reads exactly one")
    return found[0]


def take_the_card(job: str) -> None:
    """Pass the gate, then set core up in this process the way the server sets itself up.

    The gate is `bench/_lib/gpu_gate.py`: no peer job, the server idle and asked to unload, the job lock
    held until exit. The setup is the one `data/head_atlas_2026-11-27/run_av_lens_32b.py` ran with.
    """
    gpu_gate.refuse_if_peers()
    if gpu_gate.refuse_if_server_busy():
        gpu_gate.free_server()
    gpu_gate.hold_job_lock(job)
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    bootstrap(cpu=False)
    import comfy.cli_args as cli_args

    cli_args.args.mmap_torch_files = True
    cli_args.args.supports_fp8_compute = True
    cli_args.args.cuda_malloc = True
    cli_args.args.reserve_vram = 1.0
    server_memory_mode()
    importlib.import_module("cuda_malloc")
    needs("a CUDA device", card_visible())
    import nodes as comfy_nodes

    extra = COMFY / "extra_model_paths.yaml"
    if extra.is_file():
        importlib.import_module("utils.extra_config").load_extra_path_config(str(extra))
    asyncio.run(comfy_nodes.init_builtin_extra_nodes())
    if str(REPO_DIR) not in sys.path:
        sys.path.append(str(REPO_DIR))


def load_encoder():
    """H3's encoder as the shipped image graph loads it."""
    import h3_encoder_loader

    return h3_encoder_loader.MiniMaxH3EncoderLoader.execute(**shipped_inputs("MiniMaxH3EncoderLoader")).args[0]


def encode_rows(clip, thoughts: tuple[Thought, ...] = STAGE_A) -> tuple[list[dict], dict, dict]:
    """Encode every row once with every layer captured.

    Returns the rows (as `build_rows` gives them, with the encode time added), the trained
    conditioning per `(key, format)`, and the captured states per `(key, format)` as `{layer: rows}`.
    Refuses when the clip's token count is not the conditioning's length.
    """
    import h3_lens

    modules = h3_lens.encoder_layers(clip)
    depth = len(modules)

    def tokenize(text: str) -> list[int]:
        return h3_lens.token_ids(clip.tokenize(text)[TOKENIZER_KEY][0])

    rows = build_rows(thoughts, tokenize)
    layers = [*LAYERS_BELOW_TRAINED, depth]
    trained: dict = {}
    states: dict = {}
    for r in rows:
        tokens = clip.tokenize(r["prompt"])
        started = time.monotonic()
        with h3_lens.capture_layers(modules, layers) as got:
            cond = clip.encode_from_tokens_scheduled(tokens)
        r["encode_s"] = round(time.monotonic() - started, 3)
        if cond[0][0].shape[1] != r["n_tokens"]:
            raise ValueError(f"{r['key']}/{r['format']}: {r['n_tokens']} tokens but {cond[0][0].shape[1]} rows")
        trained[(r["key"], r["format"])] = cond
        states[(r["key"], r["format"])] = dict(got)
    return rows, trained, states


def measure(rows: list[dict], trained: dict, states: dict) -> dict:
    """What the sweep's design rests on, from one encode per row. Pure: no model, no card."""
    import torch

    import h3_lens

    depth = max(next(iter(states.values())))
    layers = sorted(next(iter(states.values())))
    per_row = []
    problems: list[str] = []
    for r in rows:
        who = (r["key"], r["format"])
        got, cond = states[who], trained[who][0][0]
        tap = got[depth].to(dtype=cond.dtype)
        tap_diff = float((tap - cond.to("cpu")).abs().max())
        tap_scale = float(cond.abs().max())
        if tap_diff > 1e-3 * tap_scale:
            problems.append(f"{who}: layer {depth}'s hook is not the encoder's output (max abs diff {tap_diff:.4g})")
        same = [(a, b) for a, b in zip(layers, layers[1:]) if torch.equal(got[a], got[b])]
        if same:
            problems.append(f"{who}: layers {same} are the same tensor, so the capture did not read different layers")
        per_row.append({
            "key": r["key"], "format": r["format"], "n_tokens": r["n_tokens"], "encode_s": r["encode_s"],
            "tap_max_abs_diff": tap_diff,
            "meta_keys": sorted(str(k) for k in (trained[who][0][1] or {})),
            "layers": {str(layer): h3_lens.row_norms(got[layer].float()) for layer in layers},
        })
    row0: dict = {}
    for fmt in FORMATS:
        members = [r["key"] for r in rows if r["format"] == fmt]
        if len(members) < 2:
            continue
        ref = states[(members[0], fmt)]
        row0[fmt] = {}
        for layer in layers:
            base = ref[layer][0, 0].float()
            worst = max(float((states[(k, fmt)][layer][0, 0].float() - base).abs().max()) for k in members[1:])
            rel = worst / max(float(base.abs().max()), 1e-12)
            row0[fmt][str(layer)] = {"max_abs_diff": worst, "relative": rel}
            if rel > ROW0_REL_TOLERANCE:
                problems.append(f"{fmt} L{layer}: row 0 differs across rows by {rel:.3g} of its size; the encoder is not causal here")
    return {"depth": depth, "layers": layers, "rows": per_row, "row0_across_rows": row0, "problems": problems}


def cmd_census(args: argparse.Namespace) -> int:
    take_the_card("encoder lens census")
    from make_attention_defaults_json import substrate

    started = time.monotonic()
    clip = load_encoder()
    rows, trained, states = encode_rows(clip)
    report = measure(rows, trained, states)
    times = [r["encode_s"] for r in rows]
    report.update({
        "encoder": shipped_inputs("MiniMaxH3EncoderLoader"),
        "encode_s": {"first_including_load": times[0], "median_after_first": round(statistics.median(times[1:]), 3)},
        "wall_s": round(time.monotonic() - started, 1),
        "substrate": substrate(),
    })
    out_dir = Path(args.out) if args.out else REPO_DIR / "data" / f"h3_lens_{datetime.date.today().isoformat()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "census.json").write_text(json.dumps(report, indent=2))

    print(f"depth {report['depth']}; encode {times[0]} s first (with the load), "
          f"{report['encode_s']['median_after_first']} s median after; wrote {out_dir / 'census.json'}")
    print()
    print("row-0 norm over the body's median norm, by layer")
    print(f"{'row':<18}{'format':<7}" + "".join(f"{'L' + str(layer):>8}" for layer in report["layers"]))
    for r in report["rows"]:
        print(f"{r['key']:<18}{r['format']:<7}"
              + "".join(f"{r['layers'][str(layer)]['row0_to_body_ratio']:>8.1f}" for layer in report["layers"]))
    print()
    print("body median norm, by layer")
    for r in report["rows"]:
        print(f"{r['key']:<18}{r['format']:<7}"
              + "".join(f"{r['layers'][str(layer)]['body_median_norm']:>8.1f}" for layer in report["layers"]))
    print()
    for fmt, by_layer in report["row0_across_rows"].items():
        worst = max(v["relative"] for v in by_layer.values())
        print(f"{fmt}: row 0 across rows differs by at most {worst:.2g} of its size")
    for problem in report["problems"]:
        print(f"FAIL  {problem}")
    return 1 if report["problems"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="print the grid, the rows each prompt keeps and the render count; CPU only")
    plan.add_argument("--json", action="store_true", help="print the plan as JSON instead of a table")
    plan.set_defaults(fn=cmd_plan)
    census = sub.add_parser("census", help="encode every row once and measure the layers; needs the card, renders nothing")
    census.add_argument("--out", help="folder for census.json; default data/h3_lens_<date>/")
    census.set_defaults(fn=cmd_census)
    args = parser.parse_args(argv)
    try:
        return int(args.fn(args))
    except (ValueError, gpu_gate.Refused) as exc:
        raise SystemExit(f"encoder_lens: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
