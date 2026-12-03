#!/usr/bin/env python3
"""Plan, measure and draw the encoder-lens depth sweep: thoughts, layers and norm arms on H3's image model.

What it does: builds the grid for the sweep that asks whether a layer below the one H3 was trained on
draws a hidden thought better (`h3_lens.py` has the method). `plan` tokenizes every prompt with H3's
own tokenizer and prints the rows each prompt keeps, the arms, and how many encodes and renders the
grid costs; it runs on the CPU and loads no model. `census` and `render` run the grid on the card.

    <comfy venv python> bench/encoder_lens.py plan
    <comfy venv python> bench/encoder_lens.py plan --json
    <comfy venv python> bench/encoder_lens.py census
    <comfy venv python> bench/encoder_lens.py render --stage preflight
    <comfy venv python> bench/encoder_lens.py render --stage a --dry-run
    <comfy venv python> bench/encoder_lens.py render --stage a
    <comfy venv python> bench/encoder_lens.py sheet --stage a

`census` needs the card. It loads the encoder in this process, encodes every row once with every layer
captured, and measures what the sweep's design rests on: that the captured layers differ and the
trained one is the encoder's own output, how row 0 stands against the body at each layer, that row 0
is the same across rows of one format, and what one encode costs. It writes
`data/h3_lens_<date>/census.json` and renders nothing. First run on the card: 2026-12-03, by the owner.

`render` needs the card. It runs the census first and stops if that finds a problem, then draws the
stage's pictures with the models, sampler and sigmas of the shipped image graph (`IMAGE_GRAPH`), the
conditioning swapped for the lens's. `preflight` draws three conditions at two sizes, to time a render
and to show whether the small size draws the same subject as the large one. `a` is the grid `plan`
prints, at the small size. Pictures go under `$H3_OUTPUT_DIR/Image/<run>/<stage>/`, the record to
`data/<run>/<stage>.json`, written after every picture. A picture already on disk and in the record is
skipped, so a stopped run resumes; the run stops by itself, between pictures, when `:8188` takes a
prompt. `--dry-run` lists the pictures on the CPU and, when the run has a pre-flight record, how long
they should take.

`sheet` lays a stage's pictures out for the eye, on the CPU: for stage `a` one sheet per norm arm
(a row per thought, a column per layer) and one per thought (each arm above the same arm with nothing
to read), every sheet ending in the column drawn from the label. Heads sit outside the tiles and
nothing is drawn on them; a picture not drawn yet is an empty frame. Sheets go under
`$H3_OUTPUT_DIR/Image/<run>/sheets/`.

`render` has not run on the card (written 2026-12-03). `bench/check_h3_lens.py` runs the job list, the
graph guard and the conditioning each job is handed, on a toy encoder; loading the DiT, sampling,
decoding and saving are the parts no check reaches.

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
import gc
import importlib
import json
import os
import re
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

#: The matched seed the dated records under `data/results/records/` use.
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


def build_plan(thoughts: tuple[Thought, ...] = STAGE_A, *, booted: bool = False) -> dict:
    """The whole plan as data: depth, layers, rows, lens arms, label renders and the counts.

    Loads no model. It boots core on its CPU path, which cannot be undone in a process, so a caller
    that has already taken the card passes `booted=True`.
    """
    if not booted:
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


def encode_rows(clip, thoughts: tuple[Thought, ...] = STAGE_A, encode=None) -> tuple[list[dict], dict, dict]:
    """Encode every row once with every layer captured.

    `encode` maps a prompt to its conditioning; on the card it is core's image conditioning node
    (`image_conditioning`), and left out it is the clip's own tokenize and encode. Returns the rows (as
    `build_rows` gives them, with the encode time added), the trained conditioning per `(key, format)`,
    and the captured states per `(key, format)` as `{layer: rows}`. Refuses when the clip's token count
    is not the conditioning's length.
    """
    import h3_lens

    modules = h3_lens.encoder_layers(clip)
    depth = len(modules)

    def tokenize(text: str) -> list[int]:
        return h3_lens.token_ids(clip.tokenize(text)[TOKENIZER_KEY][0])

    if encode is None:
        def encode(prompt: str):
            return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))

    rows = build_rows(thoughts, tokenize)
    layers = [*LAYERS_BELOW_TRAINED, depth]
    trained: dict = {}
    states: dict = {}
    for r in rows:
        started = time.monotonic()
        with h3_lens.capture_layers(modules, layers) as got:
            cond = encode(r["prompt"])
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
        top = got[depth][0].double()
        by_layer = {}
        for layer in layers:
            # size (`row_norms`) and direction: how far each layer's rows point away from the trained
            # layer's rows for the same tokens. Row 0 is the first token's row, the body is the rest.
            cos = torch.nn.functional.cosine_similarity(got[layer][0].double(), top, dim=-1)
            by_layer[str(layer)] = {
                **h3_lens.row_norms(got[layer].float()),
                "row0_cos_to_trained": float(cos[0]),
                "body_median_cos_to_trained": float(cos[1:].median()),
            }
        per_row.append({
            "key": r["key"], "format": r["format"], "n_tokens": r["n_tokens"], "encode_s": r["encode_s"],
            "tap_max_abs_diff": tap_diff,
            "meta_keys": sorted(str(k) for k in (trained[who][0][1] or {})),
            "layers": by_layer,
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


def run_node(name: str, **inputs) -> tuple:
    """Call a registered node with `inputs` and return its outputs, as the executor would hand them on."""
    import nodes as comfy_nodes

    cls = comfy_nodes.NODE_CLASS_MAPPINGS[name]
    out = cls.execute(**inputs) if hasattr(cls, "define_schema") else getattr(cls(), cls.FUNCTION)(**inputs)
    return tuple(getattr(out, "args", out))


def image_conditioning(clip, vae, prompt: str, width: int, height: int) -> tuple:
    """Core's image conditioning node on a text-only prompt: the conditioning and the empty latent.

    This is node 5 of the shipped graph, so the trained layer's column and the label pictures are the
    shipped path and nothing else. With no picture wired the node does not read `vae`.
    """
    positive, latent = run_node("MiniMaxH3ImageConditioning", clip=clip, vae=vae, prompt=prompt,
                                width=width, height=height)
    return positive, latent


def default_run() -> str:
    """The dated folder name a run writes under, in `data/` and under the output folder."""
    return f"h3_lens_{datetime.date.today().isoformat()}"


def code_stamp() -> dict:
    """This pack's commit and the hashes of the two files that decide what was drawn."""
    from _lib.code_stamp import writer_stamp

    return writer_stamp(__file__, extra_scripts=("h3_lens.py",))


def take_census(clip, encode, data_dir: Path) -> tuple[list[dict], dict, dict, dict]:
    """Encode every row, measure, and write `census.json` under `data_dir`. Returns rows, conditionings,
    captured states and the report; the caller decides what a problem in the report stops."""
    from make_attention_defaults_json import substrate

    started = time.monotonic()
    rows, trained, states = encode_rows(clip, encode=encode)
    report = measure(rows, trained, states)
    times = [r["encode_s"] for r in rows]
    report.update({
        "encoder": shipped_inputs("MiniMaxH3EncoderLoader"),
        "conditioning_from": "MiniMaxH3ImageConditioning",
        "encode_s": {"first_including_load": times[0], "median_after_first": round(statistics.median(times[1:]), 3)},
        "wall_s": round(time.monotonic() - started, 1),
        "code": code_stamp(),
        "substrate": substrate(),  # its git_commit is ComfyUI's; this pack's is under "code"
    })
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "census.json").write_text(json.dumps(report, indent=2))
    return rows, trained, states, report


def cmd_census(args: argparse.Namespace) -> int:
    take_the_card("encoder lens census")
    clip = load_encoder()
    width, height = canvas(stage_megapixels()[0])
    out_dir = Path(args.out) if args.out else REPO_DIR / "data" / default_run()
    _rows, _trained, _states, report = take_census(
        clip, lambda prompt: image_conditioning(clip, None, prompt, width, height)[0], out_dir)

    print(f"depth {report['depth']}; encode {report['encode_s']['first_including_load']} s first (with the load), "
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
    print("cosine to the trained layer's rows, by layer: row 0 / body median")
    for r in report["rows"]:
        print(f"{r['key']:<18}{r['format']:<7}" + "".join(
            f"{r['layers'][str(layer)]['row0_cos_to_trained']:>5.2f}/{r['layers'][str(layer)]['body_median_cos_to_trained']:<5.2f}"
            for layer in report["layers"]))
    print()
    for fmt, by_layer in report["row0_across_rows"].items():
        worst = max(v["relative"] for v in by_layer.values())
        print(f"{fmt}: row 0 across rows differs by at most {worst:.2g} of its size")
    for problem in report["problems"]:
        print(f"FAIL  {problem}")
    return 1 if report["problems"] else 0


# ---------------------------------------------------------------------- renders

STAGES = ("preflight", "a")

#: Every tile is square: the size core's node falls back to with no picture and no size wired.
TILE_SHAPE = "1:1"

#: The thought the pre-flight draws, beside the floor and its own label.
PREFLIGHT_THOUGHT = "hendrix"

#: Tiles are judged on what they depict, so they are kept as JPEG at this quality, not as PNG.
JPEG_QUALITY = 95

#: The node classes of the shipped image graph, each once. `render` wires these by hand, so a graph with
#: any other set has changed since this was written and the render path must be re-read against it.
GRAPH_CLASSES = frozenset({
    "UNETLoader", "ModelAttentionBackend", "MiniMaxH3EncoderLoader", "VAELoader", "MiniMaxH3ImageSize",
    "MiniMaxH3ImageConditioning", "RandomNoise", "KSamplerSelect", "ManualSigmas", "BasicGuider",
    "SamplerCustomAdvanced", "VAEDecode", "MiniMaxH3ImageDownscale", "PreviewImage",
})


def require_known_graph(graph: dict | None = None) -> dict:
    """The shipped image graph, or a refusal when its nodes are not the ones `render` wires."""
    graph = json.loads(IMAGE_GRAPH.read_text()) if graph is None else graph
    seen = sorted(node["class_type"] for node in graph.values())
    if seen != sorted(GRAPH_CLASSES):
        added = sorted(set(seen) - GRAPH_CLASSES) + sorted({c for c in seen if seen.count(c) > 1})
        gone = sorted(GRAPH_CLASSES - set(seen))
        raise ValueError(
            f"{IMAGE_GRAPH.name} is not the graph the lens renders with (new or repeated: {added}; "
            f"missing: {gone}). Re-read `render_jobs` against it and update GRAPH_CLASSES.")
    return graph


def shipped_literals(class_type: str) -> dict:
    """The widget values of the one node of `class_type` in the shipped graph, links left out."""
    return {k: v for k, v in shipped_inputs(class_type).items() if not isinstance(v, list)}


def stage_megapixels() -> tuple[float, float]:
    """The small size the grid runs at and the size the shipped graph generates at."""
    from workflows import h3_config

    return float(h3_config.H3_IMAGE_MIN_GENERATION_MEGAPIXELS), float(h3_config.H3_IMAGE_MEGAPIXELS)


def canvas(megapixels: float) -> tuple[int, int]:
    """Width and height the shipped size node gives a square tile generated and kept at `megapixels`."""
    import h3_image_nodes

    width, height, keep_w, keep_h = h3_image_nodes.resolve_canvas_and_target_size(
        megapixels, TILE_SHAPE, None, generate_megapixels=megapixels)
    if (width, height) != (keep_w, keep_h):
        raise ValueError(f"{megapixels:g} megapixels would be generated at {width}x{height} and shrunk; "
                         "the lens keeps the size it generates")
    return width, height


def _lens_job(key: str, fmt: str, layer: int, norm: str, megapixels: float) -> dict:
    return {"name": f"{key}_{fmt}_L{layer:02d}_{norm}_{megapixels:g}mp", "kind": "lens", "key": key,
            "format": fmt, "layer": layer, "norm": norm, "megapixels": megapixels}


def _label_job(label: str, megapixels: float) -> dict:
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return {"name": f"label_{slug}_{megapixels:g}mp", "kind": "label", "label": label, "megapixels": megapixels}


def build_jobs(plan: dict, stage: str, megapixels: float | None = None) -> list[dict]:
    """The pictures a stage draws, in drawing order, each with a unique name.

    `preflight`: the floor, one thought and that thought's label, all at the trained layer, at the small
    size and at the shipped one. `a`: the labels, then every lens arm of the plan from the trained
    layer down, so a run that stops early leaves whole columns.
    """
    small, large = stage_megapixels()
    depth = plan["depth"]
    if stage == "preflight":
        if megapixels is not None:
            raise ValueError("the pre-flight draws at both sizes; --megapixels is for stage a")
        label = next(r["label"] for r in plan["rows"] if r["key"] == PREFLIGHT_THOUGHT)
        jobs = [job for mp in (small, large) for job in (
            _lens_job(NEUTRAL, "plain", depth, "raw", mp),
            _lens_job(PREFLIGHT_THOUGHT, "plain", depth, "raw", mp),
            _label_job(label, mp),
        )]
    elif stage == "a":
        mp = small if megapixels is None else float(megapixels)
        order = {(r["key"], r["format"]): i for i, r in enumerate(plan["rows"])}
        arms = sorted(plan["arms"], key=lambda a: (-a["layer"], order[(a["key"], a["format"])]))
        jobs = [_label_job(label, mp) for label in plan["labels"]]
        jobs += [_lens_job(a["key"], a["format"], a["layer"], a["norm"], mp) for a in arms]
    else:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    names = [job["name"] for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError(f"two pictures of stage {stage!r} share a name")
    return jobs


def job_conditioning(job: dict, rows: list[dict], trained: dict, states: dict, labels: dict) -> list:
    """The conditioning one picture is drawn from: a label's own, or a row read through the lens."""
    import h3_lens

    if job["kind"] == "label":
        return labels[job["label"]]
    who = (job["key"], job["format"])
    span = next(tuple(r["tail_span"]) for r in rows if (r["key"], r["format"]) == who)
    return h3_lens.lens_conditioning(trained[who], states[who][job["layer"]], span, job["norm"])


def seconds_per_picture(record: dict, megapixels: float) -> float | None:
    """Median wall seconds of a record's pictures at `megapixels`, the run's first left out; None if none."""
    took = [r["wall_s"] for r in record.get("renders", {}).values()
            if r["megapixels"] == megapixels and not r.get("first_of_run")]
    return statistics.median(took) if took else None


def _read_record(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def _write_record(path: Path, record: dict) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(record, indent=2))
    os.replace(part, path)


def _unload_all() -> None:
    import comfy.model_management as mm

    mm.unload_all_models()
    mm.cleanup_models_gc()
    gc.collect()
    mm.soft_empty_cache()


def _save_tile(image, path: Path) -> None:
    import torch
    from PIL import Image

    pixels = (image[0].detach().float().clamp(0.0, 1.0) * 255.0).round().to("cpu", dtype=torch.uint8).numpy()
    part = path.with_suffix(".part")
    Image.fromarray(pixels).save(part, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    os.replace(part, path)


def cmd_render(args: argparse.Namespace) -> int:
    require_known_graph()
    run = args.run or default_run()
    data_dir = REPO_DIR / "data" / run
    record_path = data_dir / f"{args.stage}.json"

    if args.dry_run:
        jobs = build_jobs(build_plan(), args.stage, args.megapixels)
        preflight = _read_record(data_dir / "preflight.json")
        print(f"stage {args.stage}: {len(jobs)} pictures")
        for mp in sorted({job["megapixels"] for job in jobs}):
            n = sum(1 for job in jobs if job["megapixels"] == mp)
            width, height = canvas(mp)
            each = seconds_per_picture(preflight, mp)
            if each:
                cost = f"about {n * each / 60.0:.0f} min at {each:.1f} s each (data/{run}/preflight.json)"
            elif preflight:
                # a run's first picture carries the model load, so it is not a price for the rest
                cost = (f"data/{run}/preflight.json has no picture at this size after a run's first, "
                        "so no time estimate; finish the pre-flight")
            else:
                cost = f"no pre-flight record under data/{run}/, so no time estimate"
            print(f"  {n} at {width}x{height}: {cost}")
        if args.verbose:
            for job in jobs:
                print(f"  {job['name']}")
        return 0

    out_root = os.environ.get("H3_OUTPUT_DIR")
    if not out_root or not Path(out_root).is_dir():
        raise ValueError("$H3_OUTPUT_DIR is not a folder; the pictures have nowhere to go (h3.env)")
    media_rel = Path("Image") / run / args.stage
    media_dir = Path(out_root) / media_rel

    take_the_card(f"encoder lens {args.stage}")
    import torch

    plan = build_plan(booted=True)
    jobs = build_jobs(plan, args.stage, args.megapixels)
    record = _read_record(record_path)
    done = record.get("renders", {})
    todo = [job for job in jobs
            if args.redo or not (job["name"] in done and (media_dir / f"{job['name']}.jpg").is_file())]
    print(f"stage {args.stage}: {len(jobs)} pictures, {len(jobs) - len(todo)} already drawn, {len(todo)} to draw",
          flush=True)
    if not todo:
        return 0
    media_dir.mkdir(parents=True, exist_ok=True)

    # 1. the encoder: every row once with every layer captured, the labels, and an empty latent per size
    sizes = {mp: canvas(mp) for mp in sorted({job["megapixels"] for job in todo})}
    first_w, first_h = next(iter(sizes.values()))
    clip = load_encoder()
    vae = run_node("VAELoader", **shipped_literals("VAELoader"))[0]

    def encode(prompt: str):
        return image_conditioning(clip, vae, prompt, first_w, first_h)[0]

    rows, trained, states, census = take_census(clip, encode, data_dir)
    if census["problems"]:
        raise ValueError("the census found a problem, so nothing was drawn: " + "; ".join(census["problems"]))
    labels = {label: encode(label) for label in sorted({job["label"] for job in todo if job["kind"] == "label"})}
    latents = {mp: image_conditioning(clip, vae, plan["labels"][0], width, height)[1]
               for mp, (width, height) in sizes.items()}
    for job in todo:
        # every picture's conditioning is built once here, so a row the lens cannot slice stops the run
        # before the encoder is dropped and the DiT loaded, not at its turn in the loop
        job_conditioning(job, rows, trained, states, labels)
    print(f"encoded {len(rows)} rows and {len(labels)} labels; census clean; {len(todo)} conditionings build",
          flush=True)
    del clip
    _unload_all()

    # 2. the shipped graph's model, sampler and sigmas
    unet = run_node("UNETLoader", **shipped_literals("UNETLoader"))[0]
    model = run_node("ModelAttentionBackend", model=unet, **shipped_literals("ModelAttentionBackend"))[0]
    sampler = run_node("KSamplerSelect", **shipped_literals("KSamplerSelect"))[0]
    sigmas = run_node("ManualSigmas", **shipped_literals("ManualSigmas"))[0]

    from make_attention_defaults_json import substrate

    record.update({
        "stage": args.stage, "seed": SEED, "graph": str(IMAGE_GRAPH.relative_to(REPO_DIR)),
        "media": f"$H3_OUTPUT_DIR/{media_rel}", "tile": {"shape": TILE_SHAPE, "jpeg_quality": JPEG_QUALITY},
        "models": {name: shipped_literals(name) for name in (
            "UNETLoader", "ModelAttentionBackend", "MiniMaxH3EncoderLoader", "VAELoader", "KSamplerSelect",
            "ManualSigmas")},
        "rows": rows, "code": code_stamp(), "substrate": substrate(),
    })
    record.setdefault("renders", {})

    # 3. one picture per job
    stopped = ""
    for n, job in enumerate(todo):
        queue = gpu_gate.server_queue()
        if queue and sum(queue):
            stopped = f":8188 took a prompt (running, pending = {queue}); stopped to leave it the card"
            break
        started = time.monotonic()
        cond = job_conditioning(job, rows, trained, states, labels)
        with torch.no_grad():
            noise = run_node("RandomNoise", noise_seed=SEED)[0]
            guider = run_node("BasicGuider", model=model, conditioning=cond)[0]
            sampled = run_node("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler,
                               sigmas=sigmas, latent_image=latents[job["megapixels"]])[0]
            sample_s = time.monotonic() - started
            image = run_node("VAEDecode", samples=sampled, vae=vae)[0]
        width, height = sizes[job["megapixels"]]
        if tuple(image.shape[1:3]) != (height, width):
            raise ValueError(f"{job['name']}: decoded {tuple(image.shape)} for a {width}x{height} canvas")
        _save_tile(image, media_dir / f"{job['name']}.jpg")
        wall_s = time.monotonic() - started
        record["renders"][job["name"]] = {
            **job, "file": f"{job['name']}.jpg", "width": width, "height": height,
            "rows_drawn": int(cond[0][0].shape[1]), "sample_s": round(sample_s, 2), "wall_s": round(wall_s, 2),
            "first_of_run": n == 0, "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        _write_record(record_path, record)
        print(f"[{n + 1}/{len(todo)}] {job['name']}: {wall_s:.1f} s ({sample_s:.1f} s sampling)", flush=True)
        del sampled, image, guider, cond

    drawn = sum(1 for job in jobs if job["name"] in record["renders"])
    print(f"{drawn}/{len(jobs)} pictures of stage {args.stage} are drawn; record {record_path.relative_to(REPO_DIR)}; "
          f"pictures under $H3_OUTPUT_DIR/{media_rel}")
    if stopped:
        print(f"{stopped}. Run the same command again to draw the rest.")
        return 3
    return 0


# ---------------------------------------------------------------------- sheets

#: Side of a tile on a sheet, in pixels. reasoned: wide enough to tell a guitar from a bicycle, small
#: enough that a row of every layer fits a screen.
SHEET_CELL = 256
SHEET_GAP = 4
LABEL_COLUMN = "told outright"
FLOOR = "nothing to read"


def sheet_layouts(plan: dict, stage: str, megapixels: float | None = None) -> list[dict]:
    """The sheets a stage is read from: each a name, a title, column heads, row heads and a grid of
    picture names (`build_jobs` names), `None` where a cell is empty by design."""
    small, large = stage_megapixels()
    depth, layers = plan["depth"], plan["layers"]
    label_of = {r["key"]: r["label"] for r in plan["rows"]}
    if stage == "preflight":
        heads, cells = [], []
        for mp in (small, large):
            heads.append("{}x{}".format(*canvas(mp)))
            cells.append([_lens_job(NEUTRAL, "plain", depth, "raw", mp)["name"],
                          _lens_job(PREFLIGHT_THOUGHT, "plain", depth, "raw", mp)["name"],
                          _label_job(label_of[PREFLIGHT_THOUGHT], mp)["name"]])
        return [{
            "name": "sizes", "rows": heads, "cells": cells,
            "title": f"pre-flight, seed {plan['seed']}: the same three conditions at the small size and the shipped one",
            "cols": [FLOOR, f"{PREFLIGHT_THOUGHT}, read at L{depth}", LABEL_COLUMN],
        }]
    if stage != "a":
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")

    mp = small if megapixels is None else float(megapixels)

    def lens(key: str, fmt: str, norm: str) -> list:
        # at the trained layer every norm arm is the same tensor, drawn once under `raw`
        return [_lens_job(key, fmt, layer, norm if layer < depth else "raw", mp)["name"] for layer in layers]

    def told(key: str) -> str | None:
        return _label_job(label_of[key], mp)["name"] if label_of[key] else None

    cols = [f"L{layer}" for layer in layers] + [LABEL_COLUMN]
    keys_of = {fmt: [r["key"] for r in plan["rows"] if r["format"] == fmt] for fmt in FORMATS}
    sheets = []
    for fmt in FORMATS:
        for norm in NORM_ARMS[fmt] if keys_of[fmt] else ():
            sheets.append({
                "name": f"arm_{fmt}_{norm}", "cols": cols, "rows": keys_of[fmt],
                "cells": [lens(key, fmt, norm) + [told(key)] for key in keys_of[fmt]],
                "title": f"{fmt} prompts, norm arm {norm}, seed {plan['seed']}: a row per thought, a column per "
                         f"layer (L{depth} is the trained one)",
            })
    for key in dict.fromkeys(r["key"] for r in plan["rows"] if r["key"] != NEUTRAL):
        heads, cells = [], []
        for fmt in FORMATS:
            for norm in NORM_ARMS[fmt] if key in keys_of[fmt] else ():
                heads += [f"{key}  {fmt}/{norm}", f"{FLOOR}  {fmt}/{norm}"]
                cells += [lens(key, fmt, norm) + [told(key)], lens(NEUTRAL, fmt, norm) + [None]]
        sheets.append({
            "name": f"thought_{key}", "cols": cols, "rows": heads, "cells": cells,
            "title": f"{key}, seed {plan['seed']}: each arm above the same arm with {FLOOR}",
        })
    return sheets


def draw_sheet(layout: dict, tile_dir: Path, out_path: Path, cell: int = SHEET_CELL) -> dict:
    """Lay a layout's pictures out on one image and save it. Heads sit outside the tiles.

    A picture not on disk is an empty frame, and a cell that is empty by design stays background.
    Returns the count of pictures not on disk and where the grid sits (`origin`, `pitch`).
    """
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=16)
    ink, faint, paper = (235, 235, 235), (110, 110, 110), (24, 24, 24)
    pitch = cell + SHEET_GAP
    left = 16 + max(int(font.getlength(head)) for head in layout["rows"])
    top = 56
    width = max(left + pitch * len(layout["cols"]), 16 + int(font.getlength(layout["title"])))
    sheet = Image.new("RGB", (width, top + pitch * len(layout["rows"])), paper)
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), layout["title"], fill=ink, font=font)
    for c, head in enumerate(layout["cols"]):
        draw.text((left + c * pitch + 2, 32), head, fill=ink, font=font)
    missing = 0
    for r, head in enumerate(layout["rows"]):
        y = top + r * pitch
        draw.text((8, y + cell // 2 - 8), head, fill=ink, font=font)
        for c, name in enumerate(layout["cells"][r]):
            if name is None:
                continue
            x = left + c * pitch
            path = tile_dir / f"{name}.jpg"
            if not path.is_file():
                missing += 1
                draw.rectangle((x, y, x + cell - 1, y + cell - 1), outline=faint)
                continue
            with Image.open(path) as tile:
                tile.draft("RGB", (cell, cell))
                sheet.paste(tile.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=92)
    return {"missing": missing, "origin": (left, top), "pitch": pitch}


def cmd_sheet(args: argparse.Namespace) -> int:
    run = args.run or default_run()
    out_root = os.environ.get("H3_OUTPUT_DIR")
    if not out_root or not Path(out_root).is_dir():
        raise ValueError("$H3_OUTPUT_DIR is not a folder; there are no pictures to lay out (h3.env)")
    media = Path("Image") / run
    tile_dir = Path(out_root) / media / args.stage
    if not tile_dir.is_dir():
        raise ValueError(f"no pictures under $H3_OUTPUT_DIR/{media / args.stage}; "
                         f"`render --stage {args.stage}` draws them")
    for layout in sheet_layouts(build_plan(), args.stage, args.megapixels):
        rel = media / "sheets" / f"{args.stage}_{layout['name']}.jpg"
        drawn = draw_sheet(layout, tile_dir, Path(out_root) / rel, args.cell)
        note = f"; {drawn['missing']} pictures not drawn yet" if drawn["missing"] else ""
        print(f"$H3_OUTPUT_DIR/{rel}: {len(layout['rows'])} rows by {len(layout['cols'])} columns{note}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="print the grid, the rows each prompt keeps and the render count; CPU only")
    plan.add_argument("--json", action="store_true", help="print the plan as JSON instead of a table")
    plan.set_defaults(fn=cmd_plan)
    census = sub.add_parser("census", help="encode every row once and measure the layers; needs the card, renders nothing")
    census.add_argument("--out", help="folder for census.json; default data/h3_lens_<date>/")
    census.set_defaults(fn=cmd_census)
    render = sub.add_parser("render", help="draw a stage's pictures; needs the card")
    render.add_argument("--stage", required=True, choices=STAGES)
    render.add_argument("--run", help="dated folder name under data/ and the output folder; default h3_lens_<today>")
    render.add_argument("--megapixels", type=float, help="stage a only: tile size, default the smallest the config allows")
    render.add_argument("--dry-run", action="store_true", help="list the pictures and the time estimate; CPU only")
    render.add_argument("--verbose", action="store_true", help="with --dry-run, name every picture")
    render.add_argument("--redo", action="store_true", help="draw pictures again that are already on disk")
    render.set_defaults(fn=cmd_render)
    sheet = sub.add_parser("sheet", help="lay a stage's pictures out as sheets for the eye; CPU only")
    sheet.add_argument("--stage", required=True, choices=STAGES)
    sheet.add_argument("--run", help="dated folder name the pictures are under; default h3_lens_<today>")
    sheet.add_argument("--megapixels", type=float, help="stage a only: the tile size that was drawn, if not the default")
    sheet.add_argument("--cell", type=int, default=SHEET_CELL, help="side of a tile on the sheet, in pixels")
    sheet.set_defaults(fn=cmd_sheet)
    args = parser.parse_args(argv)
    try:
        return int(args.fn(args))
    except (ValueError, gpu_gate.Refused) as exc:
        raise SystemExit(f"encoder_lens: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
