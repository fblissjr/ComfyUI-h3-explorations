#!/usr/bin/env python3
"""Draw what the text rows after a picture carry of it: the encoder lens with a picture as the thought.

What it does: hands H3's encoder a picture followed by a short tail, keeps row 0 and the tail's rows
(`h3_lens.py::slice_after_picture`), and lets the shipped image graph draw them at a few layers. No row
of the picture and no VAE copy of it reaches the DiT, so whatever of the picture shows was written
into the tail's rows by the encoder. `use_vae=False` on a reference node is a different cut: it drops
the VAE copy and keeps the picture's own rows.

    <comfy venv python> bench/picture_lens.py plan
    <comfy venv python> bench/picture_lens.py render --run h3_lens_2026-12-03 --dry-run
    <comfy venv python> bench/picture_lens.py render --run h3_lens_2026-12-03
    <comfy venv python> bench/picture_lens.py sheet --run h3_lens_2026-12-03

`render` needs the card. It encodes each picture with each tail through the shipped image node with no
VAE wired, measures the rows, and stops before drawing if that finds a problem. The record goes to
`data/<run>/p.json` and the measurement to `data/<run>/census_p.json`; pictures go under
`$H3_OUTPUT_DIR/Image/<run>/p/`, beside the pictures the encoder was given (`given_<key>.jpg`). It
draws with `bench/encoder_lens.py::draw_jobs`, so it resumes and yields to `:8188` as that tool does.

The pictures (`PICTURES`) are three that stage b of `bench/encoder_lens.py` drew from an ordinary
prompt, read from that run's folder, so `--run` names a run whose stage b is on disk. Each stands
beside two floors: its phase-scrambled twin, which keeps its colours and its spatial spectrum and has
no object in it, and a flat grey picture. The tails (`TAILS`) are stage b's pointing one, the same
caption without the pointer, and the pointer in the words the vendor's image prompts open with. Below
the trained layer the kept rows are rescaled as `body_keep_first`, the arm stage e settled on.

What the measurement adds: `tail_difference` is how far a picture's tail rows stand from a floor's,
over the tail rows alone. The first try at a picture lens, arm `j1a` of
`data/head_atlas_2026-11-27/run_sauers_joy_encoder_probe.py`, compared the mean of the kept rows,
row 0 included; row 0 is the same in both arms and far larger than the rest, so that comparison could
not tell the arms apart. That arm ran on the video model, at the trained layer, under a tail ending
"Just reply OK.".

Ran on the card on 2026-12-04 and drew every job. `bench/check_h3_lens.py` runs the slice, the scramble, the
rows, the jobs, the measurement, the conditioning each job is handed and the sheets, on a toy encoder;
loading the models, encoding a real picture, sampling and saving are the parts no check reaches.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import encoder_lens as el  # noqa: E402
from _lib import bootstrap, gpu_gate  # noqa: E402

STAGE = "p"

#: The stage of the run whose pictures are the inputs, and the inputs: a key and the stem of a label
#: picture stage b drew at `encoder_lens.SEED`. Looked at 2026-12-04: two giraffes against sky and sea;
#: the body of a blue electric guitar on white; a cyclist in a yellow and blue jersey on a road bike
#: on white, with lettering on the jersey.
SOURCE_STAGE = "b"
PICTURES = {"giraffe": "label_a_giraffe", "guitar": "label_an_electric_guitar", "bicycle": "label_a_bicycle"}

#: The floors' keys: a picture's scrambled twin is its key with this ending, and one flat grey picture.
SCRAMBLED = "_scrambled"
GREY = "grey"

#: The tails by name. Each follows a picture, not a sentence, so none opens with a space. The first two
#: are stage b's pointing tail and the same caption without the pointer. The third points back in the
#: words the vendor's image prompts open with (`vendor_guides/h3_image/examples/revised_prompt.t2i.txt`).
TAILS = {
    "photo_of_it": el.TAILS["photo_of_it"].strip(),
    "photo": el.TAILS["photo"].strip(),
    "image_is_it": "The image is a photograph of it.",
}

#: The layer below the trained one where stage b drew a named object on both seeds, and the norm arm
#: stage e settled on. At the trained layer every arm is the same rows.
LAYERS_BELOW = (46,)
NORM = "body_keep_first"
SEEDS = (el.SEED, el.SEED_B)

#: Seeds the scramble's phase field. reasoned: any number serves; it is fixed so a rerun scrambles alike.
SCRAMBLE_SEED = 20261204

GIVEN = "given"


def row_id(entry: dict) -> tuple[str, str]:
    """What names a row: its picture and its tail."""
    return entry["key"], entry["tail"]


def phase_scramble(img_u8, seed: int = SCRAMBLE_SEED):
    """A picture with its spatial phases replaced by one random field: the same values per channel and
    the same amplitude spectrum, with no object left. The method of `_phase_scramble_rgb` in
    `data/head_atlas_2026-11-27/run_sauers_joy_encoder_probe.py`."""
    import numpy as np

    rng = np.random.default_rng(seed)
    h, w, _ = img_u8.shape
    phase = rng.uniform(-math.pi, math.pi, size=(h, w))
    phase = 0.5 * (phase - np.flipud(np.fliplr(phase)))  # one field for all channels keeps their colours together
    out = np.zeros_like(img_u8)
    for c in range(3):
        channel = img_u8[:, :, c].astype(np.float64)
        spectrum = np.fft.fft2(channel)
        field = phase.copy()
        field[0, 0] = np.angle(spectrum[0, 0])
        rebuilt = np.fft.ifft2(np.abs(spectrum) * np.exp(1j * field)).real
        # rank-order match back to the channel's own values, so the histogram is the picture's exactly
        matched = np.empty(channel.size)
        matched[np.argsort(rebuilt.ravel(), kind="stable")] = np.sort(channel.ravel())
        out[:, :, c] = np.round(matched.reshape(h, w)).astype(img_u8.dtype)
    return out


def build_rows(tokenize) -> list[dict]:
    """One entry per (picture or floor, tail): the tail's text and how many rows it takes.

    `tokenize` maps a string to its token ids. A row's `of` is the picture a floor is the twin of.
    """
    rows: list[dict] = []
    for tail, text in TAILS.items():
        n_tail = len(tokenize(text))
        if n_tail < 2:
            raise ValueError(f"tail {tail!r} is {n_tail} token(s); the lens keeps at least two rows after row 0")
        for key in PICTURES:
            rows.append({"key": key, "of": key, "kind": "picture", "tail": tail, "text": text, "n_tail": n_tail})
            rows.append({"key": key + SCRAMBLED, "of": key, "kind": "scrambled", "tail": tail, "text": text,
                         "n_tail": n_tail})
        rows.append({"key": GREY, "of": "", "kind": "grey", "tail": tail, "text": text, "n_tail": n_tail})
    return rows


def job_name(key: str, tail: str, layer: int, seed: int, megapixels: float) -> str:
    return f"{key}_{tail}_L{layer:02d}_{NORM}_s{seed}_{megapixels:g}mp"


def build_jobs(rows: list[dict], depth: int, megapixels: float) -> list[dict]:
    """The pictures the stage draws, in drawing order: seed by seed, the trained layer first."""
    below = sorted(LAYERS_BELOW, reverse=True)
    if any(layer >= depth for layer in below):
        raise ValueError(f"a layer in {LAYERS_BELOW} is at or above the encoder's depth {depth}")
    jobs = [
        {"name": job_name(r["key"], r["tail"], layer, seed, megapixels), "kind": "picture_lens",
         "key": r["key"], "tail": r["tail"], "layer": layer, "norm": NORM, "seed": seed, "megapixels": megapixels}
        for seed in SEEDS for layer in (depth, *below) for r in rows]
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two pictures of the picture lens share a name")
    return jobs


def given_name(key: str) -> str:
    return f"{GIVEN}_{key}"


def given_images(out_root: Path, run: str, side: int) -> dict:
    """Every picture the encoder is given, as `uint8` arrays of `side` by `side`: the sources from the
    run's stage b, their scrambled twins and the grey floor."""
    import numpy as np
    from PIL import Image

    small = el.stage_megapixels()[0]
    given: dict = {}
    for key, stem in PICTURES.items():
        path = out_root / "Image" / run / SOURCE_STAGE / f"{stem}_s{el.SEED}_{small:g}mp.jpg"
        if not path.is_file():
            raise ValueError(f"$H3_OUTPUT_DIR/Image/{run}/{SOURCE_STAGE}/{path.name} is not on disk; "
                             f"the picture lens reads stage {SOURCE_STAGE}'s label pictures of that run")
        with Image.open(path) as image:
            given[key] = np.asarray(image.convert("RGB").resize((side, side), Image.Resampling.LANCZOS))
        given[key + SCRAMBLED] = phase_scramble(given[key])
    given[GREY] = np.full((side, side, 3), 128, dtype=np.uint8)
    return given


def encode_rows(rows: list[dict], images: dict, modules, layers: list[int], encode) -> tuple[dict, dict]:
    """Encode every row once with every layer captured, and keep row 0 and the tail's rows of each.

    `encode(text, image)` gives the conditioning. Returns, per `row_id`, the trained conditioning cut
    down (`h3_lens.slice_after_picture`) and each layer's kept rows, and writes each row's length and
    its count of picture rows into the row.
    """
    import torch

    import h3_lens

    trained: dict = {}
    kept: dict = {}
    for r in rows:
        with h3_lens.capture_layers(modules, layers) as got:
            cond = encode(r["text"], images[r["key"]])
        n = int(cond[0][0].shape[1])
        tags = (cond[0][1] or {}).get(h3_lens.TOKEN_TAGS_KEY)
        r["n_tokens"] = n
        r["n_picture_rows"] = int((torch.as_tensor(tags).flatten() == 0).sum()) if tags is not None else 0
        trained[row_id(r)] = h3_lens.slice_after_picture(cond, r["n_tail"])
        index = [0, *range(n - r["n_tail"], n)]
        kept[row_id(r)] = {layer: got[layer][:, index].clone() for layer in layers}
    return trained, kept


def measure(rows: list[dict], trained: dict, kept: dict) -> dict:
    """What the picture lens rests on, from the kept rows of one encode per row. Pure: no model, no card.

    Problems: a trained layer that is not the encoder's output, and a row 0 that differs across rows.
    `tail_difference` is each picture's tail rows against each floor's at each layer, as a share of the
    floor's size, over the tail rows alone.
    """
    layers = sorted(next(iter(kept.values())))
    depth = layers[-1]
    problems: list[str] = []
    per_row = []
    for r in rows:
        who = row_id(r)
        cond = trained[who][0][0].to("cpu")
        tap_diff = float((kept[who][depth].to(dtype=cond.dtype) - cond).abs().max())
        if tap_diff > 1e-3 * float(cond.abs().max()):
            problems.append(f"{who}: layer {depth}'s hook is not the encoder's output (max abs diff {tap_diff:.4g})")
        per_row.append({"key": r["key"], "tail": r["tail"], "kind": r["kind"], "n_tokens": r["n_tokens"],
                        "n_tail": r["n_tail"], "n_picture_rows": r["n_picture_rows"], "tap_max_abs_diff": tap_diff})

    first = row_id(rows[0])
    row0 = {}
    for layer in layers:
        base = kept[first][layer][0, 0].double()
        worst = max(float((kept[row_id(r)][layer][0, 0].double() - base).abs().max()) for r in rows[1:])
        rel = worst / max(float(base.abs().max()), 1e-12)
        row0[str(layer)] = {"max_abs_diff": worst, "relative": rel}
        if rel > el.ROW0_REL_TOLERANCE:
            problems.append(f"L{layer}: row 0 differs across rows by {rel:.3g} of its size")

    differences = []
    for r in rows:
        if r["kind"] != "picture":
            continue
        for floor in (r["key"] + SCRAMBLED, GREY):
            by_layer = {}
            for layer in layers:
                own = kept[row_id(r)][layer][0, 1:].double()
                other = kept[(floor, r["tail"])][layer][0, 1:].double()
                by_layer[str(layer)] = float((own - other).norm() / other.norm())
            differences.append({"key": r["key"], "tail": r["tail"], "against": floor, "by_layer": by_layer})
    return {"depth": depth, "layers": layers, "rows": per_row, "row0_across_rows": row0,
            "tail_difference": differences, "problems": problems}


def job_conditioning(job: dict, trained: dict, kept: dict) -> list:
    """The conditioning one picture is drawn from: row 0 and the tail's rows of the layer the job names,
    handed over as the job's norm arm says against the same rows of the trained layer."""
    import h3_lens

    cond = trained[row_id(job)]
    t = cond[0][0]
    layer_rows = kept[row_id(job)][job["layer"]].to(device=t.device, dtype=t.dtype)
    return [[h3_lens.match_rows(layer_rows, t, job["norm"]), dict(cond[0][1])]]


def sheet_layouts(rows: list[dict], depth: int, megapixels: float) -> list[dict]:
    """One sheet per tail: a row per picture with its scrambled twin under it and grey last; the first
    column is the picture the encoder was given, the rest are layers, seed by seed."""
    layers = [*sorted(LAYERS_BELOW), depth]
    sheets = []
    for tail in TAILS:
        mine = [r for r in rows if r["tail"] == tail]
        cells = [[given_name(r["key"]),
                  *(job_name(r["key"], tail, layer, seed, megapixels) for seed in SEEDS for layer in layers)]
                 for r in mine]
        sheets.append({
            "name": f"pictures_{tail}", "rows": [r["key"] for r in mine], "cells": cells,
            "cols": [GIVEN, *(f"L{layer} seed {seed}" for seed in SEEDS for layer in layers)],
            "title": f"picture lens, tail {tail} ({mine[0]['text']!r}): the first column is the picture the encoder was "
                     f"given, the others what the tail's rows drew (L{depth} is the trained layer). Under each picture "
                     "is its phase-scrambled twin; flat grey is last.",
        })
    return sheets


def _tokenizer():
    """H3's tokenizer as a function from text to ids, on the CPU, and the encoder's depth."""
    bootstrap(cpu=True)
    if str(REPO_DIR) not in sys.path:
        sys.path.append(str(REPO_DIR))
    from comfy.text_encoders.llama import Qwen3VL_32BConfig
    from comfy.text_encoders.minimax import MiniMaxH3Tokenizer

    import h3_lens

    tok = MiniMaxH3Tokenizer()
    return (lambda text: h3_lens.token_ids(tok.tokenize_with_weights(text)[el.TOKENIZER_KEY][0]),
            int(Qwen3VL_32BConfig().num_hidden_layers))


def cmd_plan(_args: argparse.Namespace) -> int:
    tokenize, depth = _tokenizer()
    rows = build_rows(tokenize)
    jobs = build_jobs(rows, depth, el.stage_megapixels()[0])
    print(f"pictures {tuple(PICTURES)} from stage {SOURCE_STAGE} at seed {el.SEED}, each with a scrambled twin, and {GREY}")
    for tail in TAILS:
        row = next(r for r in rows if r["tail"] == tail)
        print(f"tail {tail}: {row['text']!r}, {row['n_tail']} rows kept after row 0")
    print(f"layers {[*sorted(LAYERS_BELOW), depth]} (the last is the trained one), norm arm {NORM}, seeds {list(SEEDS)}")
    print(f"total: {len(rows)} encodes, {len(jobs)} renders")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    el.require_known_graph()
    run = args.run or el.default_run()
    data_dir = REPO_DIR / "data" / run
    record_path = data_dir / f"{STAGE}.json"

    if args.dry_run:
        tokenize, depth = _tokenizer()
        small = el.stage_megapixels()[0]
        jobs = build_jobs(build_rows(tokenize), depth, small)
        known = el.known_seconds(data_dir, small)
        cost = (f"about {len(jobs) * known[0] / 60.0:.0f} min at {known[0]:.1f} s each (data/{run}/{known[1]})"
                if known else f"no record under data/{run}/ holds a picture at this size, so no time estimate")
        print(f"picture lens: {len(jobs)} pictures; {cost}")
        return 0

    out_root = os.environ.get("H3_OUTPUT_DIR")
    if not out_root or not Path(out_root).is_dir():
        raise ValueError("$H3_OUTPUT_DIR is not a folder; the pictures have nowhere to go (h3.env)")
    media_rel = Path("Image") / run / STAGE
    media_dir = Path(out_root) / media_rel

    el.take_the_card("picture lens")
    small = el.stage_megapixels()[0]
    import torch
    from PIL import Image

    import h3_lens
    from comfy_extras import nodes_minimax_h3 as core

    width, height = el.canvas(small)
    clip = el.load_encoder()
    vae = el.run_node("VAELoader", **el.shipped_literals("VAELoader"))[0]
    modules = h3_lens.encoder_layers(clip)
    depth = len(modules)
    layers = [*sorted(LAYERS_BELOW), depth]

    def tokenize(text: str) -> list[int]:
        return h3_lens.token_ids(clip.tokenize(text)[el.TOKENIZER_KEY][0])

    rows = build_rows(tokenize)
    jobs = build_jobs(rows, depth, small)
    record = el._read_record(record_path)
    done = record.get("renders", {})
    todo = [job for job in jobs
            if args.redo or not (job["name"] in done and (media_dir / f"{job['name']}.jpg").is_file())]
    print(f"picture lens: {len(jobs)} pictures, {len(jobs) - len(todo)} already drawn, {len(todo)} to draw", flush=True)
    if not todo:
        return 0
    media_dir.mkdir(parents=True, exist_ok=True)

    # 1. the encoder: each picture with each tail, through the shipped image node with no VAE wired
    given = given_images(Path(out_root), run, int(core.IMAGE_REF_SHORT_EDGE))
    for key, array in given.items():
        Image.fromarray(array).save(media_dir / f"{given_name(key)}.jpg", quality=el.JPEG_QUALITY)
    tensors = {key: torch.from_numpy(array.astype("float32") / 255.0).unsqueeze(0) for key, array in given.items()}

    def encode(text: str, image):
        return el.run_node("MiniMaxH3ImageConditioning", clip=clip, vae=None, prompt=text, width=width,
                           height=height, images={"image_1": image})[0]

    for r in rows:
        # the tail must be the last rows of what the node hands the encoder, or the wrong rows are kept
        with_picture = clip.tokenize(r["text"], images=[tensors[r["key"]]], picture_label="Picture %d: ")
        last = [entry[0] for entry in with_picture[el.TOKENIZER_KEY][0][-r["n_tail"]:]]
        if last != tokenize(r["text"]):
            raise ValueError(f"{row_id(r)}: the tail is not the last {r['n_tail']} tokens after the picture")
    started = time.monotonic()
    trained, kept = encode_rows(rows, tensors, modules, layers, encode)
    report = measure(rows, trained, kept)
    latent = el.image_conditioning(clip, None, rows[0]["text"], width, height)[1]
    report.update({"encoder": el.shipped_inputs("MiniMaxH3EncoderLoader"),
                   "conditioning_from": "MiniMaxH3ImageConditioning, no VAE wired",
                   "given": {"side": int(core.IMAGE_REF_SHORT_EDGE), "scramble_seed": SCRAMBLE_SEED,
                             "sources": {key: f"{stem}_s{el.SEED}_{small:g}mp.jpg" for key, stem in PICTURES.items()}},
                   "wall_s": round(time.monotonic() - started, 1), "code": el.code_stamp()})
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / f"census_{STAGE}.json").write_text(json.dumps(report, indent=2))
    if report["problems"]:
        raise ValueError("the measurement found a problem, so nothing was drawn: " + "; ".join(report["problems"]))
    for job in todo:
        job_conditioning(job, trained, kept)
    print(f"encoded {len(rows)} rows; measurement clean; {len(todo)} conditionings build", flush=True)
    for item in report["tail_difference"]:
        said = ", ".join(f"L{layer} {value:.3f}" for layer, value in item["by_layer"].items())
        print(f"  tail rows of {item['key']} ({item['tail']}) against {item['against']}: {said}", flush=True)
    del clip
    el._unload_all()

    # 2. the shipped graph's model, sampler and sigmas, one picture per job
    from make_attention_defaults_json import substrate

    record.update({
        "stage": STAGE, "seeds": list(SEEDS), "tails": dict(TAILS), "norm": NORM,
        "census": f"census_{STAGE}.json", "graph": str(el.IMAGE_GRAPH.relative_to(REPO_DIR)),
        "media": f"$H3_OUTPUT_DIR/{media_rel}", "tile": {"shape": el.TILE_SHAPE, "jpeg_quality": el.JPEG_QUALITY},
        "rows": rows, "code": el.code_stamp(), "substrate": substrate(),
    })
    record.setdefault("renders", {})
    stopped = el.draw_jobs(todo, lambda job: job_conditioning(job, trained, kept), vae=vae,
                           latents={small: latent}, sizes={small: (width, height)}, media_dir=media_dir,
                           record=record, record_path=record_path)
    drawn = sum(1 for job in jobs if job["name"] in record["renders"])
    print(f"{drawn}/{len(jobs)} pictures of the picture lens are drawn; record {record_path.relative_to(REPO_DIR)}; "
          f"pictures under $H3_OUTPUT_DIR/{media_rel}")
    if stopped:
        print(f"{stopped}. Run the same command again to draw the rest.")
        return 3
    return 0


def cmd_sheet(args: argparse.Namespace) -> int:
    run = args.run or el.default_run()
    out_root = os.environ.get("H3_OUTPUT_DIR")
    if not out_root or not Path(out_root).is_dir():
        raise ValueError("$H3_OUTPUT_DIR is not a folder; there are no pictures to lay out (h3.env)")
    media = Path("Image") / run
    tile_dir = Path(out_root) / media / STAGE
    if not tile_dir.is_dir():
        raise ValueError(f"no pictures under $H3_OUTPUT_DIR/{media / STAGE}; `render` draws them")
    tokenize, depth = _tokenizer()
    for layout in sheet_layouts(build_rows(tokenize), depth, el.stage_megapixels()[0]):
        rel = media / "sheets" / f"{STAGE}_{layout['name']}.jpg"
        drawn = el.draw_sheet(layout, tile_dir, Path(out_root) / rel, args.cell)
        note = f"; {drawn['missing']} pictures not drawn yet" if drawn["missing"] else ""
        print(f"$H3_OUTPUT_DIR/{rel}: {len(layout['rows'])} rows by {len(layout['cols'])} columns{note}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="print the pictures, tails, layers and the render count; CPU only").set_defaults(fn=cmd_plan)
    render = sub.add_parser("render", help="encode, measure and draw; needs the card")
    render.add_argument("--run", help="dated folder name under data/ and the output folder; default h3_lens_<today>")
    render.add_argument("--dry-run", action="store_true", help="the picture count and the time estimate; CPU only")
    render.add_argument("--redo", action="store_true", help="draw pictures again that are already on disk")
    render.set_defaults(fn=cmd_render)
    sheet = sub.add_parser("sheet", help="lay the pictures out as sheets for the eye; CPU only")
    sheet.add_argument("--run", help="dated folder name the pictures are under; default h3_lens_<today>")
    sheet.add_argument("--cell", type=int, default=el.SHEET_CELL, help="side of a tile on the sheet, in pixels")
    sheet.set_defaults(fn=cmd_sheet)
    args = parser.parse_args(argv)
    try:
        return int(args.fn(args))
    except (ValueError, gpu_gate.Refused) as exc:
        raise SystemExit(f"picture_lens: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
