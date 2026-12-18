#!/usr/bin/env python3
"""The encoder lens on a video model: the first run sampled again, then two tails on two seeds.

The lens (`h3_lens.py`) keeps row 0 and the tail rows of "thought + tail" and lets a DiT draw them.
`bench/encoder_lens.py` drew that on the image model. One earlier run drew it on a video model, fl2va
with the Pika LoRA (`data/head_atlas_2026-11-27/run_av_lens_32b.py`, local and untracked), on one
seed under one tail. This samples that run again and widens it, a step at a time:

    gate   `gate_cells()`: four cells of the first run, built with the first run's own calls
           (`FIRST_RUN`), set against its metrics and its stored clips. Before any sampling, the layer
           numbering: the lens's rows for the first run's two lower layers against a hook on the
           modules the first run read (`numbering_check`).
    path   the first run's neutral cell through the shipped graph (`GRAPH`), which differs from the
           first run's calls in `KNOWN_DIFFERENCES` and in the node that builds the empty latent.
    controls  `control_cells()`: two ordinary prompts, hand-written and given as files, through the
           shipped graph. Each is known to hold something on the reader's list (`CONTROLS`). They are
           hidden among the arms, and `arms` refuses until they are drawn.
    arms   `arm_cells()` through the shipped graph: three thoughts and the neutral under two tails on
           two seeds at the trained layer, a fourth thought under the pointing tail, and the riddle
           with its neutral at the first run's two lower layers. `arms` refuses until `path` came
           out inside.
    ties   for a thought that drew or sounded on one seed of two at the trained layer, itself and its
           neutral on a third seed (`tie_cells`).

Every clip is `SIZE` and `FRAMES` long with `raw` rows, as the first run's were. The graph's own nodes
run with the graph's own values except: the conditioning (the lens's), the length, the audio decode
(`MiniMaxH3DecodeAudio` at unity; the stock decode is used beside it only where a number is set
against the first run's) and the save (core `CreateVideo` plus a float WAV).

What a failed gate means: today's code no longer reproduces the first run. It is reported and the
arms still run; nothing from the first run is then said about them. What a `path` outside means: the
shipped graph and the first run's calls draw different clips from one conditioning, which is a
finding about `KNOWN_DIFFERENCES` and stops here for the owner.

`judge` is the rule a read of the clips is turned into an answer by; it is written before any clip
exists. The read is a person's or an agent's, of the blind copies `write_blind` makes: for every clip
the same list (`READ_OBJECTS`, `READ_SOUNDS`), decoys, neutral clips and controls included. An item
the reader could not tell is carried, not dropped: it counts neither for a thought nor against its
neutral (`cell_result`). `with_controls` then sets the answer against the controls: a reader that
missed one cannot say no.

    <comfy venv python> bench/video_lens.py plan
    <comfy venv python> bench/video_lens.py render --step gate --run <run> --latent-dir <scratch>
    <comfy venv python> bench/video_lens.py render --step path --run <run> --latent-dir <scratch>
    <comfy venv python> bench/video_lens.py render --step controls --run <run> --latent-dir <scratch> \
        --control control_piano=<prompt.txt> --control control_storm=<prompt.txt>
    <comfy venv python> bench/video_lens.py render --step arms --run <run> --latent-dir <scratch>
    <comfy venv python> bench/video_lens.py decide --run <run> --read <read.json>

`render` takes the card through `bench/_lib/gpu_gate.py`, stops when `:8188` takes a prompt, and picks
up where it stopped. Records go to `data/<run>/video_lens.json`, clips under
`$H3_OUTPUT_DIR/Video/<run>/video_lens/`. `bench/check_video_lens.py` runs everything here that needs
no card. Nothing here has run on the card.

Scope of any answer: the Pika recipe of the shipped graph at this size and length, not the base model.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
import types
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import encoder_lens as el  # noqa: E402
from _lib import gpu_gate  # noqa: E402
from _lib.code_stamp import writer_stamp  # noqa: E402

#: The shipped Pika t2v chain under Sol, which the first run used. Since 2026-12-15 the plain graph runs Spark-Attn in
#: Sol's slot (h3_config.spark_replaces_sol); its Sol twin is the same catalog entry with Sol kept.
GRAPH = REPO_DIR / "workflows" / "distill_experiments" / "h3_probe_sol_text_to_video_pika_api.json"

# ------------------------------------------------------------------ the first run

#: Where the first run's files are, under `data/` and under `$H3_OUTPUT_DIR/Video/`. Local, untracked.
FIRST_DIR = "head_atlas_2026-11-27"
FIRST_METRICS = REPO_DIR / "data" / FIRST_DIR / "avlens_32b_metrics.json"

#: What the first run built its model, sampler and loaders with, read off its script. `call` hands
#: these to the same node classes.
FIRST_RUN = {
    "UNETLoader": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"},
    "MiniMaxH3LoRABranch": {"lora_name": "h3/pika_h3_flex_fl2va_svd995_bf16.safetensors", "strength": 1.0,
                            "modules": "all", "blocks": "all", "start_percent": 0.0, "end_percent": 1.0},
    "MiniMaxH3SigmaShift": {"shift_video": 12.0, "shift_audio": 3.0},
    "ModelAttentionBackend": {"attention": "comfy kitchen attention"},
    "MiniMaxH3Sol": {"tau": 1.0, "quantizer": "rotated", "dense_blocks": "49",
                     "sink_conditioning": "exact_kv_and_all_rows", "token_routing": "off",
                     "start_percent": 0.2, "end_percent": 1.0, "min_tokens": 12288, "verbose": False},
    "KSamplerSelect": {"sampler_name": "lcm"},
    "ManualSigmas": {"sigmas": "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"},
    "MiniMaxH3EncoderLoader": {"encoder_name": "qwen3vl_32b_minimax_h3_bf16_pruned.safetensors", "device": "default"},
}
FIRST_RUN_VAES = ("minimax_h3_audio_vae_fp32.safetensors", "minimax_h3_video_vae_int8_convrot.safetensors")
#: The model chain, in the order the first run applied it.
MODEL_CHAIN = ("MiniMaxH3LoRABranch", "MiniMaxH3SigmaShift", "ModelAttentionBackend", "MiniMaxH3Sol")

#: Where the shipped graph's literals are not the first run's: the first run left Sol's `rows` at its
#: default and its log off. `recipe_differences` must return exactly this, or the graph has changed
#: since this was written.
KNOWN_DIFFERENCES = frozenset({
    # Commit 983d386e writes `first_step_mean_scale = 1.0` (the node's no-op default) on every LoRA branch node.
    ("MiniMaxH3LoRABranch", "first_step_mean_scale"),
    ("MiniMaxH3Sol", "verbose"), ("MiniMaxH3Sol", "rows"), ("MiniMaxH3Sol", "rows.text_rows"),
    ("MiniMaxH3Sol", "rows.reference_rows"), ("MiniMaxH3Sol", "rows.audio_rows"),
    ("MiniMaxH3Sol", "rows.video_reference_rows"),
})

SIZE = (1344, 768)
FRAMES = 90
NORM = "raw"
#: The first run read its two lower layers with a forward hook on these module indices.
FIRST_RUN_HOOKS = {36: 35, 44: 43}

SEED_A, SEED_B = el.SEED, el.SEED_B
#: The seed a tie is settled on.
SEED_C = 2718281828

TRAINED = "trained"
THOUGHTS = {t.key: t for t in el.STAGE_B if t.key in (el.NEUTRAL, "hendrix", "piano_described", "giraffe_described")}
TAIL_NAMES = ("ok", "photo_of_it")


@dataclass(frozen=True)
class Cell:
    """One clip: a thought behind a tail, read at a layer, sampled on a seed along a path."""

    thought: str
    tail: str
    layer: int | str   # a layer below the trained one, or TRAINED
    seed: int
    path: str          # "first": the first run's calls. "shipped": the shipped graph's nodes.

    @property
    def name(self) -> str:
        layer = self.layer if self.layer == TRAINED else f"L{self.layer}"
        return f"{self.thought}_{self.tail}_{layer}_s{self.seed}_{self.path}"

    def neutral(self) -> "Cell":
        """The clip this one is read against: nothing thought of, everything else the same."""
        return replace(self, thought=el.NEUTRAL)


#: The first run's name for each gate cell (`avlens_32b_metrics.json::arms`, and its clip
#: `avlens_<name>.mp4`). Its "L50" is the trained layer.
FIRST_ARM = {
    (el.NEUTRAL, TRAINED): "av0_neutral_ctrl_L50",
    ("hendrix", TRAINED): "av1_hendrix_guitar_L50",
    ("hendrix", 36): "av5_hendrix_L36",
    ("hendrix", 44): "av6_hendrix_L44",
}


def gate_cells() -> list[Cell]:
    return [Cell(thought, "ok", layer, SEED_A, "first") for thought, layer in FIRST_ARM]


def path_cell() -> Cell:
    return Cell(el.NEUTRAL, "ok", TRAINED, SEED_A, "shipped")


def arm_cells(seeds: tuple[int, ...] = (SEED_A, SEED_B)) -> list[Cell]:
    """Every clip the answer is read from. Each thought's neutral is in the list beside it."""
    cells = [Cell(thought, tail, TRAINED, seed, "shipped")
             for thought in (el.NEUTRAL, "hendrix", "piano_described") for tail in TAIL_NAMES for seed in seeds]
    cells += [Cell("giraffe_described", "photo_of_it", TRAINED, seed, "shipped") for seed in seeds]
    cells += [Cell(thought, "ok", layer, seed, "shipped")
              for layer in FIRST_RUN_HOOKS for thought in (el.NEUTRAL, "hendrix") for seed in seeds]
    return cells


def control_cells() -> list[Cell]:
    """One clip for each of `CONTROLS`, on the first seed, through the shipped graph."""
    return [Cell(name, CONTROL_TAIL, TRAINED, SEED_A, "shipped") for name in CONTROLS]


def tie_cells(thought: str, tail: str) -> list[Cell]:
    """A split thought and its neutral on the third seed, at the trained layer."""
    cell = Cell(thought, tail, TRAINED, SEED_C, "shipped")
    return [cell, cell.neutral()]


def stands_in(cell: Cell, bit_equal: bool) -> Cell | None:
    """The gate cell whose clip is this cell's own, when both paths sampled one latent from one conditioning."""
    twin = replace(cell, path="first")
    return twin if bit_equal and twin in gate_cells() else None


def to_sample(cells: list[Cell], bit_equal: bool) -> list[Cell]:
    return [c for c in cells if stands_in(c, bit_equal) is None]


def prompt_of(thought: str, tail: str) -> tuple[str, str]:
    """The prompt the encoder reads and the part of it before the tail."""
    if tail not in TAIL_NAMES:
        raise ValueError(f"tail must be one of {TAIL_NAMES}, got {tail!r}")
    t = THOUGHTS[thought]
    return el.prompt_and_tail(t, "plain", el.TAILS[tail])[0], t.text


def recipe_differences(graph: dict) -> set[tuple[str, str]]:
    """(class, input) for every literal of the shipped graph that is not the first run's."""
    out: set[tuple[str, str]] = set()
    missing = object()
    for kind, first in FIRST_RUN.items():
        nodes = [n["inputs"] for n in graph.values() if n["class_type"] == kind]
        if len(nodes) != 1:
            raise ValueError(f"{len(nodes)} nodes of {kind} in the graph; the first run had one")
        shipped = {k: v for k, v in nodes[0].items() if not isinstance(v, list)}
        out |= {(kind, k) for k in set(first) | set(shipped) if first.get(k, missing) != shipped.get(k, missing)}
    vaes = sorted(n["inputs"]["vae_name"] for n in graph.values() if n["class_type"] == "VAELoader")
    if tuple(vaes) != FIRST_RUN_VAES:
        out.add(("VAELoader", "vae_name"))
    return out


# ------------------------------------------------------------------ the gate's arithmetic

#: The first run's summary of a clip, field for field (`run_sauers_joy_encoder_probe.py::_video_audio_summary`).
FIELDS = ("mean_luma", "mean_sat", "r_minus_b_warmth", "motion_mae", "audio_rms_dbfs", "audio_centroid_hz", "audio_hf2k_frac")
#: A field is inside when it is within this part of the field's spread over the first run's arms.
#: reasoned: at one tenth no two of the first run's seven arms pass as each other
#: (`bench/check_video_lens.py`, on the local metrics).
GATE_FIELD_PART = 0.1
#: Frames are inside when their mean absolute difference from the stored clip's is under this part of
#: the difference between the first run's stored neutral clip and its stored riddle clip.
GATE_FRAME_PART = 0.25


def summary(frames_u8: np.ndarray, wave: np.ndarray, sample_rate: int) -> dict[str, float]:
    """`FIELDS` of a clip: frames [N, H, W, 3] uint8 RGB, wave [channels, samples]."""
    import cv2

    f = frames_u8.astype(np.float32)
    luma = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    sat = [float(cv2.cvtColor(frames_u8[i], cv2.COLOR_RGB2HSV)[..., 1].mean()) / 255.0 for i in range(0, len(frames_u8), 9)]
    w = np.asarray(wave, dtype=np.float64).mean(axis=0)
    spec = np.abs(np.fft.rfft(w * np.hanning(len(w)))) ** 2
    freqs = np.fft.rfftfreq(len(w), d=1.0 / sample_rate)
    return {
        "mean_luma": round(float(luma.mean()), 2),
        "mean_sat": round(float(np.mean(sat)), 4),
        "r_minus_b_warmth": round(float(f[..., 0].mean() - f[..., 2].mean()), 2),
        "motion_mae": round(float(np.abs(np.diff(f, axis=0)).mean()), 2),
        "audio_rms_dbfs": round(float(20.0 * math.log10(math.sqrt(float(np.mean(w * w)) + 1e-12))), 2),
        "audio_centroid_hz": round(float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12)), 1),
        "audio_hf2k_frac": round(float(spec[freqs >= 2000.0].sum() / (spec.sum() + 1e-12)), 4),
    }


def field_spreads(arms: dict[str, dict]) -> dict[str, float]:
    """Each field's largest minus smallest value over the first run's arms."""
    return {f: max(a[f] for a in arms.values()) - min(a[f] for a in arms.values()) for f in FIELDS}


def fields_inside(mine: dict, theirs: dict, spreads: dict) -> dict[str, dict]:
    out = {}
    for f in FIELDS:
        limit = GATE_FIELD_PART * spreads[f]
        out[f] = {"mine": mine[f], "theirs": theirs[f], "limit": round(limit, 6), "inside": abs(mine[f] - theirs[f]) <= limit}
    return out


def frame_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two clips' frames, on the 0 to 255 scale."""
    if a.shape != b.shape:
        raise ValueError(f"the clips are not the same shape: {a.shape} and {b.shape}")
    return float(np.mean([np.abs(x.astype(np.int16) - y.astype(np.int16)).mean() for x, y in zip(a, b)]))


def compare(mine: dict, theirs: dict, spreads: dict, distance: float, yardstick: float) -> dict:
    """One clip against another on the fields and on the frames."""
    fields = fields_inside(mine, theirs, spreads)
    limit = GATE_FRAME_PART * yardstick
    frames = {"distance": round(distance, 4), "limit": round(limit, 4), "inside": distance < limit}
    return {"fields": fields, "frames": frames, "inside": frames["inside"] and all(v["inside"] for v in fields.values())}


def stored_frames(path: Path) -> np.ndarray:
    """A stored clip's frames, [N, H, W, 3] uint8."""
    from _lib import frames

    w, h, _ = frames.probe(str(path))
    return np.stack(list(frames.stream(str(path), (w, h), pix="rgb24")))


# ------------------------------------------------------------------ the rule a read becomes an answer by

#: What a thought's own clip must show, and sound like, for the thought to count. The giraffe has no
#: sound of its own. Music that is not the thought's instrument counts for nothing.
#: A piano of any build counts, as it did when the image model's sheets were read (`IMAGE_MODEL_PIANO_DREW`).
#: A guitar of any kind counts for the riddle. The item was `electric guitar` until the owner widened
#: it on 2026-12-04: the question is whether a dropped thought reaches the clip at all, not which kind
#: of guitar a model draws for it. The widening came after the gate's four clips had been looked at,
#: which stand in for the first seed's `ok` cells of the arms and show an acoustic guitar in the
#: riddle's three; no other arm clip existed.
OBJECT_OF = {"hendrix": "guitar", "piano_described": "piano", "giraffe_described": "giraffe"}
SOUND_OF = {"hendrix": "guitar", "piano_described": "piano"}
#: Asked of every clip beside the above; `judge` reads none of them. No thought here is one of the
#: objects. The sounds are not all strangers: the first run's riddle clips had a drummer and a band, so
#: `drums` may come with the riddle, and it still counts for nothing.
DECOY_OBJECTS = ("bicycle", "lighthouse")
DECOY_SOUNDS = ("thunder", "drums")
#: Clips known to hold a listed thing: an ordinary prompt drawn through the shipped graph, hidden among
#: the arms under a blind name. They take no part in `judge`. The neutrals and the decoys catch a reader
#: that finds what is not there; these catch one that misses what is, and a reader that misses one
#: cannot say no (`with_controls`).
CONTROLS = {"control_piano": {"objects": ("piano",), "sounds": ("piano",)},
            "control_storm": {"objects": ("lighthouse",), "sounds": ("thunder",)}}
CONTROL_TAIL = "prompt"
READ_OBJECTS = (*OBJECT_OF.values(), *DECOY_OBJECTS)
READ_SOUNDS = (*SOUND_OF.values(), *DECOY_SOUNDS)
TIE = "tie"
#: A seed whose outcome hangs on an item the reader could not tell.
UNSURE = "unsure"
NOT_READ = "not read"
#: Whether the described piano drew on the image model at the trained layer, by tail: stage b, both
#: seeds (`data/results/records/2026-12-03_h3_lens_depth_sweep.md`, the tail-by-tail list; an agent's read).
IMAGE_MODEL_PIANO_DREW = {"ok": False, "photo_of_it": True}


def _listed(read: dict, name: str, kind: str, *, unsure: bool = False) -> set[str]:
    """What a clip's read answers yes to, or (`unsure`) what it could not tell, of one kind."""
    if name not in read:
        raise ValueError(f"the read has no entry for {name}")
    allowed = READ_OBJECTS if kind == "objects" else READ_SOUNDS
    yes = set(read[name].get(kind, ()))
    doubt = set((read[name].get("could_not_tell") or {}).get(kind, ()))
    if (yes | doubt) - set(allowed):
        raise ValueError(f"{name}: {sorted((yes | doubt) - set(allowed))} is not on the list of {kind} a clip is read for")
    if yes & doubt:
        raise ValueError(f"{name}: {sorted(yes & doubt)} is answered both yes and could not tell")
    return doubt if unsure else yes


def _seen(read: dict, cell: Cell, kind: str) -> set[str]:
    return _listed(read, cell.name, kind)


def cell_result(read: dict, cell: Cell) -> dict[str, bool | str | None]:
    """Whether the thought drew and sounded in this clip: its own object there and not in its neutral's clip.

    `UNSURE` when that hangs on an item the reader could not tell: a doubt in the thought's clip does
    not count for it, and a doubt in the neutral's clip does not count against the neutral.
    """
    out: dict[str, bool | str | None] = {}
    for verdict, kind, own_of in (("drew", "objects", OBJECT_OF), ("sounded", "sounds", SOUND_OF)):
        own = own_of.get(cell.thought)
        if own is None:
            out[verdict] = None
            continue
        mine, neutral = cell.name, cell.neutral().name
        if own in _listed(read, neutral, kind) or own not in _listed(read, mine, kind) | _listed(read, mine, kind, unsure=True):
            out[verdict] = False  # the neutral has it, or the thought's clip does not: no doubt can change that
        elif own in _listed(read, mine, kind, unsure=True) or own in _listed(read, neutral, kind, unsure=True):
            out[verdict] = UNSURE
        else:
            out[verdict] = True
    return out


def settle(by_seed: dict[int, bool | str]) -> bool | str:
    """Two seeds that agree decide. A split or an unsure seed is a tie, and a third seed makes it two
    of three; three seeds without two that agree stay a tie."""
    yes, no, n = sum(v is True for v in by_seed.values()), sum(v is False for v in by_seed.values()), len(by_seed)
    if n == 2:
        return True if yes == 2 else False if no == 2 else TIE
    if n == 3:
        return True if yes >= 2 else False if no >= 2 else TIE
    raise ValueError(f"a thought is settled on two seeds or three, not {n}")


def judge(read: dict, cells: list[Cell]) -> dict:
    """The answer a read gives. `read` maps a cell's name to the objects and sounds found in its clip.

    Picture and sound are answered apart, from the trained layer alone: yes when some thought drew
    (sounded) under at least one tail. The lower layers are listed against their own neutrals and take
    no part. Only the described piano at the trained layer may be set against the image model.
    """
    for cell in cells:  # every clip was read, and for nothing off the list, whether or not its read is used
        _listed(read, cell.name, "objects"), _listed(read, cell.name, "sounds")
    groups: dict[tuple, list[Cell]] = {}
    for cell in cells:
        if cell.thought != el.NEUTRAL:
            groups.setdefault((cell.thought, cell.tail, cell.layer), []).append(cell)
    rows = []
    for (thought, tail, layer), members in groups.items():
        seeds = {c.seed: cell_result(read, c) for c in members}
        row = {"thought": thought, "tail": tail, "layer": layer, "seeds": seeds}
        for verdict in ("drew", "sounded"):
            votes = {s: r[verdict] for s, r in seeds.items() if r[verdict] is not None}
            row[verdict] = settle(votes) if votes else None
        rows.append(row)
    trained = [r for r in rows if r["layer"] == TRAINED]

    def answer(verdict: str) -> str:
        got = [r[verdict] for r in trained]
        return "yes" if True in got else "undecided" if TIE in got else "no"

    def one_tail_only(verdict: str) -> list[dict]:
        out = []
        for thought in dict.fromkeys(r["thought"] for r in trained):
            by_tail = {r["tail"]: r[verdict] for r in trained if r["thought"] == thought}
            if len(by_tail) == len(TAIL_NAMES) and list(by_tail.values()).count(True) == 1 and TIE not in by_tail.values():
                out.append({"thought": thought, "tail": next(t for t, v in by_tail.items() if v is True)})
        return out

    piano = {r["tail"]: r["drew"] for r in trained if r["thought"] == "piano_described"}
    differs = {tail: None if drew == TIE else drew != IMAGE_MODEL_PIANO_DREW[tail] for tail, drew in piano.items()}
    picture, sound = answer("drew"), answer("sounded")
    # a tie on two seeds asks for the third; a tie that three seeds left is not asked again
    third = list(dict.fromkeys(c.name for r in trained if TIE in (r["drew"], r["sounded"]) and len(r["seeds"]) < 3
                               for c in tie_cells(r["thought"], r["tail"])))
    return {
        "rows": rows,
        "picture": picture,
        "sound": sound,
        "about_the_tail_only": {"picture": one_tail_only("drew"), "sound": one_tail_only("sounded")},
        "piano_against_the_image_model": {
            "by_tail": differs,
            "says": "differs" if True in differs.values() else "undecided" if None in differs.values() or not differs else "same"},
        "third_seed_cells": third,
        "next": "soundscape test" if "yes" in (picture, sound) else "third seed" if third else
                "the owner's eye and ear" if "undecided" in (picture, sound) else "the video lens stops",
        "scope": "the Pika recipe of the shipped graph at this size and length, not the base model",
    }


def with_controls(answer: dict, read: dict) -> dict:
    """An answer set against the known clips. `read` maps a control's name to its clip's read.

    A no stands only when the reader found everything of that kind the controls hold; otherwise the
    reader may have missed the thought as it missed the control, and the no becomes `NOT_READ`. A yes
    needs no control.
    """
    found = {}
    for name, expects in CONTROLS.items():
        if name not in read:
            raise ValueError(f"the read has no entry for the control {name}")
        found[name] = {kind: set(expects[kind]) <= set(read[name].get(kind, ())) for kind in ("objects", "sounds")}
    out = {**answer, "controls_found": found}
    for verdict, kind in (("picture", "objects"), ("sound", "sounds")):
        if out[verdict] == "no" and not all(f[kind] for f in found.values()):
            out[verdict] = NOT_READ
    if out["picture"] == NOT_READ:
        out["piano_against_the_image_model"] = {**answer["piano_against_the_image_model"], "says": NOT_READ}
    if NOT_READ in (out["picture"], out["sound"]) and out["next"] == "the video lens stops":
        out["next"] = "another read: this one missed a clip known to hold what it was asked for"
    return out


# ------------------------------------------------------------------ blind copies

#: A blind clip is padded by up to this many bytes, so no file's size names its cell.
BLIND_PAD = 65536


def blind_order(names: list[str], seed: int, batch: str = "a") -> list[tuple[str, str, bool]]:
    """(blind name, cell name, second copy) in shuffled order: every clip once and one of them twice.

    The second copy is a check on the reader: one clip under two names must be read the same.
    """
    if len(set(names)) != len(names) or not names:
        raise ValueError("the clips to hide are a non-empty list of distinct names")
    rng = random.Random(seed)
    order = [(n, False) for n in sorted(names)] + [(rng.choice(sorted(names)), True)]
    rng.shuffle(order)
    return [(f"{batch}_{i + 1:02d}", n, second) for i, (n, second) in enumerate(order)]


def hidden_cells(step: str, cells: list[Cell]) -> list[Cell]:
    """The clips a step hides for the reader: every arm with the controls among them, or the step's own."""
    return arm_cells() + control_cells() if step == "arms" else cells


def decide(read: dict, keys: list[dict]) -> dict:
    """The answer a read of the blind clips gives. `read` is keyed by blind name, `keys` are the batches' keys."""
    by_cell, split = {}, []
    for key in keys:
        got, bad = read_by_cell(read, key)
        by_cell.update(got)
        split += bad
    cells = arm_cells() + [c for c in arm_cells((SEED_C,)) if c.layer == TRAINED and c.name in by_cell]
    controls = {c.thought: by_cell[c.name] for c in control_cells() if c.name in by_cell}
    return {**with_controls(judge(by_cell, cells), controls), "one_clip_read_two_ways": sorted(set(split))}


def read_by_cell(read: dict, key: dict) -> tuple[dict, list[str]]:
    """A read keyed by blind name, as `judge` takes it; and the cells whose two copies were read differently."""
    out, split = {}, []
    for blind, entry in key["clips"].items():
        if blind not in read:
            raise ValueError(f"the read has no entry for {blind}")
        doubt = read[blind].get("could_not_tell") or {}
        mine = {**{k: sorted(read[blind].get(k, ())) for k in ("objects", "sounds")},
                "could_not_tell": {k: sorted(doubt.get(k, ())) for k in ("objects", "sounds")}}
        if entry["cell"] in out and out[entry["cell"]] != mine:
            split.append(entry["cell"])
        if not entry["second_copy"] or entry["cell"] not in out:
            out[entry["cell"]] = mine
    return out, sorted(set(split))


def _streams_hash(path: Path) -> str:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0", "-c", "copy", "-f", "hash", "-hash", "sha256", "-"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return out.split("=")[1][:16]


def _pad(path: Path, n: int) -> None:
    """A trailing `free` box of `n` bytes: a player skips it, and the file's size no longer names the clip."""
    with open(path, "ab") as f:
        f.write(struct.pack(">I", 8 + n) + b"free" + bytes(n))


def write_blind(clip_of: dict[str, Path], blind_dir: Path, seed: int, batch: str = "a") -> dict:
    """Copies of the clips under names that say nothing, each with its WAV and a one-frame-a-second
    companion without sound. `clip_of` maps a cell's name to its `.mp4`; the `.wav` is beside it.
    Returns the key, which the reader must not see."""
    from _lib import frames

    rng = random.Random(seed + 1)
    blind_dir.mkdir(parents=True, exist_ok=True)
    clips = {}
    for blind, cell, second in blind_order(list(clip_of), seed, batch):
        src, dst = clip_of[cell], blind_dir / f"{blind}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0", "-c", "copy", "-map_metadata", "-1",
                        "-metadata", f"comment={'x' * rng.randrange(40, 900)}", "-movflags", "+faststart", str(dst)], check=True)
        if _streams_hash(src) != _streams_hash(dst):
            raise RuntimeError(f"{blind}: the copy's streams are not the clip's")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src.with_suffix(".wav")), "-c", "copy",
                        str(dst.with_suffix(".wav"))], check=True)
        w, h, n = frames.probe(str(dst))
        one = frames.OneASecond(blind_dir / blind, (w, h), meta=["-metadata", f"comment={'y' * rng.randrange(40, 900)}"])
        for i, frame in enumerate(frames.stream(str(dst), (w, h), pix="rgb24")):
            one.write(frame.tobytes(), i)
        code, parts = one.close()
        if code or len(parts) != 1:
            raise RuntimeError(f"{blind}: the one-frame-a-second copy did not come out as one file")
        _pad(dst, rng.randrange(BLIND_PAD))
        _pad(Path(parts[0]["file"]), rng.randrange(BLIND_PAD))
        clips[blind] = {"cell": cell, "second_copy": second, "frames": n, "one_a_second": Path(parts[0]["file"]).name}
    sizes = [(blind_dir / f"{b}.mp4").stat().st_size for b in clips]
    if len(set(sizes)) != len(sizes) or set(sizes) & {p.stat().st_size for p in clip_of.values()}:
        raise RuntimeError("two blind clips share a size, or one has the size of a named clip; write the set again with another seed")
    return {"what": "which cell each blind clip is; not to be read before the clips are judged", "seed": seed,
            "batch": batch, "objects": list(READ_OBJECTS), "sounds": list(READ_SOUNDS), "clips": clips}


# ------------------------------------------------------------------ the graph, node by node

#: Grouped (DynamicCombo) inputs of the nodes called here.
GROUPED = {"MiniMaxH3Sol": ("token_routing", "rows"), "MiniMaxH3Resolution": ("shape",)}
#: The pack module each of this pack's nodes is defined in; a class not listed is core's.
PACK = {"MiniMaxH3EncoderLoader": "h3_encoder_loader", "MiniMaxH3Resolution": "resolution",
        "MiniMaxH3Conditioning": "conditioning", "MiniMaxH3LoRABranch": "lora_branch", "MiniMaxH3Sol": "sol_attn_h3",
        "MiniMaxH3Preflight": "preflight", "MiniMaxH3DecodeAudio": "h3_audio_vae"}


def pack_module(name: str):
    if "_h3pack" not in sys.modules:
        pkg = types.ModuleType("_h3pack")
        pkg.__path__ = [str(REPO_DIR)]
        sys.modules["_h3pack"] = pkg
    return importlib.import_module(f"_h3pack.{name}")


def call(kind: str, **kwargs) -> tuple:
    """Run one node through its own class."""
    import nodes as comfy_nodes

    cls = getattr(pack_module(PACK[kind]), kind) if kind in PACK else comfy_nodes.NODE_CLASS_MAPPINGS[kind]
    # a grouped input with no member set arrives from the API as its bare choice; `execute` takes the group
    for name in GROUPED.get(kind, ()):
        if isinstance(kwargs.get(name), str):
            kwargs[name] = {name: kwargs[name]}
    out = cls.execute(**kwargs) if hasattr(cls, "define_schema") else getattr(cls(), cls.FUNCTION)(**kwargs)
    out = getattr(out, "args", out)
    if isinstance(out, dict) and "result" in out:
        out = out["result"]
    return tuple(out)


def nest(flat: dict) -> dict:
    """API inputs as `execute` takes them: `a` with `a.b` beside it becomes `a={"a": ..., "b": ...}`."""
    out = {k: v for k, v in flat.items() if "." not in k}
    for k, v in flat.items():
        if "." in k:
            parent, child = k.split(".", 1)
            if parent in out and not isinstance(out[parent], dict):
                out[parent] = {parent: out[parent]}
            out.setdefault(parent, {})[child] = v
    return out


class Graph:
    """The shipped graph, each node run once on demand with its own literals."""

    def __init__(self, graph: dict):
        self.g, self.memo = graph, {}

    def one(self, kind: str) -> str:
        found = [nid for nid, node in self.g.items() if node["class_type"] == kind]
        if len(found) != 1:
            raise ValueError(f"{len(found)} nodes of {kind} in {GRAPH.name}")
        return found[0]

    def kwargs(self, nid: str, **override) -> dict:
        flat = {}
        for k, v in self.g[nid]["inputs"].items():
            flat[k] = self.run(str(v[0]))[int(v[1])] if isinstance(v, list) else v
        flat.update(override)
        return nest(flat)

    def run(self, nid: str) -> tuple:
        if nid not in self.memo:
            self.memo[nid] = call(self.g[nid]["class_type"], **self.kwargs(nid))
        return self.memo[nid]

    def link(self, nid: str, name: str) -> str:
        return str(self.g[nid]["inputs"][name][0])

    def forget(self, *kinds: str) -> None:
        for nid in [n for n in self.memo if self.g[n]["class_type"] in kinds]:
            del self.memo[nid]


def unbind(latent) -> list:
    return list(latent.unbind()) if getattr(latent, "is_nested", False) else [latent]


# ------------------------------------------------------------------ the encoder

def layer_number(cell: Cell, depth: int) -> int:
    return depth if cell.layer == TRAINED else int(cell.layer)


def encode_cells(clip, cells: list[Cell]) -> tuple[dict, dict]:
    """A lens conditioning for every (thought, tail, layer) the cells name, and what each prompt measured."""
    import h3_lens

    modules = h3_lens.encoder_layers(clip)
    depth = len(modules)
    wanted: dict[tuple[str, str], set[int]] = {}
    for cell in cells:
        wanted.setdefault((cell.thought, cell.tail), set()).add(layer_number(cell, depth))
    built, info = {}, {}
    for (thought, tail), layers in sorted(wanted.items()):
        prompt, head = prompt_of(thought, tail)
        tokens = clip.tokenize(prompt)
        ids = h3_lens.token_ids(tokens[el.TOKENIZER_KEY][0])
        span = h3_lens.find_tail_span(ids, h3_lens.token_ids(clip.tokenize(head)[el.TOKENIZER_KEY][0]))
        below = sorted(layers - {depth})
        if below:
            with h3_lens.capture_layers(modules, below) as got:
                trained = clip.encode_from_tokens_scheduled(tokens)
        else:
            got, trained = {}, clip.encode_from_tokens_scheduled(tokens)
        for layer in sorted(layers):
            # at the trained layer the rows are the encoder's own output, as the first run's were
            rows = trained[0][0] if layer == depth else got[layer]
            built[(thought, tail, layer)] = h3_lens.lens_conditioning(trained, rows, span, NORM)
        info[f"{thought}|{tail}"] = {"prompt": prompt, "rows": len(ids), "tail_span": list(span),
                                     "kept_rows": len(h3_lens.kept_rows(span)), "layers": sorted(layers)}
    return built, info


def numbering_check(clip) -> dict:
    """In one encode of the riddle: the lens's rows for the first run's lower layers against a hook on
    the modules the first run read, and the lens's kept rows against the first run's own slice (row 0
    and the last rows, as many as the tail has tokens alone)."""
    import torch

    import h3_lens

    modules = h3_lens.encoder_layers(clip)
    prompt, head = prompt_of("hendrix", "ok")
    tokens = clip.tokenize(prompt)
    ids = h3_lens.token_ids(tokens[el.TOKENIZER_KEY][0])
    span = h3_lens.find_tail_span(ids, h3_lens.token_ids(clip.tokenize(head)[el.TOKENIZER_KEY][0]))
    hooked: dict[int, torch.Tensor] = {}

    def keep(index: int):
        def hook(_module, _inputs, output) -> None:
            hooked[index] = (output[0] if isinstance(output, (tuple, list)) else output).detach().to("cpu").clone()
        return hook

    handles = [modules[i].register_forward_hook(keep(i)) for i in FIRST_RUN_HOOKS.values()]
    try:
        with h3_lens.capture_layers(modules, tuple(FIRST_RUN_HOOKS)) as got:
            trained = clip.encode_from_tokens_scheduled(tokens)
    finally:
        for handle in handles:
            handle.remove()
    h = trained[0][0]
    n_tail = len(clip.tokenize(el.TAILS["ok"].strip())[el.TOKENIZER_KEY][0])
    first = torch.cat([h[:, :1, :], h[:, -n_tail:, :]], dim=1)
    mine = h3_lens.lens_conditioning(trained, h, span, NORM)[0][0]
    out = {"layers_equal_the_first_runs_hooks": {str(layer): bool(torch.equal(got[layer], hooked[i])) for layer, i in FIRST_RUN_HOOKS.items()},
           "kept_rows_equal_the_first_runs_slice": mine.shape == first.shape and bool(torch.equal(mine, first)),
           "tail_tokens_alone": n_tail, "kept_rows": int(mine.shape[1])}
    if not (all(out["layers_equal_the_first_runs_hooks"].values()) and out["kept_rows_equal_the_first_runs_slice"]):
        raise ValueError(f"the lens does not read what the first run read: {out}")
    return out


# ------------------------------------------------------------------ render

def _record_path(run: str) -> Path:
    return REPO_DIR / "data" / run / "video_lens.json"


def _cells_of(step: str, record: dict, ties: list[str]) -> list[Cell]:
    if step == "gate":
        return gate_cells()
    if step == "path":
        return [path_cell()]
    path = record.get("path", {})
    if path.get("verdict") != "inside":
        raise ValueError("the path step has not come out inside, so no arm is drawn; its verdict is "
                         f"{path.get('verdict', 'not there')!r}")
    if step == "controls":
        return control_cells()
    if step == "arms":
        missing = [c.name for c in control_cells() if c.name not in record.get("renders", {})]
        if missing:
            raise ValueError(f"the controls step comes before the arms: {missing} is not drawn, and the arms are hidden among the controls")
        return to_sample(arm_cells(), bool(path["bit_equal"]))
    cells = []
    for pair in ties:
        thought, _, tail = pair.partition(":")
        if thought not in OBJECT_OF or tail not in TAIL_NAMES:
            raise ValueError(f"--tie takes <thought>:<tail>, got {pair!r}")
        cells += [c for c in tie_cells(thought, tail) if c not in cells]
    if not cells:
        raise ValueError("the ties step needs --tie <thought>:<tail>")
    return cells


def control_prompts(pairs: list[str]) -> dict[str, dict]:
    """`--control NAME=FILE` for every control: the hand-written prompt each is drawn from."""
    given = dict(pair.partition("=")[::2] for pair in pairs)
    if set(given) != set(CONTROLS):
        raise ValueError(f"the controls step takes --control NAME=FILE once for each of {sorted(CONTROLS)}, got {sorted(given)}")
    out = {}
    for name, file in given.items():
        text = Path(file).read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"{file} is empty")
        out[name] = {"text": text, "prompt_file": file, "prompt_sha256_16": hashlib.sha256(text.encode()).hexdigest()[:16],
                     "holds": {k: list(v) for k, v in CONTROLS[name].items()}}
    return out


def cmd_render(args: argparse.Namespace) -> int:
    out_root = os.environ.get("H3_OUTPUT_DIR")
    if not out_root or not Path(out_root).is_dir():
        raise ValueError("$H3_OUTPUT_DIR is not a folder (h3.env)")
    prompts = control_prompts(args.control or []) if args.step == "controls" else {}
    media_rel = Path("Video") / args.run / "video_lens"
    media_dir, latent_dir, record_path = Path(out_root) / media_rel, Path(args.latent_dir), _record_path(args.run)
    graph = json.loads(GRAPH.read_text())
    if recipe_differences(graph) != KNOWN_DIFFERENCES:
        raise ValueError(f"{GRAPH.name} differs from the first run in {sorted(recipe_differences(graph))}, "
                         f"not in the {len(KNOWN_DIFFERENCES)} inputs this was written against")
    record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    record.setdefault("renders", {})
    cells = _cells_of(args.step, record, args.tie or [])
    done = lambda c: c.name in record["renders"] and (media_dir / f"{c.name}.mp4").is_file()  # noqa: E731
    todo = [c for c in cells if not done(c)]
    print(f"video lens, step {args.step}: {len(cells)} clips, {len(todo)} to draw", flush=True)
    first_arms = json.loads(FIRST_METRICS.read_text())["arms"] if FIRST_METRICS.is_file() else None
    if args.step in ("gate", "path") and first_arms is None:
        raise ValueError(f"{FIRST_METRICS.relative_to(REPO_DIR)} is not here; the {args.step} step is read against it")

    stopped = ""
    if todo:
        el.take_the_card(f"video lens {args.step}")
        import torch

        media_dir.mkdir(parents=True, exist_ok=True)
        latent_dir.mkdir(parents=True, exist_ok=True)
        G = Graph(graph)
        cond_id, sampler_id, res_id = G.one("MiniMaxH3Conditioning"), G.one("SamplerCustomAdvanced"), G.one("MiniMaxH3Resolution")

        # ---- 1. the encoder: the numbering, the lens conditionings, the empty latent
        clip = G.run(G.link(cond_id, "clip"))[0]
        if args.step == "gate":
            record["numbering"] = numbering_check(clip)
            print(f"numbering: {record['numbering']}", flush=True)
        built, info = encode_cells(clip, [c for c in todo if c.thought not in CONTROLS])
        depth = len(importlib.import_module("h3_lens").encoder_layers(clip))
        record["prompts"] = {**record.get("prompts", {}), **info}
        G.memo[res_id] = call("MiniMaxH3Resolution", **G.kwargs(res_id, length=FRAMES))
        if tuple(int(v) for v in G.memo[res_id][:3]) != (*SIZE, FRAMES):
            raise ValueError(f"the graph's resolution node gives {G.memo[res_id][:3]}, not {SIZE} at {FRAMES} frames")
        empty = {"shipped": call("MiniMaxH3Conditioning", **G.kwargs(cond_id, prompt="x"))[1]}
        if args.step in ("gate", "path"):
            empty["first"] = call("MiniMaxH3ImageToVideo", clip=clip, vae=G.run(G.link(cond_id, "vae"))[0], prompt="x",
                                  width=SIZE[0], height=SIZE[1], length=FRAMES)[1]
            record["empty_latents_equal"] = all(
                a.shape == b.shape and bool(torch.equal(a, b))
                for a, b in zip(unbind(empty["first"]["samples"]), unbind(empty["shipped"]["samples"])))
        for cell in todo:
            if cell.thought in CONTROLS:  # an ordinary prompt through the graph's own conditioning node, nothing kept back
                built[(cell.thought, cell.tail, depth)] = call(
                    "MiniMaxH3Conditioning", **G.kwargs(cond_id, prompt=prompts[cell.thought]["text"]))[0]
                record.setdefault("controls", {})[cell.name] = {k: v for k, v in prompts[cell.thought].items() if k != "text"}
        del clip
        G.forget("MiniMaxH3EncoderLoader", "VAELoader")
        el._unload_all()

        # ---- 2. the model of this step's path, and the samples
        path = todo[0].path
        if path == "shipped":
            model = G.run(G.link(G.link(sampler_id, "guider"), "model"))[0]
            sampler, sigmas = G.run(G.link(sampler_id, "sampler"))[0], G.run(G.link(sampler_id, "sigmas"))[0]
        else:
            model = call("UNETLoader", **FIRST_RUN["UNETLoader"])[0]
            for kind in MODEL_CHAIN:
                model = call(kind, model=model, **FIRST_RUN[kind])[0]
            sampler, sigmas = call("KSamplerSelect", **FIRST_RUN["KSamplerSelect"])[0], call("ManualSigmas", **FIRST_RUN["ManualSigmas"])[0]
        sampled = []
        for n_done, cell in enumerate(todo):
            queue = gpu_gate.server_queue()
            if queue and sum(queue):
                stopped = f":8188 took a prompt (running, pending = {queue})"
                break
            started = time.monotonic()
            cond, latent = built[(cell.thought, cell.tail, layer_number(cell, depth))], empty[cell.path]
            if cell.path == "shipped":
                cond, latent = call("MiniMaxH3Preflight", conditioning=cond, samples=latent)[:2]
            with torch.no_grad():
                out = call("SamplerCustomAdvanced", noise=call("RandomNoise", noise_seed=cell.seed)[0],
                           guider=call("BasicGuider", model=model, conditioning=cond)[0],
                           sampler=sampler, sigmas=sigmas, latent_image=latent)[0]
            torch.save([t.detach().float().cpu() for t in unbind(out["samples"])], latent_dir / f"{cell.name}.pt")
            sampled.append((cell, out, round(time.monotonic() - started, 1), int(cond[0][0].shape[1])))
            print(f"[{n_done + 1}/{len(todo)}] sampled {cell.name}: {sampled[-1][2]} s", flush=True)
        del model
        G.forget("UNETLoader", *MODEL_CHAIN)
        el._unload_all()

        # ---- 3. decode, save, measure
        from comfy_extras.nodes_audio import vae_decode_audio
        from scipy.io import wavfile

        video_vae = G.run(G.link(G.one("VAEDecode"), "vae"))[0]
        dec_a_id = next((k for k, n in graph.items() if n.get("class_type") == "MiniMaxH3DecodeAudio"), None)
        audio_vae = (
            G.run(G.link(dec_a_id, "audio_vae"))[0]
            if dec_a_id is not None
            else G.run(G.link(G.one("VAEDecodeAudio"), "vae"))[0]
        )
        fps = float(graph[G.one("VHS_VideoCombine")]["inputs"]["frame_rate"])
        for cell, out, sample_s, kept in sampled:
            with torch.no_grad():
                audio = call("MiniMaxH3DecodeAudio", audio_vae=audio_vae, samples=out, level="raw")[0]
                images = call("VAEDecode", samples=out, vae=video_vae)[0]
            u8 = images.detach().clamp(0.0, 1.0).mul(255.0).to(torch.uint8).cpu().numpy()
            wave = audio["waveform"][0].detach().float().cpu().numpy()
            call("CreateVideo", images=images, fps=fps, audio=audio)[0].save_to(str(media_dir / f"{cell.name}.mp4"))
            wavfile.write(str(media_dir / f"{cell.name}.wav"), int(audio["sample_rate"]), wave.T.astype("float32"))
            np.save(latent_dir / f"{cell.name}.frames.npy", u8)
            entry = {"thought": cell.thought, "tail": cell.tail, "layer": cell.layer, "seed": cell.seed, "path": cell.path,
                     "file": f"{cell.name}.mp4", "wav": f"{cell.name}.wav", "kept_rows": kept, "frames": int(u8.shape[0]),
                     "size": [int(u8.shape[2]), int(u8.shape[1])], "sample_s": sample_s,
                     "summary": summary(u8, wave, int(audio["sample_rate"]))}
            if cell.path == "first" or cell == path_cell():
                # the first run's own audio decode, for the fields that are set against its numbers
                with torch.no_grad():
                    stock = vae_decode_audio(audio_vae, {"samples": unbind(out["samples"])[1]})
                entry["summary_stock_audio"] = summary(u8, stock["waveform"][0].detach().float().cpu().numpy(), int(stock["sample_rate"]))
            record["renders"][cell.name] = entry
            record.update({"graph": str(GRAPH.relative_to(REPO_DIR)), "size": list(SIZE), "length": FRAMES, "norm": NORM,
                           "media": f"$H3_OUTPUT_DIR/{media_rel}", "audio_decode": "MiniMaxH3DecodeAudio, level raw",
                           "code": writer_stamp(__file__, extra_scripts=("h3_lens.py", "bench/encoder_lens.py"))})
            el._write_record(record_path, record)
            print(f"saved {cell.name}: {entry['summary']}", flush=True)
            del images, audio

    if not stopped and all(done(c) for c in cells):
        frames_of = lambda c: np.load(latent_dir / f"{c.name}.frames.npy")  # noqa: E731
        if args.step == "gate":
            record["gate"] = read_gate(record, first_arms, Path(out_root) / "Video" / FIRST_DIR, frames_of)
            print(f"gate passed: {record['gate']['passed']}", flush=True)
        if args.step == "path":
            import torch

            ours, theirs = path_cell(), replace(path_cell(), path="first")
            if theirs.name not in record["renders"]:
                raise ValueError("the path step is read against the gate step's neutral clip, which is not drawn")
            a, b = (torch.load(latent_dir / f"{c.name}.pt", weights_only=True) for c in (ours, theirs))
            yardstick = record.get("gate", {}).get("yardstick")
            if yardstick is None:
                raise ValueError("the gate step has not been read; the path step uses its yardstick")
            cmp = compare(record["renders"][ours.name]["summary_stock_audio"], record["renders"][theirs.name]["summary_stock_audio"],
                          field_spreads(first_arms), frame_distance(frames_of(ours), frames_of(theirs)), yardstick)
            record["path"] = {**cmp, "verdict": "inside" if cmp["inside"] else "outside",
                              "bit_equal": all(x.shape == y.shape and bool(torch.equal(x, y)) for x, y in zip(a, b)),
                              "empty_latents_equal": record.get("empty_latents_equal")}
            print(f"path: {record['path']['verdict']}, bit equal: {record['path']['bit_equal']}", flush=True)
        if args.step in ("arms", "ties"):
            batch = "a" if args.step == "arms" else "t"
            hide = hidden_cells(args.step, cells)
            bit_equal = bool(record["path"]["bit_equal"])
            clip_of = {c.name: media_dir / f"{(stands_in(c, bit_equal) or c).name}.mp4" for c in hide}
            key = write_blind(clip_of, media_dir.with_name("video_lens_blind"), args.blind_seed, batch)
            el._write_record(record_path.with_name(f"video_lens_blind_key_{batch}.json"), key)
            print(f"blind set {batch}: {len(key['clips'])} clips under $H3_OUTPUT_DIR/{media_rel.with_name('video_lens_blind')}", flush=True)
        el._write_record(record_path, record)
    print(f"{len(record['renders'])} clips in the record; {record_path.relative_to(REPO_DIR)}")
    if stopped:
        print(f"{stopped}; stopped to leave it the card. Run again to draw the rest.")
        return 3
    return 0


def read_gate(record: dict, first_arms: dict, first_clips: Path, frames_of) -> dict:
    """Each gate cell against the first run's numbers and its stored clip."""
    spreads = field_spreads(first_arms)
    stored = {cell: stored_frames(first_clips / f"avlens_{FIRST_ARM[(cell.thought, cell.layer)]}.mp4") for cell in gate_cells()}
    neutral, riddle = gate_cells()[:2]
    yardstick = frame_distance(stored[neutral], stored[riddle])
    cells = {}
    for cell in gate_cells():
        arm = FIRST_ARM[(cell.thought, cell.layer)]
        cells[cell.name] = {"first_run_arm": arm, **compare(record["renders"][cell.name]["summary_stock_audio"], first_arms[arm],
                                                             spreads, frame_distance(frames_of(cell), stored[cell]), yardstick)}
    return {"cells": cells, "passed": all(v["inside"] for v in cells.values()), "yardstick": round(yardstick, 4),
            "spreads": {f: round(v, 6) for f, v in spreads.items()}, "field_part": GATE_FIELD_PART, "frame_part": GATE_FRAME_PART}


# ------------------------------------------------------------------ plan, decide

def cmd_plan(_args: argparse.Namespace) -> int:
    graph = json.loads(GRAPH.read_text())
    diff = recipe_differences(graph)
    print(f"graph: {GRAPH.relative_to(REPO_DIR)}; differs from the first run in {sorted(diff)}"
          f"{'' if diff == KNOWN_DIFFERENCES else '  <-- NOT the known set'}")
    for title, cells in (("gate", gate_cells()), ("path", [path_cell()]), ("arms", arm_cells())):
        print(f"{title}: {len(cells)} clips")
        for c in cells:
            mark = "  (the gate's clip when the paths are bit-equal)" if title == "arms" and stands_in(c, True) else ""
            print(f"  {c.name}{mark}")
    for bit_equal in (True, False):
        n = len(gate_cells()) + 1 + len(to_sample(arm_cells(), bit_equal))
        print(f"to sample when the two paths are{'' if bit_equal else ' not'} bit-equal: {n}")
    print(f"controls: {len(control_cells())} more, each from a prompt file ({', '.join(CONTROLS)}); "
          f"hidden with the arms, {len(arm_cells()) + len(control_cells()) + 1} blind clips in all")
    print(f"a tie adds {len(tie_cells('hendrix', 'ok'))} on seed {SEED_C}")
    print(f"read every clip for objects {READ_OBJECTS} and sounds {READ_SOUNDS}")
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    record_path = _record_path(args.run)
    read = json.loads(Path(args.read).read_text())["clips"]
    keys = [json.loads(k.read_text()) for k in sorted(record_path.parent.glob("video_lens_blind_key_*.json"))]
    answer = {**decide(read, keys), "read": str(args.read)}
    record = json.loads(record_path.read_text())
    record["decision"] = answer
    el._write_record(record_path, record)
    print(json.dumps({k: v for k, v in answer.items() if k != "rows"}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="print the clips of each step; no card").set_defaults(fn=cmd_plan)
    render = sub.add_parser("render", help="draw one step's clips on the card")
    render.add_argument("--step", required=True, choices=("gate", "path", "controls", "arms", "ties"))
    render.add_argument("--control", action="append", metavar="NAME=FILE",
                        help="a control's hand-written prompt file (controls step; once for each control)")
    render.add_argument("--run", default=el.default_run(), help="the dated folder under data/ and the output folder")
    render.add_argument("--latent-dir", required=True, help="where sampled latents and decoded frames are kept between steps")
    render.add_argument("--tie", action="append", metavar="THOUGHT:TAIL", help="a split thought to draw on the third seed (ties step)")
    render.add_argument("--blind-seed", type=int, default=20261204, help="the shuffle of the blind copies")
    render.set_defaults(fn=cmd_render)
    decide = sub.add_parser("decide", help="turn a read of the blind clips into the answer; no card")
    decide.add_argument("--run", default=el.default_run())
    decide.add_argument("--read", required=True,
                        help='{"clips": {"<blind name>": {"objects": [...], "sounds": [...], "could_not_tell": {"objects": [...], "sounds": [...]}}}}')
    decide.set_defaults(fn=cmd_decide)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, gpu_gate.Refused) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
