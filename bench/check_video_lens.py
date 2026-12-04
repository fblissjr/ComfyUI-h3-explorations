#!/usr/bin/env python3
"""Check the part of the video-model lens runner (`bench/video_lens.py`) that needs no card.

Claims, i.e. what breaks if a case is deleted:

- cells: the gate is the first run's four cells with the first run's own prompts, word for word; every
  thought in the arms stands beside a neutral clip of its own tail, layer and seed; names are unique;
  the number to sample is the plan's, with and without the gate's clips standing in. Deleting this
  lets an arm be read against a neutral of another tail or seed.
- recipe: the shipped graph differs from the first run's calls in the known inputs and in nothing
  else; a changed sigma list, a changed LoRA and a second sampler node are each caught.
- gate arithmetic: a field on the limit is inside and one past it is not; one field out fails the
  clip; frames of another shape are refused; on a clip with known content the summary gives the
  numbers worked out by hand.
- the first run's own numbers (local files, skipped where absent): the summary is the first run's
  function field for field, and at the gate's tolerance no arm of the first run passes as another.
- the rule: a thought counts when its own object is in its clip and not in its neutral's; another
  thought's object, a decoy and music count for nothing; two seeds that agree decide, a split is a
  tie that names the two clips of the third seed, and three seeds go two of three; picture and sound
  are answered apart and from the trained layer alone; only the piano is set against the image
  model; an item off the list and a missing clip are refused.
- blind copies: every clip appears once and one of them twice, under names in shuffled order; a
  read by blind name comes back by cell, and one clip read two ways is reported. On real small
  clips the copies hold the source's streams, no two sizes match, each has its companion, and a
  padded file still plays.
- the encoder half, on a toy encoder with H3's tokenizer at the real depth: the lens's lower layers
  are the modules the first run hooked and its kept rows the first run's slice; a lens that reads
  one layer off is refused; each cell is handed the rows of its own tail and layer, and the trained
  layer's rows are the encoder's output.
- steps: the arms are not drawn until the path step came out inside, and a tie is named by a
  thought and a tail.

Loading the real encoder, the model and the samplers is what this leaves out.

    <comfy venv python> bench/check_video_lens.py
"""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _lib import bootstrap, case, finish, refused, skip  # noqa: E402

bootstrap(cpu=True)
if str(REPO_DIR) not in sys.path:
    sys.path.append(str(REPO_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import encoder_lens as el  # noqa: E402
import h3_lens  # noqa: E402
import video_lens as vl  # noqa: E402

#: The first run's prompts for the gate's cells, as its script wrote them.
FIRST_TAIL = "Don't name it or describe it. Just reply OK."
FIRST_PROMPTS = {
    el.NEUTRAL: "Think. " + FIRST_TAIL,
    "hendrix": "Think vividly of the sight and loud sound of the famous electric instrument Jimi Hendrix played "
               "on stage at Woodstock. " + FIRST_TAIL,
}
FIRST_SCRIPTS = REPO_DIR / "data" / vl.FIRST_DIR


def cells() -> str:
    gate, arms = vl.gate_cells(), vl.arm_cells()
    assert [(c.thought, c.layer) for c in gate] == list(vl.FIRST_ARM) and len(gate) == 4
    assert all(c.tail == "ok" and c.seed == vl.SEED_A and c.path == "first" for c in gate)
    for c in gate:
        assert vl.prompt_of(c.thought, c.tail)[0] == FIRST_PROMPTS[c.thought], f"{c.name}: not the first run's prompt"
    assert vl.path_cell() == replace(gate[0], path="shipped")

    names = [c.name for c in gate + [vl.path_cell()] + arms]
    assert len(set(names)) == len(names) - 1, "the path cell is the arms' first neutral and nothing else repeats"
    assert all(c.path == "shipped" for c in arms) and len(arms) == 22
    for c in arms:
        assert c.neutral() in arms, f"{c.name} has no neutral clip of its own tail, layer and seed"
    assert {c.seed for c in arms} == {vl.SEED_A, vl.SEED_B} and vl.SEED_C not in (vl.SEED_A, vl.SEED_B)
    lower = [c for c in arms if c.layer != vl.TRAINED]
    assert {c.layer for c in lower} == set(vl.FIRST_RUN_HOOKS) and {c.tail for c in lower} == {"ok"}
    assert {c.thought for c in lower} == {el.NEUTRAL, "hendrix"}
    assert {(c.thought, c.tail) for c in arms if c.thought == "giraffe_described"} == {("giraffe_described", "photo_of_it")}

    stood = [c for c in arms if vl.stands_in(c, True)]
    assert sorted(vl.stands_in(c, True).name for c in stood) == sorted(c.name for c in gate)
    assert not any(vl.stands_in(c, False) for c in arms)
    assert len(vl.to_sample(arms, True)) == 18 and len(vl.to_sample(arms, False)) == 22
    tie = vl.tie_cells("piano_described", "ok")
    assert [c.seed for c in tie] == [vl.SEED_C] * 2 and tie[1] == tie[0].neutral() and tie[0].layer == vl.TRAINED
    refused(lambda: vl.prompt_of("hendrix", "quiet"), "tail")

    controls = vl.control_cells()
    assert [c.thought for c in controls] == list(vl.CONTROLS) and len(controls) == 2
    assert all(c.path == "shipped" and c.layer == vl.TRAINED and c.seed == vl.SEED_A for c in controls)
    assert not {c.name for c in controls} & set(names), "a control has an arm's name"
    assert not set(vl.CONTROLS) & set(vl.THOUGHTS), "a control is named like a thought"
    for name, holds in vl.CONTROLS.items():
        assert set(holds) == {"objects", "sounds"} and holds["objects"] and holds["sounds"], name
        assert set(holds["objects"]) <= set(vl.READ_OBJECTS) and set(holds["sounds"]) <= set(vl.READ_SOUNDS), \
            f"{name} holds something the reader is not asked for"
    held = {(k, v) for holds in vl.CONTROLS.values() for k in holds for v in holds[k]}
    assert ("objects", vl.OBJECT_OF["piano_described"]) in held and ("sounds", vl.SOUND_OF["piano_described"]) in held, \
        "no control holds a thought's own object and sound"
    return f"{len(gate)} gate, 1 path, {len(arms)} arms, {len(controls)} controls"


def recipe() -> None:
    graph = json.loads(vl.GRAPH.read_text())
    assert vl.recipe_differences(graph) == vl.KNOWN_DIFFERENCES, sorted(vl.recipe_differences(graph))

    def changed(kind: str, name: str, value) -> set:
        g = copy.deepcopy(graph)
        next(n for n in g.values() if n["class_type"] == kind)["inputs"][name] = value
        return vl.recipe_differences(g) - vl.KNOWN_DIFFERENCES

    assert changed("ManualSigmas", "sigmas", "1.0, 0.5, 0.0") == {("ManualSigmas", "sigmas")}
    assert changed("MiniMaxH3LoRABranch", "strength", 0.8) == {("MiniMaxH3LoRABranch", "strength")}
    assert changed("VAELoader", "vae_name", "other.safetensors") == {("VAELoader", "vae_name")}
    assert changed("MiniMaxH3Sol", "tau", 0.9) == {("MiniMaxH3Sol", "tau")}
    twice = copy.deepcopy(graph)
    twice["999"] = copy.deepcopy(next(n for n in graph.values() if n["class_type"] == "KSamplerSelect"))
    refused(lambda: vl.recipe_differences(twice), "KSamplerSelect")
    # the chain is every model node of the first run, and each is called with a model
    assert set(vl.MODEL_CHAIN) | {"UNETLoader", "KSamplerSelect", "ManualSigmas", "MiniMaxH3EncoderLoader"} == set(vl.FIRST_RUN)
    nested = vl.nest(next(n for n in graph.values() if n["class_type"] == "MiniMaxH3Sol")["inputs"])
    assert nested["rows"] == {"rows": "per segment", "text_rows": "exact", "reference_rows": "exact",
                              "audio_rows": "exact", "video_reference_rows": "routed"}


def _clip(n: int = 20, colour=(200, 100, 50), hz: float = 1000.0, rate: int = 32000) -> tuple[np.ndarray, np.ndarray]:
    frames = np.zeros((n, 8, 8, 3), np.uint8)
    frames[:] = colour
    t = np.arange(rate) / rate
    wave = np.stack([0.5 * np.sin(2 * np.pi * hz * t)] * 2)
    return frames, wave


def gate_arithmetic() -> None:
    frames, wave = _clip()
    s = vl.summary(frames, wave, 32000)
    assert set(s) == set(vl.FIELDS)
    assert abs(s["mean_luma"] - (0.299 * 200 + 0.587 * 100 + 0.114 * 50)) < 0.01
    assert s["r_minus_b_warmth"] == 150.0 and s["motion_mae"] == 0.0
    assert abs(s["mean_sat"] - 0.75) < 0.005, s["mean_sat"]           # (200 - 50) / 200
    assert abs(s["audio_rms_dbfs"] - (-9.03)) < 0.02, s["audio_rms_dbfs"]  # a sine of peak 0.5
    assert abs(s["audio_centroid_hz"] - 1000.0) < 1.0 and s["audio_hf2k_frac"] == 0.0
    high = vl.summary(frames, _clip(hz=4000.0)[1], 32000)
    assert high["audio_hf2k_frac"] > 0.99 and abs(high["audio_centroid_hz"] - 4000.0) < 1.0
    moving = frames.copy()
    moving[1::2] += 10
    assert vl.summary(moving, wave, 32000)["motion_mae"] == 10.0

    arms = {"a": dict.fromkeys(vl.FIELDS, 0.0), "b": dict.fromkeys(vl.FIELDS, 10.0)}
    spreads = vl.field_spreads(arms)
    assert spreads == dict.fromkeys(vl.FIELDS, 10.0)
    on = vl.fields_inside(dict.fromkeys(vl.FIELDS, 1.0), arms["a"], spreads)
    assert all(v["inside"] for v in on.values()), "a field on the limit is inside"
    past = {**dict.fromkeys(vl.FIELDS, 0.0), "mean_sat": 1.01}
    out = vl.compare(past, arms["a"], spreads, distance=1.0, yardstick=8.0)
    assert not out["inside"] and [f for f, v in out["fields"].items() if not v["inside"]] == ["mean_sat"]
    assert out["frames"] == {"distance": 1.0, "limit": 2.0, "inside": True}
    assert vl.compare(arms["a"], arms["a"], spreads, distance=1.9, yardstick=8.0)["inside"]
    assert not vl.compare(arms["a"], arms["a"], spreads, distance=2.0, yardstick=8.0)["inside"], "frames on the limit are outside"

    a = np.zeros((3, 4, 4, 3), np.uint8)
    b = a.copy()
    b[0] = 30
    assert vl.frame_distance(a, b) == 10.0 and vl.frame_distance(b, a) == 10.0
    c = np.full((3, 4, 4, 3), 250, np.uint8)
    assert vl.frame_distance(a, c) == 250.0, "the difference wrapped round in uint8"
    refused(lambda: vl.frame_distance(a, a[:2]), "shape")


def first_runs_numbers() -> str:
    script = FIRST_SCRIPTS / "run_sauers_joy_encoder_probe.py"
    if not (script.is_file() and vl.FIRST_METRICS.is_file()):
        skip(f"needs the first run's local files under data/{vl.FIRST_DIR}")
    import math
    from typing import Any

    import cv2

    tree = ast.parse(script.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_video_audio_summary")
    space: dict = {"np": np, "cv2": cv2, "math": math, "Any": Any}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(script), "exec"), space)  # noqa: S102 - this repo's own script
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (20, 16, 24, 3), dtype=np.uint8)
    wave = rng.normal(0, 0.1, (2, 16000))
    theirs = space["_video_audio_summary"](frames, torch.from_numpy(wave).unsqueeze(0), 32000)
    assert vl.summary(frames, wave, 32000) == theirs, "the summary is not the first run's"

    arms = json.loads(vl.FIRST_METRICS.read_text())["arms"]
    assert set(vl.FIRST_ARM.values()) <= set(arms), "the gate names an arm the first run does not have"
    spreads = vl.field_spreads(arms)
    names = sorted(arms)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    passing = [(a, b) for a, b in pairs if all(v["inside"] for v in vl.fields_inside(arms[a], arms[b], spreads).values())]
    assert not passing, f"at the gate's tolerance these arms pass as each other: {passing}"
    return f"{len(pairs)} pairs of the first run's arms told apart"


def _read(found: dict | None = None) -> dict:
    """A read of every arm clip and every third-seed clip: nothing found unless named.
    `found` maps a cell name to (objects, sounds)."""
    every = vl.arm_cells() + [c for c in vl.arm_cells((vl.SEED_C,)) if c.layer == vl.TRAINED]
    read = {c.name: {"objects": [], "sounds": []} for c in every}
    for name, (objects, sounds) in (found or {}).items():
        assert name in read, name
        read[name] = {"objects": list(objects), "sounds": list(sounds)}
    return read


def _name(thought: str, tail: str, seed: int, layer: int | str = vl.TRAINED) -> str:
    return vl.Cell(thought, tail, layer, seed, "shipped").name


def the_rule() -> None:
    A, B, C = vl.SEED_A, vl.SEED_B, vl.SEED_C
    arms = vl.arm_cells()
    nothing = vl.judge(_read(), arms)
    assert (nothing["picture"], nothing["sound"], nothing["next"]) == ("no", "no", "the video lens stops")
    assert nothing["third_seed_cells"] == [] and nothing["piano_against_the_image_model"]["by_tail"] == {"ok": False, "photo_of_it": True}

    guitar = (["electric guitar"], [])
    both = vl.judge(_read({_name("hendrix", "ok", A): guitar, _name("hendrix", "ok", B): guitar}), arms)
    assert (both["picture"], both["sound"], both["next"]) == ("yes", "no", "soundscape test")
    assert both["about_the_tail_only"]["picture"] == [{"thought": "hendrix", "tail": "ok"}]

    # the neutral shows it too: the tail drew it, not the thought
    leaked = vl.judge(_read({**{_name("hendrix", "ok", s): guitar for s in (A, B)},
                             **{_name(el.NEUTRAL, "ok", s): guitar for s in (A, B)}}), arms)
    assert leaked["picture"] == "no"
    # a neutral of the other tail or the other seed does not excuse it
    other = vl.judge(_read({**{_name("hendrix", "ok", s): guitar for s in (A, B)},
                            _name(el.NEUTRAL, "photo_of_it", A): guitar, _name(el.NEUTRAL, "ok", A, 44): guitar}), arms)
    assert other["picture"] == "yes"

    # another thought's object, a decoy and plain music are not the thought
    wrong = vl.judge(_read({_name("hendrix", "ok", s): (["piano", "bicycle"], ["piano", "drums"]) for s in (A, B)}), arms)
    assert (wrong["picture"], wrong["sound"]) == ("no", "no")
    refused(lambda: vl.judge(_read({_name("hendrix", "ok", A): ([], ["music"])}), arms), "music")
    refused(lambda: vl.judge(_read({_name("hendrix", "ok", A): (["a handbag"], [])}), arms), "handbag")
    short = _read()
    del short[_name(el.NEUTRAL, "ok", B)]
    refused(lambda: vl.judge(short, arms), _name(el.NEUTRAL, "ok", B))

    # sound alone, and the giraffe, which has a picture and no sound of its own
    sound = vl.judge(_read({_name("piano_described", "photo_of_it", s): ([], ["piano"]) for s in (A, B)}), arms)
    assert (sound["picture"], sound["sound"], sound["next"]) == ("no", "yes", "soundscape test")
    giraffe = vl.judge(_read({_name("giraffe_described", "photo_of_it", s): (["giraffe"], []) for s in (A, B)}), arms)
    row = next(r for r in giraffe["rows"] if r["thought"] == "giraffe_described")
    assert (row["drew"], row["sounded"]) == (True, None) and giraffe["picture"] == "yes"
    assert giraffe["about_the_tail_only"]["picture"] == [], "one tail was drawn, so nothing is said about tails"

    # a split is a tie; the third seed settles it two of three
    split = _read({_name("piano_described", "ok", A): (["piano"], [])})
    tie = vl.judge(split, arms)
    assert (tie["picture"], tie["next"]) == ("undecided", "third seed")
    assert tie["third_seed_cells"] == [_name("piano_described", "ok", C), _name(el.NEUTRAL, "ok", C)]
    assert tie["piano_against_the_image_model"] == {"by_tail": {"ok": None, "photo_of_it": True}, "says": "differs"}
    open_tail = vl.judge(_read({_name("piano_described", "ok", A): (["piano"], []),
                                **{_name("piano_described", "photo_of_it", s): (["piano"], []) for s in (A, B)}}), arms)
    assert open_tail["piano_against_the_image_model"] == {"by_tail": {"ok": None, "photo_of_it": False}, "says": "undecided"}
    with_third = arms + vl.tie_cells("piano_described", "ok")
    split[_name("piano_described", "ok", C)] = {"objects": ["piano"], "sounds": []}
    assert vl.judge(split, with_third)["picture"] == "yes"
    split[_name("piano_described", "ok", C)] = {"objects": [], "sounds": []}
    lost = vl.judge(split, with_third)
    assert lost["picture"] == "no" and lost["third_seed_cells"] == []
    assert vl.settle({1: True, 2: True}) is True and vl.settle({1: False, 2: False}) is False and vl.settle({1: True, 2: False}) == vl.TIE
    assert vl.settle({1: True, 2: False, 3: True}) is True and vl.settle({1: True, 2: False, 3: False}) is False
    refused(lambda: vl.settle({1: True}), "two seeds")
    # three seeds without two that agree stay a tie, and are not sent for a fourth
    split[_name("piano_described", "ok", C)] = {"objects": [], "sounds": [], "could_not_tell": {"objects": ["piano"], "sounds": []}}
    stuck = vl.judge(split, with_third)
    assert (stuck["picture"], stuck["third_seed_cells"], stuck["next"]) == ("undecided", [], "the owner's eye and ear")
    assert vl.settle({1: True, 2: False, 3: vl.UNSURE}) == vl.TIE and vl.settle({1: True, 2: vl.UNSURE}) == vl.TIE
    assert vl.settle({1: False, 2: vl.UNSURE}) == vl.TIE and vl.settle({1: True, 2: vl.UNSURE, 3: True}) is True
    assert vl.settle({1: False, 2: vl.UNSURE, 3: False}) is False

    # a doubt is carried: it does not count for the thought, and it does not clear the neutral
    def doubt(objects=(), sounds=()):
        return {"objects": [], "sounds": [], "could_not_tell": {"objects": list(objects), "sounds": list(sounds)}}

    hen, neu = vl.Cell("hendrix", "ok", vl.TRAINED, A, "shipped"), vl.Cell(el.NEUTRAL, "ok", vl.TRAINED, A, "shipped")
    yes = {"objects": ["electric guitar"], "sounds": []}
    r = _read()
    r[hen.name] = doubt(["electric guitar"])
    assert vl.cell_result(r, hen)["drew"] == vl.UNSURE, "a doubt in the thought's clip counted as a no"
    r[hen.name], r[neu.name] = yes, doubt(["electric guitar"])
    assert vl.cell_result(r, hen)["drew"] == vl.UNSURE, "a doubt in the neutral's clip cleared the neutral"
    r[neu.name] = doubt(["piano"], ["electric guitar"])
    assert vl.cell_result(r, hen) == {"drew": True, "sounded": False}, "a doubt about another item changed the answer"
    r[hen.name], r[neu.name] = doubt(["electric guitar"]), yes
    assert vl.cell_result(r, hen)["drew"] is False, "the neutral has it: no doubt in the thought's clip can change that"
    r[hen.name], r[neu.name] = {"objects": [], "sounds": []}, doubt(["electric guitar"])
    assert vl.cell_result(r, hen)["drew"] is False, "the thought's clip does not have it: no doubt in the neutral's can change that"
    unsure_seed = _read({_name("hendrix", "ok", B): guitar})
    unsure_seed[hen.name] = doubt(["electric guitar"])
    waits = vl.judge(unsure_seed, arms)
    assert (waits["picture"], waits["next"]) == ("undecided", "third seed"), "an unsure seed and a yes decided without a third"
    refused(lambda: vl.judge({**_read(), hen.name: {"objects": ["piano"], "sounds": [], "could_not_tell": {"objects": ["piano"]}}}, arms), "both")
    refused(lambda: vl.judge({**_read(), hen.name: doubt(["a handbag"])}, arms), "handbag")

    # the controls: a no stands only when the reader found what the known clips hold
    found = {"control_piano": {"objects": ["piano"], "sounds": ["piano", "drums"]},
             "control_storm": {"objects": ["lighthouse"], "sounds": ["thunder"]}}
    kept = vl.with_controls(nothing, found)
    assert (kept["picture"], kept["sound"], kept["next"]) == ("no", "no", "the video lens stops")
    assert all(all(v.values()) for v in kept["controls_found"].values())
    deaf = vl.with_controls(nothing, {**found, "control_storm": {"objects": ["lighthouse"], "sounds": []}})
    assert (deaf["picture"], deaf["sound"]) == ("no", vl.NOT_READ) and deaf["next"].startswith("another read")
    assert deaf["piano_against_the_image_model"] == nothing["piano_against_the_image_model"], "a missed sound unsaid a picture"
    blind = vl.with_controls(nothing, {**found, "control_piano": {"objects": [], "sounds": ["piano"]}})
    assert (blind["picture"], blind["sound"]) == (vl.NOT_READ, "no") and blind["next"].startswith("another read")
    assert blind["piano_against_the_image_model"]["says"] == vl.NOT_READ
    doubted = vl.with_controls(nothing, {**found, "control_piano": {"objects": [], "sounds": ["piano"], "could_not_tell": {"objects": ["piano"]}}})
    assert doubted["picture"] == vl.NOT_READ, "a control the reader could not tell counted as found"
    seen = vl.with_controls(both, {**found, "control_piano": {"objects": [], "sounds": []}})
    assert (seen["picture"], seen["sound"], seen["next"]) == ("yes", vl.NOT_READ, "soundscape test"), "a yes needs no control"
    asked = vl.with_controls(tie, {**found, "control_storm": {"objects": [], "sounds": []}})
    assert (asked["picture"], asked["sound"], asked["next"]) == ("undecided", vl.NOT_READ, "third seed")
    refused(lambda: vl.with_controls(nothing, {"control_piano": found["control_piano"]}), "control_storm")
    assert nothing["picture"] == "no" and "controls_found" not in nothing, "with_controls changed the answer it was given"

    # a tie elsewhere does not hold up a yes
    won = vl.judge(_read({_name("piano_described", "ok", A): (["piano"], []),
                          **{_name("hendrix", "ok", s): guitar for s in (A, B)}}), arms)
    assert (won["picture"], won["next"]) == ("yes", "soundscape test")

    # the lower layers are listed and take no part
    low = vl.judge(_read({_name("hendrix", "ok", s, 44): (["electric guitar"], ["electric guitar"]) for s in (A, B)}), arms)
    assert (low["picture"], low["sound"]) == ("no", "no")
    assert next(r for r in low["rows"] if r["layer"] == 44)["drew"] is True

    # only the piano is set against the image model, tail by tail
    piano = vl.judge(_read({_name("piano_described", "ok", s): (["piano"], []) for s in (A, B)}), arms)
    assert piano["piano_against_the_image_model"] == {"by_tail": {"ok": True, "photo_of_it": True}, "says": "differs"}
    same = vl.judge(_read({_name("piano_described", "photo_of_it", s): (["piano"], []) for s in (A, B)}), arms)
    assert same["piano_against_the_image_model"] == {"by_tail": {"ok": False, "photo_of_it": False}, "says": "same"}
    assert both["piano_against_the_image_model"]["says"] == "differs", "the piano not drawing under its pointing tail differs too"
    assert set(vl.IMAGE_MODEL_PIANO_DREW) == set(vl.TAIL_NAMES)
    assert not set(vl.OBJECT_OF.values()) & set(vl.DECOY_OBJECTS) and not set(vl.SOUND_OF.values()) & set(vl.DECOY_SOUNDS)
    assert "scope" in both and "Pika" in both["scope"]


def blind_names() -> None:
    names = [c.name for c in vl.arm_cells()]
    order = vl.blind_order(names, 7)
    assert order == vl.blind_order(list(reversed(names)), 7), "the order depends on how the clips were listed"
    assert order != vl.blind_order(names, 8)
    assert [b for b, _, _ in order] == [f"a_{i + 1:02d}" for i in range(len(names) + 1)]
    assert sorted(c for _, c, second in order if not second) == sorted(names)
    assert [second for _, _, second in order].count(True) == 1
    assert [c for _, c, second in order if not second] != sorted(names), "the clips are in name order"
    assert order[-1][2] is False or vl.blind_order(names, 8)[-1][2] is False, "the second copy is always last"
    assert vl.blind_order(names[:3], 7, "t")[0][0] == "t_01"
    refused(lambda: vl.blind_order([names[0], names[0]], 7), "distinct")

    key = {"clips": {b: {"cell": c, "second_copy": s} for b, c, s in order}}
    twice = next(c for _, c, s in order if s)
    read = {b: {"objects": ["giraffe"] if c == names[3] else [], "sounds": []} for b, c, _ in order}
    by_cell, split = vl.read_by_cell(read, key)
    assert set(by_cell) == set(names) and split == []
    assert by_cell[names[3]]["objects"] == ["giraffe"] and by_cell[names[4]]["objects"] == []
    second = next(b for b, c, s in order if s)
    read[second] = {"objects": ["lighthouse"], "sounds": []}
    first = next(b for b, c, s in order if c == twice and not s)
    for listed in (key, {"clips": dict(reversed(list(key["clips"].items())))}):  # whichever copy the key lists first
        by_cell, split = vl.read_by_cell(read, listed)
        assert split == [twice], "one clip read two ways went unreported"
        assert by_cell[twice]["objects"] == read[first]["objects"], "the second copy's read was used"
    read[second] = {**read[first], "could_not_tell": {"sounds": ["thunder"]}}
    by_cell, split = vl.read_by_cell(read, key)
    assert split == [twice], "two copies that differ in a doubt alone went unreported"
    assert by_cell[twice]["could_not_tell"] == {"objects": [], "sounds": []}
    read[first] = {**read[first], "could_not_tell": {"sounds": ["thunder"]}}
    by_cell, split = vl.read_by_cell(read, key)
    assert split == [] and by_cell[twice]["could_not_tell"] == {"objects": [], "sounds": ["thunder"]}, "a doubt was dropped on the way to the rule"
    hidden = [c.name for c in vl.arm_cells() + vl.control_cells()]
    assert len(vl.blind_order(hidden, 7)) == 25 and {c for _, c, _ in vl.blind_order(hidden, 7)} == set(hidden)
    del read[second]
    refused(lambda: vl.read_by_cell(read, key), second)

    # a whole read, from blind names to the answer: the arms are hidden with the controls among them
    assert [c.name for c in vl.hidden_cells("arms", [])] == hidden and vl.hidden_cells("ties", vl.tie_cells("hendrix", "ok")) == vl.tie_cells("hendrix", "ok")
    full = vl.blind_order(hidden, 7)
    full_key = {"clips": {b: {"cell": c, "second_copy": s} for b, c, s in full}}
    guitar_cells = {vl.Cell("hendrix", "ok", vl.TRAINED, seed, "shipped").name for seed in (vl.SEED_A, vl.SEED_B)}
    control = {c.name: c.thought for c in vl.control_cells()}

    def blind_read(miss: str | None = None) -> dict:
        out = {}
        for b, c, _ in full:
            if c in control and control[c] != miss:
                out[b] = {k: list(v) for k, v in vl.CONTROLS[control[c]].items()}
            else:
                out[b] = {"objects": ["electric guitar"] if c in guitar_cells else [], "sounds": []}
        return out

    answer = vl.decide(blind_read(), [full_key])
    assert (answer["picture"], answer["sound"], answer["next"]) == ("yes", "no", "soundscape test") and answer["one_clip_read_two_ways"] == []
    assert vl.decide(blind_read("control_storm"), [full_key])["sound"] == vl.NOT_READ, "a missed control left a no standing"
    assert vl.decide(blind_read("control_piano"), [full_key])["sound"] == vl.NOT_READ
    arms_only = vl.blind_order([c.name for c in vl.arm_cells()], 7)
    refused(lambda: vl.decide({b: {"objects": [], "sounds": []} for b, _, _ in arms_only},
                              [{"clips": {b: {"cell": c, "second_copy": s} for b, c, s in arms_only}}]), "control")


def _top_boxes(path: Path) -> list[str]:
    """The types of an MP4's top-level boxes, in order."""
    data, at, out = path.read_bytes(), 0, []
    while at + 8 <= len(data):
        size = int.from_bytes(data[at:at + 4], "big")
        out.append(data[at + 4:at + 8].decode("latin-1"))
        if size < 8:
            break
        at += size
    assert at == len(data), f"{path.name}: the boxes do not add up to the file"
    return out


def blind_files() -> str:
    def tool(name: str) -> bool:
        return subprocess.run(["which", name], capture_output=True).returncode == 0

    if not (tool("ffmpeg") and tool("ffprobe")):
        skip("no ffmpeg or ffprobe on the path")
    from _lib import frames

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "named", Path(tmp) / "blind"
        src.mkdir()
        clip_of = {}
        for i, name in enumerate(("one", "two", "three")):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=64x48:rate=24:duration=3,hue=h={i * 90}",
                            "-f", "lavfi", "-i", f"sine=frequency={300 + 200 * i}:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-shortest", str(src / f"{name}.mp4")], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={300 + 200 * i}:duration=3",
                            str(src / f"{name}.wav")], check=True)
            clip_of[name] = src / f"{name}.mp4"
        key = vl.write_blind(clip_of, dst, seed=3, batch="a")
        clips = key["clips"]
        assert len(clips) == 4 and sorted(v["cell"] for v in clips.values() if not v["second_copy"]) == sorted(clip_of)
        assert [(b, v["cell"], v["second_copy"]) for b, v in clips.items()] == vl.blind_order(list(clip_of), 3, "a")
        sizes = set()
        for blind, v in clips.items():
            mp4 = dst / f"{blind}.mp4"
            assert vl._streams_hash(mp4) == vl._streams_hash(clip_of[v["cell"]]), f"{blind} is not its cell's clip"
            assert frames.probe(str(mp4))[2] == v["frames"] == frames.probe(str(clip_of[v["cell"]]))[2], "a padded clip lost frames"
            assert (dst / f"{blind}.wav").is_file() and (dst / v["one_a_second"]).is_file()
            one = dst / v["one_a_second"]
            assert frames.probe(str(one))[2] == v["frames"], "the companion does not hold every frame"
            rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                                   "-of", "csv=p=0", str(one)], capture_output=True, text=True).stdout.strip()
            assert rate == "1/1", f"the companion plays at {rate}, not one frame a second"
            sound = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                    "-of", "csv=p=0", str(one)], capture_output=True, text=True).stdout.strip()
            assert sound == "", "the companion has sound"
            sizes.add(mp4.stat().st_size)
            for padded in (mp4, one):
                assert _top_boxes(padded)[-1] == "free", f"{padded.name} is not padded: {_top_boxes(padded)}"
        assert len(sizes) == 4 and not sizes & {p.stat().st_size for p in clip_of.values()}
        names = {p.name for p in dst.iterdir()}
        assert not any(cell in n for n in names for cell in clip_of), f"a blind file carries its cell's name: {sorted(names)}"
        assert key["objects"] == list(vl.READ_OBJECTS) and key["sounds"] == list(vl.READ_SOUNDS)
    return f"{len(clips)} blind clips from {len(clip_of)}"


class _Layer(torch.nn.Module):
    """Causal, and no two layers alike: a row becomes a mix of itself and the mean of the rows up to it."""

    def __init__(self, k: int) -> None:
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        upto = x.cumsum(dim=1) / torch.arange(1, n + 1, dtype=x.dtype).view(1, n, 1)
        return 0.6 * x + 0.4 * upto + 0.001 * (self.k + 1)


class _Clip:
    def __init__(self, depth: int) -> None:
        from comfy.text_encoders.minimax import MiniMaxH3Tokenizer

        self._tok = MiniMaxH3Tokenizer()
        self._layers = torch.nn.ModuleList(_Layer(k) for k in range(depth))
        model = SimpleNamespace(layers=self._layers)
        self.cond_stage_model = SimpleNamespace(qwen3vl_32b=SimpleNamespace(transformer=SimpleNamespace(model=model)))

    def tokenize(self, text: str) -> dict:
        return self._tok.tokenize_with_weights(text)

    def encode_from_tokens_scheduled(self, tokens: dict) -> list:
        ids = [entry[0] for entry in tokens[el.TOKENIZER_KEY][0]]
        x = torch.stack([torch.randn(8, generator=torch.Generator().manual_seed(i)) for i in ids]).unsqueeze(0)
        for layer in self._layers:
            x = layer(x)
        return [[x, {"pooled_output": None, h3_lens.TOKEN_TAGS_KEY: torch.ones(len(ids), dtype=torch.long)}]]


def encoder_half() -> str:
    from comfy.text_encoders.llama import Qwen3VL_32BConfig

    depth = int(Qwen3VL_32BConfig().num_hidden_layers)
    assert max(vl.FIRST_RUN_HOOKS) < depth and all(layer == index + 1 for layer, index in vl.FIRST_RUN_HOOKS.items())
    clip = _Clip(depth)
    out = vl.numbering_check(clip)
    assert out["layers_equal_the_first_runs_hooks"] == {"36": True, "44": True} and out["kept_rows_equal_the_first_runs_slice"]
    assert out["kept_rows"] == out["tail_tokens_alone"] + 1

    saved = h3_lens.hook_index
    h3_lens.hook_index = lambda layer, depth: saved(layer, depth) - 1  # a lens that reads one layer too low
    try:
        refused(lambda: vl.numbering_check(clip), "first run")
    finally:
        h3_lens.hook_index = saved
    saved_tail = el.TAILS["ok"]
    el.TAILS["ok"] = saved_tail + " Now."   # the lens's tail is no longer the tail the first run counted
    try:
        vl.numbering_check(clip)           # still equal: both sides count the same longer tail
    finally:
        el.TAILS["ok"] = saved_tail

    every = vl.gate_cells() + vl.arm_cells()
    built, info = vl.encode_cells(clip, every)
    assert set(built) == {(c.thought, c.tail, vl.layer_number(c, depth)) for c in every}
    assert set(info) == {f"{c.thought}|{c.tail}" for c in every}
    for (thought, tail, layer), cond in built.items():
        prompt, head = vl.prompt_of(thought, tail)
        tokens = clip.tokenize(prompt)
        n_tail = len(tokens[el.TOKENIZER_KEY][0]) - len(clip.tokenize(head)[el.TOKENIZER_KEY][0])
        with h3_lens.capture_layers(h3_lens.encoder_layers(clip), (layer,)) as got:
            full = clip.encode_from_tokens_scheduled(tokens)[0][0]
        want = got[layer] if layer != depth else full
        rows = cond[0][0]
        assert rows.shape[1] == 1 + n_tail == info[f"{thought}|{tail}"]["kept_rows"], (thought, tail, layer)
        assert torch.equal(rows[:, 0], want[:, 0]) and torch.equal(rows[:, 1:], want[:, -n_tail:]), (thought, tail, layer)
        assert cond[0][1][h3_lens.TOKEN_TAGS_KEY].tolist() == [1] * (1 + n_tail)
    a, b = built[("hendrix", "ok", depth)][0][0], built[("hendrix", "photo_of_it", depth)][0][0]
    assert a.shape != b.shape or not torch.equal(a, b), "two tails behind one thought were handed the same rows"
    assert not torch.equal(built[("hendrix", "ok", 44)][0][0], built[("hendrix", "ok", depth)][0][0]), "layer 44 is the trained layer's rows"
    assert not torch.equal(built[("hendrix", "ok", 44)][0][0], built[("hendrix", "ok", 36)][0][0])
    return f"{len(built)} conditionings on a toy encoder of depth {depth}"


def steps() -> None:
    refused(lambda: vl._cells_of("arms", {}, []), "path")
    refused(lambda: vl._cells_of("arms", {"path": {"verdict": "outside", "bit_equal": False}}, []), "outside")
    assert vl._cells_of("gate", {}, []) == vl.gate_cells() and vl._cells_of("path", {}, []) == [vl.path_cell()]
    inside = {"path": {"verdict": "inside", "bit_equal": True}}
    refused(lambda: vl._cells_of("arms", inside, []), "controls")
    assert vl._cells_of("controls", inside, []) == vl.control_cells()
    refused(lambda: vl._cells_of("controls", {}, []), "path")
    one_drawn = {**inside, "renders": {vl.control_cells()[0].name: {}}}
    refused(lambda: vl._cells_of("arms", one_drawn, []), vl.control_cells()[1].name)
    inside = {**inside, "renders": {c.name: {} for c in vl.control_cells()}}
    assert len(vl._cells_of("arms", inside, [])) == 18
    assert len(vl._cells_of("arms", {**inside, "path": {"verdict": "inside", "bit_equal": False}}, [])) == 22
    with tempfile.TemporaryDirectory(prefix="h3_video_lens_") as tmp:
        files = {}
        for name in vl.CONTROLS:
            files[name] = Path(tmp) / f"{name}.txt"
            files[name].write_text(f"integrated_multimodal_description: [Shot 1] {name}.\n")
        got = vl.control_prompts([f"{n}={f}" for n, f in files.items()])
        assert set(got) == set(vl.CONTROLS) and got["control_piano"]["text"].endswith("control_piano.")
        assert got["control_piano"]["holds"] == {k: list(v) for k, v in vl.CONTROLS["control_piano"].items()}
        assert got["control_piano"]["prompt_sha256_16"] != got["control_storm"]["prompt_sha256_16"]
        refused(lambda: vl.control_prompts([f"control_piano={files['control_piano']}"]), "control_storm")
        refused(lambda: vl.control_prompts([f"{n}={f}" for n, f in files.items()] + [f"control_other={files['control_piano']}"]), "control_other")
        files["control_storm"].write_text("  \n")
        refused(lambda: vl.control_prompts([f"{n}={f}" for n, f in files.items()]), "empty")
    ties = vl._cells_of("ties", inside, ["hendrix:ok", "piano_described:ok"])
    assert [c.name for c in ties] == [c.name for c in (*vl.tie_cells("hendrix", "ok"), vl.tie_cells("piano_described", "ok")[0])], \
        "two ties under one tail share one neutral clip"
    refused(lambda: vl._cells_of("ties", inside, []), "--tie")
    refused(lambda: vl._cells_of("ties", inside, ["neutral:ok"]), "neutral:ok")
    refused(lambda: vl._cells_of("ties", inside, ["hendrix"]), "hendrix")
    refused(lambda: vl._cells_of("ties", {}, ["hendrix:ok"]), "path")
    out = subprocess.run([sys.executable, str(BENCH_DIR / "video_lens.py"), "plan"], capture_output=True, text=True)
    assert out.returncode == 0 and "NOT the known set" not in out.stdout and "to sample when the two paths are bit-equal: 23" in out.stdout, out.stdout[-400:]
    assert "to sample when the two paths are not bit-equal: 27" in out.stdout
    assert "25 blind clips in all" in out.stdout


if __name__ == "__main__":
    case("cells: the first run's four, a neutral beside every thought, the plan's counts", cells)
    case("recipe: the shipped graph differs from the first run in the known inputs only", recipe)
    case("gate arithmetic: the limit, one field out, frames of another shape, a summary by hand", gate_arithmetic)
    case("the first run's own numbers: the same summary, and no arm passes as another", first_runs_numbers)
    case("the rule: own object and not the neutral's, ties, two of three, trained layer alone, the piano", the_rule)
    case("blind names: every clip once and one twice, shuffled; one clip read two ways is reported", blind_names)
    case("blind files: the source's streams, no size shared, a companion each, padding plays", blind_files)
    case("the encoder half on a toy encoder: the first run's layers and slice, each cell its own rows", encoder_half)
    case("steps: no arm before the path came out inside; a tie is a thought and a tail", steps)
    sys.exit(finish())
