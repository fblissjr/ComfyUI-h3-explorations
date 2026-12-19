#!/usr/bin/env python3
"""Check the encoder lens (`h3_lens.py`) and the CPU half of its two tools (`bench/encoder_lens.py`, `bench/picture_lens.py`).

Claims, i.e. what breaks if a case is deleted:

- layer names: the three ways of indexing a layer agree, the trained layer is the last module and
  `CLIPSetLastLayer`'s -1, and a layer outside the encoder is refused instead of wrapped.
- tail span: the tail is found by what the prefix leaves over, and a token merged across the boundary
  is refused instead of shifting the kept rows by one.
- slice: row 0 and the tail are kept in order, the token tags are rebuilt to the new length, the input
  is not written to, and a conditioning with pictures, references or a sequence-long tensor is refused.
- norms: `body` is the legacy norm match bit for bit (an independent implementation,
  `steering/legacy_nodes.py::match_conditioning_row_norm`), `body_keep_first` leaves row 0 untouched,
  and at the trained layer every mode gives the same conditioning.
- capture: a hook reads the layer it was asked for, comes off afterwards also on an error, and a layer
  that ran twice or never is refused.
- row edits: `no_row0` drops row 0 and rebuilds the tags, a trade moves exactly one tail row and from
  the right side, `with_row0` replaces row 0 alone, nothing is written in place, and a trade without a
  floor, a floor of another tail, a tail row that does not exist and an unknown edit are refused.
  Deleting this lets a trade draw the wrong row, or the whole floor, under a head that names one row.
- grid: on H3's real tokenizer every planned row of every grid has a clean tail, rows of one format
  share their first token and rows of one tail their tail length, every thought stands beside a
  neutral row at each of its (tail, layer, arm) cells, and the trained layer is planned once per row
  and edit. A tail no one named is refused. In a grid with row edits the floor is drawn under no
  trade, the trades cover every tail row both ways, and the row-0 donor opens with another token.
- census: on a toy causal encoder with the real tokenizer and the real depth, encoding the planned
  rows and measuring them reports no problem; an encoder that is not causal, a capture that read one
  layer twice, and a trained layer that is not the encoder's output are each reported; at the trained
  layer every row's cosine to itself is one. Loading the real encoder is the part this leaves out.
- jobs: a grid stage draws exactly the plan's arms and labels once per seed, each seed's labels first
  and its trained layer before any lower one, under unique names at one size; stage `a` keeps the
  names its record on disk holds and stage `b` names the tail and the seed of every picture; the
  pre-flight draws three conditions at two sizes; a plan of another grid is refused.
- job conditioning: on the toy encoder a lens job is handed the kept rows of the layer it names, the
  trained layer's job is the ordinary conditioning sliced, `body` restores the trained body size, a
  label job is handed the label's own conditioning, and of two tails behind one thought each job
  gets its own tail's rows. A stage `d` job is handed the edit it names: a trade differs from the
  floor (give) or the thought (take) in that one row, `row0_donor` carries the donor's row 0 of the
  job's own layer and is refused without a donor.
- graph guard: the shipped image graph is the one `render` wires; a graph with a node added, repeated
  or removed is refused. Deleting this lets a LoRA or a sampling node join the shipped graph while
  the lens goes on drawing without it.
- time estimate: the median leaves out a run's first picture and pictures of another size, and is
  read from the latest stage's record that has one.
- sheets: every picture of a stage is on a sheet and no sheet names a picture the stage does not
  draw; on stand-in tiles of known colours each tile lands in the cell its row and column heads
  name (thought, format, norm arm, tail, layer and seed), a picture not on disk is counted and leaves
  an empty frame, and a cell empty by design stays background. Deleting this lets a sheet show one
  layer's, tail's or seed's picture under another's head. On a stage with row edits each cell sits
  under the edit, beside the thought and layer, and on the seed's sheet its name carries.
- norm scan: on the toy encoder every row of every prompt gets a norm at every layer; a token is
  classed by the fixed string it lies in, also when its text starts before it; pieces that do not
  spell the prompt give no classes; rows of a shared opening are equal on a causal encoder and not on
  one that is not; the summary's ratios are against each prompt's own body median.
- read: `h3_lens.read` joins a thought and a tail with one space whatever either brought to the join,
  and on the toy encoder hands back, for each layer and norm mode, exactly the conditioning the bench
  tool builds for the same prompt. The trained layer is the ordinary conditioning sliced and a lower
  layer is not; row 0 is the same after another thought and the tail's rows are not. An empty thought
  or tail, a layer outside the encoder, an unknown mode, a tail that merges into the thought, a
  picture in the prompt, and a clip whose returned state is not its last layer are refused.
  Deleting this lets the node draw other rows, or another layer, than its inputs name.
- node: `MiniMaxH3EncoderLens` has the inputs the manifest records in that order, the two outputs
  of core's image conditioning node in its order, the encoder's depth as its default and largest
  layer, a tail and norm mode that are the ones the stages picked, and no canvas side that can be 0.
  Run on the toy encoder it returns `read`'s conditioning and the empty latent core makes, and core
  still makes that latent the way this node copies it.

Loading the real encoder and the DiT, sampling, decoding and saving are not reached by any case here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _lib import bootstrap, case, finish, refused  # noqa: E402

bootstrap(cpu=True)
if str(REPO_DIR) not in sys.path:
    sys.path.append(str(REPO_DIR))

import torch  # noqa: E402

import encoder_lens  # noqa: E402
import h3_lens  # noqa: E402
import picture_lens  # noqa: E402

DEPTH = 6  # a toy encoder; the real depth is read from the config in the grid case


def _rows(n: int, seed: int, gain: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(1, n, 16, generator=g) * gain
    t[:, 0] *= 40.0  # a sink row, as H3's row 0 is
    return t


class _AddOne(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0


def layer_names() -> str:
    for layer in range(1, DEPTH + 1):
        stop = h3_lens.stop_at_clip_layer(layer, DEPTH)
        assert stop < 0 and h3_lens.layer_from_stop_at_clip_layer(stop, DEPTH) == layer, (layer, stop)
        assert h3_lens.hook_index(layer, DEPTH) + 1 == h3_lens.hidden_state_index(layer, DEPTH) == layer
    assert h3_lens.stop_at_clip_layer(DEPTH, DEPTH) == -1, "the trained layer must be CLIPSetLastLayer's -1"
    assert h3_lens.hook_index(DEPTH, DEPTH) == DEPTH - 1, "the trained layer must be the last module"
    for bad in (0, DEPTH + 1, -1):
        refused(lambda bad=bad: h3_lens.hook_index(bad, DEPTH), "outside")
    refused(lambda: h3_lens.layer_from_stop_at_clip_layer(-(DEPTH + 1), DEPTH), "outside")
    refused(lambda: h3_lens.layer_from_stop_at_clip_layer(0, DEPTH), "negative")
    return f"{DEPTH} layers round-trip"


def tail_span_synthetic() -> None:
    assert h3_lens.find_tail_span([7, 8, 9, 1, 2], [7, 8, 9]) == (3, 5)
    assert h3_lens.kept_rows((3, 5)) == [0, 3, 4]
    refused(lambda: h3_lens.find_tail_span([7, 8, 99, 2], [7, 8, 9]), "merged", "row 2")
    refused(lambda: h3_lens.find_tail_span([1, 2], []), "row 0")
    refused(lambda: h3_lens.find_tail_span([7, 8], [7, 8]), "empty")
    refused(lambda: h3_lens.kept_rows((0, 3)), "start")
    refused(lambda: h3_lens.token_ids([(5, 1.0), ({"type": "image"}, 1.0)]), "text-only")
    assert h3_lens.token_ids([(5, 1.0), (6, 1.0)]) == [5, 6]


def slice_keeps_row0_and_tail() -> None:
    t = _rows(9, 1)
    before = t.clone()
    meta = {h3_lens.TOKEN_TAGS_KEY: torch.ones(9, dtype=torch.long), "pooled_output": None}
    out = h3_lens.slice_conditioning([[t, meta]], (6, 9))
    got, got_meta = out[0]
    assert torch.equal(got, before[:, [0, 6, 7, 8]]), "kept rows are not row 0 and the tail, in order"
    assert torch.equal(got_meta[h3_lens.TOKEN_TAGS_KEY], torch.ones(4, dtype=torch.long))
    assert torch.equal(t, before) and meta[h3_lens.TOKEN_TAGS_KEY].numel() == 9, "the input was written to"

    refused(lambda: h3_lens.slice_conditioning([[t, meta]], (6, 8)), "9 rows")
    mixed = {h3_lens.TOKEN_TAGS_KEY: torch.tensor([1, 0, 0, 1, 1, 1, 1, 1, 1])}
    refused(lambda: h3_lens.slice_conditioning([[t, mixed]], (6, 9)), "text-only")
    for key in h3_lens.REFERENCE_KEYS:
        refused(lambda key=key: h3_lens.slice_conditioning([[t, {key: [object()]}]], (6, 9)), "text-only", key)
    refused(lambda: h3_lens.slice_conditioning([[t, {"some_mask": torch.zeros(9)}]], (6, 9)), "some_mask")


def row_edits() -> None:
    tags = {h3_lens.TOKEN_TAGS_KEY: torch.ones(6, dtype=torch.long), "pooled_output": None}
    own, floor = [[_rows(6, 11), dict(tags)]], [[_rows(6, 12), dict(tags)]]
    floor[0][0][:, 0] = own[0][0][:, 0]  # one first token, so one row 0
    before = own[0][0].clone(), floor[0][0].clone()

    assert h3_lens.parse_edit("give_t3") == (h3_lens.EDIT_GIVE, 3) and h3_lens.parse_edit("take_t10") == (h3_lens.EDIT_TAKE, 10)
    assert h3_lens.needs_floor("give_t0") and h3_lens.needs_floor("take_t4")
    assert not any(h3_lens.needs_floor(e) for e in ("full", "no_row0", "row0_donor"))
    for bad in ("give_t", "give_tx", "take3", "row0", "", "give_t-1"):
        refused(lambda bad=bad: h3_lens.parse_edit(bad), "a row edit is")

    full = h3_lens.edit_rows(own, "full")
    assert torch.equal(full[0][0], before[0]) and full[0][0] is not own[0][0]
    cut = h3_lens.edit_rows(own, "no_row0")
    assert torch.equal(cut[0][0], before[0][:, 1:]), "no_row0 did not drop row 0 alone"
    assert torch.equal(cut[0][1][h3_lens.TOKEN_TAGS_KEY], torch.ones(5, dtype=torch.long)), "the tags kept the old length"
    for index in range(5):
        give = h3_lens.edit_rows(own, f"give_t{index}", floor)[0][0]
        take = h3_lens.edit_rows(own, f"take_t{index}", floor)[0][0]
        others = [r for r in range(6) if r != 1 + index]
        assert torch.equal(give[:, 1 + index], before[0][:, 1 + index]) and torch.equal(give[:, others], before[1][:, others]), (
            f"give_t{index} is not the floor with that one row from the thought")
        assert torch.equal(take[:, 1 + index], before[1][:, 1 + index]) and torch.equal(take[:, others], before[0][:, others]), (
            f"take_t{index} is not the thought with that one row from the floor")
    assert torch.equal(own[0][0], before[0]) and torch.equal(floor[0][0], before[1]), "an edit wrote to its input"
    assert own[0][1][h3_lens.TOKEN_TAGS_KEY].numel() == 6

    refused(lambda: h3_lens.edit_rows(own, "give_t2"), "no floor")
    refused(lambda: h3_lens.edit_rows(own, "take_t5", floor), "tail row 5", "5 rows")
    refused(lambda: h3_lens.edit_rows(own, "give_t0", [[_rows(7, 3), {}]]), "not one tail")
    refused(lambda: h3_lens.edit_rows(own, "row0_donor"), "with_row0")
    refused(lambda: h3_lens.edit_rows(own, "shuffle"), "a row edit is")

    whole, donor = _rows(9, 21), _rows(4, 22)
    kept = whole.clone()
    lent = h3_lens.with_row0(whole, donor)
    assert torch.equal(lent[:, 0], donor[:, 0]) and torch.equal(lent[:, 1:], kept[:, 1:]), "with_row0 moved more than row 0"
    assert torch.equal(whole, kept), "with_row0 wrote to its input"
    refused(lambda: h3_lens.with_row0(whole, torch.zeros(1, 4, 8)), "wide")


def norms_match_legacy() -> str:
    layer, trained = _rows(9, 2, gain=3.0), _rows(9, 3)
    # Direct body-median match formula (`layer * (median(trained[1:]) / median(layer[1:]))`)
    want_med = float(torch.linalg.vector_norm(trained[:, 1:].float(), dim=-1).median().item())
    have_med = float(torch.linalg.vector_norm(layer[:, 1:].float(), dim=-1).median().item())
    expected_body = (layer.float() * (want_med / have_med)).to(dtype=layer.dtype)
    body = h3_lens.match_rows(layer, trained, "body")
    assert torch.allclose(body, expected_body, atol=1e-5, rtol=1e-5), (
        f"body differs from direct median match by {float((body - expected_body).abs().max())}"
    )

    keep = h3_lens.match_rows(layer, trained, "body_keep_first")
    assert torch.equal(keep[:, 0], layer[:, 0]), "body_keep_first moved row 0"
    assert torch.equal(keep[:, 1:], body[:, 1:]), "body_keep_first scaled the body differently from body"
    assert not torch.equal(body[:, 0], layer[:, 0]), "body is meant to scale row 0 too"
    assert torch.equal(h3_lens.match_rows(layer, trained, "raw"), layer)

    want = h3_lens.row_norms(trained)["body_median_norm"]
    for name, got in (("body", body), ("body_keep_first", keep)):
        have = h3_lens.row_norms(got)["body_median_norm"]
        assert abs(have - want) <= 1e-5 * want, f"{name}: body median {have} is not the trained {want}"
    refused(lambda: h3_lens.match_rows(layer, trained, "tap"), "norm mode")
    refused(lambda: h3_lens.match_rows(layer, _rows(8, 3), "body"), "same prompt")
    return "body equals the legacy match bit for bit"


def trained_layer_collapses() -> None:
    trained = _rows(9, 4)
    cond = [[trained, {h3_lens.TOKEN_TAGS_KEY: torch.ones(9, dtype=torch.long)}]]
    plain = h3_lens.slice_conditioning(cond, (6, 9))[0][0]
    for mode in h3_lens.NORM_MODES:
        got = h3_lens.lens_conditioning(cond, trained.clone(), (6, 9), mode)[0][0]
        assert torch.equal(got, plain), f"{mode} at the trained layer is not the trained rows"
    lower = h3_lens.lens_conditioning(cond, _rows(9, 5, gain=2.0), (6, 9), "raw")[0][0]
    assert not torch.equal(lower, plain), "a different layer gave the trained rows"


def capture_reads_the_layer() -> None:
    modules = torch.nn.ModuleList(_AddOne() for _ in range(DEPTH))

    def run(x: torch.Tensor, times: int = 1) -> torch.Tensor:
        y = x
        for _ in range(times):
            y = x
            for m in modules:
                y = m(y)
        return y

    x = torch.zeros(1, 3, 2)
    with h3_lens.capture_layers(modules, (2, DEPTH, 2)) as got:
        out = run(x)
    assert sorted(got) == [2, DEPTH], sorted(got)
    assert torch.equal(got[2], x + 2.0), "layer 2's hook did not read the state after two layers"
    assert torch.equal(got[DEPTH], out), "the trained layer's hook is not the encoder's output"
    assert not any(m._forward_hooks for m in modules), "a hook was left on"

    def twice() -> None:
        with h3_lens.capture_layers(modules, (2,)):
            run(x, times=2)

    def never() -> None:
        with h3_lens.capture_layers(modules, (2,)):
            pass

    for fn in (twice, never):
        try:
            fn()
        except RuntimeError as exc:
            assert "exactly once" in str(exc), exc
        else:
            raise AssertionError(f"{fn.__name__}: a layer that did not run exactly once was accepted")

    try:
        with h3_lens.capture_layers(modules, (3,)):
            raise KeyError("encode failed")
    except KeyError:
        pass
    assert not any(m._forward_hooks for m in modules), "a hook survived an error in the block"
    refused(lambda: h3_lens.capture_layers(modules, (DEPTH + 1,)).__enter__(), "outside")


def grid_on_the_real_tokenizer() -> str:
    said = []
    for grid in encoder_lens.GRIDS:
        plan = encoder_lens.build_plan(grid)
        depth, rows, arms = plan["depth"], plan["rows"], plan["arms"]
        assert plan["layers"][-1] == depth and all(1 <= layer < depth for layer in plan["layers"][:-1])
        assert len(plan["seeds"]) == len(set(plan["seeds"])) >= 1
        seen = set()
        for fmt in encoder_lens.FORMATS:
            members = [r for r in rows if r["format"] == fmt]
            assert len({r["first_token_id"] for r in members}) <= 1, f"{grid}/{fmt}: rows start with different tokens"
            for tail in plan["tails"]:
                same_tail = [r for r in members if r["tail"] == tail]
                assert len({r["n_kept"] for r in same_tail}) <= 1, f"{grid}/{fmt}/{tail}: rows keep different numbers of rows"
                seen.update(encoder_lens.row_id(r) for r in same_tail)
        assert len(seen) == len(rows), f"grid {grid}: a row is planned twice or has a tail the plan does not list"
        cells = {(*encoder_lens.row_id(a), a["layer"], a["norm"], a["edit"]) for a in arms}
        assert len(cells) == len(arms), "an arm is planned twice"
        assert {a["edit"] for a in arms} == set(plan["edits"]), f"grid {grid}: an edit is planned that the plan does not list"
        for key, fmt, tail, layer, norm, edit in cells:
            # a trade stands beside the floor itself, which is the floor's `full` picture
            beside = "full" if h3_lens.needs_floor(edit) else edit
            assert (encoder_lens.NEUTRAL, fmt, tail, layer, norm, beside) in cells, (
                f"{key}/{fmt}/{tail} L{layer} {norm} {edit} has no neutral beside it")
            assert not (key == encoder_lens.NEUTRAL and h3_lens.needs_floor(edit)), f"the floor is planned under {edit}"
        for r in rows:
            at_trained = [a["edit"] for a in arms if (*encoder_lens.row_id(a), a["layer"]) == (*encoder_lens.row_id(r), depth)]
            assert len(at_trained) == len(set(at_trained)) >= 1, (
                f"{'/'.join(encoder_lens.row_id(r))}: the trained layer is planned {len(at_trained)} times")
        if len(plan["edits"]) == 1:
            assert plan["edits"] == ["full"] and plan["donor"] is None
        else:
            for tail, pieces in plan["tail_pieces"].items():
                assert "".join(pieces) == plan["tails"][tail], f"{tail}: the tail's pieces do not spell it"
                for kind in (h3_lens.EDIT_GIVE, h3_lens.EDIT_TAKE):
                    traded = sorted(h3_lens.parse_edit(e)[1] for e in plan["edits"] if h3_lens.parse_edit(e)[0] == kind)
                    assert traded == list(range(len(pieces))), f"grid {grid}: {kind} trades rows {traded} of {len(pieces)}"
            assert plan["donor"]["first_token_id"] != rows[0]["first_token_id"], "the row-0 donor opens with the grid's own token"
        assert plan["counts"]["lens_renders"] == len(arms) * len(plan["seeds"])
        assert plan["counts"]["label_renders"] == len(plan["labels"]) * len(plan["seeds"])
        said.append(f"{grid}: {len(rows)} rows")
    both = encoder_lens.build_plan("b")
    assert len(both["tails"]) > 1 and len(both["seeds"]) > 1, "stage b no longer varies the tail and the seed"
    assert len(encoder_lens.build_plan("d")["edits"]) > 1, "stage d no longer edits rows"
    norms_e = encoder_lens.build_plan("e")
    assert set(norms_e["norms"]["plain"]) == set(h3_lens.NORM_MODES), "stage e no longer runs every norm arm"
    assert list(norms_e["tails"]) == ["photo_of_it"] and len(norms_e["seeds"]) > 1
    spec = encoder_lens.GRIDS["d"]
    short = encoder_lens.replace(spec, edits=("full", "give_t5"))
    refused(lambda: encoder_lens.build_arms(encoder_lens.build_plan("d")["rows"], depth, short), "tail row 5")
    refused(lambda: encoder_lens.build_arms(encoder_lens.build_plan("d")["rows"], depth,
                                            encoder_lens.replace(spec, edits=("full", "full"))), "each once")
    return ", ".join(said) + f", depth {depth}"


def grid_refuses_a_broken_one() -> None:
    def tokenize(text: str) -> list[int]:  # one id per character: no merges, first id is the first letter
        return [ord(c) for c in text]

    T = encoder_lens.Thought
    ok = (T(encoder_lens.NEUTRAL, "Think.", "", ("plain",)), T("a", "Think of a.", "a", ("plain",)))
    assert len(encoder_lens.build_rows(ok, tokenize)) == 2
    other_first = (ok[0], T("b", "Picture b.", "b", ("plain",)))
    refused(lambda: encoder_lens.build_rows(other_first, tokenize), "same token")
    refused(lambda: encoder_lens.build_rows(ok[1:], tokenize), "no neutral row")

    def merging(text: str) -> list[int]:  # "a." is one token only when the tail follows it
        return [ord(c) for c in text.replace(". Don", "\x01")]

    refused(lambda: encoder_lens.build_rows(ok, merging), "merged")
    refused(lambda: encoder_lens.build_rows(ok, tokenize, ("ok", "no_such_tail")), "TAILS")
    refused(lambda: encoder_lens.build_rows(ok, tokenize, ()), "TAILS")
    two = encoder_lens.build_rows(ok, tokenize, ("ok", "photo"))
    assert [encoder_lens.row_id(r) for r in two] == [
        (encoder_lens.NEUTRAL, "plain", "ok"), ("a", "plain", "ok"), (encoder_lens.NEUTRAL, "plain", "photo"), ("a", "plain", "photo")]
    assert two[0]["n_kept"] != two[2]["n_kept"], "two tails of different length keep the same number of rows"
    assert all(r["prompt"].endswith(encoder_lens.TAILS[r["tail"]]) for r in two)


class _ToyLayer(torch.nn.Module):
    """Causal: a row becomes a mix of itself and the mean of the rows up to and including it."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        upto = x.cumsum(dim=1) / torch.arange(1, n + 1, dtype=x.dtype).view(1, n, 1)
        return (0.5 * x + 0.5 * upto) * 1.02 + 0.01


class _ToyClip:
    """The three things the census asks of a clip, over H3's real tokenizer and a toy encoder."""

    def __init__(self, depth: int, causal: bool = True) -> None:
        from comfy.text_encoders.minimax import MiniMaxH3Tokenizer

        self._tok, self._causal = MiniMaxH3Tokenizer(), causal
        self._layers = torch.nn.ModuleList(_ToyLayer() for _ in range(depth))
        model = SimpleNamespace(layers=self._layers)
        self.cond_stage_model = SimpleNamespace(qwen3vl_32b=SimpleNamespace(transformer=SimpleNamespace(model=model)))

    def tokenize(self, text: str) -> dict:
        return self._tok.tokenize_with_weights(text)

    def encode_from_tokens_scheduled(self, tokens: dict) -> list:
        ids = [entry[0] for entry in tokens[encoder_lens.TOKENIZER_KEY][0]]
        x = torch.stack([torch.randn(8, generator=torch.Generator().manual_seed(i)) for i in ids]).unsqueeze(0)
        if not self._causal:
            x = x + x.mean(dim=1, keepdim=True)  # every row, row 0 included, now sees the whole prompt
        for layer in self._layers:
            x = layer(x)
        return [[x, {"pooled_output": None, h3_lens.TOKEN_TAGS_KEY: torch.ones(len(ids), dtype=torch.long)}]]


def census_on_a_toy_encoder() -> str:
    from comfy.text_encoders.llama import Qwen3VL_32BConfig

    depth = int(Qwen3VL_32BConfig().num_hidden_layers)
    wide = encoder_lens.measure(*encoder_lens.encode_rows(_ToyClip(depth), "b"))
    assert wide["problems"] == [], wide["problems"]
    assert {r["tail"] for r in wide["rows"]} == set(encoder_lens.GRIDS["b"].tails)
    assert all(v["max_abs_diff"] == 0.0 for v in wide["row0_across_rows"]["plain"].values()), "row 0 moved with the tail"

    rows, trained, states = encoder_lens.encode_rows(_ToyClip(depth))
    report = encoder_lens.measure(rows, trained, states)
    assert report["problems"] == [], report["problems"]
    assert report["depth"] == depth and report["layers"][-1] == depth
    assert all(r["tap_max_abs_diff"] == 0.0 for r in report["rows"]), "the trained layer's hook is not the output"
    assert set(report["row0_across_rows"]) == set(encoder_lens.FORMATS)
    for fmt, by_layer in report["row0_across_rows"].items():
        assert all(v["max_abs_diff"] == 0.0 for v in by_layer.values()), f"{fmt}: row 0 moved on a causal encoder"
    assert all(set(r["layers"]) == {str(layer) for layer in report["layers"]} for r in report["rows"])
    for r in report["rows"]:
        top, low = r["layers"][str(depth)], r["layers"][str(report["layers"][0])]
        assert abs(top["row0_cos_to_trained"] - 1.0) < 1e-9 and abs(top["body_median_cos_to_trained"] - 1.0) < 1e-9
        assert low["body_median_cos_to_trained"] < 1.0 - 1e-6, "a lower layer's body points the same way as the trained one"

    blind = encoder_lens.measure(*encoder_lens.encode_rows(_ToyClip(depth, causal=False)))
    assert any("not causal" in p for p in blind["problems"]), "an encoder whose row 0 sees the prompt passed"

    who = encoder_lens.row_id(rows[1])
    low, high = report["layers"][0], report["layers"][1]
    stuck = {k: dict(v) for k, v in states.items()}
    stuck[who][low] = stuck[who][high]
    assert any("same tensor" in p for p in encoder_lens.measure(rows, trained, stuck)["problems"])

    moved = dict(trained)
    moved[who] = [[trained[who][0][0] * 1.5, trained[who][0][1]]]
    assert any("not the encoder's output" in p for p in encoder_lens.measure(rows, moved, states)["problems"])
    return f"{len(rows)} rows through {depth} toy layers"


def jobs_follow_the_plan() -> str:
    small, large = encoder_lens.stage_megapixels()
    assert small < large
    for mp in (small, large):
        width, height = encoder_lens.canvas(mp)
        assert width == height and width % 32 == 0, (mp, width, height)

    plans = {grid: encoder_lens.build_plan(grid, booted=True) for grid in encoder_lens.GRIDS}
    said = []
    for stage, plan in plans.items():
        jobs = encoder_lens.build_jobs(plan, stage)
        counts, seeds = plan["counts"], plan["seeds"]
        assert len(jobs) == counts["lens_renders"] + counts["label_renders"]
        assert len({j["name"] for j in jobs}) == len(jobs)
        assert {j["megapixels"] for j in jobs} == {small}
        assert [s for s in dict.fromkeys(j["seed"] for j in jobs)] == seeds, "the seeds are not drawn one after the other"
        per_seed = len(jobs) // len(seeds)
        for n, seed in enumerate(seeds):
            mine = jobs[n * per_seed:(n + 1) * per_seed]
            assert {j["seed"] for j in mine} == {seed}
            n_labels = len(plan["labels"])
            assert all(j["kind"] == "label" for j in mine[:n_labels]) and all(j["kind"] == "lens" for j in mine[n_labels:])
            assert {j["label"] for j in mine[:n_labels]} == set(plan["labels"])
            layers = [j["layer"] for j in mine[n_labels:]]
            assert layers == sorted(layers, reverse=True) and layers[0] == plan["depth"], "lower layers are drawn before the trained one"
            lens = {(*encoder_lens.row_id(j), j["layer"], j["norm"], j["edit"]) for j in mine[n_labels:]}
            assert lens == {(*encoder_lens.row_id(a), a["layer"], a["norm"], a["edit"]) for a in plan["arms"]}
        assert {j["megapixels"] for j in encoder_lens.build_jobs(plan, stage, 9.0)} == {9.0}
        said.append(f"stage {stage} {len(jobs)} pictures")

    # stage a's names are the ones its record on disk holds: no tail, no seed
    names_a = {j["name"] for j in encoder_lens.build_jobs(plans["a"], "a")}
    assert {f"hendrix_plain_L44_body_{small:g}mp", f"neutral_chat_L50_raw_{small:g}mp", f"label_a_bicycle_{small:g}mp"} <= names_a
    # stage b's names say which tail and which seed, so no two of its pictures can be taken for one
    for j in encoder_lens.build_jobs(plans["b"], "b"):
        assert f"_s{j['seed']}_" in j["name"], j["name"]
        if j["kind"] == "lens":
            assert j["name"].startswith(f"{j['key']}_{j['format']}_{j['tail']}_L{j['layer']}_{j['norm']}_"), j["name"]
    # and they are the names stage b's record on disk holds: no row edit in them
    assert f"bicycle_plain_photo_of_it_L46_raw_s{encoder_lens.SEED}_{small:g}mp" in {
        j["name"] for j in encoder_lens.build_jobs(plans["b"], "b")}
    # stage d's names say which row edit, so a trade cannot be taken for the whole thought
    for j in encoder_lens.build_jobs(plans["d"], "d"):
        if j["kind"] == "lens":
            assert j["name"] == f"{j['key']}_{j['format']}_L{j['layer']}_{j['norm']}_{j['edit']}_s{j['seed']}_{small:g}mp", j["name"]

    pre = encoder_lens.build_jobs(plans["a"], "preflight")
    assert [j["megapixels"] for j in pre] == [small] * 3 + [large] * 3
    assert [j["kind"] for j in pre[:3]] == ["lens", "lens", "label"]
    assert {j["layer"] for j in pre if j["kind"] == "lens"} == {plans["a"]["depth"]}
    assert pre[0]["key"] == encoder_lens.NEUTRAL and pre[1]["key"] == encoder_lens.PREFLIGHT_THOUGHT
    assert {j["seed"] for j in pre} == {encoder_lens.SEED}
    refused(lambda: encoder_lens.build_jobs(plans["a"], "preflight", 4.0), "both sizes")
    refused(lambda: encoder_lens.build_jobs(plans["a"], "z"), "stage must be")
    refused(lambda: encoder_lens.build_jobs(plans["a"], "b"), "this plan is grid 'a'")
    refused(lambda: encoder_lens.build_jobs(plans["b"], "preflight"), "this plan is grid 'b'")
    # stage c draws under one tail that is not the first in TAILS, and every job says which
    assert {j["tail"] for j in encoder_lens.build_jobs(plans["c"], "c") if j["kind"] == "lens"} == {"photo_of_it"}
    labelled = {r["key"]: r["label"] for r in plans["c"]["rows"]}
    for key, label in labelled.items():
        base = key.split("_")[0]
        if base in ("bicycle", "giraffe", "piano"):
            assert label == labelled[base], f"{key} is not labelled as the object it is a way of reaching"
    return ", ".join(said) + f", pre-flight {len(pre)}"


def job_conditioning_on_a_toy_encoder() -> None:
    from comfy.text_encoders.llama import Qwen3VL_32BConfig

    depth = int(Qwen3VL_32BConfig().num_hidden_layers)
    rows, trained, states = encoder_lens.encode_rows(_ToyClip(depth))
    who = ("hendrix", "plain", "ok")
    row = next(r for r in rows if encoder_lens.row_id(r) == who)
    kept = h3_lens.kept_rows(tuple(row["tail_span"]))
    low = encoder_lens.LAYERS_BELOW_TRAINED[0]
    label = [[torch.full((1, 3, 8), 7.0), {}]]

    def job(layer: int, norm: str) -> dict:
        return {"kind": "lens", "key": who[0], "format": who[1], "tail": who[2], "layer": layer, "norm": norm}

    def drawn(layer: int, norm: str) -> torch.Tensor:
        return encoder_lens.job_conditioning(job(layer, norm), rows, trained, states, {})[0][0]

    assert torch.equal(drawn(depth, "raw"), trained[who][0][0][:, kept]), "the trained layer's job is not the ordinary conditioning"
    assert torch.equal(drawn(low, "raw"), states[who][low][:, kept]), "a lens job did not get the layer it names"
    assert not torch.equal(drawn(low, "raw"), drawn(depth, "raw"))
    theirs = encoder_lens.job_conditioning({**job(low, "raw"), "key": "lighthouse"}, rows, trained, states, {})[0][0]
    assert torch.equal(theirs, states[("lighthouse", "plain", "ok")][low][:, h3_lens.kept_rows(tuple(
        next(r for r in rows if encoder_lens.row_id(r) == ("lighthouse", "plain", "ok"))["tail_span"]))])
    assert not torch.equal(theirs[:, 1], drawn(low, "raw")[:, 1]), "two thoughts were handed the same rows"
    scale = h3_lens.norm_scale(states[who][low], trained[who][0][0])
    assert abs(scale - 1.0) > 1e-3, "the toy layers do not differ in size, so the norm arms are not exercised"
    body, keep = drawn(low, "body"), drawn(low, "body_keep_first")
    assert torch.allclose(body, drawn(low, "raw") * scale, rtol=1e-5)
    assert torch.equal(keep[:, 0], drawn(low, "raw")[:, 0]) and torch.equal(keep[:, 1:], body[:, 1:])
    got = encoder_lens.job_conditioning({"kind": "label", "label": "a thing"}, rows, trained, states, {"a thing": label})
    assert got is label

    # two tails behind one thought: each job is handed its own tail's rows of its own encode
    rows_b, trained_b, states_b = encoder_lens.encode_rows(_ToyClip(depth), "b")
    layer_b = encoder_lens.GRIDS["b"].layers[0]
    handed = {}
    for tail in ("ok", "photo"):
        mine = ("bicycle", "plain", tail)
        span = tuple(next(r for r in rows_b if encoder_lens.row_id(r) == mine)["tail_span"])
        handed[tail] = encoder_lens.job_conditioning(
            {"kind": "lens", "key": mine[0], "format": mine[1], "tail": tail, "layer": layer_b, "norm": "raw"},
            rows_b, trained_b, states_b, {})[0][0]
        assert torch.equal(handed[tail], states_b[mine][layer_b][:, h3_lens.kept_rows(span)]), f"tail {tail} got another row's states"
    assert handed["ok"].shape[1] != handed["photo"].shape[1], "two tails of different length were handed the same rows"

    # stage d: each job is handed the row edit it names
    clip = _ToyClip(depth)
    plan_d = encoder_lens.build_plan("d", booted=True)
    rows_d, trained_d, states_d = encoder_lens.encode_rows(clip, "d")
    donor, lent = encoder_lens.encode_donor(clip, lambda prompt: clip.encode_from_tokens_scheduled(clip.tokenize(prompt)),
                                            plan_d, states_d)
    assert set(donor) == set(plan_d["layers"]) and set(lent) == {str(layer) for layer in plan_d["layers"]}
    assert all(v["cos_to_grid_row0"] < 1.0 - 1e-6 for v in lent.values()), "the donor's row 0 is the grid's own"
    assert encoder_lens.encode_donor(clip, None, encoder_lens.build_plan("c", booted=True), states_d) == (None, None)
    low_d = encoder_lens.GRIDS["d"].layers[0]
    thought, nothing = ("piano_described", "plain", "photo_of_it"), (encoder_lens.NEUTRAL, "plain", "photo_of_it")

    def of_d(who: tuple, layer: int, edit: str) -> torch.Tensor:
        return encoder_lens.job_conditioning(
            {"kind": "lens", "key": who[0], "format": who[1], "tail": who[2], "layer": layer, "norm": "raw", "edit": edit},
            rows_d, trained_d, states_d, {}, donor)[0][0]

    for layer in (low_d, depth):
        own, floor = of_d(thought, layer, "full"), of_d(nothing, layer, "full")
        span = tuple(next(r for r in rows_d if encoder_lens.row_id(r) == thought)["tail_span"])
        assert torch.equal(own, states_d[thought][layer][:, h3_lens.kept_rows(span)])
        assert torch.equal(own[:, 0], floor[:, 0]) and not torch.equal(own[:, 1:], floor[:, 1:])
        assert torch.equal(of_d(thought, layer, "no_row0"), own[:, 1:])
        lent_rows = of_d(thought, layer, "row0_donor")
        assert torch.equal(lent_rows[:, 0], donor[layer][:, 0]) and torch.equal(lent_rows[:, 1:], own[:, 1:]), (
            f"L{layer}: row0_donor is not the thought's rows behind the donor's row 0 of that layer")
        for index in range(own.shape[1] - 1):
            row, others = 1 + index, [r for r in range(own.shape[1]) if r != 1 + index]
            give, take = of_d(thought, layer, f"give_t{index}"), of_d(thought, layer, f"take_t{index}")
            assert torch.equal(give[:, row], own[:, row]) and torch.equal(give[:, others], floor[:, others]), f"L{layer} give_t{index}"
            assert torch.equal(take[:, row], floor[:, row]) and torch.equal(take[:, others], own[:, others]), f"L{layer} take_t{index}"
    refused(lambda: encoder_lens.job_conditioning(
        {"kind": "lens", "key": thought[0], "format": "plain", "tail": thought[2], "layer": low_d, "norm": "raw",
         "edit": "row0_donor"}, rows_d, trained_d, states_d, {}), "donor was not encoded")


def graph_guard() -> None:
    graph = encoder_lens.require_known_graph()
    assert set(encoder_lens.shipped_literals("ManualSigmas")) == {"sigmas"}
    assert "model" not in encoder_lens.shipped_literals("ModelAttentionBackend"), "a link was passed on as a widget value"
    grown = copy.deepcopy(graph)
    grown["900"] = {"class_type": "LoraLoaderModelOnly", "inputs": {}}
    refused(lambda: encoder_lens.require_known_graph(grown), "LoraLoaderModelOnly")
    twice = copy.deepcopy(graph)
    twice["901"] = copy.deepcopy(next(n for n in graph.values() if n["class_type"] == "ManualSigmas"))
    refused(lambda: encoder_lens.require_known_graph(twice), "ManualSigmas")
    cut = {k: v for k, v in graph.items() if v["class_type"] != "ModelAttentionBackend"}
    refused(lambda: encoder_lens.require_known_graph(cut), "missing", "ModelAttentionBackend")
    assert json.loads(encoder_lens.IMAGE_GRAPH.read_text()) == graph


def time_estimate() -> None:
    record = {"renders": {
        "a": {"megapixels": 4.0, "wall_s": 90.0, "first_of_run": True},
        "b": {"megapixels": 4.0, "wall_s": 10.0},
        "c": {"megapixels": 4.0, "wall_s": 14.0},
        "d": {"megapixels": 16.0, "wall_s": 70.0},
    }}
    assert encoder_lens.seconds_per_picture(record, 4.0) == 12.0
    assert encoder_lens.seconds_per_picture(record, 16.0) == 70.0
    assert encoder_lens.seconds_per_picture(record, 9.0) is None
    assert encoder_lens.seconds_per_picture({}, 4.0) is None
    with tempfile.TemporaryDirectory(prefix="h3_lens_time_") as tmp:
        folder = Path(tmp)
        assert encoder_lens.known_seconds(folder, 4.0) is None
        (folder / "preflight.json").write_text(json.dumps(record))
        assert encoder_lens.known_seconds(folder, 4.0) == (12.0, "preflight.json")
        (folder / "a.json").write_text(json.dumps({"renders": {"x": {"megapixels": 4.0, "wall_s": 5.0}}}))
        assert encoder_lens.known_seconds(folder, 4.0) == (5.0, "a.json"), "a later stage's record was passed over"
        assert encoder_lens.known_seconds(folder, 16.0) == (70.0, "preflight.json")


def _colour(name: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(name.encode()).digest()
    return digest[0], digest[1], digest[2]


def _near(a: tuple, b: tuple, tolerance: int = 10) -> bool:
    return all(abs(int(x) - int(y)) <= tolerance for x, y in zip(a, b))


def sheets_place_every_tile() -> str:
    from PIL import Image

    plans = {grid: encoder_lens.build_plan(grid, booted=True) for grid in encoder_lens.GRIDS}
    # a cell this wide keeps a stand-in tile's centre clear of its neighbours' colours in the sheet's JPEG
    cell, paper = 48, (24, 24, 24)
    n_sheets = 0
    for stage in encoder_lens.STAGES:
        plan = plans[encoder_lens.GRID_OF[stage]]
        names = {j["name"] for j in encoder_lens.build_jobs(plan, stage)}
        layouts = encoder_lens.sheet_layouts(plan, stage)
        assert len({lay["name"] for lay in layouts}) == len(layouts), f"stage {stage}: two sheets share a name"
        on_sheets = {name for lay in layouts for row in lay["cells"] for name in row if name is not None}
        assert on_sheets == names, f"stage {stage}: {sorted(names ^ on_sheets)[:4]} are drawn but not shown, or shown but not drawn"
        assert all(len(lay["cells"]) == len(lay["rows"]) and all(len(row) == len(lay["cols"]) for row in lay["cells"])
                   for lay in layouts)
        absent = sorted(names)[len(names) // 2]
        with tempfile.TemporaryDirectory(prefix="h3_lens_sheet_") as tmp:
            tiles = Path(tmp) / "tiles"
            tiles.mkdir()
            for name in names - {absent}:
                Image.new("RGB", (64, 64), _colour(name)).save(tiles / f"{name}.jpg", quality=95)
            for lay in layouts:
                out = Path(tmp) / f"{lay['name']}.jpg"
                drawn = encoder_lens.draw_sheet(lay, tiles, out, cell)
                expected_missing = sum(row.count(absent) for row in lay["cells"])
                assert drawn["missing"] == expected_missing, (lay["name"], drawn["missing"], expected_missing)
                (left, top), pitch = drawn["origin"], drawn["pitch"]
                with Image.open(out) as sheet:
                    sheet = sheet.convert("RGB")
                    for r, row in enumerate(lay["cells"]):
                        for c, name in enumerate(row):
                            seen = sheet.getpixel((left + c * pitch + cell // 2, top + r * pitch + cell // 2))
                            want = paper if name is None or name == absent else _colour(name)
                            assert _near(seen, want), f"{lay['name']} row {lay['rows'][r]!r} col {lay['cols'][c]!r}: {seen} is not {name}"
                n_sheets += 1
        if stage == "preflight":
            continue
        # the heads say what the cell holds: the thought and the arm in the row head (or, on an arm
        # sheet, the arm in the sheet's title), the layer and the seed in the column head
        seeds, tails, depth = plan["seeds"], plan["tails"], plan["depth"]
        label_of = {r["key"]: r["label"] for r in plan["rows"]}
        if len(plan["edits"]) > 1:
            # a sheet per arm and seed: the thought and the layer in the row head, the edit in the column head
            assert len(layouts) == len(seeds) * sum(len(norms) for norms in plan["norms"].values()) * len(tails)
            for lay in layouts:
                fmt, norm, tail, seed = re.match(
                    r"(\w+) prompts, norm arm (\w+), tail (\w+) \(.*, seed (\d+):", lay["title"]).groups()
                assert repr(tails[tail].strip()) in lay["title"] and lay["name"].endswith(f"_s{seed}")
                assert [head.split(" ")[0] for head in lay["cols"][:-1]] == plan["edits"] and lay["cols"][-1] == encoder_lens.LABEL_COLUMN
                for head in lay["cols"][:-1]:
                    edit, _, quoted = head.partition(" ")
                    kind, index = h3_lens.parse_edit(edit)
                    wanted = (repr(plan["tail_pieces"][tail][index]) if index is not None else
                              repr(plan["donor"]["first_piece"]) if kind == h3_lens.EDIT_ROW0_DONOR else "")
                    assert quoted == wanted, f"{lay['name']}: {head!r} does not quote the token whose row it touches"
                for r, row in enumerate(lay["cells"]):
                    thought, _, layer_said = lay["rows"][r].partition("  ")
                    key = encoder_lens.NEUTRAL if thought == encoder_lens.FLOOR else thought
                    for c, name in enumerate(row[:-1]):
                        edit = plan["edits"][c]
                        if name is None:
                            assert key == encoder_lens.NEUTRAL and h3_lens.needs_floor(edit), f"{lay['name']}: an empty cell under {edit}"
                            continue
                        assert name == f"{key}_{fmt}_{layer_said}_{norm}_{edit}_s{seed}_{encoder_lens.stage_megapixels()[0]:g}mp", (
                            f"{name} sits beside {lay['rows'][r]!r} under {lay['cols'][c]!r} on {lay['name']}")
                    if row[-1] is not None:
                        slug = re.sub(r"[^a-z0-9]+", "_", label_of[key].lower()).strip("_")
                        assert row[-1].startswith(f"label_{slug}_s{seed}_"), f"{row[-1]} closes the row of {lay['rows'][r]!r}"
            continue
        for lay in layouts:
            for r, row in enumerate(lay["cells"]):
                thought, _, arm = lay["rows"][r].partition("  ")
                key = encoder_lens.NEUTRAL if thought == encoder_lens.FLOOR else thought
                titled = re.search(r", tail (\w+) \(", lay["title"])
                if arm:  # a thought sheet: the row head names the arm, and the tail too when the grid has several
                    fmt, norm, *rest = arm.split("/")
                    assert bool(rest) == (len(tails) > 1), f"{lay['name']}: the arm {arm!r} names a tail only when the grid has several"
                    assert bool(titled) == (len(tails) == 1), f"{lay['name']}: a one-tail grid's title names its tail, no other does"
                    tail = rest[0] if rest else titled.group(1)
                else:  # an arm sheet: the title names the arm and always the tail
                    fmt, norm = re.match(r"(\w+) prompts, norm arm (\w+)", lay["title"]).groups()
                    arm, tail = f"{fmt}/{norm}/{titled.group(1)}", titled.group(1)
                assert tail in tails, f"{lay['name']}: tail {tail!r} is not one the grid draws"
                if titled:
                    assert repr(tails[titled.group(1)].strip()) in lay["title"], f"{lay['name']}: the title does not quote tail {tail}"
                rest = [tail] if len(tails) > 1 else []
                for c, name in enumerate(row):
                    if name is None:
                        continue
                    head, _, seed_said = lay["cols"][c].partition(" seed ")
                    assert bool(seed_said) == (len(seeds) > 1), f"{lay['name']}: {lay['cols'][c]!r} names a seed only when the grid has several"
                    seed = int(seed_said) if seed_said else seeds[0]
                    seed_part = f"s{seed}_" if seed_said else ""
                    if head == encoder_lens.LABEL_COLUMN:
                        slug = re.sub(r"[^a-z0-9]+", "_", label_of[key].lower()).strip("_")
                        assert name.startswith(f"label_{slug}_{seed_part}"), f"{name} sits under {lay['cols'][c]!r} beside {lay['rows'][r]!r}"
                        continue
                    assert not name.startswith("label_"), f"{name} sits under {lay['cols'][c]!r}"
                    drawn_as = norm if head != f"L{depth}" else "raw"
                    tail_part = f"{tail}_" if rest else ""
                    assert name.startswith(f"{key}_{fmt}_{tail_part}{head}_{drawn_as}_{seed_part}"), (
                        f"{name} sits in the {arm} row of {lay['rows'][r]!r} under {lay['cols'][c]!r}")
    return f"{n_sheets} sheets"


def norm_scan_on_a_toy_encoder() -> str:
    from comfy.text_encoders.llama import Qwen3VL_32BConfig

    depth = int(Qwen3VL_32BConfig().num_hidden_layers)
    header = "integrated_multimodal_description:"
    prompts = [
        {"graph": "one", "prompt": header + " [Shot 1] A man walks. (S1) says <d>[English] Hello there.</d>\n"
                                            "overall_soundscape: Wind.\nnon_diegetic_music: N/A"},
        {"graph": "two", "prompt": header + " [Shot 1] A dog runs across a field.\noverall_soundscape: Rain."},
        {"graph": "three", "prompt": "The image is a photograph of a red door."},
    ]
    scan = encoder_lens.scan_rows(_ToyClip(depth), prompts)
    assert scan["layers"] == [*encoder_lens.SCAN_LAYERS_BELOW, depth]
    for entry, item in zip(scan["prompts"], prompts):
        assert "".join(entry["pieces"]) == item["prompt"] and entry["classes"] is not None
        assert all(len(v) == entry["n_tokens"] == len(entry["pieces"]) for v in entry["norms"].values())
        assert set(entry["norms"]) == {str(layer) for layer in scan["layers"]}
    first = scan["prompts"][0]
    by_class: dict = {}
    for piece, cls in zip(first["pieces"], first["classes"]):
        by_class.setdefault(cls, []).append(piece)
    assert "".join(by_class["header integrated_multimodal_description"]).strip() == header
    assert "".join(by_class["header overall_soundscape"]).strip() == "overall_soundscape:"
    assert "".join(by_class["header non_diegetic_music"]).strip() == "non_diegetic_music:"
    # a token whose text starts before the fixed string still counts as part of it
    assert "".join(by_class["shot tag"]).strip() == "[Shot 1]" and "".join(by_class["speaker tag"]).strip() == "(S1)"
    assert "".join(by_class["speech open"]) == "<d>" and "".join(by_class["speech close"]).startswith("</d>")
    assert "".join(by_class["language tag"]).strip() == "[English]"
    assert "sentence end" in by_class and encoder_lens.PROSE in by_class
    assert not any(c.startswith("header") for c in scan["prompts"][2]["classes"])
    assert encoder_lens.token_classes("ab", ["a", "c"]) is None, "pieces that do not spell the prompt were classed"

    shared = {g["prompts"]: g for g in scan["shared_openings"]}
    assert set(shared) == {2}, "the two prompts that open alike are not one group, or the third joined one"
    n_header = len(by_class["header integrated_multimodal_description"])
    assert len(shared[2]["rows"]) >= n_header and all(r["relative_diff"] == 0.0 for r in shared[2]["rows"]), (
        "rows of a shared opening differ on a causal encoder")
    blind = encoder_lens.scan_rows(_ToyClip(depth, causal=False), prompts)
    assert any(r["relative_diff"] > 1e-3 for g in blind["shared_openings"] for r in g["rows"]), (
        "an encoder whose opening rows see the whole prompt passed")

    summary = encoder_lens.summarize_scan(scan, depth)
    assert summary["layer"] == depth and summary["prompts_without_classes"] == 0
    assert sum(v["rows"] for v in summary["classes"].values()) == sum(e["n_tokens"] - 1 for e in scan["prompts"])
    flat = {"prompts": [{"graph": "g", "pieces": list("abcd"), "classes": ["prose", "prose", "line break", "prose"],
                         "norms": {"1": [50.0, 2.0, 8.0, 2.0]}}]}
    got = encoder_lens.summarize_scan(flat, 1)
    assert got["row0_over_body_median"]["median"] == 25.0 and got["classes"]["line break"]["median"] == 4.0
    assert got["largest_after_row0"][0]["row"] == 2 and got["largest_after_row0"][0]["over_body_median"] == 4.0
    assert len(encoder_lens.scan_prompts()) > len(encoder_lens.scan_prompts(3)) == 3
    return f"{len(prompts)} prompts, {len(summary['classes'])} token classes"


def _picture_cond(n_label: int = 2, n_picture: int = 4, n_tail: int = 3, seed: int = 0) -> list:
    n = n_label + n_picture + 1 + n_tail  # label, picture rows, the marker that closes them, tail
    tags = torch.ones(n, dtype=torch.long)
    tags[n_label:n_label + n_picture] = 0
    return [[_rows(n, seed), {"pooled_output": None, h3_lens.TOKEN_TAGS_KEY: tags}]]


def slice_after_a_picture() -> None:
    cond = _picture_cond()
    t = cond[0][0]
    out = h3_lens.slice_after_picture(cond, 3)
    assert torch.equal(out[0][0], t[:, [0, 7, 8, 9]]), "row 0 and the last three rows, in order"
    assert out[0][1][h3_lens.TOKEN_TAGS_KEY].tolist() == [1, 1, 1, 1] and out[0][1]["pooled_output"] is None
    out[0][0].zero_()
    assert float(t.abs().sum()) > 0 and cond[0][1][h3_lens.TOKEN_TAGS_KEY].numel() == 10, "never in place"
    assert torch.equal(h3_lens.slice_after_picture(cond, 4)[0][0], t[:, [0, 6, 7, 8, 9]]), "the marker's row is text"
    refused(lambda: h3_lens.slice_after_picture(cond, 5), "not all text")       # reaches a picture row
    text_only = [[t, {h3_lens.TOKEN_TAGS_KEY: torch.ones(10, dtype=torch.long)}]]
    refused(lambda: h3_lens.slice_after_picture(text_only, 3), "no picture row")
    refused(lambda: h3_lens.slice_after_picture([[t, {}]], 3), "no token tags")
    first = _picture_cond(n_label=0)
    refused(lambda: h3_lens.slice_after_picture(first, 3), "not all text")      # row 0 is a picture row
    with_copy = [[t, {**cond[0][1], "minimax_refs": [{"kind": "image"}]}]]
    refused(lambda: h3_lens.slice_after_picture(with_copy, 3), "minimax_refs")
    long_key = [[t, {**cond[0][1], "mask": torch.ones(10)}]]
    refused(lambda: h3_lens.slice_after_picture(long_key, 3), "as long as the sequence")
    refused(lambda: h3_lens.slice_after_picture(cond, 0), "positive integer")


def picture_lens_on_a_toy_encoder() -> str:
    import numpy as np

    # the scramble keeps each channel's values and loses the picture
    rng = np.random.default_rng(7)
    img = rng.integers(0, 60, size=(32, 32, 3), dtype=np.uint8)
    img[8:20, 10:22] = (230, 40, 90)
    scrambled = picture_lens.phase_scramble(img)
    assert scrambled.shape == img.shape and scrambled.dtype == img.dtype
    for c in range(3):
        assert np.array_equal(np.sort(scrambled[:, :, c].ravel()), np.sort(img[:, :, c].ravel())), "values kept"
    assert int((scrambled[8:20, 10:22] == (230, 40, 90)).all(axis=-1).sum()) < 72, "the block is broken up"
    assert np.array_equal(scrambled, picture_lens.phase_scramble(img))
    assert not np.array_equal(scrambled, picture_lens.phase_scramble(img, seed=picture_lens.SCRAMBLE_SEED + 1))

    # rows and jobs
    rows = picture_lens.build_rows(lambda text: text.split())
    tails, pictures = picture_lens.TAILS, picture_lens.PICTURES
    assert len(rows) == len(tails) * (2 * len(pictures) + 1)
    for tail in tails:
        mine = [r for r in rows if r["tail"] == tail]
        assert [r["kind"] for r in mine] == ["picture", "scrambled"] * len(pictures) + ["grey"]
        assert all(r["text"] == tails[tail] and not r["text"].startswith(" ") for r in mine)
        assert all(b["key"] == a["key"] + picture_lens.SCRAMBLED and b["of"] == a["key"] for a, b in zip(mine[0:-1:2], mine[1:-1:2]))
    refused(lambda: picture_lens.build_rows(lambda text: [text]), "at least two rows")
    refused(lambda: picture_lens.build_jobs(rows, min(picture_lens.LAYERS_BELOW), 4.0), "at or above")

    # a toy encoder over a toy tokenization: label, picture rows read from the picture, marker, tail
    below = DEPTH - 2
    saved = picture_lens.LAYERS_BELOW
    picture_lens.LAYERS_BELOW = (below,)
    try:
        jobs = picture_lens.build_jobs(rows, DEPTH, 4.0)
        assert len(jobs) == len(picture_lens.SEEDS) * 2 * len(rows) and len({j["name"] for j in jobs}) == len(jobs)
        assert [j["layer"] for j in jobs[:2 * len(rows)]] == [DEPTH] * len(rows) + [below] * len(rows), "trained first"
        assert {j["seed"] for j in jobs[:2 * len(rows)]} == {picture_lens.SEEDS[0]}, "seed by seed"
        assert all(j["norm"] == picture_lens.NORM and picture_lens.NORM in j["name"] for j in jobs)
        modules = torch.nn.ModuleList(_ToyLayer() for _ in range(DEPTH))
        images = {r["key"]: torch.full((1, 4, 4, 3), float(i % 7) / 7.0) for i, r in enumerate(rows)}

        def make_encode(row0_reads_picture: bool = False):
            def encode(text: str, image: torch.Tensor) -> list:
                words = text.split()
                gen = lambda i: torch.randn(8, generator=torch.Generator().manual_seed(i))  # noqa: E731
                label = [gen(1) * 40.0, gen(2)]
                if row0_reads_picture:
                    label[0] = label[0] + image.mean()
                patches = [gen(10 + k) + image.mean() * (k + 1) for k in range(4)]
                tail = [gen(100 + sum(map(ord, w))) for w in words]
                x = torch.stack([*label, *patches, gen(3), *tail]).unsqueeze(0)
                for layer in modules:
                    x = layer(x)
                tags = torch.ones(x.shape[1], dtype=torch.long)
                tags[2:6] = 0
                return [[x, {"pooled_output": None, h3_lens.TOKEN_TAGS_KEY: tags}]]
            return encode

        wanted = [below, DEPTH]
        trained, kept = picture_lens.encode_rows(rows, images, modules, wanted, make_encode())
        r0 = rows[0]
        assert r0["n_tokens"] == 7 + r0["n_tail"] and r0["n_picture_rows"] == 4
        who = picture_lens.row_id(r0)
        with h3_lens.capture_layers(modules, wanted) as got:
            whole = make_encode()(r0["text"], images[r0["key"]])[0][0]
        index = [0, *range(whole.shape[1] - r0["n_tail"], whole.shape[1])]
        assert torch.equal(kept[who][below], got[below][:, index]) and torch.equal(trained[who][0][0], whole[:, index])
        report = picture_lens.measure(rows, trained, kept)
        assert report["problems"] == [] and report["depth"] == DEPTH, report["problems"]
        assert len(report["tail_difference"]) == 2 * len(pictures) * len(tails)
        assert all(v > 0 for item in report["tail_difference"] for v in item["by_layer"].values()), "a tail has read its picture"
        same = {key: images[rows[0]["key"]] for key in images}
        report_same = picture_lens.measure(rows, *picture_lens.encode_rows(rows, same, modules, wanted, make_encode()))
        assert all(v == 0 for item in report_same["tail_difference"] for v in item["by_layer"].values()), "one picture, no difference"
        leaky = picture_lens.measure(rows, *picture_lens.encode_rows(rows, images, modules, wanted, make_encode(True)))
        assert any("row 0 differs" in problem for problem in leaky["problems"])
        moved = {k: {layer: v + (1.0 if layer == DEPTH else 0.0) for layer, v in d.items()} for k, d in kept.items()}
        assert any("not the encoder's output" in problem for problem in picture_lens.measure(rows, trained, moved)["problems"])

        # the conditioning a job is handed: its own picture and tail, the layer it names, the norm arm
        for job in (jobs[1], jobs[len(rows) + 1]):
            cond = picture_lens.job_conditioning(job, trained, kept)
            who = picture_lens.row_id(job)
            n_tail = next(r["n_tail"] for r in rows if picture_lens.row_id(r) == who)
            expect = h3_lens.match_rows(kept[who][job["layer"]], trained[who][0][0], picture_lens.NORM)
            assert cond[0][0].shape[1] == 1 + n_tail and torch.equal(cond[0][0], expect)
            assert torch.equal(cond[0][0][:, 0], kept[who][job["layer"]][:, 0]), "row 0 is the layer's own"
            assert cond[0][1][h3_lens.TOKEN_TAGS_KEY].tolist() == [1] * (1 + n_tail)
            if job["layer"] == DEPTH:
                assert torch.equal(cond[0][0], trained[who][0][0])
            else:
                assert not torch.equal(cond[0][0], trained[who][0][0])
                body = torch.linalg.vector_norm(cond[0][0][0, 1:].double(), dim=-1).median()
                target = torch.linalg.vector_norm(trained[who][0][0][0, 1:].double(), dim=-1).median()
                assert abs(float(body / target) - 1.0) < 1e-5, "the tail rows are brought to the trained layer's size"

        # sheets: every picture once, under the heads that name it, beside the picture the encoder was given
        layouts = picture_lens.sheet_layouts(rows, DEPTH, 4.0)
        assert [lay["name"] for lay in layouts] == [f"pictures_{tail}" for tail in tails]
        shown = [name for lay in layouts for line in lay["cells"] for name in line[1:]]
        assert sorted(shown) == sorted(j["name"] for j in jobs), "every picture is on exactly one sheet"
        by_name = {j["name"]: j for j in jobs}
        for lay in layouts:
            tail = lay["name"].removeprefix("pictures_")
            assert lay["cols"][0] == picture_lens.GIVEN and len(lay["cols"]) == 1 + 2 * len(picture_lens.SEEDS)
            for key, line in zip(lay["rows"], lay["cells"]):
                assert line[0] == picture_lens.given_name(key)
                for head, name in zip(lay["cols"][1:], line[1:]):
                    job = by_name[name]
                    assert (job["key"], job["tail"]) == (key, tail) and head == f"L{job['layer']} seed {job['seed']}"
    finally:
        picture_lens.LAYERS_BELOW = saved
    return f"{len(rows)} rows, {len(jobs)} jobs, {len(layouts)} sheets"


def read_on_a_toy_encoder() -> str:
    key, tags = encoder_lens.TOKENIZER_KEY, h3_lens.TOKEN_TAGS_KEY
    assert h3_lens.TOKENIZER_KEY == key, "the node and the bench tool read different tokenizer keys"
    clip = _ToyClip(DEPTH)
    thought, tail = "Think of a bicycle.", encoder_lens.TAILS["photo_of_it"]

    # the join: the bench tool's prompt, whatever blank space either side brought
    prompt, head = h3_lens.join_thought_and_tail(thought, tail)
    assert (prompt, head) == (thought + tail, thought), "the node's prompt is not the bench tool's"
    for a, b in ((thought + "  \n", tail.strip()), (thought, "  " + tail.strip() + " \n")):
        assert h3_lens.join_thought_and_tail(a, b) == (prompt, head)
    refused(lambda: h3_lens.join_thought_and_tail("  ", tail), "thought is empty")
    refused(lambda: h3_lens.join_thought_and_tail(thought, " \n"), "tail is empty")
    refused(lambda: h3_lens.join_thought_and_tail(thought, None), "are text")

    # what a read must equal, built the way `encoder_lens.encode_rows` and `job_conditioning` build a tile
    def ids(text: str) -> list[int]:
        return h3_lens.token_ids(clip.tokenize(text)[key][0])

    span = h3_lens.find_tail_span(ids(prompt), ids(thought))
    n_tail = span[1] - span[0]
    assert n_tail == len(ids(prompt)) - len(ids(thought)) >= 2
    with h3_lens.capture_layers(h3_lens.encoder_layers(clip), range(1, DEPTH + 1)) as got:
        trained = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    rows = h3_lens.kept_rows(span)
    reads = 0
    for layer in (2, DEPTH - 1, DEPTH):
        for mode in h3_lens.NORM_MODES:
            cond, kept = h3_lens.read(clip, thought, tail, layer, mode)
            expect = h3_lens.lens_conditioning(trained, got[layer], span, mode)
            assert torch.equal(cond[0][0], expect[0][0]), f"layer {layer} {mode}: not the bench tool's conditioning"
            assert cond[0][0].shape[1] == 1 + n_tail and cond[0][1][tags].tolist() == [1] * (1 + n_tail)
            assert kept == {"prompt": prompt, "tail_span": span, "layer": layer, "depth": DEPTH}
            reads += 1
    top = h3_lens.read(clip, thought, tail, DEPTH, "raw")[0][0][0]
    assert torch.equal(top, trained[0][0][:, rows]), "the trained layer is not the ordinary conditioning sliced"
    for mode in h3_lens.NORM_MODES:
        assert torch.equal(h3_lens.read(clip, thought, tail, DEPTH, mode)[0][0][0], top)
    low = h3_lens.read(clip, thought, tail, 2, "raw")[0][0][0]
    assert torch.equal(low, got[2][:, rows]) and not torch.equal(low, top), "a lower layer read as the trained one"
    assert not torch.equal(h3_lens.read(clip, thought, tail, 2, "body")[0][0][0], low), "body left a lower layer's rows alone"
    assert trained[0][0].shape[1] == span[1], "the read wrote to the clip's conditioning"

    # the encoder is causal: row 0 does not know the thought, the tail's rows do
    other = h3_lens.read(clip, "Think of a giraffe.", tail, DEPTH, "raw")[0][0][0]
    assert other.shape == top.shape and torch.equal(other[:, 0], top[:, 0]) and not torch.equal(other[:, 1:], top[:, 1:])

    refused(lambda: h3_lens.read(clip, thought, tail, 0, "raw"), "outside")
    refused(lambda: h3_lens.read(clip, thought, tail, DEPTH + 1, "raw"), "outside")
    refused(lambda: h3_lens.read(clip, thought, tail, True, "raw"), "must be an int")
    refused(lambda: h3_lens.read(clip, thought, tail, DEPTH, "loud"), "norm mode")
    refused(lambda: h3_lens.read(clip, " ", tail, DEPTH, "raw"), "thought is empty")
    refused(lambda: h3_lens.read(SimpleNamespace(), thought, tail, DEPTH, "raw"), "not H3's encoder")

    class _Merging(_ToyClip):  # the thought's last token is another token once the tail follows it
        def tokenize(self, text: str) -> dict:
            out = copy.deepcopy(super().tokenize(text))
            if text != thought:
                entries, at = out[key][0], len(ids(thought)) - 1
                entries[at] = (entries[at][0] + 1, *entries[at][1:])
            return out

    refused(lambda: h3_lens.read(_Merging(DEPTH), thought, tail, DEPTH, "raw"), "merged")

    class _WithPicture(_ToyClip):  # a picture is an entry whose first item is not a token id
        def tokenize(self, text: str) -> dict:
            out = copy.deepcopy(super().tokenize(text))
            out[key][0].insert(1, ({"type": "image"}, 1.0))
            return out

    refused(lambda: h3_lens.read(_WithPicture(DEPTH), thought, tail, DEPTH, "raw"), "non-text token")

    class _Normed(_ToyClip):  # what it returns is not its last layer's output
        def encode_from_tokens_scheduled(self, tokens: dict) -> list:
            out = super().encode_from_tokens_scheduled(tokens)
            return [[out[0][0] * 1.5, out[0][1]]]

    refused(lambda: h3_lens.read(_Normed(DEPTH), thought, tail, 2, "raw"), "cannot be counted")

    class _TwoEntries(_ToyClip):
        def encode_from_tokens_scheduled(self, tokens: dict) -> list:
            return super().encode_from_tokens_scheduled(tokens) * 2

    refused(lambda: h3_lens.read(_TwoEntries(DEPTH), thought, tail, DEPTH, "raw"), "exactly one entry")
    return f"{reads} reads equal the bench tool's, {n_tail} tail rows"


def lens_node_stands_in_for_core() -> str:
    import inspect

    import comfy_extras.nodes_minimax_h3 as core
    from comfy.text_encoders.llama import Qwen3VL_32BConfig

    import h3_lens_nodes

    depth = int(Qwen3VL_32BConfig().num_hidden_layers)
    node = h3_lens_nodes.MiniMaxH3EncoderLens
    schema, core_schema = node.define_schema(), core.MiniMaxH3ImageConditioning.define_schema()
    manifest = json.loads((BENCH_DIR / "node_id_manifest.json").read_text())["MiniMaxH3EncoderLens"]
    assert schema.node_id == manifest["node_id"] == "MiniMaxH3EncoderLens"
    assert [i.id for i in schema.inputs] == manifest["inputs"] == ["clip", "thought", "tail", "width", "height", "layer", "norm"]
    assert not any(i.optional for i in schema.inputs), "an optional input would not be in every saved graph"

    # the two outputs of the node it replaces, in its order, so the image graph changes one class
    assert [type(o) for o in schema.outputs] == [type(o) for o in core_schema.outputs]
    assert [o.display_name for o in schema.outputs] == [o.display_name for o in core_schema.outputs]
    assert len(schema.outputs) == 2

    by = {i.id: i for i in schema.inputs}
    assert by["layer"].default == by["layer"].max == depth == h3_lens_nodes.TRAINED_LAYER and by["layer"].min == 1
    assert list(by["norm"].options) == list(h3_lens.NORM_MODES) and by["norm"].default == "body_keep_first"
    assert " " + by["tail"].default == encoder_lens.TAILS["photo_of_it"], "the default tail is not the one stage b picked"
    for side in ("width", "height"):
        w = by[side]
        assert w.min == w.step == core.CANVAS_MULTIPLE and w.default == core.IMAGE_SIZE, f"{side}: 0 or an off-grid side can be typed"

    thought = "Think of the two-wheeled vehicle a person pedals."
    clip = _ToyClip(depth)
    out = node.execute(clip, thought, by["tail"].default, 2048, 1536, by["layer"].default, by["norm"].default)
    cond, latent = out.args
    expect, kept = h3_lens.read(clip, thought, encoder_lens.TAILS["photo_of_it"], depth, "body_keep_first")
    assert torch.equal(cond[0][0], expect[0][0]) and kept["prompt"] == thought + encoder_lens.TAILS["photo_of_it"]
    lower = node.execute(clip, thought, by["tail"].default, 2048, 1536, depth - 6, "raw").args[0]
    assert lower[0][0].shape == cond[0][0].shape and not torch.equal(lower[0][0], cond[0][0]), "the layer input changed nothing"

    samples = latent["samples"]
    assert tuple(samples.shape) == (1, 24, 1, 1536 // 16, 2048 // 16) and not bool(samples.any())
    assert set(latent) == {"samples"}
    made = "torch.zeros([1, 24, 1, height // 16, width // 16]"
    assert made in inspect.getsource(core.MiniMaxH3ImageConditioning.execute), "core makes its empty latent another way now"
    assert made in inspect.getsource(h3_lens_nodes.empty_image_latent)
    refused(lambda: node.execute(clip, thought, " ", 2048, 2048, depth, "raw"), "tail is empty")
    return f"{len(schema.inputs)} inputs, layer 1..{depth}, latent {tuple(samples.shape)}"


def applied_primitives() -> str:
    from comfy.text_encoders.llama import Qwen3VL_32BConfig

    depth = int(Qwen3VL_32BConfig().num_hidden_layers)
    clip = _ToyClip(depth)

    # hidden_preamble on a full real prompt
    pre = "The visual medium is 1970s Japanese woodblock printmaking."
    pr = "A solitary red fox walking across a snowy bridge in that style."
    hp_cond, hp_info = h3_lens.hidden_preamble(clip, pre, pr)
    read_cond, read_info = h3_lens.read(clip, pre, pr, depth, "body_keep_first")
    assert torch.equal(hp_cond[0][0], read_cond[0][0]) and hp_info == read_info

    # slerp_conditioning endpoints, midpoint norm, collinearity, immutability, refusals
    a_t = torch.tensor([[[10.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]])
    b_t = torch.tensor([[[20.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 8.0, 0.0]]])
    ca = [[a_t.clone(), {h3_lens.TOKEN_TAGS_KEY: torch.ones(3, dtype=torch.long)}]]
    cb = [[b_t.clone(), {h3_lens.TOKEN_TAGS_KEY: torch.ones(3, dtype=torch.long)}]]
    s0 = h3_lens.slerp_conditioning(ca, cb, 0.0)
    s1 = h3_lens.slerp_conditioning(ca, cb, 1.0)
    sm = h3_lens.slerp_conditioning(ca, cb, 0.5)
    assert torch.allclose(s0[0][0], a_t, atol=1e-5)
    assert torch.allclose(s1[0][0][0, 0], a_t[0, 0], atol=1e-5)  # row 0 kept from ca
    assert torch.allclose(s1[0][0][0, 1:], b_t[0, 1:], atol=1e-5)
    # Orthogonal row 1: midpoint norm = (3+5)/2 = 4.0, equal x/y components
    assert abs(float(sm[0][0][0, 1].norm()) - 4.0) < 1e-5
    assert abs(float(sm[0][0][0, 1, 0]) - float(sm[0][0][0, 1, 1])) < 1e-5
    # Collinear row 2: midpoint norm = (4+8)/2 = 6.0, no NaN
    assert torch.isfinite(sm[0][0]).all() and abs(float(sm[0][0][0, 2].norm()) - 6.0) < 1e-5
    assert torch.equal(ca[0][0], a_t) and torch.equal(cb[0][0], b_t)  # immutable
    refused(lambda: h3_lens.slerp_conditioning(ca, cb, -0.1), "0.0, 1.0")
    refused(lambda: h3_lens.slerp_conditioning(ca, cb, 1.1), "0.0, 1.0")
    refused(lambda: h3_lens.slerp_conditioning(ca, cb, True), "alpha")
    short_b = [[b_t[:, :2].clone(), {}]]
    refused(lambda: h3_lens.slerp_conditioning(ca, short_b, 0.5), "do not match")

    # scale_row0 & drop_row0
    sc = h3_lens.scale_row0(ca, 0.25)
    assert torch.allclose(sc[0][0][0, 0], a_t[0, 0] * 0.25)
    assert torch.equal(sc[0][0][0, 1:], a_t[0, 1:])
    assert torch.equal(ca[0][0], a_t)  # immutable
    refused(lambda: h3_lens.scale_row0(ca, -1.0), "finite float")
    refused(lambda: h3_lens.scale_row0(ca, float("nan")), "finite float")
    dr = h3_lens.drop_row0(ca)
    assert dr[0][0].shape == (1, 2, 3) and torch.equal(dr[0][0], a_t[:, 1:])
    assert dr[0][1][h3_lens.TOKEN_TAGS_KEY].numel() == 2

    # read_layer unsliced
    rl_cond, rl_info = h3_lens.read_layer(clip, pr, depth - 6, "body_keep_first")
    rl_top, _ = h3_lens.read_layer(clip, pr, depth, "body_keep_first")
    assert rl_cond[0][0].shape == rl_top[0][0].shape and not torch.equal(rl_cond[0][0], rl_top[0][0])
    assert rl_info["layer"] == depth - 6 and rl_info["depth"] == depth
    refused(lambda: h3_lens.read_layer(clip, "   ", depth, "raw"), "prompt is empty")

    # MiniMaxH3HiddenPreamble & MiniMaxH3LensBlend schemas + execution
    import h3_lens_nodes

    manifest = json.loads((BENCH_DIR / "node_id_manifest.json").read_text())
    hp_node = h3_lens_nodes.MiniMaxH3HiddenPreamble
    hp_schema = hp_node.define_schema()
    assert hp_schema.node_id == manifest["MiniMaxH3HiddenPreamble"]["node_id"] == "MiniMaxH3HiddenPreamble"
    assert [i.id for i in hp_schema.inputs] == manifest["MiniMaxH3HiddenPreamble"]["inputs"]
    out_hp = hp_node.execute(clip, pre, pr, depth, "body_keep_first", False).args[0]
    assert torch.equal(out_hp[0][0], hp_cond[0][0])
    out_unsliced = hp_node.execute(clip, "", pr, depth - 6, "body_keep_first", False).args[0]
    assert torch.equal(out_unsliced[0][0], rl_cond[0][0])
    out_dropped = hp_node.execute(clip, pre, pr, depth, "body_keep_first", True).args[0]
    assert out_dropped[0][0].shape[1] == hp_cond[0][0].shape[1] - 1
    assert torch.equal(out_dropped[0][0], hp_cond[0][0][:, 1:])
    refused(lambda: hp_node.execute(clip, "", "  ", depth, "body_keep_first", False), "prompt is empty")

    lb_node = h3_lens_nodes.MiniMaxH3LensBlend
    lb_schema = lb_node.define_schema()
    assert lb_schema.node_id == manifest["MiniMaxH3LensBlend"]["node_id"] == "MiniMaxH3LensBlend"
    assert [i.id for i in lb_schema.inputs] == manifest["MiniMaxH3LensBlend"]["inputs"]
    out_lb = lb_node.execute(ca, cb, 0.5, True).args[0]
    assert torch.allclose(out_lb[0][0], sm[0][0], atol=1e-5)
    out_lb_all = lb_node.execute(ca, cb, 1.0, False).args[0]
    assert torch.allclose(out_lb_all[0][0], b_t, atol=1e-5)
    refused(lambda: lb_node.execute(ca, short_b, 0.5, True), "do not match")

    # MiniMaxH3EmptyLatent schema + execution across image / av / av_single_frame
    el_node = h3_lens_nodes.MiniMaxH3EmptyLatent
    el_schema = el_node.define_schema()
    assert el_schema.node_id == manifest["MiniMaxH3EmptyLatent"]["node_id"] == "MiniMaxH3EmptyLatent"
    assert [i.id for i in el_schema.inputs] == manifest["MiniMaxH3EmptyLatent"]["inputs"]
    img_lat = el_node.execute("image", 1024, 768, 90).args[0]["samples"]
    assert tuple(img_lat.shape) == (1, 24, 1, 768 // 16, 1024 // 16)
    av_lat = el_node.execute("av", 640, 384, 39).args[0]["samples"]
    assert getattr(av_lat, "is_nested", False) and len(av_lat.unbind()) == 2
    sf_lat = el_node.execute("av_single_frame", 640, 384, 39).args[0]["samples"]
    assert getattr(sf_lat, "is_nested", False) and len(sf_lat.unbind()) == 2
    assert int(sf_lat.unbind()[0].shape[2]) == 1 and int(sf_lat.unbind()[1].shape[-1]) == 2
    refused(lambda: el_node.execute("unknown", 1024, 768, 90), "mode must be one of")

    # Verify slice-preserving h3_span_masks + _h3_token_ids across read, read_layer, slerp_conditioning, drop_row0
    sm_hp = hp_cond[0][1].get("h3_span_masks")
    sm_rl = rl_cond[0][1].get("h3_span_masks")
    assert isinstance(sm_hp, dict) and isinstance(sm_rl, dict), "read/read_layer did not attach h3_span_masks"
    hp_ids = getattr(sm_hp["scene"], "_h3_token_ids", None)
    rl_ids = getattr(sm_rl["scene"], "_h3_token_ids", None)
    assert isinstance(hp_ids, tuple) and len(hp_ids) == int(hp_cond[0][0].shape[1])
    assert isinstance(rl_ids, tuple) and len(rl_ids) == int(rl_cond[0][0].shape[1])
    assert getattr(sm_hp["scene"], "_h3_tail_text", None) == pr
    assert getattr(sm_rl["scene"], "_h3_tail_text", None) == pr

    rl_drop = h3_lens.drop_row0(rl_cond)
    sm_drop = rl_drop[0][1].get("h3_span_masks")
    assert isinstance(sm_drop, dict)
    assert int(sm_drop["scene"].numel()) == int(rl_drop[0][0].shape[1]) == len(rl_ids) - 1
    assert getattr(sm_drop["scene"], "_h3_token_ids", None) == rl_ids[1:]
    assert getattr(rl_drop[0][1][h3_lens.TOKEN_TAGS_KEY], "_h3_span_masks", None) is sm_drop
    # Input remains unmodified
    assert getattr(sm_rl["scene"], "_h3_token_ids", None) == rl_ids

    rl_scaled = h3_lens.scale_row0(rl_cond, 0.5)
    assert getattr(rl_scaled[0][1][h3_lens.TOKEN_TAGS_KEY], "_h3_span_masks", None) is sm_rl
    rl_other, _ = h3_lens.read_layer(clip, pr, depth, "body_keep_first")
    rl_slerp = h3_lens.slerp_conditioning(rl_cond, rl_other, 0.5, keep_row0=True)
    assert getattr(rl_slerp[0][1][h3_lens.TOKEN_TAGS_KEY], "_h3_span_masks", None) is sm_rl

    # Structured prompt drop_row0 preserves & slices _h3_steerable_scene_mask, _h3_section_masks, and _h3_has_sections
    sec_pr = (
        "integrated_multimodal_description: A brass lamp.\n\n"
        "overall_soundscape: Quiet room tone.\n\n"
        "non_diegetic_music: N/A"
    )
    sec_cond, _ = h3_lens.read_layer(clip, sec_pr, depth, "body_keep_first")
    sec_drop = h3_lens.drop_row0(sec_cond)
    sec_sm_orig = sec_cond[0][1]["h3_span_masks"]
    sec_sm_drop = sec_drop[0][1]["h3_span_masks"]
    orig_len = int(sec_sm_orig["scene"].numel())
    assert getattr(sec_sm_drop["scene"], "_h3_has_sections", None) is True
    steer_orig = getattr(sec_sm_orig["scene"], "_h3_steerable_scene_mask", None)
    steer_drop = getattr(sec_sm_drop["scene"], "_h3_steerable_scene_mask", None)
    assert isinstance(steer_orig, torch.Tensor) and isinstance(steer_drop, torch.Tensor)
    assert int(steer_drop.numel()) == orig_len - 1 and torch.equal(steer_drop, steer_orig[1:])
    secs_orig = getattr(sec_sm_orig["scene"], "_h3_section_masks", None)
    secs_drop = getattr(sec_sm_drop["scene"], "_h3_section_masks", None)
    assert isinstance(secs_orig, dict) and isinstance(secs_drop, dict) and secs_orig
    assert set(secs_drop.keys()) == set(secs_orig.keys())
    for sk, sv in secs_orig.items():
        assert int(secs_drop[sk].numel()) == orig_len - 1 and torch.equal(secs_drop[sk], sv[1:])

    # read(thought, sectioned_tail): opening section header on row 1 (behind kept row 0) must still parse cleanly!
    import h3_spans

    hp_sec_cond, _ = h3_lens.read(clip, "The visual medium is 1970s Japanese woodblock printmaking.", sec_pr, depth, "body_keep_first")
    hp_sec_sm = hp_sec_cond[0][1].get("h3_span_masks")
    assert isinstance(hp_sec_sm, dict) and getattr(hp_sec_sm["scene"], "_h3_has_sections", False) is True
    hp_desc = h3_spans.inference_mask(hp_sec_sm, "description_only")
    hp_snd = h3_spans.inference_mask(hp_sec_sm, "soundscape_only")
    assert not bool(hp_desc[0].item()) and int(hp_desc.sum().item()) > 0, "read(thought, sectioned_tail) lost description_only"
    assert not bool(hp_snd[0].item()) and int(hp_snd.sum().item()) > 0, "read(thought, sectioned_tail) lost soundscape_only"

    # edit_rows(no_row0) must slice model_conds.h3_pre_refiner_ctx even when h3_span_masks is absent;
    # give_t0 / take_t0 must refresh model_conds.h3_pre_refiner_ctx to match the edited conditioning tensor!
    import comfy.conds

    g_pre = torch.Generator().manual_seed(71)
    pre_a = torch.randn(1, 6, 5120, generator=g_pre)
    pre_b = torch.randn(1, 6, 5120, generator=g_pre)
    pre_b[:, 0] = pre_a[:, 0]
    c_no_sm_a = [[pre_a.clone(), {
        h3_lens.TOKEN_TAGS_KEY: torch.ones(6, dtype=torch.long),
        "model_conds": {"h3_pre_refiner_ctx": comfy.conds.CONDConstant({"ctx": pre_a.clone()})},
    }]]
    c_no_sm_b = [[pre_b.clone(), {
        h3_lens.TOKEN_TAGS_KEY: torch.ones(6, dtype=torch.long),
        "model_conds": {"h3_pre_refiner_ctx": comfy.conds.CONDConstant({"ctx": pre_b.clone()})},
    }]]
    c_cut = h3_lens.edit_rows(c_no_sm_a, "no_row0")
    cut_pre = c_cut[0][1]["model_conds"]["h3_pre_refiner_ctx"].cond["ctx"]
    assert torch.equal(cut_pre, pre_a[:, 1:]), "no_row0 left stale model_conds.h3_pre_refiner_ctx without h3_span_masks"
    assert torch.equal(getattr(c_cut[0][1][h3_lens.TOKEN_TAGS_KEY], "_h3_pre_refiner_ctx"), pre_a[:, 1:])
    c_give = h3_lens.edit_rows(c_no_sm_a, "give_t0", c_no_sm_b)
    c_take = h3_lens.edit_rows(c_no_sm_a, "take_t0", c_no_sm_b)
    assert torch.equal(c_give[0][1]["model_conds"]["h3_pre_refiner_ctx"].cond["ctx"], c_give[0][0]), "give_t0 left stale h3_pre_refiner_ctx"
    assert torch.equal(c_take[0][1]["model_conds"]["h3_pre_refiner_ctx"].cond["ctx"], c_take[0][0]), "take_t0 left stale h3_pre_refiner_ctx"

    # read_layer must wrap encode_from_tokens_scheduled with midlayer steer context BEFORE capture_layers
    # so steered activations at L15..L36 are captured cleanly (not pre-steer and not double-applied!).
    from steering import midlayer as _ml

    class _SteerableToyClip(_ToyClip):
        def __init__(self, depth: int, causal: bool = True) -> None:
            super().__init__(depth, causal=causal)
            self.tokenizer = self._tok

        def clone(self):
            c = _SteerableToyClip(len(self._layers), causal=self._causal)
            c._layers = self._layers
            c.cond_stage_model = self.cond_stage_model
            return c

        def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
            ids = [entry[0] for entry in tokens[encoder_lens.TOKENIZER_KEY][0]]
            x = torch.stack([torch.randn(8, generator=torch.Generator().manual_seed(i)) for i in ids]).unsqueeze(0)
            for layer in self._layers:
                x = layer(x)
            return x

        def encode_from_tokens_scheduled(self, tokens: dict) -> list:
            ids = [entry[0] for entry in tokens[encoder_lens.TOKENIZER_KEY][0]]
            x = self.encode_from_tokens(tokens)
            return [[x, {"pooled_output": None, h3_lens.TOKEN_TAGS_KEY: torch.ones(len(ids), dtype=torch.long)}]]

    with tempfile.TemporaryDirectory(prefix="h3_lens_steer_") as td_s:
        s_clip = _SteerableToyClip(50)
        u_hat_s = torch.zeros((22, 8), dtype=torch.float32)
        u_hat_s[:, 0] = 1.0
        v_s = _ml.MidLayerVector(
            name="lens_test_steer",
            layers=_ml.MIDLAYER_DEFAULT_LAYERS,
            u_hat=u_hat_s,
            body_norm=torch.full((22,), 10.0, dtype=torch.float32),
            raw_norm=torch.full((22,), 2.0, dtype=torch.float32),
            mu50=None,
            body_frac_per_layer=0.1,
            metadata={"name": "lens_test_steer", "routing": {"bus": "look", "target": "all_text", "families": ["video", "h3_image"]}},
        )
        p_s = Path(td_s) / f"lens_test_steer{_ml.MIDLAYER_SUFFIX}"
        _ml.save_midlayer_vector(p_s, v_s)
        steered_clip = _ml.apply_midlayer_to_clip(
            s_clip,
            _ml.MidLayerSteerSpec(vector=str(p_s), strength=1.0, target="all_text", start_layer=20, end_layer=20, erasure_strength=0.0),
        )
        unsteered_l20, _ = h3_lens.read_layer(s_clip, pr, 20, "raw")
        steered_l20, _ = h3_lens.read_layer(steered_clip, pr, 20, "raw")
        # Row 0 stays bitwise identical; body rows at L20 shift by exactly +1.0 on channel 0 (not 0.0 and not +2.0!)
        assert torch.equal(steered_l20[0][0][:, 0, :], unsteered_l20[0][0][:, 0, :]), "Row 0 must remain untouched in read_layer"
        delta_l20 = steered_l20[0][0][0, 1:, 0] - unsteered_l20[0][0][0, 1:, 0]
        assert torch.allclose(delta_l20, torch.ones_like(delta_l20), atol=1e-4), f"Expected +1.0 steered delta at L20, got {delta_l20}"

    return "read_layer, hidden_preamble, slerp_conditioning, scale_row0, drop_row0, HiddenPreamble, LensBlend & EmptyLatent ok"


if __name__ == "__main__":
    case("layer names convert and refuse out of range", layer_names)
    case("tail span: clean suffix found, merged boundary refused", tail_span_synthetic)
    case("slice keeps row 0 and the tail, rebuilds tags, refuses references", slice_keeps_row0_and_tail)
    case("row edits: one row moves, from the right side, never in place; bad edits refused", row_edits)
    case("norm modes: body is the legacy match, keep_first leaves row 0", norms_match_legacy)
    case("the trained layer gives one conditioning in every mode", trained_layer_collapses)
    case("capture reads the asked layer and removes its hooks", capture_reads_the_layer)
    case("grid on H3's tokenizer: clean tails, shared first token, neutral beside every cell", grid_on_the_real_tokenizer)
    case("grid refuses a different first token, a missing neutral, a merged tail", grid_refuses_a_broken_one)
    case("census on a toy causal encoder: clean when right, each break reported", census_on_a_toy_encoder)
    case("jobs: each grid stage is its plan per seed, labels first, trained layer first; names; pre-flight", jobs_follow_the_plan)
    case("job conditioning on a toy encoder: the named layer, the norm arm, the label", job_conditioning_on_a_toy_encoder)
    case("graph guard: the shipped graph passes; a node added, repeated or removed is refused", graph_guard)
    case("time estimate leaves out the first picture and other sizes, latest record first", time_estimate)
    case("sheets: every picture shown once drawn, each tile under the heads that name it", sheets_place_every_tile)
    case("norm scan on a toy encoder: every row measured, tokens classed, shared openings equal", norm_scan_on_a_toy_encoder)
    case("slice after a picture: row 0 and the tail kept, picture rows and copies refused", slice_after_a_picture)
    case("picture lens on a toy encoder: scramble, rows, jobs, measurement, conditioning, sheets", picture_lens_on_a_toy_encoder)
    case("read on a toy encoder: the bench tool's conditioning per layer and mode; bad inputs refused", read_on_a_toy_encoder)
    case("lens node: core's two outputs, the manifest's inputs, read's conditioning, core's empty latent", lens_node_stands_in_for_core)
    case("applied primitives: hidden_preamble, slerp_conditioning, scale_row0, drop_row0", applied_primitives)
    sys.exit(finish())
