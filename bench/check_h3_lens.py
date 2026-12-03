#!/usr/bin/env python3
"""Check the encoder lens (`h3_lens.py`) and the sweep planner (`bench/encoder_lens.py`) on the CPU.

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
- grid: on H3's real tokenizer every planned row has a clean tail, rows of one format share their
  first token and their tail length, every thought stands beside a neutral row at each of its
  (layer, arm) cells, and the trained layer is planned once per row.
"""

from __future__ import annotations

import sys
from pathlib import Path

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


def norms_match_legacy() -> str:
    from steering.legacy_nodes import match_conditioning_row_norm

    layer, trained = _rows(9, 2, gain=3.0), _rows(9, 3)
    tags = {h3_lens.TOKEN_TAGS_KEY: torch.ones(9, dtype=torch.long)}
    legacy = match_conditioning_row_norm([[layer, dict(tags)]], reference_conditioning=[[trained, dict(tags)]])[0][0]
    body = h3_lens.match_rows(layer, trained, "body")
    assert torch.equal(body, legacy), f"body differs from the legacy match by {float((body - legacy).abs().max())}"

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
    plan = encoder_lens.build_plan()
    depth, rows, arms = plan["depth"], plan["rows"], plan["arms"]
    assert plan["layers"][-1] == depth and all(1 <= layer < depth for layer in plan["layers"][:-1])
    for fmt in encoder_lens.FORMATS:
        members = [r for r in rows if r["format"] == fmt]
        assert members, f"no row in format {fmt}"
        assert len({r["first_token_id"] for r in members}) == 1
        assert len({r["n_kept"] for r in members}) == 1, f"{fmt}: rows keep different numbers of rows"
    cells = {(a["key"], a["format"], a["layer"], a["norm"]) for a in arms}
    assert len(cells) == len(arms), "an arm is planned twice"
    for key, fmt, layer, norm in cells:
        assert (encoder_lens.NEUTRAL, fmt, layer, norm) in cells, f"{key}/{fmt} L{layer} {norm} has no neutral beside it"
    for r in rows:
        at_trained = [a for a in arms if (a["key"], a["format"], a["layer"]) == (r["key"], r["format"], depth)]
        assert len(at_trained) == 1, f"{r['key']}/{r['format']}: the trained layer is planned {len(at_trained)} times"
    assert plan["counts"]["lens_renders"] == len(arms)
    return f"{len(rows)} rows, depth {depth}"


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


if __name__ == "__main__":
    case("layer names convert and refuse out of range", layer_names)
    case("tail span: clean suffix found, merged boundary refused", tail_span_synthetic)
    case("slice keeps row 0 and the tail, rebuilds tags, refuses references", slice_keeps_row0_and_tail)
    case("norm modes: body is the legacy match, keep_first leaves row 0", norms_match_legacy)
    case("the trained layer gives one conditioning in every mode", trained_layer_collapses)
    case("capture reads the asked layer and removes its hooks", capture_reads_the_layer)
    case("grid on H3's tokenizer: clean tails, shared first token, neutral beside every cell", grid_on_the_real_tokenizer)
    case("grid refuses a different first token, a missing neutral, a merged tail", grid_refuses_a_broken_one)
    sys.exit(finish())
