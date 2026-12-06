"""Encoder lens: draw one layer of H3's text encoder with H3's own DiT.

The method is Sauers' vlens (`coderef/sauers/vlens/README.md`): give the encoder a thought followed by a
neutral tail, keep only the rows that come after the thought, and let the generator draw them. Whatever
the picture shows of the thought reached those rows through the encoder alone, because no kept row names
it. The first run on H3 is `data/head_atlas_2026-11-27/run_av_lens_32b.py`; this module is the part of it
that every later run needs, written once and checked (`bench/check_h3_lens.py`).

Everything here is a pure function of tensors and token ids, except `read`, which runs one encode on
a clip it is handed. Nothing loads a model, and nothing is registered as a node: the node is
`h3_lens_nodes.py::MiniMaxH3EncoderLens`, and it calls `read`.

Three ways to name a layer
    `layer` in this module is always the 1-based layer whose OUTPUT is meant, so `layer == depth` is the
    state H3 was trained on (`depth` is the encoder's layer count,
    `comfy/text_encoders/llama.py::Qwen3VL_32BConfig.num_hidden_layers`). The three callers that need an
    index each count differently, and `hook_index`, `stop_at_clip_layer` and `hidden_state_index` convert.

Which rows are kept
    Row 0 and the tail. Row 0 is kept because the DiT has never seen a sequence without it. The encoder
    is causal, so row 0 depends on the first token alone: two prompts that start with the same token have
    the same row 0 at every layer, and it carries nothing about the thought.

Norms
    A layer below the trained one has rows of a different size from the rows the DiT was trained on.
    `match_rows` offers the three ways to hand them over (`NORM_MODES`). It measures on the whole
    sequence, before slicing, so the median is not taken over the tail alone.

Row edits
    A row edit changes the kept rows to ask which of them the picture comes from (`parse_edit`). It
    either removes or replaces row 0, or trades one tail row between a thought's rows and the rows of
    the same prompt with no thought in it, which this module calls the floor. A trade leaves the row
    count and every other row alone, so a picture that changes with it changed because of that row.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Generator, Sequence

import torch

#: How a layer's rows are handed to the DiT. `raw`: as the layer produced them. `body`: every row scaled
#: so the median norm of the rows after row 0 matches the trained layer's, which is what
#: `steering/legacy_nodes.py::match_conditioning_row_norm` does. `body_keep_first`: the same scale on
#: the rows after row 0, with row 0 left as the layer produced it.
NORM_MODES = ("raw", "body", "body_keep_first")

TOKEN_TAGS_KEY = "minimax_token_tags"

#: Where H3's encoder keeps its tokens in a tokenized prompt (`clip.tokenize(text)`).
TOKENIZER_KEY = "qwen3vl_32b"

#: How far the last layer's captured rows may sit from the conditioning the clip returned, as a share
#: of the conditioning's largest value, before `read` refuses to call that layer the trained one.
TAP_REL_TOLERANCE = 1e-3

#: Conditioning keys that mean the prompt carried pictures, references or masks. The lens reads a
#: text-only prompt, so it refuses these instead of guessing how to slice them.
REFERENCE_KEYS = ("minimax_refs", "minimax_keyframes", "minimax_ref_items", "h3_span_masks")


# ------------------------------------------------------------------ layer names

def _layer(layer: int, depth: int) -> int:
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise ValueError(f"layer must be an int, got {layer!r}")
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")
    if not 1 <= layer <= depth:
        raise ValueError(f"layer {layer} is outside 1..{depth}, the encoder's layers")
    return layer


def hook_index(layer: int, depth: int) -> int:
    """Index into the encoder's module list whose forward output is `layer`."""
    return _layer(layer, depth) - 1


def stop_at_clip_layer(layer: int, depth: int) -> int:
    """Value of the stock `CLIPSetLastLayer` widget that selects `layer`. Always negative."""
    return _layer(layer, depth) - (depth + 1)


def layer_from_stop_at_clip_layer(value: int, depth: int) -> int:
    """The layer a `CLIPSetLastLayer` value selects. Inverse of `stop_at_clip_layer`."""
    if isinstance(value, bool) or not isinstance(value, int) or value >= 0:
        raise ValueError(f"stop_at_clip_layer is a negative int, got {value!r}")
    return _layer(value + depth + 1, depth)


def hidden_state_index(layer: int, depth: int) -> int:
    """Entry for `layer` in a list of hidden states, where entry 0 is the embeddings."""
    return _layer(layer, depth)


# ------------------------------------------------------------------ token spans

def token_ids(tokens: Sequence[Any]) -> list[int]:
    """Ids from one tokenized prompt: a list of `(id, weight)` entries or of bare ids.

    Refuses an entry that is not an int, which is how a picture appears in H3's token list.
    """
    out: list[int] = []
    for entry in tokens:
        tid = entry[0] if isinstance(entry, (tuple, list)) else entry
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise ValueError("the lens reads a text-only prompt; this one carries a non-text token")
        out.append(tid)
    return out


def find_tail_span(full_ids: Sequence[int], prefix_ids: Sequence[int]) -> tuple[int, int]:
    """Rows `[start, end)` that the tail occupies in the full prompt.

    `full_ids` are the ids of the whole prompt and `prefix_ids` the ids of the same prompt with the tail
    cut off, each tokenized on its own. The tail's rows are the ones the prefix does not account for,
    which is only true when the prefix's ids open the full prompt's ids unchanged. A token that merges
    across the boundary breaks that, and this refuses instead of counting.
    """
    full, prefix = list(full_ids), list(prefix_ids)
    if not prefix:
        raise ValueError("the prompt has nothing before the tail, so row 0 would be a tail row")
    if len(full) <= len(prefix):
        raise ValueError("the tail is empty: the full prompt is no longer than its prefix")
    if full[: len(prefix)] != prefix:
        at = next((i for i, (a, b) in enumerate(zip(full, prefix)) if a != b), len(prefix))
        raise ValueError(
            f"the tail is not a clean suffix: the prefix's ids stop matching the prompt's at row {at}, "
            "so a token merged across the boundary"
        )
    return len(prefix), len(full)


def kept_rows(span: tuple[int, int]) -> list[int]:
    """Row 0 and the tail rows, in order."""
    start, end = span
    if not 1 <= start < end:
        raise ValueError(f"a tail span is [start, end) with 1 <= start < end, got {span!r}")
    return [0, *range(start, end)]


# ------------------------------------------------------------------ norms

def _rows(t: torch.Tensor) -> torch.Tensor:
    if t.ndim != 3 or t.shape[0] != 1 or t.shape[1] < 2:
        raise ValueError(f"rows must have shape [1, L, D] with L >= 2, got {tuple(t.shape)}")
    return t


def row_norms(t: torch.Tensor) -> dict[str, float]:
    """Row 0's norm, the median norm of the rows after it, and their ratio."""
    norms = torch.linalg.vector_norm(_rows(t)[0].detach().to(dtype=torch.float64), dim=-1)
    row0, body = float(norms[0]), float(norms[1:].median())
    return {"row0_norm": row0, "body_median_norm": body, "row0_to_body_ratio": row0 / body if body > 0.0 else 1.0}


def norm_scale(layer_rows: torch.Tensor, trained_rows: torch.Tensor) -> float:
    """Factor that brings `layer_rows`' body median to `trained_rows`' body median."""
    cur, target = row_norms(layer_rows)["body_median_norm"], row_norms(trained_rows)["body_median_norm"]
    if not (cur > 0.0 and target > 0.0):
        raise ValueError("a body median norm is zero; nothing to match")
    return target / cur


def match_rows(layer_rows: torch.Tensor, trained_rows: torch.Tensor, mode: str) -> torch.Tensor:
    """`layer_rows` handed over as `mode` says (`NORM_MODES`), same shape and dtype, never in place.

    Both tensors are the whole sequence, `[1, L, D]`, for the same prompt.
    """
    if mode not in NORM_MODES:
        raise ValueError(f"norm mode must be one of {NORM_MODES}, got {mode!r}")
    if _rows(layer_rows).shape != _rows(trained_rows).shape:
        raise ValueError(
            f"layer rows {tuple(layer_rows.shape)} and trained rows {tuple(trained_rows.shape)} "
            "are not the same prompt"
        )
    out = layer_rows.clone()
    if mode == "raw":
        return out
    scale = norm_scale(layer_rows, trained_rows)
    first = 1 if mode == "body_keep_first" else 0
    out[:, first:] = (out[:, first:].to(dtype=torch.float64) * scale).to(dtype=out.dtype)
    return out


# ------------------------------------------------------------------ slicing

def slice_conditioning(conditioning: list[Any], span: tuple[int, int]) -> list[Any]:
    """Keep row 0 and the tail rows of a text-only conditioning, with its token tags rebuilt.

    Refuses a conditioning that carries pictures, references or masks, one whose length is not the
    span's end, and one with any other tensor as long as the sequence: that tensor would need slicing
    too and this does not know how.
    """
    if not isinstance(conditioning, list) or not conditioning:
        raise ValueError("conditioning must be a non-empty list")
    rows = kept_rows(span)
    out: list[Any] = []
    for entry in conditioning:
        t = _rows(entry[0])
        meta = dict(entry[1]) if len(entry) > 1 and isinstance(entry[1], dict) else {}
        n = t.shape[1]
        if n != span[1]:
            raise ValueError(f"the conditioning has {n} rows but the tail span ends at {span[1]}")
        carried = [k for k in REFERENCE_KEYS if meta.get(k) is not None]
        if carried:
            raise ValueError(f"the lens reads a text-only prompt; this conditioning carries {carried}")
        tags = meta.get(TOKEN_TAGS_KEY)
        if tags is not None:
            flat = torch.as_tensor(tags).flatten()
            if flat.numel() != n or bool((flat == 0).any()):
                raise ValueError("the lens reads a text-only prompt; the token tags mark a row that is not text")
        for key, value in meta.items():
            if key != TOKEN_TAGS_KEY and isinstance(value, torch.Tensor) and n in value.shape and n != len(rows):
                raise ValueError(f"conditioning key {key!r} is as long as the sequence and cannot be sliced here")
        meta[TOKEN_TAGS_KEY] = torch.ones(len(rows), dtype=torch.long)
        out.append([t[:, rows].clone(), meta])
    return out


def slice_after_picture(conditioning: list[Any], n_tail: int) -> list[Any]:
    """Keep row 0 and the last `n_tail` rows of a conditioning that holds a picture, tags rebuilt.

    The rows between them go: the label, the picture's own rows and the markers round them. What is
    left is row 0, which came before the picture, and text that came after it and so has read it.
    Refuses a conditioning with no picture row, kept rows that are not all text after the last
    picture row, a VAE copy of the picture or any other reference, and any other tensor as long as
    the sequence.
    """
    if not isinstance(conditioning, list) or not conditioning:
        raise ValueError("conditioning must be a non-empty list")
    if isinstance(n_tail, bool) or not isinstance(n_tail, int) or n_tail < 1:
        raise ValueError(f"n_tail must be a positive integer, got {n_tail!r}")
    out: list[Any] = []
    for entry in conditioning:
        t = _rows(entry[0])
        meta = dict(entry[1]) if len(entry) > 1 and isinstance(entry[1], dict) else {}
        n = t.shape[1]
        tags = meta.get(TOKEN_TAGS_KEY)
        if tags is None:
            raise ValueError("the conditioning has no token tags, so its picture rows cannot be told from text")
        flat = torch.as_tensor(tags).flatten()
        if flat.numel() != n:
            raise ValueError(f"the conditioning has {n} rows but {flat.numel()} token tags")
        picture = (flat == 0).nonzero().flatten()
        if picture.numel() == 0:
            raise ValueError("the conditioning holds no picture row; slice_conditioning reads a text-only prompt")
        if int(flat[0]) == 0 or n - n_tail <= int(picture.max()):
            raise ValueError(f"row 0 and the last {n_tail} rows are not all text with the picture between them")
        carried = [k for k in REFERENCE_KEYS if meta.get(k) is not None]
        if carried:
            raise ValueError(f"the picture lens drops every copy of the picture; this conditioning carries {carried}")
        rows = [0, *range(n - n_tail, n)]
        for key, value in meta.items():
            if key != TOKEN_TAGS_KEY and isinstance(value, torch.Tensor) and n in value.shape and n != len(rows):
                raise ValueError(f"conditioning key {key!r} is as long as the sequence and cannot be sliced here")
        meta[TOKEN_TAGS_KEY] = torch.ones(len(rows), dtype=torch.long)
        out.append([t[:, rows].clone(), meta])
    return out


def lens_conditioning(trained: list[Any], layer_rows: torch.Tensor, span: tuple[int, int], mode: str) -> list[Any]:
    """The conditioning the DiT draws: `layer_rows` in place of the trained rows, matched, then sliced.

    `trained` is the ordinary conditioning for the prompt (one entry) and `layer_rows` the captured
    state of one layer for the same prompt. At the trained layer every mode gives the same tensor.
    """
    if not isinstance(trained, list) or len(trained) != 1:
        raise ValueError("the lens takes a conditioning with exactly one entry")
    t = trained[0][0]
    rows = match_rows(layer_rows.to(device=t.device, dtype=t.dtype), t, mode)
    meta = trained[0][1] if len(trained[0]) > 1 else {}
    return slice_conditioning([[rows, meta]], span)


# ------------------------------------------------------------------ row edits

#: The row edits. `full`: the kept rows as they are. `no_row0`: the tail rows without row 0.
#: `row0_donor`: row 0 replaced by another prompt's row 0 (`with_row0`, before slicing). `give_t<i>`:
#: the floor's rows with tail row `i` taken from the thought. `take_t<i>`: the thought's rows with tail
#: row `i` taken from the floor. Tail rows count from 0 at the first row after the thought.
EDIT_FULL, EDIT_NO_ROW0, EDIT_ROW0_DONOR = "full", "no_row0", "row0_donor"
EDIT_GIVE, EDIT_TAKE = "give_t", "take_t"


def parse_edit(edit: str) -> tuple[str, int | None]:
    """A row edit's kind and, for a trade, the tail row it trades."""
    if edit in (EDIT_FULL, EDIT_NO_ROW0, EDIT_ROW0_DONOR):
        return edit, None
    for kind in (EDIT_GIVE, EDIT_TAKE):
        index = edit[len(kind):] if isinstance(edit, str) and edit.startswith(kind) else ""
        if index.isdecimal():
            return kind, int(index)
    raise ValueError(
        f"a row edit is {EDIT_FULL}, {EDIT_NO_ROW0}, {EDIT_ROW0_DONOR}, {EDIT_GIVE}<i> or {EDIT_TAKE}<i>, got {edit!r}")


def needs_floor(edit: str) -> bool:
    """Whether the edit trades a row with the floor, so it means nothing on the floor itself."""
    return parse_edit(edit)[0] in (EDIT_GIVE, EDIT_TAKE)


def with_row0(layer_rows: torch.Tensor, donor_rows: torch.Tensor) -> torch.Tensor:
    """`layer_rows` with its row 0 replaced by `donor_rows`' row 0, never in place.

    Both are one layer's whole sequence, for two prompts. This runs before `lens_conditioning`, so the
    norm arm treats the donor's row 0 as it would have treated the prompt's own.
    """
    own, donor = _rows(layer_rows), _rows(donor_rows)
    if own.shape[2] != donor.shape[2]:
        raise ValueError(f"the donor's rows are {donor.shape[2]} wide and the prompt's {own.shape[2]}")
    out = own.clone()
    out[:, 0] = donor[:, 0].to(device=own.device, dtype=own.dtype)
    return out


def _unwrap_clip_hf_tokenizer(clip: Any) -> Any | None:
    """Return the HuggingFace Qwen3-VL tokenizer when `clip` carries one, else `None`."""
    try:
        from . import h3_spans
    except ImportError:
        import h3_spans

    for candidate in (clip, getattr(clip, "tokenizer", None), getattr(clip, "_tok", None)):
        tok = h3_spans.unwrap_hf_tokenizer(candidate)
        if tok is not None:
            return tok
    return None


def _attach_lens_span_masks(
    cond: list[Any],
    clip: Any,
    row_token_ids: Sequence[int],
    *,
    tail_text: str = "",
    has_kept_row0: bool = False,
) -> list[Any]:
    """Attach exact row-aligned `h3_span_masks` + `_h3_token_ids` onto a lens conditioning."""
    if not isinstance(cond, list) or len(cond) != 1:
        return cond
    hf_tok = _unwrap_clip_hf_tokenizer(clip)
    if hf_tok is None:
        return cond
    rows_t = _rows(cond[0][0])
    ids_list = [int(i) for i in row_token_ids]
    if len(ids_list) != int(rows_t.shape[1]):
        return cond
    meta = dict(cond[0][1]) if len(cond[0]) > 1 and isinstance(cond[0][1], dict) else {}
    tags_raw = meta.get(TOKEN_TAGS_KEY)
    if isinstance(tags_raw, torch.Tensor) and int(tags_raw.numel()) == len(ids_list):
        tags_t = tags_raw
    else:
        tags_t = torch.ones(len(ids_list), dtype=torch.long)
        meta[TOKEN_TAGS_KEY] = tags_t

    try:
        from . import h3_spans
    except ImportError:
        import h3_spans

    def _decode(ids: Sequence[int]) -> str:
        return hf_tok.decode(list(ids), skip_special_tokens=False)

    tags_list = tags_t.detach().to("cpu", dtype=torch.long).tolist()
    if has_kept_row0 and len(ids_list) > 1:
        # Row 0 is the preserved attention sink from `thought` and rows 1..L-1 are `tail`.
        # Parse `tail` starting at offset 0 (prefix_len=1) so opening section headers like
        # `integrated_multimodal_description:` match at offset 0 and row 0 stays non-steerable.
        tail_sm = h3_spans.spans(ids_list[1:], tags_list[1:], _decode, prefix_len=1)
        z1 = torch.zeros(1, dtype=torch.bool)
        span_masks: dict[str, Any] = {}
        for k, v in tail_sm.items():
            if isinstance(v, torch.Tensor) and v.ndim == 1:
                cat_v = torch.cat([z1, v], dim=0)
                if k == "scene":
                    for attr in (
                        "_h3_look_mask",
                        "_h3_description_mask",
                        "_h3_soundscape_mask",
                        "_h3_steerable_scene_mask",
                    ):
                        sub = getattr(v, attr, None)
                        if isinstance(sub, torch.Tensor) and sub.ndim == 1:
                            setattr(cat_v, attr, torch.cat([z1, sub], dim=0))
                    sec_m = getattr(v, "_h3_section_masks", None)
                    if isinstance(sec_m, dict):
                        setattr(
                            cat_v,
                            "_h3_section_masks",
                            {
                                sn: torch.cat([z1, sv], dim=0)
                                for sn, sv in sec_m.items()
                                if isinstance(sv, torch.Tensor) and sv.ndim == 1
                            },
                        )
                    setattr(cat_v, "_h3_has_sections", bool(getattr(v, "_h3_has_sections", False)))
                    setattr(cat_v, "_h3_tail_text", str(tail_text or getattr(v, "_h3_tail_text", "")))
                    setattr(cat_v, "_h3_token_ids", tuple(ids_list))
                span_masks[k] = cat_v
            else:
                span_masks[k] = v
    else:
        span_masks = h3_spans.spans(ids_list, tags_list, _decode)
        if tail_text and "scene" in span_masks:
            setattr(span_masks["scene"], "_h3_tail_text", str(tail_text))
    meta["h3_span_masks"] = span_masks
    setattr(tags_t, "_h3_span_masks", span_masks)
    mc = dict(meta.get("model_conds") or {})
    try:
        import comfy.conds

        mc["h3_span_masks"] = comfy.conds.CONDConstant(span_masks)
        if rows_t.ndim == 3 and int(rows_t.shape[-1]) == 5120:
            pre_ctx = rows_t.detach().to(device="cpu").clone()
            mc["h3_pre_refiner_ctx"] = comfy.conds.CONDConstant({"ctx": pre_ctx})
            setattr(tags_t, "_h3_pre_refiner_ctx", pre_ctx)
    except Exception:
        pass
    meta["model_conds"] = mc
    cond[0] = [cond[0][0], meta]
    return cond


def _slice_span_masks_drop_row0(sm: dict[str, Any]) -> dict[str, Any]:
    """Slice a `h3_span_masks` dict along dim 0 to drop row 0, preserving `_h3_token_ids` & attrs."""
    out: dict[str, Any] = {}
    for k, v in sm.items():
        if isinstance(v, torch.Tensor) and v.ndim == 1 and int(v.shape[0]) >= 1:
            nv = v[1:].clone()
            if k == "scene":
                for attr in (
                    "_h3_look_mask",
                    "_h3_description_mask",
                    "_h3_soundscape_mask",
                    "_h3_steerable_scene_mask",
                ):
                    sub = getattr(v, attr, None)
                    if isinstance(sub, torch.Tensor) and sub.ndim == 1 and int(sub.shape[0]) == int(v.shape[0]):
                        setattr(nv, attr, sub[1:].clone())
                sec_map = getattr(v, "_h3_section_masks", None)
                if isinstance(sec_map, dict):
                    sliced_sec = {
                        sec_k: (
                            sec_v[1:].clone()
                            if isinstance(sec_v, torch.Tensor)
                            and sec_v.ndim == 1
                            and int(sec_v.shape[0]) == int(v.shape[0])
                            else sec_v
                        )
                        for sec_k, sec_v in sec_map.items()
                    }
                    setattr(nv, "_h3_section_masks", sliced_sec)
                has_sec = getattr(v, "_h3_has_sections", None)
                if isinstance(has_sec, bool):
                    setattr(nv, "_h3_has_sections", has_sec)
                tok_ids = getattr(v, "_h3_token_ids", None)
                if isinstance(tok_ids, (tuple, list)) and len(tok_ids) == int(v.shape[0]):
                    setattr(nv, "_h3_token_ids", tuple(int(i) for i in tok_ids[1:]))
                tail_txt = getattr(v, "_h3_tail_text", None)
                if isinstance(tail_txt, str):
                    setattr(nv, "_h3_tail_text", tail_txt)
                setattr(nv, "_h3_row0_dropped", True)
            out[k] = nv
        else:
            out[k] = v
    return out


def _clone_meta_preserving_spans(meta_in: dict[str, Any], rows_t: torch.Tensor) -> dict[str, Any]:
    """Copy conditioning metadata without mutating input tensors or losing `_h3_span_masks`."""
    meta = dict(meta_in)
    tags_raw = meta.get(TOKEN_TAGS_KEY)
    sm = meta.get("h3_span_masks")
    if isinstance(tags_raw, torch.Tensor):
        if sm is None:
            sm = getattr(tags_raw, "_h3_span_masks", None)
        tags_copy = tags_raw.clone()
        if isinstance(sm, dict):
            setattr(tags_copy, "_h3_span_masks", sm)
        meta[TOKEN_TAGS_KEY] = tags_copy
    mc = dict(meta.get("model_conds") or {}) if isinstance(meta.get("model_conds"), dict) else {}
    if mc:
        try:
            import comfy.conds

            if rows_t.ndim == 3 and int(rows_t.shape[-1]) == 5120 and "h3_pre_refiner_ctx" in mc:
                pre_ctx = rows_t.detach().to(device="cpu").clone()
                mc["h3_pre_refiner_ctx"] = comfy.conds.CONDConstant({"ctx": pre_ctx})
                if isinstance(meta.get(TOKEN_TAGS_KEY), torch.Tensor):
                    setattr(meta[TOKEN_TAGS_KEY], "_h3_pre_refiner_ctx", pre_ctx)
        except Exception:
            pass
        meta["model_conds"] = mc
    return meta


def edit_rows(own: list[Any], edit: str, floor: list[Any] | None = None) -> list[Any]:
    """A lens conditioning (`lens_conditioning`) with one row edit applied, never in place.

    `floor` is the lens conditioning of the same prompt with no thought in it, for the same tail, layer
    and norm arm; a trade needs it and refuses without it. `row0_donor` is refused here: it is applied
    before slicing, by `with_row0`.
    """
    kind, index = parse_edit(edit)
    if kind == EDIT_ROW0_DONOR:
        raise ValueError(f"{EDIT_ROW0_DONOR} is applied before slicing, by with_row0, not here")
    if not isinstance(own, list) or len(own) != 1:
        raise ValueError("a row edit takes a conditioning with exactly one entry")
    t = _rows(own[0][0])
    meta = dict(own[0][1]) if len(own[0]) > 1 and isinstance(own[0][1], dict) else {}
    if kind == EDIT_FULL:
        return [[t.clone(), _clone_meta_preserving_spans(meta, t)]]
    if kind == EDIT_NO_ROW0:
        out = _rows(t[:, 1:].clone())
        tags_new = torch.ones(out.shape[1], dtype=torch.long)
        sm = meta.get("h3_span_masks")
        if sm is None and isinstance(meta.get(TOKEN_TAGS_KEY), torch.Tensor):
            sm = getattr(meta[TOKEN_TAGS_KEY], "_h3_span_masks", None)
        mc = dict(meta.get("model_conds") or {})
        if isinstance(sm, dict):
            sliced_sm = _slice_span_masks_drop_row0(sm)
            meta["h3_span_masks"] = sliced_sm
            setattr(tags_new, "_h3_span_masks", sliced_sm)
            try:
                import comfy.conds

                mc["h3_span_masks"] = comfy.conds.CONDConstant(sliced_sm)
            except Exception:
                pass
        if out.ndim == 3 and int(out.shape[-1]) == 5120 and (
            "h3_pre_refiner_ctx" in mc or isinstance(sm, dict)
        ):
            try:
                import comfy.conds

                pre_ctx = out.detach().to(device="cpu").clone()
                mc["h3_pre_refiner_ctx"] = comfy.conds.CONDConstant({"ctx": pre_ctx})
                setattr(tags_new, "_h3_pre_refiner_ctx", pre_ctx)
            except Exception:
                pass
        if mc:
            meta["model_conds"] = mc
        meta[TOKEN_TAGS_KEY] = tags_new
        return [[out, meta]]
    if not isinstance(floor, list) or len(floor) != 1:
        raise ValueError(f"{edit} trades a row with the floor, and no floor was given")
    f = _rows(floor[0][0])
    if f.shape != t.shape:
        raise ValueError(f"the floor keeps rows {tuple(f.shape)} and the thought {tuple(t.shape)}; they are not one tail")
    row = 1 + index
    if row >= t.shape[1]:
        raise ValueError(f"{edit} names tail row {index}, and the tail has {t.shape[1] - 1} rows")
    base, other = (f, t) if kind == EDIT_GIVE else (t, f)
    out = base.clone()
    out[:, row] = other[:, row].to(device=base.device, dtype=base.dtype)
    return [[out, _clone_meta_preserving_spans(meta, out)]]


# ------------------------------------------------------------------ capture

@contextmanager
def capture_layers(
    modules: Sequence[torch.nn.Module], layers: Sequence[int]
) -> Generator[dict[int, torch.Tensor], None, None]:
    """Capture the output of each layer in `layers` while the body runs one encode.

        with capture_layers(encoder_layers(clip), (36, 44, depth)) as got:
            cond = clip.encode_from_tokens_scheduled(tokens)
        got[36]  # [1, L, D], on the CPU

    The hooks come off when the block exits, also on an error. Leaving the block refuses when a
    requested layer was not reached or ran more than once, so a second pass cannot overwrite the first
    unseen.
    """
    depth = len(modules)
    wanted = sorted({_layer(layer, depth) for layer in layers})
    if not wanted:
        raise ValueError("no layer was asked for")
    got: dict[int, torch.Tensor] = {}
    calls = {layer: 0 for layer in wanted}

    def hook_for(layer: int) -> Callable[..., None]:
        def hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
            x = output[0] if isinstance(output, (tuple, list)) else output
            calls[layer] += 1
            got[layer] = x.detach().to("cpu").clone()
        return hook

    handles = [modules[hook_index(layer, depth)].register_forward_hook(hook_for(layer)) for layer in wanted]
    try:
        yield got
    finally:
        for handle in handles:
            handle.remove()
    off = {layer: n for layer, n in calls.items() if n != 1}
    if off:
        raise RuntimeError(f"each layer must run exactly once inside the block; calls per layer: {off}")


def encoder_layers(clip: Any) -> Sequence[torch.nn.Module]:
    """The encoder's layer modules, from a loaded H3 `clip`. Their count is the encoder's depth."""
    try:
        return clip.cond_stage_model.qwen3vl_32b.transformer.model.layers
    except AttributeError as exc:
        raise ValueError(f"this clip is not H3's encoder: {exc}") from exc


# ------------------------------------------------------------------ one read

def join_thought_and_tail(thought: str, tail: str) -> tuple[str, str]:
    """The prompt the encoder reads, and the part of it that comes before the tail.

    One space joins the two whatever blank space either brought to the join, so a tail typed with or
    without a leading space is the same tail. Refuses an empty thought and an empty tail.
    """
    if not isinstance(thought, str) or not isinstance(tail, str):
        raise ValueError("the thought and the tail are text")
    head, end = thought.rstrip(), tail.strip()
    if not head:
        raise ValueError("the thought is empty, so nothing would come before the tail")
    if not end:
        raise ValueError("the tail is empty, so there would be no rows to draw")
    return f"{head} {end}", head


def _clip_ids(clip: Any, text: str) -> tuple[Any, list[int]]:
    tokens = clip.tokenize(text)
    try:
        entries = tokens[TOKENIZER_KEY][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"this clip does not tokenize as H3's encoder: {exc!r}") from exc
    return tokens, token_ids(entries)


def read(clip: Any, thought: str, tail: str, layer: int, mode: str) -> tuple[list[Any], dict[str, Any]]:
    """Encode `thought` followed by `tail` once, and read `layer` through the lens.

    Returns the conditioning the DiT draws (`lens_conditioning`: row 0 and the tail's rows of `layer`,
    handed over as `mode` says) and what the read kept: the prompt, the tail span, the layer and the
    encoder's depth. `clip` is a loaded H3 encoder.

    Refuses a tail that is not a clean suffix (`find_tail_span`), a layer outside the encoder, an
    encode whose row count is not the prompt's token count, and a clip whose last layer is not the
    state it returns: `layer` counts from that state, so without it no layer number would mean what
    this module says it means.
    """
    if mode not in NORM_MODES:
        raise ValueError(f"norm mode must be one of {NORM_MODES}, got {mode!r}")
    modules = encoder_layers(clip)
    depth = len(modules)
    layer = _layer(layer, depth)
    prompt, head = join_thought_and_tail(thought, tail)
    tokens, full_ids = _clip_ids(clip, prompt)
    span = find_tail_span(full_ids, _clip_ids(clip, head)[1])
    with capture_layers(modules, (layer, depth)) as got:
        trained = clip.encode_from_tokens_scheduled(tokens)
    if not isinstance(trained, list) or len(trained) != 1:
        raise ValueError("the lens takes a conditioning with exactly one entry")
    rows = _rows(trained[0][0])
    if rows.shape[1] != span[1]:
        raise ValueError(f"the prompt is {span[1]} tokens but the encoder returned {rows.shape[1]} rows")
    tap = got[depth].to(dtype=rows.dtype)
    off, size = float((tap - rows.detach().to("cpu")).abs().max()), float(rows.abs().max())
    if off > TAP_REL_TOLERANCE * size:
        raise ValueError(
            f"layer {depth}'s output is not the state this clip returns (largest difference {off:.4g} "
            f"against a largest value of {size:.4g}), so its layers cannot be counted from the trained one"
        )
    conditioning = lens_conditioning(trained, got[layer], span, mode)
    kept_ids = [full_ids[i] for i in kept_rows(span)]
    conditioning = _attach_lens_span_masks(
        conditioning, clip, kept_ids, tail_text=tail, has_kept_row0=True
    )
    return conditioning, {"prompt": prompt, "tail_span": span, "layer": layer, "depth": depth}


def read_layer(clip: Any, prompt: str, layer: int, mode: str) -> tuple[list[Any], dict[str, Any]]:
    """Encode an unsliced text-only `prompt` once and return all rows at `layer` matched by `mode`.

    At `layer == depth` every norm mode returns the trained state unchanged. Refuses empty prompts,
    non-text tokens, reference keys, and clips whose last layer does not match the returned state.
    """
    if mode not in NORM_MODES:
        raise ValueError(f"norm mode must be one of {NORM_MODES}, got {mode!r}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("the prompt is empty")
    modules = encoder_layers(clip)
    depth = len(modules)
    layer = _layer(layer, depth)
    text = prompt.strip()
    tokens, full_ids = _clip_ids(clip, text)
    with capture_layers(modules, (layer, depth)) as got:
        trained = clip.encode_from_tokens_scheduled(tokens)
    if not isinstance(trained, list) or len(trained) != 1:
        raise ValueError("the lens takes a conditioning with exactly one entry")
    rows = _rows(trained[0][0])
    if rows.shape[1] != len(full_ids):
        raise ValueError(f"the prompt is {len(full_ids)} tokens but the encoder returned {rows.shape[1]} rows")
    meta = dict(trained[0][1]) if len(trained[0]) > 1 and isinstance(trained[0][1], dict) else {}
    carried = [k for k in REFERENCE_KEYS if meta.get(k) is not None]
    if carried:
        raise ValueError(f"the lens reads a text-only prompt; this conditioning carries {carried}")
    tap = got[depth].to(dtype=rows.dtype)
    off, size = float((tap - rows.detach().to("cpu")).abs().max()), float(rows.abs().max())
    if off > TAP_REL_TOLERANCE * size:
        raise ValueError(
            f"layer {depth}'s output is not the state this clip returns (largest difference {off:.4g} "
            f"against a largest value of {size:.4g}), so its layers cannot be counted from the trained one"
        )
    matched = match_rows(got[layer].to(device=rows.device, dtype=rows.dtype), rows, mode)
    meta[TOKEN_TAGS_KEY] = torch.ones(matched.shape[1], dtype=torch.long)
    out = _attach_lens_span_masks([[matched, meta]], clip, full_ids, tail_text=text)
    return out, {"prompt": text, "layer": layer, "depth": depth}


# ------------------------------------------------------------------ applied primitives

def _slerp_vec(u: torch.Tensor, v: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation between two 1D vectors with linearly interpolated norm."""
    u64 = u.detach().to(dtype=torch.float64)
    v64 = v.detach().to(dtype=torch.float64)
    un, vn = u64.norm(), v64.norm()
    if float(un) <= 0.0 or float(vn) <= 0.0:
        return ((1.0 - alpha) * u64 + alpha * v64).to(device=u.device, dtype=u.dtype)
    uh, vh = u64 / un, v64 / vn
    dot = torch.clamp((uh * vh).sum(), -1.0, 1.0)
    omega = torch.acos(dot)
    if float(omega.abs()) < 1e-6:
        oh = (1.0 - alpha) * uh + alpha * vh
        oh = oh / oh.norm().clamp(min=1e-12)
    else:
        sin_o = torch.sin(omega)
        oh = (torch.sin((1.0 - alpha) * omega) * uh + torch.sin(alpha * omega) * vh) / sin_o
    target_n = (1.0 - alpha) * un + alpha * vn
    return (oh * target_n).to(device=u.device, dtype=u.dtype)


def slerp_conditioning(
    cond_a: list[Any], cond_b: list[Any], alpha: float, *, keep_row0: bool = True
) -> list[Any]:
    """Row-wise SLERP between two matching-shape lens conditionings, never in place.

    `alpha` in `[0.0, 1.0]`: `0.0` returns `cond_a`'s rows, `1.0` returns `cond_b`'s rows (with row 0
    kept from `cond_a` when `keep_row0=True`).
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a float in [0.0, 1.0], got {alpha!r}")
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha!r}")
    if not isinstance(cond_a, list) or len(cond_a) != 1 or not isinstance(cond_b, list) or len(cond_b) != 1:
        raise ValueError("slerp_conditioning takes two single-entry conditionings")
    ta = _rows(cond_a[0][0])
    tb = _rows(cond_b[0][0])
    if ta.shape != tb.shape:
        raise ValueError(f"conditioning shapes {tuple(ta.shape)} and {tuple(tb.shape)} do not match")
    out = ta.clone()
    start = 1 if keep_row0 else 0
    for idx in range(start, ta.shape[1]):
        out[0, idx] = _slerp_vec(ta[0, idx], tb[0, idx].to(device=ta.device, dtype=ta.dtype), a)
    meta_in = dict(cond_a[0][1]) if len(cond_a[0]) > 1 and isinstance(cond_a[0][1], dict) else {}
    meta = _clone_meta_preserving_spans(meta_in, out)
    return [[out, meta]]


def scale_row0(conditioning: list[Any], scale: float) -> list[Any]:
    """Scale row 0 of a single-entry conditioning by `scale >= 0.0`, never in place."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"scale must be a finite float >= 0.0, got {scale!r}")
    s = float(scale)
    if not (s >= 0.0 and torch.isfinite(torch.tensor(s))):
        raise ValueError(f"scale must be a finite float >= 0.0, got {scale!r}")
    if not isinstance(conditioning, list) or len(conditioning) != 1:
        raise ValueError("scale_row0 takes a conditioning with exactly one entry")
    t = _rows(conditioning[0][0])
    out = t.clone()
    out[:, 0] = (out[:, 0].to(dtype=torch.float64) * s).to(dtype=out.dtype)
    meta_in = dict(conditioning[0][1]) if len(conditioning[0]) > 1 and isinstance(conditioning[0][1], dict) else {}
    meta = _clone_meta_preserving_spans(meta_in, out)
    return [[out, meta]]


def drop_row0(conditioning: list[Any]) -> list[Any]:
    """Remove row 0 from a single-entry conditioning and rebuild token tags, never in place."""
    return edit_rows(conditioning, EDIT_NO_ROW0)


def hidden_preamble(
    clip: Any,
    preamble: str,
    prompt: str,
    *,
    layer: int | None = None,
    mode: str = "body_keep_first",
) -> tuple[list[Any], dict[str, Any]]:
    """Encode `preamble` followed by `prompt`, then drop the preamble rows before the DiT.

    Keeps row 0 and the real `prompt` rows at `layer` (defaulting to the trained layer). Usable for
    both image and video text prompts when `prompt` refers back to `preamble` (e.g. "in that style",
    "at it").
    """
    depth = len(encoder_layers(clip))
    target_layer = depth if layer is None else layer
    return read(clip, preamble, prompt, target_layer, mode)
