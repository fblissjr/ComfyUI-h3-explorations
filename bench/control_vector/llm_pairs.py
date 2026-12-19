"""Local LLM pair generation (`transformers` and `exllamav3`) for H3 control vectors."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import os
from pathlib import Path
import sys
import time
import tomllib
from typing import Any, Callable, Mapping, Sequence

import torch

from steering import constants as _sc
from steering import data as cv

from .helpers import PROMPT_BANK_DIR, REPO_ROOT, USER_PAIR_BANK_DIR, _display_path


def _single_clause_section_pair(sec_a: str, sec_b: str) -> tuple[str, str]:
    """Ensure `(sec_a, sec_b)` differs in at most one non-empty contiguous clause."""
    if sec_a == sec_b:
        return sec_a, sec_b
    try:
        cv.differing_span(sec_a, sec_b, frame="scene")
        return sec_a, sec_b
    except ValueError:
        pass

    words_a = sec_a.split()
    words_b = sec_b.split()
    if words_a == words_b:
        return sec_a, sec_a

    matcher = difflib.SequenceMatcher(None, words_a, words_b, autojunk=False)
    opcodes = matcher.get_opcodes()
    clusters: list[list[tuple[str, int, int, int, int]]] = []
    cur_cluster: list[tuple[str, int, int, int, int]] = []
    for idx, op in enumerate(opcodes):
        tag, i1, i2, _j1, _j2 = op
        if tag != "equal":
            cur_cluster.append(op)
        elif cur_cluster:
            has_more_ne = any(o[0] != "equal" for o in opcodes[idx + 1 :])
            if has_more_ne and (i2 - i1) < _sc.MAX_SHARED_INTERIOR_WORDS:
                cur_cluster.append(op)
            else:
                clusters.append(cur_cluster)
                cur_cluster = []
    if cur_cluster:
        clusters.append(cur_cluster)

    if not clusters:
        return sec_a, sec_a

    def _cluster_score(cl: list[tuple[str, int, int, int, int]]) -> tuple[int, int]:
        a0, a1 = cl[0][1], cl[-1][2]
        b0, b1 = cl[0][3], cl[-1][4]
        span_a = " ".join(words_a[a0:a1])
        span_b = " ".join(words_b[b0:b1])
        crosses = any(m in span_a or m in span_b for m in _sc.SECTION_AND_SHOT_MARKERS)
        if crosses:
            return (-2, 0)
        both_nonempty = 1 if (bool(span_a) and bool(span_b)) else 0
        return (both_nonempty, max(a1 - a0, b1 - b0))

    best = max(clusters, key=_cluster_score)
    a0, a1 = best[0][1], best[-1][2]
    b0, b1 = best[0][3], best[-1][4]
    if a0 == a1 or b0 == b1:
        return sec_a, sec_b
    rebuilt_a = " ".join(words_a)
    rebuilt_b = " ".join(words_a[:a0] + words_b[b0:b1] + words_a[a1:])
    try:
        cv.differing_span(rebuilt_a, rebuilt_b, frame="scene")
        return rebuilt_a, rebuilt_b
    except ValueError:
        return sec_a, sec_b


def _single_clause_section(sec_a: str, sec_b: str) -> str:
    """Ensure `sec_b` differs from `sec_a` in at most one contiguous clause."""
    _ra, rb = _single_clause_section_pair(sec_a, sec_b)
    return rb


def _repair_pair_prompts(a: str, b: str) -> tuple[str, str]:
    """Repair an LLM-generated `(a, b)` pair if a section contains multiple separate edits or a pure insertion."""
    try:
        cv.differing_span(a, b, frame="scene")
        return a, b
    except ValueError:
        pass

    blocks_a = [
        "\n".join(" ".join(ln.split()) for ln in blk.strip().splitlines() if ln.strip())
        for blk in a.strip().split("\n\n")
        if blk.strip()
    ]
    blocks_b = [
        "\n".join(" ".join(ln.split()) for ln in blk.strip().splitlines() if ln.strip())
        for blk in b.strip().split("\n\n")
        if blk.strip()
    ]
    if len(blocks_a) != len(blocks_b) or not blocks_a:
        return a, b

    repaired_a: list[str] = []
    repaired_b: list[str] = []
    for ba, bb in zip(blocks_a, blocks_b):
        if ba == bb:
            repaired_a.append(ba)
            repaired_b.append(ba)
            continue
        hdr_a = ba.split(":", 1)[0].strip() if ":" in ba else ""
        if hdr_a in (
            "integrated_multimodal_description",
            "detailed_description",
            "overall_soundscape",
            "non_diegetic_music",
        ):
            na, nb = _single_clause_section_pair(ba, bb)
            repaired_a.append(na)
            repaired_b.append(nb)
        else:
            repaired_a.append(ba)
            repaired_b.append(bb)

    cand_a = "\n\n".join(repaired_a)
    cand_b = "\n\n".join(repaired_b)
    try:
        cv.differing_span(cand_a, cand_b, frame="scene")
        return cand_a, cand_b
    except ValueError:
        return a, b


def _repair_multichange_markdown_pairs(md_text: str) -> str:
    """Normalize any LLM-generated Markdown pairs that contain secondary non-contiguous edits or truncated tail pairs."""
    any_repaired = False
    try:
        parsed = cv.parse_markdown_pairs(md_text)
    except Exception:
        body = cv._unwrap_markdown_fence(md_text)
        matches = list(cv._PAIR_HEADING_RE.finditer(body))
        if len(matches) < 7:
            return md_text
        trimmed = body[: matches[-1].start()].rstrip()
        try:
            parsed = cv.parse_markdown_pairs(trimmed)
        except Exception:
            return md_text
        any_repaired = True

    pairs = parsed.get("pairs") or []
    if not pairs:
        return md_text

    repaired_pairs: list[dict[str, Any]] = []
    valid_pairs: list[dict[str, Any]] = []
    for p in pairs:
        a_orig, b_orig = p["a"], p["b"]
        a_new, b_new = _repair_pair_prompts(a_orig, b_orig)
        if (a_new, b_new) != (a_orig, b_orig):
            any_repaired = True
        entry = {**p, "a": a_new, "b": b_new}
        repaired_pairs.append(entry)
        try:
            cv.differing_span(a_new, b_new, frame="scene")
            valid_pairs.append(entry)
        except ValueError:
            any_repaired = True

    if valid_pairs and len(valid_pairs) < len(repaired_pairs):
        repaired_pairs = [
            {**entry, "number": idx + 1} for idx, entry in enumerate(valid_pairs)
        ]

    if not any_repaired:
        return md_text

    out_lines: list[str] = []
    test_scene = (parsed.get("test_scene_prompt") or "").strip()
    if test_scene:
        out_lines.append("### Test Scene Prompt\n")
        out_lines.append(test_scene + "\n")
    out_lines.append(f"### Contrastive Pairs (1–{len(repaired_pairs)})\n")
    for p in repaired_pairs:
        out_lines.append(f"#### Pair {p['number']}\n")
        out_lines.append("##### Prompt A (Baseline)")
        out_lines.append(p["a"].strip() + "\n")
        out_lines.append("##### Prompt B (Steered)")
        out_lines.append(p["b"].strip() + "\n")
    for h in parsed.get("holds") or []:
        out_lines.append(f"#### Hold {h['number']} ({h['group']})\n")
        out_lines.append("##### Prompt A (Baseline)")
        out_lines.append(h["a"].strip() + "\n")
        out_lines.append("##### Prompt B (Steered)")
        out_lines.append(h["b"].strip() + "\n")
    return "\n".join(out_lines).strip()


def _extract_system_prompt_text() -> str:
    standalone_path = (
        REPO_ROOT / "docs" / "system_prompts" / "h3_control_vector_standalone_system_prompt.md"
    )
    if standalone_path.is_file():
        txt = standalone_path.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return ""


def build_control_vector_user_prompt(concept: str) -> str:
    """Build the zero-lore user-turn prompt for contrastive pair-pack authoring."""
    return (
        f"Requested visual, physical, vocal, or acoustic quality:\n{concept.strip()}\n\n"
        "Generate the complete Markdown prompt-pair pack (`### Test Scene Prompt` followed by "
        "`### Contrastive Pairs (1–10)` with `#### Pair 1` through `#### Pair 10`, each containing "
        "`##### Prompt A (Baseline)` and `##### Prompt B (Steered)`)."
    )


def build_control_vector_repair_prompt(
    concept: str,
    lint_warns: Sequence[str],
    draft_md: str,
) -> str:
    """Build the zero-lore 1-shot lint-repair user prompt."""
    clean_warns: list[str] = []
    for w in list(lint_warns)[:12]:
        cw = str(w)
        cw = cw.replace("a_span", "Prompt A changed clause").replace("b_span", "Prompt B changed clause")
        clean_warns.append(cw)
    return (
        f"{concept.strip()}\n\n"
        "Revise the draft Markdown pair pack below so every validation issue is resolved:\n"
        "- All 10 pairs must use 10 unrelated scenes, each opening with a full shared setting-and-subject clause before a single self-contained in-place replacement clause matched in scope across Prompt A and Prompt B\n"
        "- Use 10 distinct concrete real-world baseline descriptions across Prompt A rather than repeating generic wording\n"
        "- Make all 10 Prompt B replacement clauses distinct across scenes (anchoring 2–3 core target terms while varying verbs and scene-specific details; never copy-paste identical wording across pairs)\n"
        "- Omit onset or rate adverbs (`slowly`, `gradually`, `steadily`, `progressively`, `rapidly`, `increasingly`, `begins to`, `starts to`), avoid repeating target nouns inside Prompt A's replaced clause, include `[Language]` inside every `<d>[Language] ...</d>` tag, and omit `### Hold Pairs` unless explicitly requested\n\n"
        "Issues to fix:\n"
        + "\n".join(f"- {w}" for w in clean_warns)
        + "\n\nDraft Markdown to revise:\n"
        + draft_md
    )


SUPPORTED_LLM_PROVIDERS: tuple[str, ...] = ("transformers", "exllamav3", "heylook")
DEFAULT_LLM_MAX_TOKENS: int = 8192


def _resolve_exl3_library_root(explicit_root: str | None = None) -> Path | None:
    """Locate the `exllamav3` Python package root from `explicit_root`, `EXLLAMAV3_ROOT`, or sibling directories."""
    for raw in (explicit_root, os.environ.get("EXLLAMAV3_ROOT", "")):
        s = str(raw or "").strip()
        if s and (Path(s).expanduser() / "exllamav3").is_dir():
            return Path(s).expanduser().resolve()
    for parent in [REPO_ROOT.parent, *REPO_ROOT.parents]:
        if (parent / "exllamav3").is_dir():
            return parent
    base = REPO_ROOT.parents[2] if len(REPO_ROOT.parents) >= 3 else REPO_ROOT.parent
    for cand in base.glob("*/*"):
        if cand.name == "exllamav3" and (cand / "exllamav3").is_dir():
            return cand.resolve()
    return None


def _generate_pairs_with_llm(
    *,
    provider: str,
    model_spec: str,
    concept_prompt: str,
    system_prompt: str | None = None,
    load_in_4bit: bool = True,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float = 0.8,
    top_k: int = 20,
    rep_p: float = 1.05,
    seed: int = 42,
    exl3_root: str | None = None,
    heylook_url: str = "",
    preset: str = "",
    thinking: str = "model default",
    reasoning_effort: str = "",
    thinking_budget: int | None = None,
    sampler_overrides: Mapping[str, Any] | None = None,
    fallback_models: tuple[str, ...] = (),
    extra_messages: list[dict[str, Any]] | None = None,
    llm_cache: dict[tuple[str, str, bool], Any] | None = None,
    cancel_token: Any = None,
    interrupt_check: Callable[[], None] | None = None,
    on_request_id: Callable[[str], None] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Generate H3 control-vector Markdown pairs using a user-selected `provider` (`transformers`,
    `exllamav3`, or `heylook`) and any user-specified `model_spec`.
    """
    prov = str(provider or "").strip().lower()
    if prov in ("exl3", "exllama", "exllamav3"):
        prov = "exllamav3"
    elif prov in ("hf", "huggingface", "transformers"):
        prov = "transformers"
    elif prov in ("heylook", "heylookitsanllm"):
        prov = "heylook"
    else:
        raise ValueError(
            f"unsupported LLM provider {provider!r}; expected one of {SUPPORTED_LLM_PROVIDERS}"
        )

    mspec = str(model_spec or "").strip()
    if not mspec and prov != "heylook":
        mspec = (
            os.environ.get("H3_LLM_MODEL", "").strip()
            or os.environ.get("H3_EXL3_MODEL_DIR", "").strip()
        )
    if not mspec and prov != "heylook":
        raise ValueError(
            "LLM model path or HuggingFace model ID is required (pass --llm-model, set H3_LLM_MODEL, or enter it in the Studio UI)"
        )

    concept = str(concept_prompt or "").strip()
    if not concept:
        raise ValueError("concept description is required to generate pairs")

    explicit_sys = (system_prompt or "").strip()
    sys_txt = explicit_sys or _extract_system_prompt_text()
    if not sys_txt:
        sys_txt = (
            "You write structured three-section audiovisual prompts (`integrated_multimodal_description:`, "
            "`overall_soundscape:`, `non_diegetic_music:`). Author 10 contrasting `Prompt A (Baseline)` and "
            "`Prompt B (Steered)` pairs in Markdown using `#### Pair N`, `##### Prompt A (Baseline)`, and "
            "`##### Prompt B (Steered)` headings where only one single contiguous clause changes per pair."
        )

    user_msg = build_control_vector_user_prompt(concept)

    t0 = time.perf_counter()
    provenance: dict[str, Any] | None = None
    cache_store = llm_cache if llm_cache is not None else {}
    cache_key = (prov, mspec, bool(load_in_4bit))
    if prov != "heylook" and cache_key not in cache_store:
        from .helpers import _free_idle_comfy_vram

        _free_idle_comfy_vram()

    if prov == "heylook":
        import httpx
        import heylook_client as hlc

        if cancel_token is not None:
            cancel_token.check()
        if interrupt_check is not None:
            interrupt_check()
        # Ignore local filesystem paths inherited from H3_EXL3_MODEL_DIR / transformers defaults.
        if mspec and (mspec.startswith(("/", "~", ".")) or Path(mspec).expanduser().exists()):
            mspec = ""
        requested_model_raw = mspec
        base = hlc.resolve_heylook_base_url(heylook_url)

        def _capture_req_id(request: httpx.Request) -> None:
            if on_request_id is None:
                return
            if request.method.upper() != "POST":
                return
            rid = request.headers.get("X-Request-ID") or request.headers.get("x-request-id")
            if rid and request.url.path.endswith("/v1/messages"):
                on_request_id(str(rid))

        hooks = {"request": [_capture_req_id]} if on_request_id is not None else None
        eff_thinking = str(thinking or "model default").strip() or "model default"
        if eff_thinking not in hlc.THINKING_MODES:
            eff_thinking = "model default"
        eff_effort = "" if eff_thinking == "off" else str(reasoning_effort or "").strip()
        eff_budget = int(thinking_budget) if (thinking_budget is not None and eff_thinking != "off") else None
        eff_preset_req = str(preset or "").strip()
        eff_fallbacks = tuple(dict.fromkeys([hlc.DEFAULT_HEYLOOK_MODEL, *fallback_models]))
        stream_res = None
        with hlc.make_heylook_client(
            base,
            allow_key=hlc._resolve_allow_key(base),
            event_hooks=hooks,
        ) as client:
            attached_client = cancel_token.attach_client(client) if cancel_token is not None else False
            try:
                model_row = hlc.discover_heylook_model(
                    client,
                    base,
                    mspec,
                    need=frozenset({"chat"}),
                    fallback_models=eff_fallbacks,
                )
                preset_fields: dict[str, Any] | None = None
                eff_preset_name = eff_preset_req
                sys_source = "custom" if explicit_sys else "local"
                eff_sys_prompt = sys_txt
                resolved_stack = None
                if not explicit_sys:
                    resolved_stack = hlc.resolve_heylook_preset_stack_for_request(
                        client,
                        base,
                        model_row,
                        preset=eff_preset_req,
                        canonical_slug="" if eff_preset_req else "h3-control-vector",
                        local_system_prompt=sys_txt,
                        refuse_first_user_media=False,
                    )
                if resolved_stack is not None:
                    preset_fields, resolved_name, resolved_sys, sys_source, _ext = resolved_stack
                    if resolved_name:
                        eff_preset_name = resolved_name
                    eff_sys_prompt = resolved_sys or sys_txt
                elif eff_preset_req:
                    preset_fields = hlc.expand_heylook_preset(client, base, eff_preset_req, model_row)
                    if preset_fields and not explicit_sys:
                        preset_sys = str(preset_fields.get("system") or "").strip()
                        if preset_sys:
                            eff_sys_prompt, sys_source, _ = hlc.compose_preset_system_prompt(
                                sys_txt,
                                preset_sys,
                                preset_name=eff_preset_name,
                                prompt_mode=str(preset_fields.get("_prompt_mode") or ""),
                            )
                            preset_fields = {k: v for k, v in preset_fields.items() if k != "system"}
                elif not explicit_sys:
                    preset_fields, eff_preset_name = hlc.try_inherit_heylook_preset(
                        client,
                        base,
                        "h3-control-vector",
                        model_row,
                    )
                    if preset_fields:
                        preset_sys = str(preset_fields.get("system") or "").strip()
                        if preset_sys:
                            eff_sys_prompt, sys_source, _ = hlc.compose_preset_system_prompt(
                                sys_txt,
                                preset_sys,
                                preset_name=eff_preset_name,
                                prompt_mode=str(preset_fields.get("_prompt_mode") or ""),
                            )
                            preset_fields = {k: v for k, v in preset_fields.items() if k != "system"}
                if cancel_token is not None:
                    cancel_token.check()
                if interrupt_check is not None:
                    interrupt_check()
                mspec = str(model_row["id"])
                overrides: dict[str, Any] = {}
                if isinstance(sampler_overrides, Mapping):
                    for sk, sv in sampler_overrides.items():
                        if sv is not None:
                            overrides[sk] = sv
                if max_new_tokens is not None:
                    overrides["max_tokens"] = int(max_new_tokens)
                if temperature is not None:
                    overrides["temperature"] = float(temperature)
                eff_sampler_mode = "custom" if overrides else "heylook / preset default"
                body = hlc.build_heylook_request_body(
                    model_row=model_row,
                    system_prompt=eff_sys_prompt,
                    user_prompt=user_msg,
                    prepared_images=[],
                    thinking=eff_thinking,
                    request_seed=int(seed) if seed is not None else None,
                    preset_fields=preset_fields,
                    sampler_mode=eff_sampler_mode,
                    sampler_overrides=overrides or None,
                    reasoning_effort_override=eff_effort,
                    default_reasoning_effort=eff_effort,
                    thinking_budget=eff_budget,
                    extra_messages=extra_messages,
                )
                stream_res = hlc.with_heylook_backoff(
                    lambda: hlc.stream_heylook_message(
                        base,
                        body,
                        client=client,
                        interrupt_check=interrupt_check,
                        cancel_token=cancel_token,
                        on_event=on_event,
                    ),
                    interrupt_check=interrupt_check,
                    cancel_token=cancel_token,
                )
                mspec = str(stream_res.model or mspec)
                sys_for_prov, _ = hlc._extract_system_text(body.get("system"))
                provenance = hlc.build_heylook_provenance(
                    requested_model=requested_model_raw,
                    res=stream_res,
                    model_row=model_row,
                    preset=eff_preset_name,
                    system_source=sys_source,
                    system_prompt=str(sys_for_prov or eff_sys_prompt or ""),
                    request_body=body,
                    thinking=eff_thinking,
                    reasoning_effort=eff_effort,
                    repair_used=False,
                )
            except BaseException:
                if cancel_token is not None and cancel_token.is_cancelled:
                    cancel_token.check()
                raise
            finally:
                if cancel_token is not None and attached_client:
                    cancel_token.detach_client(client)
        markdown_out = stream_res.text.strip()
    elif prov == "exllamav3":
        ex_root = _resolve_exl3_library_root(exl3_root)
        if ex_root is not None and str(ex_root) not in sys.path:
            sys.path.insert(0, str(ex_root))
        try:
            from exllamav3 import Cache, CacheLayer_quant, ComboSampler, Config, Model, Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "ExLlamaV3 ('exllamav3') is not importable; set EXLLAMAV3_ROOT to your exllamav3 checkout or select the 'transformers' provider."
            ) from exc

        model_dir = Path(mspec).expanduser()
        if not model_dir.is_dir():
            raise ValueError(f"ExLlamaV3 model directory not found: {mspec!r}")

        if cache_key in cache_store:
            model, cache, tokenizer = cache_store[cache_key]
        else:
            config = Config.from_directory(str(model_dir))
            tokenizer = Tokenizer.from_config(config)
            model = Model.from_config(config)
            cache = Cache(
                model,
                max_num_tokens=12288,
                layer_type=CacheLayer_quant,
                k_bits=4,
                v_bits=4,
            )
            model.load(progressbar=False)
            cache_store[cache_key] = (model, cache, tokenizer)

        if hasattr(cache, "reset"):
            cache.reset()

        chatml = (
            f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        context_ids = tokenizer.encode(
            chatml,
            add_bos=False,
            add_eos=False,
            encode_special_tokens=True,
        )
        sampler = ComboSampler(
            rep_p=float(rep_p),
            temperature=float(temperature),
            min_p=0.0,
            top_k=int(top_k),
            top_p=float(top_p),
        )
        stop_ids: set[int] = set()
        if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
            stop_ids.add(int(tokenizer.eos_token_id))
        for tok_s in ("<|im_end|>", "<|endoftext|>"):
            try:
                enc_s = tokenizer.encode(tok_s, add_bos=False, add_eos=False, encode_special_tokens=True)
                if enc_s.numel() == 1:
                    stop_ids.add(int(enc_s.item()))
            except Exception:
                pass

        if context_ids.shape[-1] > 1:
            prefill_tokens = context_ids[:, :-1]
            chunk_size = 1024
            for start_pos in range(0, int(prefill_tokens.shape[1]), chunk_size):
                end_pos = min(start_pos + chunk_size, int(prefill_tokens.shape[1]))
                prefill_params: dict[str, Any] = {
                    "attn_mode": "flash_attn",
                    "cache": cache,
                    "past_len": start_pos,
                    "batch_shape": (1, cache.max_num_tokens),
                }
                model.prefill(input_ids=prefill_tokens[:, start_pos:end_pos], params=prefill_params)

        gen_ids: list[int] = []
        max_steps = min(int(max_new_tokens), int(cache.max_num_tokens) - int(context_ids.shape[-1]) - 1)
        for step_idx in range(max(0, max_steps)):
            step_params: dict[str, Any] = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "past_len": context_ids.shape[-1] - 1,
                "batch_shape": (1, cache.max_num_tokens),
            }
            logits = model.forward(input_ids=context_ids[:, -1:], params=step_params)
            rand_u32 = int.from_bytes(
                hashlib.blake2b(f"{seed}:{step_idx}".encode("utf-8"), digest_size=4).digest(),
                "little",
            )
            sample = sampler.forward(
                logits,
                sequence_ids=context_ids,
                rand_u32=rand_u32,
                tokenizer=tokenizer,
            )
            tid = int(sample.item())
            if tid in stop_ids:
                break
            gen_ids.append(tid)
            context_ids = torch.cat((context_ids, sample.cpu()), dim=-1)

        out_tensor = torch.tensor([gen_ids], dtype=torch.long) if gen_ids else torch.zeros((1, 0), dtype=torch.long)
        markdown_out = tokenizer.decode(out_tensor, decode_special_tokens=False)[0].strip() if gen_ids else ""
    else:
        try:
            import transformers
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFace 'transformers' is not importable in this Python environment."
            ) from exc

        resolved_target = str(Path(mspec).expanduser()) if Path(mspec).expanduser().exists() else mspec
        if cache_key in cache_store:
            hf_model, hf_tokenizer = cache_store[cache_key]
        else:
            hf_tokenizer = AutoTokenizer.from_pretrained(resolved_target, trust_remote_code=True)
            load_kwargs: dict[str, Any] = {
                "device_map": "auto",
                "trust_remote_code": True,
                "torch_dtype": torch.bfloat16,
            }
            if load_in_4bit and torch.cuda.is_available():
                try:
                    from transformers import BitsAndBytesConfig

                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_quant_type="nf4",
                    )
                except Exception:
                    pass
            cfg = AutoConfig.from_pretrained(resolved_target, trust_remote_code=True)
            arch_names = " ".join(getattr(cfg, "architectures", None) or ())
            model_cls = AutoModelForCausalLM
            if "Qwen3VL" in arch_names and hasattr(transformers, "Qwen3VLForConditionalGeneration"):
                model_cls = getattr(transformers, "Qwen3VLForConditionalGeneration")
            elif "Qwen2_5_VL" in arch_names and hasattr(transformers, "Qwen2_5_VLForConditionalGeneration"):
                model_cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration")
            hf_model = model_cls.from_pretrained(resolved_target, **load_kwargs)
            hf_model.eval()
            cache_store[cache_key] = (hf_model, hf_tokenizer)

        messages = [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": user_msg},
        ]
        if hasattr(hf_tokenizer, "apply_chat_template"):
            try:
                prompt_str = hf_tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_str = hf_tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
        else:
            prompt_str = (
                f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
                f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
        inputs = hf_tokenizer(prompt_str, return_tensors="pt")
        target_dev = next(hf_model.parameters()).device
        inputs = {k: v.to(target_dev) for k, v in inputs.items()}
        with torch.inference_mode():
            eff_max = int(max_new_tokens if max_new_tokens is not None else DEFAULT_LLM_MAX_TOKENS)
            eff_temp = float(temperature if temperature is not None else 0.7)
            out_ids = hf_model.generate(
                **inputs,
                max_new_tokens=eff_max,
                do_sample=eff_temp > 0.0,
                temperature=max(eff_temp, 1e-4),
                top_p=float(top_p),
                top_k=int(top_k),
                repetition_penalty=float(rep_p),
            )
        new_tokens = out_ids[0, inputs["input_ids"].shape[-1] :]
        markdown_out = hf_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    markdown_out = cv._unwrap_markdown_fence(markdown_out)
    if markdown_out.startswith("```"):
        first_nl = markdown_out.find("\n")
        if first_nl >= 0:
            markdown_out = markdown_out[first_nl + 1 :].strip()
        if markdown_out.endswith("```"):
            markdown_out = markdown_out[:-3].strip()
    markdown_out = _repair_multichange_markdown_pairs(markdown_out)

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "provider": prov,
        "model": mspec,
        "markdown": markdown_out,
        "elapsed_s": elapsed_s,
        "provenance": provenance,
        "_stream_result": stream_res if prov == "heylook" else None,
        "_initial_user_msg": user_msg if prov == "heylook" else None,
    }



def _resolve_concept_prompt_for_generation(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    """Build `(concept_prompt, concept_meta)` from positional/flag `--concept` and optional `--from-concept`."""
    concept = str(getattr(args, "concept_flag", "") or getattr(args, "concept", "") or "").strip()
    from_concept = str(getattr(args, "from_concept", "") or "").strip()
    meta: dict[str, Any] = {}
    if from_concept and from_concept.lower() != "none":
        import auto_edit_prompt as aep

        brief = aep.load_concept_brief(from_concept, exemplar_count=4)
        notes_clean = aep.clean_concept_notes(brief.notes)
        display_title = (
            brief.title.replace("_", " ").strip()
            if ("_" in brief.title and " " not in brief.title)
            else brief.title
        )
        block_lines = [
            f"Concept Title: {display_title}",
            f"Core Intent: {brief.summary}",
        ]
        if brief.a_side and brief.b_side:
            block_lines.append(f"Axis: {brief.a_side} -> {brief.b_side}")
        if notes_clean:
            block_lines.append(f"Creative Notes: {notes_clean}")
        if brief.avoid:
            block_lines.append(f"Avoid: {brief.avoid}")
        if brief.exemplars:
            block_lines.append("Reference Concept Shifts (author 10 fresh, distinct non-overlapping pairs matching these style cues):")
            for sec_s, ea, eb in brief.exemplars[:3]:
                block_lines.append(f"  - [{sec_s}] {ea} -> {eb}")
        brief_txt = "\n".join(block_lines)
        concept = f"{concept}\n\n{brief_txt}".strip() if concept else brief_txt
        meta = {
            "stem": brief.stem,
            "a_side": brief.a_side or "varied everyday neutral scene baselines",
            "b_side": brief.b_side or brief.summary,
            "quality": f"{brief.b_side or brief.summary} vs. {brief.a_side or 'varied neutral scene baselines'}",
        }
    if not concept:
        raise ValueError("concept description is required (pass positional concept, --concept, or --from-concept)")
    return concept, meta


def _lint_markdown_pairs_text(md_text: str, *, frame: str = "scene") -> list[str]:
    """Parse Markdown pair text and return `cv.lint_pair_set` warnings or structural errors."""
    try:
        parsed = cv.parse_markdown_pairs(md_text)
    except Exception as exc:
        return [f"parse_error: {exc}"]
    pairs = parsed.get("pairs") or []
    if not pairs:
        return ["no pairs parsed"]
    try:
        return list(cv.lint_pair_set(pairs, frame=frame))
    except Exception as exc:
        return [f"span_error: {exc}"]


def _generate_pairs_from_args(
    args: argparse.Namespace,
    *,
    llm_cache: Any = None,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    thinking_budget: int | None = None,
    preset: str = "",
    sampler_overrides: Mapping[str, Any] | None = None,
    fallback_models: tuple[str, ...] = (),
    cancel_token: Any = None,
    interrupt_check: Callable[[], None] | None = None,
    on_request_id: Callable[[str], None] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """The LLM call `generate-pairs` makes, from a parsed namespace. `cmd_generate_pairs` prints or
    writes its Markdown; the studio's route hands it to the page's editor. `llm_cache` lets the
    studio keep a loaded model between calls."""
    concept, c_meta = _resolve_concept_prompt_for_generation(args)
    eff_thinking = str(
        thinking if thinking is not None else (getattr(args, "thinking", None) or "model default")
    )
    eff_effort = str(
        reasoning_effort if reasoning_effort is not None else (getattr(args, "reasoning_effort", None) or "")
    )
    eff_budget = thinking_budget if thinking_budget is not None else getattr(args, "thinking_budget", None)
    eff_preset = str(preset or getattr(args, "preset", "") or "").strip()
    raw_max_new = getattr(args, "max_new_tokens", None)
    raw_temp = getattr(args, "temperature", None)
    extra = {"llm_cache": llm_cache} if llm_cache is not None else {}
    res = _generate_pairs_with_llm(
        provider=args.llm_provider,
        model_spec=args.llm_model,
        concept_prompt=concept,
        load_in_4bit=not bool(getattr(args, "no_4bit", False)),
        max_new_tokens=int(raw_max_new) if raw_max_new is not None else None,
        temperature=float(raw_temp) if raw_temp is not None else None,
        exl3_root=getattr(args, "exl3_root", None) or None,
        heylook_url=str(getattr(args, "heylook_url", "") or ""),
        preset=eff_preset,
        thinking=eff_thinking,
        reasoning_effort=eff_effort,
        thinking_budget=eff_budget,
        sampler_overrides=sampler_overrides,
        fallback_models=fallback_models,
        cancel_token=cancel_token,
        interrupt_check=interrupt_check,
        on_request_id=on_request_id,
        on_event=on_event,
        **extra,
    )
    lint_warns = _lint_markdown_pairs_text(res["markdown"])
    if lint_warns and bool(getattr(args, "repair", False)):
        if cancel_token is not None:
            cancel_token.check()
        if interrupt_check is not None:
            interrupt_check()
        repair_prompt = build_control_vector_repair_prompt(concept, lint_warns, res["markdown"])
        extra_rep_msgs = None
        rep_concept_prompt = repair_prompt
        if str(args.llm_provider or "").strip().lower() in ("heylook", "heylookitsanllm") and res.get("_stream_result") is not None:
            import heylook_client as hlc
            init_user = str(res.get("_initial_user_msg") or concept)
            rep_concept_prompt, extra_rep_msgs = hlc.build_heylook_repair_turn(
                init_user, res["_stream_result"], repair_prompt
            )
        rep_temp: float | None = None
        if raw_temp is not None:
            rep_temp = max(0.2, min(float(raw_temp), 0.5))
        rep_res = _generate_pairs_with_llm(
            provider=args.llm_provider,
            model_spec=args.llm_model,
            concept_prompt=rep_concept_prompt,
            load_in_4bit=not bool(getattr(args, "no_4bit", False)),
            max_new_tokens=int(raw_max_new) if raw_max_new is not None else None,
            temperature=rep_temp,
            exl3_root=getattr(args, "exl3_root", None) or None,
            heylook_url=str(getattr(args, "heylook_url", "") or ""),
            preset=eff_preset,
            thinking=eff_thinking,
            reasoning_effort=eff_effort,
            thinking_budget=eff_budget,
            sampler_overrides=sampler_overrides,
            fallback_models=fallback_models,
            extra_messages=extra_rep_msgs,
            cancel_token=cancel_token,
            interrupt_check=interrupt_check,
            on_request_id=on_request_id,
            on_event=on_event,
            **extra,
        )
        rep_warns = _lint_markdown_pairs_text(rep_res["markdown"])
        if len(rep_warns) <= len(lint_warns):
            merged_prov = rep_res.get("provenance")
            prev_prov = res.get("provenance")
            if isinstance(merged_prov, dict):
                merged_prov = dict(merged_prov)
                merged_prov["repair_used"] = True
                if isinstance(prev_prov, dict):
                    merged_prov["input_tokens"] = int(prev_prov.get("input_tokens") or 0) + int(
                        merged_prov.get("input_tokens") or 0
                    )
                    merged_prov["output_tokens"] = int(prev_prov.get("output_tokens") or 0) + int(
                        merged_prov.get("output_tokens") or 0
                    )
            res = {
                **rep_res,
                "elapsed_s": round(float(res["elapsed_s"]) + float(rep_res["elapsed_s"]), 2),
                "repaired": True,
                "provenance": merged_prov,
            }
            lint_warns = rep_warns
    res["lint_warnings"] = lint_warns
    if c_meta:
        res["concept_meta"] = c_meta
    return res


def _derive_concept_sides(
    concept: str,
    *,
    a_side: str | None = None,
    b_side: str | None = None,
    quality: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Derive clean concept-level `a_side` / `b_side` / `quality` so `[vector]` headers never
    scrape Pair 1's punctuation diff (e.g. `a_side = 'shot.'`)."""
    raw = str(concept or "").strip()
    derived_a = str(a_side or "").strip() or None
    derived_b = str(b_side or "").strip() or None
    derived_q = str(quality or "").strip() or None
    if raw and (derived_a is None or derived_b is None):
        if "->" in raw:
            lhs, rhs = raw.split("->", 1)
            if derived_a is None and lhs.strip():
                derived_a = lhs.strip()
            if derived_b is None and rhs.strip():
                derived_b = rhs.strip()
        else:
            if derived_a is None:
                derived_a = "neutral scene baseline"
            if derived_b is None:
                derived_b = raw
    if derived_q is None and derived_a and derived_b:
        derived_q = f"{derived_b} vs. {derived_a}"
    return derived_a, derived_b, derived_q


def inject_toml_provenance(toml_path: Path, provenance: Mapping[str, Any]) -> None:
    """Insert or replace a canonical `[provenance]` table inside a generated `.toml` pair file."""
    import heylook_client as hlc

    raw = toml_path.read_text(encoding="utf-8")
    prov_block = hlc.format_heylook_provenance_toml(provenance).strip()
    # Replace any existing [provenance] section cleanly if re-writing
    import re as _re

    cleaned = _re.sub(
        r"(?ms)^\[provenance\]\n.*?(?=^\[|\Z)",
        "",
        raw,
    ).strip()
    marker_idx = cleaned.find("\n[[pair]]")
    if marker_idx < 0:
        marker_idx = cleaned.find("[[pair]]")
    if marker_idx >= 0:
        head = cleaned[:marker_idx].rstrip()
        tail = cleaned[marker_idx:].lstrip("\n")
        updated = f"{head}\n\n{prov_block}\n\n{tail}\n"
    else:
        updated = f"{cleaned}\n\n{prov_block}\n"
    parsed_doc = tomllib.loads(updated)
    if not isinstance(parsed_doc.get("provenance"), dict):
        raise ValueError(f"failed to serialize valid [provenance] table in {toml_path}")
    toml_path.write_text(updated, encoding="utf-8")


def cmd_generate_pairs(args: argparse.Namespace) -> int:
    res = _generate_pairs_from_args(args)
    md_text = res["markdown"]
    if getattr(args, "out_md", ""):
        out_p = Path(args.out_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md_text + "\n", encoding="utf-8")
        print(f"wrote {out_p} ({res['elapsed_s']}s via {res['provider']})")
    else:
        print(md_text)
    c_meta = res.get("concept_meta") or {}
    concept = str(getattr(args, "concept_flag", "") or getattr(args, "concept", "") or "").strip()
    a_side_val, b_side_val, quality_val = _derive_concept_sides(
        concept,
        a_side=getattr(args, "a_side", None) or c_meta.get("a_side"),
        b_side=getattr(args, "b_side", None) or c_meta.get("b_side"),
        quality=getattr(args, "quality", None) or c_meta.get("quality"),
    )
    eff_name = str(getattr(args, "name", "") or c_meta.get("stem") or "").strip()
    saved: Path | None = None
    out_toml = str(getattr(args, "out_toml", "") or "").strip()
    if out_toml:
        tp = Path(out_toml)
        tp.parent.mkdir(parents=True, exist_ok=True)
        saved = cv.write_markdown_to_toml(
            md_text,
            tp.parent,
            name=tp.stem,
            a_side=a_side_val,
            b_side=b_side_val,
            quality=quality_val,
            overwrite=bool(getattr(args, "overwrite", False)),
            bank_dir=PROMPT_BANK_DIR,
        )
        print(f"wrote {_display_path(saved)}")
    elif getattr(args, "save_toml", False) and eff_name:
        saved = cv.write_markdown_to_toml(
            md_text,
            USER_PAIR_BANK_DIR,
            name=eff_name,
            a_side=a_side_val,
            b_side=b_side_val,
            quality=quality_val,
            overwrite=bool(getattr(args, "overwrite", False)),
            bank_dir=PROMPT_BANK_DIR,
        )
        print(f"wrote {_display_path(saved)}")
    if saved is not None:
        prov_meta = res.get("provenance")
        supports_prov_key = "provenance" in getattr(cv, "ALLOWED_TOP_KEYS", ())
        if isinstance(prov_meta, Mapping) and supports_prov_key:
            inject_toml_provenance(saved, prov_meta)
        ps_check = cv.load_pairs(saved, bank_dir=PROMPT_BANK_DIR)
        lint_warns = cv.lint_pair_set(ps_check)
        if isinstance(prov_meta, Mapping) and not supports_prov_key:
            inject_toml_provenance(saved, prov_meta)
        if lint_warns:
            print(f"WARNING: {len(lint_warns)} pair-quality lint warning(s) on {_display_path(saved)}:", file=sys.stderr)
            for w in lint_warns:
                print(f"  - {w}", file=sys.stderr)
        else:
            print(f"lint OK: 0 pair-quality warnings ({len(ps_check.pairs)} pairs, {len(ps_check.holds)} holds)")
    else:
        draft_warns = res.get("lint_warnings") or []
        if draft_warns:
            print(f"WARNING: {len(draft_warns)} pair-quality lint warning(s) on generated draft:", file=sys.stderr)
            for w in draft_warns:
                print(f"  - {w}", file=sys.stderr)
    return 0

