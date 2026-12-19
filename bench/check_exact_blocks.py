#!/usr/bin/env python3
"""`MiniMaxH3ExactBlocks` rests on a name, so assert the thing the name stands for.

The node keeps its forward out of Sol-Attn's hands by setting
`_uses_optimized_attention` on it. Both of Sol's composition sites skip a
forward carrying that flag -- and that is a **branch on a private attribute of
somebody else's module**, which is the failure class CLAUDE.md names: an
assumption that has only ever met one implementation. If a vendored update
renames the flag or drops the guard, this node silently starts being composed,
its blocks quietly go back to sage, and nothing anywhere says so. The render
still succeeds. The number still prints.

So two things are checked, and neither of them needs a GPU, a model or a server:

1. **The contract still exists in the Sol node's source.** Both compose
   sites -- `_apply_sol`'s patch-time loop and `_install_compose_hooks`'s
   run-time pre_hook -- must still read `_uses_optimized_attention`. Parsed from the
   AST rather than grepped, so a mention inside a comment or docstring does not
   satisfy it.

2. **The forward does what the module docstring says**, executably: it strips
   the attention override from what it passes down, and it does NOT mutate the
   caller's dict. The second half is the one worth having. `transformer_options`
   is the live dict the sampler threads through every block, so stripping in
   place would disable sage and Sol for the REST of the model -- a two-block
   request silently becoming a whole-model change, in the direction that looks
   like an improvement.

**What this does NOT establish:** that a real render routes a named block away
from both kernels. That needs the model, and the observable is the node's own
log line beside Sol's `keeping blocks [...] dense` -- see `docs/attention/SOLATTN.md`.
This check covers the part that rots silently, not the part a render shows.

    python bench/check_exact_blocks.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
#: The LIVE Sol node. Was `vendor/sol_attn_minimax.py` until 2026-08-31,
#: which stopped being the running node on 2026-08-30 -- so this graded a
#: compose contract in a file ComfyUI does not load.
SOL_SRC = REPO / "sol_attn_h3.py"
FLAG = "_uses_optimized_attention"

# The two functions in the Sol node that must keep skipping our forward.
# Named rather than "any function", so a guard moving out of one of them is a
# failure rather than being covered by the other. `_apply_sol` replaced
# `_apply_patch` with the node redesign (2026-09-27).
COMPOSE_SITES = ("_apply_sol", "_install_compose_hooks")


def _functions(tree):
    """Every function in the module, including nested ones, by name."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(node.name, []).append(node)
    return out


def check_contract(problems):
    if not SOL_SRC.exists():
        problems.append(f"{SOL_SRC.relative_to(REPO)} is missing; the node's "
                        f"whole ordering argument is about that file")
        return
    tree = ast.parse(SOL_SRC.read_text())
    funcs = _functions(tree)
    before = len(problems)
    for site in COMPOSE_SITES:
        if site not in funcs:
            problems.append(
                f"{SOL_SRC.name} has no {site}(); the compose site "
                f"MiniMaxH3ExactBlocks documents was renamed or removed, so its "
                f"ordering claim needs re-deriving against the new shape")
            continue
        # The observable is a string constant equal to the flag used as a
        # VALUE -- `getattr(fwd, "_uses_optimized_attention", False)`.
        # Comments are not in the AST at all, so only docstrings could
        # masquerade.
        #
        # **Corrected 2026-08-29.** This skipped `ast.Expr` nodes whose value
        # is a Constant, with a comment claiming that excluded docstrings. It
        # did not: `ast.walk` is breadth-first over a queue, so the Expr's
        # Constant child is already enqueued by the time the Expr is
        # `continue`d, and a function whose body is exactly the bare string
        # `"_uses_optimized_attention"` satisfied the check. What actually
        # kept the red-proof honest was `node.value == FLAG` exact equality --
        # the prose control used a multi-line docstring, which is not equal to
        # the flag. Docstrings are now excluded by SUBTRACTING them, which is
        # the only way that works against a walk.
        docstring_constants = set()
        for fn in funcs[site]:
            for node in ast.walk(fn):
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                    docstring_constants.add(id(node.value))
        found = False
        for fn in funcs[site]:
            for node in ast.walk(fn):
                if (isinstance(node, ast.Constant) and node.value == FLAG
                        and id(node) not in docstring_constants):
                    found = True
        if not found:
            problems.append(
                f"{SOL_SRC.name}::{site} no longer reads {FLAG!r}. "
                f"MiniMaxH3ExactBlocks relies on that skip to stay uncomposed; "
                f"without it, its blocks silently fall back to sage and the "
                f"render still succeeds. Re-derive the ordering before shipping.")
    if len(problems) == before:
        print(f"  ok    contract      both compose sites still read {FLAG!r}")


def check_forward(problems):
    # Order matters and getting it wrong is not subtle -- the same trap
    # `check_schema_defaults.py` documents. `custom_nodes/` has to be on the
    # path so the package imports by name, but the repo directory itself must
    # NOT be: it holds a `nodes.py`, and ComfyUI's own
    # `comfy_extras/nodes_minimax_h3` does a bare `import nodes` expecting
    # ComfyUI's. The ComfyUI root goes ahead of both.
    sys.path.insert(0, str(REPO.parent))          # custom_nodes/
    sys.path.insert(0, str(REPO.parents[1]))      # ComfyUI root, must win
    # Importing the node module pulls Comfy's model-management layer; this
    # check never executes a node and must not select the GPU.
    import comfy.cli_args
    comfy.cli_args.args.cpu = True

    pkg = REPO.name
    try:
        mod = __import__(f"{pkg}.exact_blocks", fromlist=["_exact_forward"])
    except Exception as exc:                       # pragma: no cover
        problems.append(f"cannot import exact_blocks: {exc!r}")
        return
    fwd = mod._exact_forward

    if not getattr(fwd, FLAG, False):
        problems.append(f"_exact_forward does not carry {FLAG}; Sol-Attn would "
                        f"compose it and the named blocks would run sage")

    # Stand in for ComfyUI's Attention.forward and record what it was handed.
    seen = {}

    class _Stub:
        @staticmethod
        def forward(self, x, rope_freqs=None, transformer_options=None):
            seen["options"] = transformer_options
            pref = getattr(self, "comfy_attention", None)
            seen["preferred_during"] = getattr(pref, "function", "absent")
            return "out"

    import torch
    import types

    att_mod = __import__(f"{pkg}.attention", fromlist=["make_sage_override", "make_audio_gain_override"])
    sol_mod = __import__(f"{pkg}.sol_attn_h3", fromlist=["make_override"])
    rb_mod = __import__(f"{pkg}.reference_binding", fromlist=["make_override"])
    arr_mod = __import__(f"{pkg}.audio_ref_router", fromlist=["make_audio_ref_router_override"])
    sh_mod = __import__(f"{pkg}.steering.hooks", fromlist=["make_steer_attention_override"])

    fake_comfy = types.ModuleType("comfy.ldm.minimax.model")
    fake_comfy.Attention = _Stub
    saved = sys.modules.get("comfy.ldm.minimax.model")

    # 1. Kernel overrides (Sol -> Sage) MUST be stripped from top and leave caller dict untouched.
    kernel_calls = {"sage": 0}
    sage_ov = att_mod.make_sage_override(
        lambda qkv, **kw: (kernel_calls.__setitem__("sage", kernel_calls["sage"] + 1), qkv[0])[1],
        {},
        previous=None,
    )
    sol_ov = sol_mod.make_override(previous=sage_ov)
    assert getattr(sage_ov, "_h3_is_kernel_override", False) is True
    assert getattr(sol_ov, "_h3_is_kernel_override", False) is True

    sys.modules["comfy.ldm.minimax.model"] = fake_comfy
    try:
        layout = types.SimpleNamespace(seq_len=4096, segments=[(0, 4096, "video")])
        caller_options = {"optimized_attention_override": sol_ov,
                          "sigmas": [1.0], "block_index": 49,
                          "minimax_h3_layout": layout}
        fwd(object(), "X", rope_freqs=None, transformer_options=caller_options)
    finally:
        if saved is None:
            del sys.modules["comfy.ldm.minimax.model"]
        else:
            sys.modules["comfy.ldm.minimax.model"] = saved

    passed = seen.get("options")
    if passed is None:
        problems.append("_exact_forward never reached Attention.forward")
        return
    if "optimized_attention_override" in passed:
        problems.append(
            "_exact_forward passed the Sol/Sage kernel override down, so a named "
            "block still reaches sage or Sol -- the node does nothing")
    else:
        print("  ok    strips kernel Sol->Sage kernel overrides are stripped from what it passes down")

    if caller_options.get("optimized_attention_override") is not sol_ov:
        problems.append(
            "_exact_forward MUTATED the caller's transformer_options. That dict "
            "is threaded through every remaining block, so this would disable "
            "sage and Sol for the whole rest of the model while looking like a "
            "two-block change.")
    else:
        print("  ok    no mutation   the caller's transformer_options is intact")

    # 2. NH-7 bidirectional stacking: non-kernel overrides (SpatialQueryRouter-like, AudioRefRouter,
    #    ReferenceBinding, AudioAttentionGain, QueryRouter) MUST be preserved while kernel overrides
    #    above OR below them are stripped/bypassed so neither Sage nor Sol runs.
    router_ran = {"spatial": 0, "exact_func": 0}

    def _spatial_like(func, q, k, v, heads, **kw):
        router_ran["spatial"] += 1
        return sol_ov(func, q, k, v, heads, **kw)

    _spatial_like.h3_previous = sol_ov

    # Case A: Semantic override ABOVE kernel overrides (Spatial -> Sol -> Sage).
    sys.modules["comfy.ldm.minimax.model"] = fake_comfy
    try:
        layout_s = types.SimpleNamespace(seq_len=8, segments=[(0, 4, "video"), (4, 8, "audio")])
        caller_a = {
            "optimized_attention_override": _spatial_like,
            "sigmas": [0.5],
            "block_index": 49,
            "minimax_h3_layout": layout_s,
        }
        fwd(object(), "X", rope_freqs=None, transformer_options=caller_a)
    finally:
        if saved is None:
            del sys.modules["comfy.ldm.minimax.model"]
        else:
            sys.modules["comfy.ldm.minimax.model"] = saved

    passed_a = seen.get("options") or {}
    kept_a = passed_a.get("optimized_attention_override")
    if kept_a is not _spatial_like:
        problems.append(f"NH-7: _exact_forward dropped non-kernel semantic override above Sol/Sage ({kept_a!r})")
    else:
        q = torch.ones((1, 2, 8, 4), dtype=torch.bfloat16)
        k = torch.ones((1, 2, 8, 4), dtype=torch.bfloat16)
        v = torch.ones((1, 2, 8, 4), dtype=torch.bfloat16)

        def _exact_func(q_, k_, v_, heads_, **kw_):
            router_ran["exact_func"] += 1
            return v_

        kept_a(_exact_func, q, k, v, 2, skip_reshape=True, skip_output_reshape=True, transformer_options=passed_a)
        if router_ran["spatial"] != 1 or router_ran["exact_func"] != 1 or kernel_calls["sage"] != 0:
            problems.append(
                f"NH-7: semantic->Sol->Sage execution failed: spatial={router_ran['spatial']}, "
                f"exact_func={router_ran['exact_func']}, sage_calls={kernel_calls['sage']}"
            )
        else:
            print("  ok    NH-7 above    non-kernel override preserved above Sol->Sage; both kernels bypassed")

    # Case B: Kernel override ABOVE non-kernel override (Sol -> AudioGain -> Sage).
    gain_ov = att_mod.make_audio_gain_override(previous=sage_ov)
    sol_over_gain = sol_mod.make_override(previous=gain_ov)
    sys.modules["comfy.ldm.minimax.model"] = fake_comfy
    try:
        layout_b = types.SimpleNamespace(seq_len=8, segments=[(0, 4, "video"), (4, 8, "audio")])
        caller_b = {
            "optimized_attention_override": sol_over_gain,
            "minimax_h3_audio_gain": {
                "key_gain": 1.0, "value_gain": 2.0,
                "sigma_start": 1.0, "sigma_end": 0.0,
                "blocks": None, "include_reference_rows": False,
            },
            "sigmas": [0.5],
            "block_index": 49,
            "minimax_h3_layout": layout_b,
        }
        fwd(object(), "X", rope_freqs=None, transformer_options=caller_b)
    finally:
        if saved is None:
            del sys.modules["comfy.ldm.minimax.model"]
        else:
            sys.modules["comfy.ldm.minimax.model"] = saved

    passed_b = seen.get("options") or {}
    kept_b = passed_b.get("optimized_attention_override")
    if kept_b is not gain_ov:
        problems.append(f"NH-7: _exact_forward failed to unwrap Sol to reveal AudioGain ({kept_b!r})")
    else:
        q = torch.ones((1, 2, 8, 4), dtype=torch.bfloat16)
        k = torch.ones((1, 2, 8, 4), dtype=torch.bfloat16)
        v = torch.ones((1, 2, 8, 4), dtype=torch.bfloat16)
        seen_v = {}

        def _exact_func_b(q_, k_, v_, heads_, **kw_):
            seen_v["aud"] = float(v_[0, 0, 4, 0])
            seen_v["vid"] = float(v_[0, 0, 0, 0])
            return v_

        kept_b(_exact_func_b, q, k, v, 2, skip_reshape=True, skip_output_reshape=True, transformer_options=passed_b)
        if seen_v.get("aud") != 2.0 or seen_v.get("vid") != 1.0 or kernel_calls["sage"] != 0:
            problems.append(
                f"NH-7: Sol->AudioGain->Sage failed: seen_v={seen_v}, sage_calls={kernel_calls['sage']}"
            )
        else:
            print("  ok    NH-7 below    Sol stripped above AudioGain; AudioGain ran & Sage bypassed")

    # Case C: AudioRefRouter, ReferenceBinding, and QueryRouter(steer_active) are all preserved without double-wrap.
    for label, ov_obj in (
        ("AudioRefRouter", arr_mod.make_audio_ref_router_override(sol_ov)),
        ("ReferenceBinding", rb_mod.make_override(sol_ov)),
        ("QueryRouter", sh_mod.make_steer_attention_override(sol_ov)),
    ):
        sys.modules["comfy.ldm.minimax.model"] = fake_comfy
        try:
            caller_c = {
                "optimized_attention_override": ov_obj,
                "sigmas": [0.5],
                "block_index": 49,
                "minimax_h3_layout": layout,
            }
            if label == "QueryRouter":
                caller_c["_h3_steer_runtime"] = types.SimpleNamespace(active=True)
            fwd(object(), "X", rope_freqs=None, transformer_options=caller_c)
        finally:
            if saved is None:
                del sys.modules["comfy.ldm.minimax.model"]
            else:
                sys.modules["comfy.ldm.minimax.model"] = saved
        kept_c = (seen.get("options") or {}).get("optimized_attention_override")
        if kept_c is not ov_obj:
            problems.append(f"NH-7: {label} override was dropped or double-wrapped ({kept_c!r})")
    print("  ok    NH-7 routers  AudioRefRouter, ReferenceBinding, and QueryRouter preserved intact")

    # A checkpoint-named kernel (Comfy-Org/ComfyUI#16419) is reached exactly
    # when no override is set, which is the state this forward creates. It
    # must be set aside for the call and restored after, or a block asked to
    # stay exact runs kitchen INT8 on such a file.
    block = types.SimpleNamespace(comfy_attention=types.SimpleNamespace(function="INT8"))
    sys.modules["comfy.ldm.minimax.model"] = fake_comfy
    try:
        fwd(block, "X", rope_freqs=None, transformer_options={})
    finally:
        if saved is None:
            del sys.modules["comfy.ldm.minimax.model"]
        else:
            sys.modules["comfy.ldm.minimax.model"] = saved
    if seen.get("preferred_during") is not None:
        problems.append(
            "_exact_forward left a checkpoint's preferred attention in place, so "
            "a block this node keeps exact runs the file's kernel instead")
    elif block.comfy_attention.function != "INT8":
        problems.append(
            "_exact_forward did not restore the checkpoint's preferred attention "
            "after the call, so every later use of that block loses it")
    else:
        print("  ok    preference    a checkpoint-named kernel is set aside, then restored")

    dropped = [k for k in ("sigmas", "block_index", "minimax_h3_layout")
               if passed.get(k) is not caller_options[k]]
    for key in dropped:
        problems.append(f"_exact_forward dropped {key!r} on the way down; "
                        f"it must remove ONLY kernel overrides")
    if not dropped:
        print("  ok    passes rest   everything but kernel overrides is forwarded")


def main() -> int:
    problems = []
    print("MiniMaxH3ExactBlocks stays out of Sol's composition:")
    check_contract(problems)
    check_forward(problems)
    if problems:
        print(f"\n  FAIL  {len(problems)} problem(s):")
        for p in problems:
            print(f"    - {p}")
        return 1
    print("\na named block reaches neither sage nor Sol")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
