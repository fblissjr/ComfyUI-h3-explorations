"""Static `/object_info` validator and live-schema staleness guard for `workflows/build_workflows.py`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.request

try:
    from .h3_config import SOL_CORE_DEFAULTS, SOL_CORE_NODE, refine_scheduler_ids
except ImportError:  # standalone script invocation from workflows/
    from h3_config import SOL_CORE_DEFAULTS, SOL_CORE_NODE, refine_scheduler_ids


# --------------------------------------------------------------------------
_PKG_NAME = Path(__file__).resolve().parent.parent.name

# Static validation against /object_info
# --------------------------------------------------------------------------

def object_info_is_stale(oi: dict, source: str):
    """(verdict, details) for whether the served schema matches the code on disk.

    **Why the generator has to ask this itself.** Its report reads "validated N
    graphs against object_info: ok", and on 2026-08-22 that line printed while
    the running ComfyUI predated a schema change made minutes earlier -- so the
    graphs were validated against a schema that did not include a new input,
    and 34 of them turned out to disagree the moment the server was restarted.
    A green line that cannot distinguish "agrees with the current code" from
    "agrees with a stale server" teaches you to trust the wrong thing.

    Compares the input NAMES `/object_info` serves for each of this pack's
    nodes against the names their `define_schema` declares right now. Names
    only: types and defaults are `bench/check_schema_defaults.py`'s job, and
    this is a staleness signal rather than a second schema validator.

    Four verdicts, and the last two exist because the first version of this
    function had only two. It returned "matches" whenever the pack failed to
    import -- so a syntax error in a node file, which is one of the ways the
    server ends up stale in the first place, produced a clean green line.
    Found 2026-08-22 by a deliberate violation that broke a node's schema:
    the run reported ok because the import raised and the failure was
    swallowed. **Green because it could not look is the failure this repo
    names most often, and it went straight back in.**

      "matches"  compared, the server serves what the code declares
      "stale"    compared, they disagree; details say how
      "skipped"  a cached --object-info file, with no live server behind it,
                 so staleness is not a question that has an answer
      "blind"    the pack could not be imported or exposes no nodes, so
                 NOTHING was compared. Never report this as ok.
    """
    if not source.startswith("http"):
        return "skipped", ["--object-info is a cached file, so there is no "
                           "live server whose staleness could be checked"]
    try:
        import importlib
        # custom_nodes/ on the path so the pack resolves by its directory name,
        # which carries hyphens and is therefore not an importable identifier.
        _parent = str(Path(__file__).resolve().parents[2])
        if _parent not in sys.path:
            sys.path.insert(0, _parent)
        pkg = importlib.import_module(_PKG_NAME)
    except Exception as exc:
        return "blind", [f"could not import {_PKG_NAME}: "
                         f"{type(exc).__name__}: {exc}"]
    ext = getattr(pkg, "comfy_entrypoint", None) or getattr(pkg, "NODES_LIST", None)
    if ext is None:
        return "blind", [f"{_PKG_NAME} exposes neither comfy_entrypoint nor "
                         f"NODES_LIST, so its nodes cannot be enumerated"]
    try:
        import asyncio, inspect
        val = ext() if callable(ext) else ext
        if inspect.iscoroutine(val):
            val = asyncio.run(val)
        nodes = val.get_node_list() if hasattr(val, "get_node_list") else val
        if inspect.iscoroutine(nodes):
            nodes = asyncio.run(nodes)
    except Exception as exc:
        return "blind", [f"could not enumerate this pack's nodes: "
                         f"{type(exc).__name__}: {exc}"]
    if not nodes:
        return "blind", ["this pack registered no nodes, so nothing was "
                         "compared against the server"]

    out = []
    compared = 0
    for node in nodes:
        try:
            schema = node.define_schema()
            nid = schema.node_id
            declared = {i.id for i in schema.inputs}
        except Exception as exc:
            out.append(f"{getattr(node, '__name__', node)}: define_schema "
                       f"raised, so it could not be compared: "
                       f"{type(exc).__name__}: {exc}")
            continue
        compared += 1
        served_entry = oi.get(nid)
        if served_entry is None:
            out.append(f"{nid}: this pack registers it, the server does not "
                       f"serve it -- the server has not loaded this code")
            continue
        served = set()
        for section in ("required", "optional"):
            served |= set((served_entry.get("input") or {}).get(section, {}))
        if declared - served:
            out.append(f"{nid}: code declares {sorted(declared - served)}, "
                       f"the server does not serve them")
        if served - declared:
            out.append(f"{nid}: the server serves {sorted(served - declared)}, "
                       f"the code no longer declares them")
    if compared == 0:
        return "blind", ["no node's schema could be read, so nothing was "
                         "compared"] + out
    if out:
        return "stale", out
    return "matches", [f"{compared} node schema(s) match the served schema"]


def load_object_info(source: str) -> dict:
    if source.startswith("http"):
        with urllib.request.urlopen(source.rstrip("/") + "/object_info", timeout=60) as r:
            return json.loads(r.read())
    return json.loads(Path(source).read_text())


#: Inputs that name a file in the server's input or output folder. Their combo
#: lists are a listing of that folder on the day `/object_info` was read, so
#: they say what is on one box, not whether a graph is right.
_FILE_INPUTS = {("LoadImage", "image"), ("LoadAudio", "audio"),
                ("VHS_LoadVideoFFmpeg", "video"), ("LoadLatent", "latent")}


def _names_a_file(class_type: str, name: str) -> bool:
    """True for an input whose value is a file name, which this validator does not hold to a folder listing.

    **A graph's file inputs are placeholders: which file sits in the input
    folder is the box's state, not the graph's.** Until 2026-11-11 a bare file
    name had to be in the server's combo list. That day the owner cleared the
    old placeholder stills, video and track out of the input folder, and every
    graph that named one failed validation, so the generator wrote nothing, for
    any graph, though no graph had changed. The owner suggested taking file inputs
    out of this check, and that is what this does.

    The rule before it was already half of this one. `LoadImage` fills its
    combo from a non-recursive listing of the input folder
    (`ComfyUI/nodes.py`, `LoadImage.INPUT_TYPES`), so a file in a subfolder
    never appears in `/object_info`, while the node's own `VALIDATE_INPUTS`
    (`folder_paths.exists_annotated_filepath`) accepts it and ComfyUI's
    executor skips its combo check for an input the node validates itself
    (read 2026-08-16). So a value with a subfolder was let through here from
    then on; now every value is.

    What is given up: a mistyped file name in a constant no longer fails the
    build. It fails where a missing file always did, at the server when the
    graph is queued, and `unlisted_input_files` names every file the server
    does not list so the build still says so, as a note. The value still has
    to be a name: a non-empty string (`validate_api`).
    """
    return (class_type, name) in _FILE_INPUTS


def unlisted_input_files(graph: dict, oi: dict) -> list[str]:
    """The file names a graph's file inputs carry that the server's listing does not offer.

    A note for the build's last lines, never an error. A name with a subfolder
    is left out: the listing cannot see into subfolders, so its absence says
    nothing.
    """
    missing = []
    for node in graph.values():
        ct = node.get("class_type")
        spec = oi.get(ct, {}).get("input", {})
        for name, val in node.get("inputs", {}).items():
            if not _names_a_file(ct, name) or not isinstance(val, str) or "/" in val:
                continue
            entry = spec.get("required", {}).get(name) or spec.get("optional", {}).get(name)
            opts = _combo_options(entry) if entry else None
            if opts is not None and val not in opts:
                missing.append(val)
    return missing


def _combo_options(spec):
    """Combo option lists come in two shapes across ComfyUI node versions."""
    t = spec[0]
    if isinstance(t, list):
        return t
    if t == "COMBO":
        return (spec[1] or {}).get("options")
    return None


def core_sol_defaults_drift(oi: dict) -> list[str]:
    """Where `h3_config.SOL_CORE_DEFAULTS` disagrees with core's served defaults.

    The core-node probe renders ComfyUI's `BlockSparseAttention` AS CORE SHIPS
    IT, so its inputs must be the node's own schema defaults. The constant is a
    copy of those, and this is what stops the copy going quiet when a core
    release moves one: every validating build reads the defaults back out of
    /object_info and compares. The DynamicCombo branch's own inputs
    (`selection.tau`) are read from the option the constant selects.
    """
    node = oi.get(SOL_CORE_NODE)
    if node is None:
        return [f"{SOL_CORE_NODE} is not served, so the core-node probe cannot run here"]
    spec = node.get("input") or {}
    inputs = dict(spec.get("required") or {}) | dict(spec.get("optional") or {})
    served: dict = {}
    for name, s in inputs.items():
        meta = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
        if s[0] == "COMFY_DYNAMICCOMBO_V3":
            want = SOL_CORE_DEFAULTS.get(name)
            opt = next((o for o in meta.get("options", []) if o.get("key") == want), None)
            if opt is None:
                continue
            served[name] = want
            branch = opt.get("inputs") or {}
            for sub, ss in (dict(branch.get("required") or {})
                            | dict(branch.get("optional") or {})).items():
                sub_meta = ss[1] if len(ss) > 1 and isinstance(ss[1], dict) else {}
                if "default" in sub_meta:
                    served[f"{name}.{sub}"] = sub_meta["default"]
        elif "default" in meta:
            served[name] = meta["default"]
    missing = object()
    return [f"{SOL_CORE_NODE}.{k}: h3_config.SOL_CORE_DEFAULTS has {v!r}, the server "
            f"serves {served.get(k, '<no default>')!r}"
            for k, v in SOL_CORE_DEFAULTS.items() if served.get(k, missing) != v]


def validate_api(graph: dict, oi: dict, label: str) -> list[str]:
    errs = []

    def e(msg):
        errs.append(f"{label}: {msg}")

    for nid, node in graph.items():
        ct = node["class_type"]
        if ct not in oi:
            e(f"node {nid}: unknown class_type {ct!r}")
            continue
        spec = oi[ct]["input"]
        req = spec.get("required") or {}
        opt = spec.get("optional") or {}
        known = dict(req) | dict(opt)
        # Autogrow inputs are declared once but addressed as
        # "<input>.<prefix><i>" (TemplatePrefix) or "<input>.<name>" (TemplateNames);
        # expand the legal names.
        for name, s in list(known.items()):
            if s[0] != "COMFY_AUTOGROW_V3":
                continue
            tpl = (s[1] or {}).get("template") or {}
            inner = tpl.get("input") or {}
            inner_spec = next(iter((inner.get("required") or inner.get("optional") or {}).values()), None)
            if "names" in tpl:
                for child_name in tpl["names"]:
                    known[f"{name}.{child_name}"] = inner_spec
            else:
                for i in range(tpl.get("max", 0)):
                    known[f"{name}.{tpl['prefix']}{i}"] = inner_spec

        # Format-dependent widgets. VHS_VideoCombine declares `format` as a
        # combo whose spec carries a per-format widget list (pix_fmt, crf,
        # save_metadata, ...), and reads those from **kwargs at run time --
        # `apply_format_widgets` warns and substitutes a default for any it
        # does not find. They are real inputs that /object_info does not
        # declare as inputs, so a plain known-name check calls every one of
        # them unknown. Third false-positive class this validator has had, all
        # the same shape: a node whose input set is not fully static.
        for parent, spec in list(req.items()) + list(opt.items()):
            meta = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            for widgets in (meta.get("formats") or {}).values():
                for w in widgets:
                    if isinstance(w, list) and w and isinstance(w[0], str):
                        known.setdefault(w[0], None)
            # A DynamicCombo declares each option's inputs nested under
            # `options` rather than as top-level inputs, and the API prompt
            # addresses them by their DOTTED path: `shape.wide_resolution`.
            #
            # This registered the BARE name until 2026-08-13, on the belief
            # that "the API prompt carries them flat for ComfyUI to re-nest".
            # It does not. ComfyUI's executor rejects the flat spelling with
            # `required_input_missing` naming `shape.wide_resolution`, so this
            # validator was passing graphs the server refuses -- every API
            # graph in the repo, for as long as the Resolution node has been
            # wired into them. A validator that accepts what the server
            # rejects is worse than no validator: it is a green light for a
            # graph that cannot run. Caught by `bench/smoke_h3.py` against a
            # live server, which is the only thing here that actually submits.
            #
            # A member of the option the graph selects is graded against its
            # own spec, so `extent.seconds` and `size_policy.*` get the type,
            # option and range checks a top-level input gets. Until 2026-09-14
            # every member was registered with no spec and graded on nothing.
            # A member of an option not selected stays known and ungraded.
            chosen = node["inputs"].get(parent)
            for option in (meta.get("options") or []):
                inner = (option.get("inputs") or {}) if isinstance(option, dict) else {}
                selected = isinstance(option, dict) and option.get("key") == chosen
                for section in ("required", "optional"):
                    for name, inner_spec in (inner.get(section) or {}).items():
                        if selected:
                            known[f"{parent}.{name}"] = inner_spec
                        else:
                            known.setdefault(f"{parent}.{name}", None)

        given = node["inputs"]
        # A DynamicCombo member must come after its parent in `inputs`: the
        # editor rebuilds every member when it sets the parent, so a member set
        # first is dropped when the file is loaded. Read from the frontend's
        # `core/graph/widgets/dynamicWidgets.ts` (comfyui_frontend_package
        # 1.52.7), not measured. Autogrow sockets are a different mechanism.
        earlier = set()
        for name in given:
            parent = name.split(".", 1)[0]
            if ("." in name and parent not in earlier
                    and (known.get(parent) or [None])[0] != "COMFY_AUTOGROW_V3"):
                e(f"node {nid} ({ct}): {name!r} comes before its parent {parent!r}, "
                  f"which the editor drops on load")
            earlier.add(name)
        for name in req:
            if req[name][0] == "COMFY_AUTOGROW_V3":
                continue
            if name not in given:
                e(f"node {nid} ({ct}): missing required input {name!r}")
        for name, val in given.items():
            if name not in known:
                e(f"node {nid} ({ct}): unknown input {name!r}")
                continue
            s = known[name]
            if isinstance(val, list):  # a link
                src, slot = val
                if src not in graph:
                    e(f"node {nid} ({ct}).{name}: links to missing node {src!r}")
                    continue
                souts = oi[graph[src]["class_type"]]["output"]
                if slot >= len(souts):
                    e(f"node {nid} ({ct}).{name}: output slot {slot} out of range "
                      f"on node {src} ({graph[src]['class_type']})")
                    continue
                got = souts[slot]
                want = s[0] if s else None
                got_name = got if isinstance(got, str) else "COMBO"
                allowed_wants = {w.strip() for w in want.split(",")} if isinstance(want, str) else set()
                if want and isinstance(want, str) and "*" not in allowed_wants and got_name not in allowed_wants:
                    e(f"node {nid} ({ct}).{name}: type {got_name} from node {src} "
                      f"does not match {want}")
                continue
            if s is None:
                continue
            # The value's type, as the input's widget holds it. The executor
            # casts a `True` into an INT without a word, so only this refuses
            # it. As lenient as the UI validator it replaces: a FLOAT takes an int.
            meta = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
            want = s[0] if isinstance(s[0], str) else "COMBO"
            opts = _combo_options(s)
            if want == "COMBO" and meta.get("multiselect"):
                # ComfyUI's API executor (`execution.py`) wraps MultiSelect list widgets in
                # `{"__value__": [...]}` because bare `[src, slot]` lists represent node links.
                if not (
                    isinstance(val, dict)
                    and set(val) == {"__value__"}
                    and isinstance(val["__value__"], list)
                    and all(isinstance(v, (str, int, float, bool)) for v in val["__value__"])
                ):
                    e(f"node {nid} ({ct}).{name}: {val!r} is not a multiselect COMBO {{\"__value__\": [...]}} value")
                    continue
                if opts is not None:
                    bad_items = [v for v in val["__value__"] if v not in opts]
                    if bad_items:
                        e(f"node {nid} ({ct}).{name}: {bad_items!r} not in available options")
                continue
            fits = {"BOOLEAN": isinstance(val, bool),
                    "INT": isinstance(val, int) and not isinstance(val, bool),
                    "FLOAT": isinstance(val, (int, float)) and not isinstance(val, bool),
                    "STRING": isinstance(val, str),
                    "COMBO": isinstance(val, (str, int, float, bool))}.get(want, True)
            if not fits:
                e(f"node {nid} ({ct}).{name}: {val!r} is not a {want} value")
                continue
            if _names_a_file(ct, name) and not (isinstance(val, str) and val.strip()):
                e(f"node {nid} ({ct}).{name}: {val!r} is not a file name")
                continue
            if opts is not None and val not in opts and not _names_a_file(ct, name):
                e(f"node {nid} ({ct}).{name}: {val!r} is not an available option")
                continue
            if s[0] in ("INT", "FLOAT") and isinstance(val, (int, float)):
                if "min" in meta and val < meta["min"]:
                    e(f"node {nid} ({ct}).{name}: {val} below min {meta['min']}")
                if "max" in meta and val > meta["max"]:
                    e(f"node {nid} ({ct}).{name}: {val} above max {meta['max']}")

        # H3-specific: frame count is snapped up to 17k+5 by the node, so an
        # off-grid `length` silently renders a different duration than asked.
        if ct in ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo",
                  "MiniMaxH3Conditioning", "MiniMaxH3ReferenceConditioning",
                  "EmptyMiniMaxH3LatentAV"):
            ln = given.get("length")
            if isinstance(ln, int) and ln % 17 != 5:
                e(f"node {nid} ({ct}): length {ln} is off the 17k+5 grid; "
                  f"the node will snap it up to {ln + (5 - ln % 17) % 17}")

    # The mistake this whole file exists to prevent.
    #
    # A two-stage split legitimately has TWO model paths -- that is the point
    # of it -- so the invariant becomes: at most one source per stage, and a
    # second source is only allowed when SplitSigmas is actually present. That
    # keeps the check able to fail: without the SplitSigmas condition, adding a
    # stray second model path to an ordinary graph would now pass.
    split_nodes = [nid for nid, n in graph.items()
                   if n["class_type"] == "SplitSigmas"]
    # An audio-only refine pass (audio_refine.py) is a second sampler with its
    # own model path by design. Its scheduler and guider must agree with EACH
    # OTHER, and are taken out of the main pass's pool; anything else reading a
    # third source still fails below.
    refine_ids = set(refine_scheduler_ids(graph))
    for n in graph.values():
        if (n["class_type"] == "SamplerCustomAdvanced"
                and isinstance(n["inputs"].get("sigmas"), list)
                and str(n["inputs"]["sigmas"][0]) in refine_ids):
            sid, gid = str(n["inputs"]["sigmas"][0]), str(n["inputs"]["guider"][0])
            pair = {tuple(graph[x]["inputs"]["model"]) for x in (sid, gid)}
            if len(pair) != 1:
                e(f"refine pass: scheduler {sid} and guider {gid} read MODEL from "
                  f"different sources {pair}")
            refine_ids.add(gid)
    # A step-switch second pass (docs/archive/2026-09-26_distill_routing.md;
    # the generator's route was retired on 2026-11-04, and the exemption stays
    # for a graph built by hand) is also a second sampler on its own model by design. Recognised by structure, not by name, so the
    # exemption stays narrow: no added noise (DisableNoise), its own
    # ManualSigmas, and its latent is another sampler's output.
    for n in graph.values():
        if n["class_type"] != "SamplerCustomAdvanced":
            continue
        noise, li, sig, gd = (n["inputs"].get(k) for k in ("noise", "latent_image", "sigmas", "guider"))
        if (all(isinstance(x, list) for x in (noise, li, sig, gd))
                and graph[str(noise[0])]["class_type"] == "DisableNoise"
                and graph[str(li[0])]["class_type"] == "SamplerCustomAdvanced"
                and graph[str(sig[0])]["class_type"] == "ManualSigmas"):
            refine_ids.add(str(gd[0]))
    # A same-seed side-by-side Split-A/B comparison (`MiniMaxH3DirectorHUD` with
    # `hud_layout == "split_ab_card"` and `baseline_images` fed from a twin
    # `VAEDecode -> SamplerCustomAdvanced` sharing the primary sampler's exact
    # `noise`, `sigmas`, and `latent_image`) legitimately runs a second `BasicGuider`
    # on the baseline steering branch.
    for n in graph.values():
        if n["class_type"] != "MiniMaxH3DirectorHUD":
            continue
        bi = n["inputs"].get("baseline_images")
        if (
            n["inputs"].get("hud_layout") == "split_ab_card"
            and isinstance(bi, list)
            and str(bi[0]) in graph
            and graph[str(bi[0])]["class_type"] == "VAEDecode"
        ):
            bsmp_ref = graph[str(bi[0])]["inputs"].get("samples")
            if (
                isinstance(bsmp_ref, list)
                and str(bsmp_ref[0]) in graph
                and graph[str(bsmp_ref[0])]["class_type"] == "SamplerCustomAdvanced"
                and "10" in graph
            ):
                bsmp = graph[str(bsmp_ref[0])]["inputs"]
                psmp = graph["10"]["inputs"]
                if (
                    bsmp.get("noise") == psmp.get("noise")
                    and bsmp.get("sigmas") == psmp.get("sigmas")
                    and bsmp.get("latent_image") == psmp.get("latent_image")
                    and isinstance(bsmp.get("guider"), list)
                ):
                    refine_ids.add(str(bsmp["guider"][0]))

    consumers = [(nid, n) for nid, n in graph.items()
                 if n["class_type"] in ("BasicScheduler", "BasicGuider")
                 and nid not in refine_ids]
    srcs = {tuple(n["inputs"]["model"]) for _, n in consumers
            if isinstance(n["inputs"].get("model"), list)}
    if split_nodes and len(srcs) == 2:
        # Both halves must still read sigmas from the SAME BasicScheduler --
        # one schedule cut in two is the precondition the whole split rests on.
        sched_ids = {nid for nid, n in graph.items()
                     if n["class_type"] == "BasicScheduler"}
        if len(sched_ids) != 1:
            e(f"split graph has {len(sched_ids)} BasicScheduler nodes; both "
              "stages must read one schedule or they are integrating "
              "different curves")
        for nid in split_nodes:
            src = graph[nid]["inputs"].get("sigmas")
            if not (isinstance(src, list) and src[0] in sched_ids):
                e(f"node {nid} (SplitSigmas): sigmas do not come from the "
                  "graph's BasicScheduler")
        srcs = set()          # two sources are expected here; checked above
    if len(srcs) > 1:
        e(f"BasicScheduler and BasicGuider read MODEL from different sources {srcs}; "
          f"one of them is bypassing a model patch")
    return errs
