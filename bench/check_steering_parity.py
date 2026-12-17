#!/usr/bin/env python3
"""Fast CPU end-to-end data integrity gate across tracked TOMLs, active bank payloads/sidecars, L49 cache, and lexicon.

What it checks (always, < 5 s on CPU, zero CUDA):
1. Every active `prompt_bank/control_vectors/*.toml` parses cleanly via `control_vectors.load_pairs`,
   passes `lint_pair_set` with 0 issues, has 0 consecutive duplicate words and 0 `five-second take,`
   comma splices, and declares `[routing].families` matching `NON_H3_IMAGE_STEMS`.
2. Zero stem collisions between active `prompt_bank/control_vectors/*.toml` and `_retired/*.toml`.

When `<comfy>/models/control_vectors/bank/` is present:
3. Strict filename parsing (zero unmatched `.safetensors` files, zero duplicate `(stem, family)`),
   exact set equality on `fl2va` / `ref2va` / `h3_image` against TOML `[routing].families`,
   zero `_retired/` stems in `bank/`, and zero stranded duplicate TOMLs in `data/control_vectors/`.
4. Every `.safetensors` file in `bank/` is world-readable (`0o444`), has a matching `.md` sidecar
   (`name`, `pairs.sha256[:12]`, `erasure_contrastive_alpha`, `raw_norm`), passes `cv.load_vector`
   payload validation (`float32`, finite, orthonormal `erasure.vr`, `diag in [0,1]`, and
   `vector.post_refiner`/`erasure.mu_d`/`erasure.vr` orthogonal to `holds.post_refiner`),
   matches its TOML `pairs.sha256` and `[routing]`, records `erasure_contrastive_alpha == DEFAULT_CONTRASTIVE_ALPHA`,
   has `0` J-Lens `inverted_neg` flags, and carries populated `hold_conflict` on hold-bearing stems.
5. Per-family `LookPC16` overlap on all `audio`/`motion` files is `<= 1e-5`, and stored
   `quality_report.bank_orthogonality.max_abs_cos` matches the freshly recomputed pairwise cosine matrix
   within `1e-3`.

When `data/l49_cache/` is present:
6. Zero stale/orphan `.pt` files not matching `(active_stem, active_pairs_sha256, active_encoder_sha256)`,
   plus spot-check round-trip via `control_vector.build_cmd._load_l49_cache`.

When `model2vec_h3_lexicon.safetensors` is present:
7. `j_lens.load_model2vec_lexicon()` returns non-empty `terms` and `categories`, and
   `>= 90%` of active tracked stems match at least one lexicon entry.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from _lib import bootstrap

bootstrap(cpu=True)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import control_vectors as cv  # noqa: E402
import folder_paths  # noqa: E402
import j_lens  # noqa: E402
from steering import extract as se  # noqa: E402
from steering import midlayer as ml  # noqa: E402
from steering.constants import NON_H3_IMAGE_STEMS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPT_BANK_CV_DIR = REPO_ROOT / "prompt_bank" / "control_vectors"
RETIRED_CV_DIR = PROMPT_BANK_CV_DIR / "_retired"
DATA_CV_DIR = REPO_ROOT / "data" / "control_vectors"
L49_CACHE_DIR = REPO_ROOT / "data" / "l49_cache"

LEXICON_COVERAGE_FLOOR: float = 0.90
_BANK_FILE_RE = re.compile(r"^([a-z0-9_]+)__(fl2va|ref2va|h3_image|fasth3)__.+\.safetensors$")
_L49_FILE_RE = re.compile(r"^([a-z0-9_]+)__([0-9a-f]{24})\.pt$")
_DUP_WORD_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.IGNORECASE)
_SPLICE_RE = re.compile(r"\bfive-second take,\s+", re.IGNORECASE)
_LOOK_OVERLAP_TOL: float = 1e-5
_BANK_ORTH_TOL: float = 1e-3


def _stem_matches_lexicon(stem: str, term_to_idx: dict[str, int]) -> bool:
    q_tokens = [tok for tok in stem.split("_") if len(tok) > 1]
    if not q_tokens:
        return False
    if " ".join(q_tokens) in term_to_idx:
        return True
    if any(tok in term_to_idx for tok in q_tokens):
        return True
    for i in range(len(q_tokens) - 1):
        if f"{q_tokens[i]} {q_tokens[i + 1]}" in term_to_idx:
            return True
    for term in term_to_idx:
        t_words = set(re.split(r"[^a-z0-9]+", term))
        if any(len(qt) >= 3 and qt in t_words for qt in q_tokens):
            return True
    return False


def _bank_dir() -> Path:
    models_root = Path(getattr(folder_paths, "models_dir", REPO_ROOT.parent.parent / "models"))
    return models_root / "control_vectors" / "bank"


def _midlayer_dir() -> Path:
    models_root = Path(getattr(folder_paths, "models_dir", REPO_ROOT.parent.parent / "models"))
    return models_root / "control_vectors" / "midlayer"


def main() -> int:
    errs: list[str] = []

    if not PROMPT_BANK_CV_DIR.is_dir():
        print(f"FAIL  missing {PROMPT_BANK_CV_DIR.relative_to(REPO_ROOT)}")
        return 1

    active_tomls = sorted(PROMPT_BANK_CV_DIR.glob("*.toml"))
    if not active_tomls:
        errs.append("prompt_bank/control_vectors/ contains zero active .toml packs")
    active_stems: set[str] = {p.stem for p in active_tomls}
    pair_sets: dict[str, cv.PairSet] = {}
    expected_by_family: dict[str, set[str]] = {"fl2va": set(), "ref2va": set(), "h3_image": set()}

    for p in active_tomls:
        try:
            ps = cv.load_pairs(p)
            if not ps.pairs:
                errs.append(f"{p.relative_to(REPO_ROOT)} parsed with zero [[pair]] entries")
                continue
            pair_sets[p.stem] = ps
            li = cv.lint_pair_set(ps)
            if li:
                errs.append(f"{p.stem}.toml has {len(li)} lint issue(s): {li[0]}")
            for idx, pr in enumerate(ps.pairs):
                for side, txt in (("a", pr.a), ("b", pr.b)):
                    m_dup = _DUP_WORD_RE.search(txt)
                    if m_dup:
                        errs.append(f"{p.stem}.toml pair[{idx}].{side} has consecutive duplicate word {m_dup.group(0)!r}")
                    if _SPLICE_RE.search(txt):
                        errs.append(f"{p.stem}.toml pair[{idx}].{side} has 'five-second take,' comma splice")
            for idx, hd in enumerate(ps.holds):
                for side, txt in (("a", hd.a), ("b", hd.b)):
                    m_dup = _DUP_WORD_RE.search(txt)
                    if m_dup:
                        errs.append(f"{p.stem}.toml hold[{idx}].{side} has consecutive duplicate word {m_dup.group(0)!r}")
                    if _SPLICE_RE.search(txt):
                        errs.append(f"{p.stem}.toml hold[{idx}].{side} has 'five-second take,' comma splice")
            if ps.routing is None:
                errs.append(f"{p.stem}.toml is missing explicit [routing] table")
            else:
                for fam in ps.routing.families:
                    expected_by_family.setdefault(str(fam), set()).add(p.stem)
        except Exception as exc:
            errs.append(f"{p.relative_to(REPO_ROOT)} failed load_pairs: {exc}")

    retired_stems: set[str] = (
        {p.stem for p in RETIRED_CV_DIR.glob("*.toml")} if RETIRED_CV_DIR.is_dir() else set()
    )
    overlap = sorted(active_stems & retired_stems)
    if overlap:
        errs.append(f"stems present in both prompt_bank/control_vectors/ and _retired/: {overlap}")

    stale_allowlist = sorted(NON_H3_IMAGE_STEMS - active_stems)
    if stale_allowlist:
        errs.append(f"NON_H3_IMAGE_STEMS contains stems missing from active prompt_bank: {stale_allowlist}")
    derived_non_h3 = active_stems - expected_by_family.get("h3_image", set())
    if pair_sets and derived_non_h3 != set(NON_H3_IMAGE_STEMS):
        errs.append(
            f"NON_H3_IMAGE_STEMS mismatch vs TOML [routing].families: "
            f"toml={sorted(derived_non_h3)} vs allowlist={sorted(NON_H3_IMAGE_STEMS)}"
        )

    print(
        f"  ok    repo_tomls         {len(active_stems)} active TOML(s), "
        f"{len(retired_stems)} retired, 0 lint/dup/splice/collisions"
        if not errs
        else f"  FAIL  repo_tomls         {len(errs)} error(s)"
    )

    # Bank parity + full payload / sidecar / LookPC16 / bank_orthogonality checks
    bdir = _bank_dir()
    bank_files = sorted(bdir.glob("*.safetensors")) if bdir.is_dir() else []
    bank_enc_digests: set[str] = set()
    if bank_files:
        by_family: dict[str, set[str]] = {"fl2va": set(), "ref2va": set(), "h3_image": set()}
        seen_pair_files: dict[tuple[str, str], Path] = {}
        all_bank_stems: set[str] = set()
        bank_errs: list[str] = []

        for bf in bank_files:
            m = _BANK_FILE_RE.match(bf.name)
            if not m:
                bank_errs.append(f"unmatched .safetensors filename in active bank/: {bf.name}")
                continue
            stem, fam = m.group(1), m.group(2)
            all_bank_stems.add(stem)
            if (stem, fam) in seen_pair_files:
                bank_errs.append(
                    f"duplicate ({stem}, {fam}) build in bank/: {seen_pair_files[(stem, fam)].name} and {bf.name}"
                )
            else:
                seen_pair_files[(stem, fam)] = bf
            by_family.setdefault(fam, set()).add(stem)

        mdir = _midlayer_dir()
        midlayer_ok_stems: set[str] = set()
        if mdir.is_dir():
            for stem, ps in pair_sets.items():
                mp = mdir / f"{stem}{ml.MIDLAYER_SUFFIX}"
                if not mp.is_file():
                    continue
                if (mp.stat().st_mode & 0o444) != 0o444:
                    continue
                try:
                    m_meta = ml.read_midlayer_metadata(mp)
                except Exception:
                    continue
                got_msha = str((m_meta.get("pairs") or {}).get("sha256") or "")
                if got_msha == ps.sha256:
                    midlayer_ok_stems.add(stem)

        for fam in ("fl2va", "ref2va", "h3_image"):
            want = expected_by_family.get(fam, set())
            have = by_family.get(fam, set())
            missing_in_bank = sorted(s for s in (want - have) if s not in midlayer_ok_stems)
            extra_in_bank = sorted(have - want)
            if missing_in_bank:
                bank_errs.append(f"bank missing {fam} build(s) for active TOMLs: {missing_in_bank}")
            if extra_in_bank:
                bank_errs.append(f"bank has unexpected/extra {fam} stem(s): {extra_in_bank}")
        extra_fams = sorted(set(by_family) - set(expected_by_family))
        for fam in extra_fams:
            if by_family[fam]:
                bank_errs.append(f"bank has unexpected family {fam!r} files: {sorted(by_family[fam])}")

        undead = sorted(all_bank_stems & retired_stems)
        if undead:
            bank_errs.append(f"retired stem(s) still present in active bank/: {undead}")

        if DATA_CV_DIR.is_dir():
            data_stems = {p.stem for p in DATA_CV_DIR.glob("*.toml")}
            stranded = sorted(data_stems & all_bank_stems)
            if stranded:
                bank_errs.append(
                    f"active bank stem(s) still have stranded/duplicate TOMLs in data/control_vectors/: {stranded}"
                )

        # Open and validate every .safetensors payload + .md sidecar once
        payload_errs: list[str] = []
        look_ers_by_fam: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        non_look_ers_by_fam: dict[str, list[tuple[str, str, torch.Tensor, torch.Tensor]]] = {}
        vecs_by_fam: dict[str, dict[str, torch.Tensor]] = {}
        stored_orth_by_fam: dict[str, dict[str, dict]] = {}

        for (stem, fam), bf in sorted(seen_pair_files.items()):
            ps = pair_sets.get(stem)
            if ps is None:
                continue
            mode_bits = bf.stat().st_mode
            if (mode_bits & 0o444) != 0o444:
                payload_errs.append(f"{bf.name}: not world-readable (mode={oct(mode_bits & 0o777)})")
            try:
                tensors, meta = cv.load_vector(bf)
            except Exception as exc:
                payload_errs.append(f"{bf.name}: load_vector failed: {exc}")
                continue

            # Encoder digest tracking for L49 cache verification
            enc_sha = str(((meta.get("recipe") or {}).get("encoder") or {}).get("sha256") or "")
            if len(enc_sha) == 64:
                bank_enc_digests.add(enc_sha)

            # Pairs sha256, [routing], and erasure_contrastive_alpha parity
            got_sha = str((meta.get("pairs") or {}).get("sha256") or "")
            if got_sha != ps.sha256:
                payload_errs.append(f"{bf.name}: pairs.sha256 {got_sha[:12]} != TOML {ps.sha256[:12]}")
            if ps.routing is not None and meta.get("routing") != ps.routing.to_dict():
                payload_errs.append(f"{bf.name}: metadata routing != TOML [routing]")
            got_alpha = (meta.get("measured_under") or {}).get("erasure_contrastive_alpha")
            if got_alpha is None or abs(float(got_alpha) - float(cv.DEFAULT_CONTRASTIVE_ALPHA)) > 1e-6:
                payload_errs.append(
                    f"{bf.name}: erasure_contrastive_alpha={got_alpha!r} != {cv.DEFAULT_CONTRASTIVE_ALPHA}"
                )

            # Required tensors
            for req_k in ("vector.post_refiner", "vector.encoder", "erasure.mu_d", "erasure.vr", "erasure.diag"):
                if req_k not in tensors:
                    payload_errs.append(f"{bf.name}: missing required tensor {req_k!r}")
            if ps.holds:
                if "holds.post_refiner" not in tensors:
                    payload_errs.append(f"{bf.name}: hold-bearing TOML missing 'holds.post_refiner'")
                hc = (meta.get("quality_report") or {}).get("hold_conflict")
                if not isinstance(hc, dict) or not {"norm_loss_pct", "overlap_words", "removed_top_words"} <= set(hc):
                    payload_errs.append(f"{bf.name}: hold-bearing vector missing quality_report.hold_conflict")
                elif float(hc.get("norm_loss_pct", 0.0)) > 0.0 and not hc.get("removed_top_words"):
                    payload_errs.append(
                        f"{bf.name}: hold_conflict has norm_loss_pct={hc.get('norm_loss_pct')} > 0 but empty removed_top_words"
                    )

            # J-Lens inverted_neg check
            qr = meta.get("quality_report") or {}
            b_align = ((qr.get("j_lens_readout") or {}).get("b_side_alignment") or {})
            inv_neg = b_align.get("inverted_neg") or []
            if inv_neg:
                payload_errs.append(f"{bf.name}: J-Lens b_side_alignment has inverted_neg={inv_neg}")

            # Companion .md sidecar check
            md_path = bf.with_suffix(".md")
            if not md_path.is_file():
                payload_errs.append(f"{bf.name}: missing companion .md sidecar")
            else:
                md_mode = md_path.stat().st_mode
                if (md_mode & 0o444) != 0o444:
                    payload_errs.append(f"{md_path.name}: sidecar not world-readable (mode={oct(md_mode & 0o777)})")
                md_txt = md_path.read_text(encoding="utf-8")
                raw_norm = float(((meta.get("points") or {}).get("post_refiner") or {}).get("raw_norm", -1.0))
                want_alpha_str = f"Erasure Contrastive α**: `{float(cv.DEFAULT_CONTRASTIVE_ALPHA):g}`"
                for tok in (bf.name, ps.sha256[:12], want_alpha_str, f"raw_norm={raw_norm:.6f}"):
                    if tok not in md_txt:
                        payload_errs.append(f"{md_path.name}: sidecar missing expected marker {tok!r}")
                for qk in ("bank_orthogonality", "hold_conflict", "bus_descaffold"):
                    if qk in qr:
                        want_line = f"- **`{qk}`**: `{json.dumps(qr[qk], sort_keys=True)}`"
                        if want_line not in md_txt:
                            payload_errs.append(f"{md_path.name}: sidecar {qk} does not match safetensors quality_report")

            # Collect for per-family LookPC16 + bank_orthogonality verification
            bus = str((meta.get("routing") or {}).get("bus", "look")).strip().lower()
            if "erasure.vr" in tensors and "erasure.diag" in tensors:
                if bus == "look":
                    look_ers_by_fam.setdefault(fam, []).append((tensors["erasure.vr"], tensors["erasure.diag"]))
                elif bus in ("audio", "motion"):
                    non_look_ers_by_fam.setdefault(fam, []).append(
                        (bf.name, bus, tensors["erasure.vr"], tensors["erasure.diag"])
                    )
            if "vector.post_refiner" in tensors:
                vecs_by_fam.setdefault(fam, {})[stem] = F.normalize(
                    tensors["vector.post_refiner"].to(dtype=torch.float64), dim=-1
                )
            bo = qr.get("bank_orthogonality")
            if isinstance(bo, dict):
                stored_orth_by_fam.setdefault(fam, {})[stem] = bo
            else:
                payload_errs.append(f"{bf.name}: missing quality_report.bank_orthogonality")

        # Per-family LookPC16 overlap check on audio/motion buses
        for fam, items in sorted(non_look_ers_by_fam.items()):
            look_ers = look_ers_by_fam.get(fam, [])
            if not look_ers:
                continue
            look_basis = se.compute_bus_erasure_basis(look_ers, rank=16)
            for fname, bus, vr, diag in items:
                ov = se.erasure_basis_overlap_share(vr, diag, look_basis)
                if ov > _LOOK_OVERLAP_TOL:
                    payload_errs.append(
                        f"{fname} (bus={bus}): LookPC16 overlap {ov:.3e} > {_LOOK_OVERLAP_TOL:.1e}"
                    )

        # Per-family settled bank_orthogonality freshness check
        for fam, vmap in sorted(vecs_by_fam.items()):
            stems_f = sorted(vmap)
            if len(stems_f) < 2:
                continue
            mat = torch.stack([vmap[s] for s in stems_f], dim=0)  # [N, D]
            cos_mat = mat @ mat.T  # [N, N]
            for i, s1 in enumerate(stems_f):
                max_abs = 0.0
                for j, s2 in enumerate(stems_f):
                    if i == j or se._is_intentional_sibling_stem(s1, s2):
                        continue
                    c = abs(float(cos_mat[i, j].item()))
                    if c > max_abs:
                        max_abs = c
                bo = stored_orth_by_fam.get(fam, {}).get(s1)
                if bo is not None:
                    stored_max = float(bo.get("max_abs_cos", -1.0))
                    if abs(stored_max - max_abs) > _BANK_ORTH_TOL:
                        payload_errs.append(
                            f"{s1} ({fam}): stale bank_orthogonality max_abs_cos={stored_max:.4f} vs actual={max_abs:.4f}"
                        )

        all_bank_errs = bank_errs + payload_errs
        if all_bank_errs:
            errs.extend(all_bank_errs)
            print(f"  FAIL  bank_parity        {len(all_bank_errs)} error(s)")
        else:
            print(
                f"  ok    bank_parity        {len(by_family['fl2va'])} fl2va, "
                f"{len(by_family['ref2va'])} ref2va, {len(by_family['h3_image'])} h3_image "
                f"({len(seen_pair_files)} payloads/sidecars/LookPC16/orthogonality verified)"
            )
    else:
        print("  skip  bank_parity        active bank directory not populated")

    # L49 cache hygiene check (when data/l49_cache/ is present)
    if L49_CACHE_DIR.is_dir():
        pts = sorted(L49_CACHE_DIR.glob("*.pt"))
        cache_errs: list[str] = []
        valid_names: set[str] = set()
        if bank_enc_digests:
            for stem, ps in pair_sets.items():
                for enc_dig in bank_enc_digests:
                    for nh in (0, 1):
                        key_raw = f"l49_v1|{enc_dig}|{ps.sha256}|{nh}"
                        dig = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
                        valid_names.add(f"{stem}__{dig}.pt")
        for pt in pts:
            m = _L49_FILE_RE.match(pt.name)
            if not m:
                cache_errs.append(f"unexpected filename in data/l49_cache/: {pt.name}")
                continue
            c_stem = m.group(1)
            if c_stem not in active_stems:
                cache_errs.append(f"orphan L49 cache for inactive stem: {pt.name}")
            elif valid_names and pt.name not in valid_names:
                cache_errs.append(f"stale L49 cache hash (does not match active TOML/encoder): {pt.name}")
        # Spot-check round-trip load of the smallest cache file
        if pts and not cache_errs:
            from control_vector import build_cmd

            smallest = min(pts, key=lambda x: x.stat().st_size)
            sm_stem = _L49_FILE_RE.match(smallest.name).group(1)  # type: ignore[union-attr]
            loaded = build_cmd._load_l49_cache(smallest, pair_sets[sm_stem], no_holds=False)
            if loaded is None:
                cache_errs.append(f"_load_l49_cache returned None on {smallest.name}")
            else:
                lp, _lh, _lc, _lw = loaded
                if len(lp) != len(pair_sets[sm_stem].pairs) or not torch.isfinite(lp[0]["enc_a"]).all():
                    cache_errs.append(f"L49 cache payload invalid in {smallest.name}")
        if cache_errs:
            errs.extend(cache_errs)
            print(f"  FAIL  l49_cache          {len(cache_errs)} error(s)")
        else:
            print(f"  ok    l49_cache          {len(pts)} cache file(s), 0 stale/orphans, spot-load ok")
    else:
        print("  skip  l49_cache          data/l49_cache/ not present")

    # Lexicon coverage check (when model2vec_h3_lexicon.safetensors is present)
    lex_path = j_lens.default_model2vec_lexicon_path()
    if lex_path.is_file():
        lex = j_lens.load_model2vec_lexicon(lex_path)
        lex_errs: list[str] = []
        if not lex or not lex.get("terms"):
            lex_errs.append("model2vec_h3_lexicon.safetensors loaded empty or invalid")
        else:
            if not lex.get("categories"):
                lex_errs.append("model2vec_h3_lexicon.safetensors loaded with empty categories list")
            t2i = lex.get("term_to_idx") or {}
            matched = [s for s in sorted(active_stems) if _stem_matches_lexicon(s, t2i)]
            cov = (len(matched) / len(active_stems)) if active_stems else 1.0
            if cov < LEXICON_COVERAGE_FLOOR:
                missing_lex = sorted(active_stems - set(matched))
                lex_errs.append(
                    f"lexicon stem coverage {len(matched)}/{len(active_stems)} ({cov:.1%}) "
                    f"< floor {LEXICON_COVERAGE_FLOOR:.0%}; unmatched={missing_lex}"
                )
            else:
                print(
                    f"  ok    lexicon_coverage   {len(matched)}/{len(active_stems)} active stems matched "
                    f"({cov:.1%}, {len(lex['terms'])} terms, {len(set(lex['categories']))} categories)"
                )
        if lex_errs:
            errs.extend(lex_errs)
            print(f"  FAIL  lexicon_coverage   {len(lex_errs)} error(s)")
    else:
        print("  skip  lexicon_coverage   model2vec_h3_lexicon.safetensors not present")

    if errs:
        for e in errs:
            print(f"  ERROR: {e}")
        return 1
    print("\nok: steering parity checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
