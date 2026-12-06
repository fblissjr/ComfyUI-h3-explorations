"""Pure-CPU cross-bus erasure de-scaffolding (`Look` top-16 visual PCs projected out of `audio` & `motion` buses).

Uses `steering/extract.py::{compute_bus_erasure_basis, project_erasure_orthogonal_to_basis}` per family
(`fl2va`, `ref2va`, `h3_image`) so `audio` and `motion` vectors stop erasing natural visual lighting/colour
dimensions while preserving `Look`-bus Regime-A erasure untouched and keeping exact `V_r V_r^T = I_r`.
"""

from __future__ import annotations

import argparse
import os
import stat
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))
from _lib import bootstrap

bootstrap(cpu=True)
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import control_vectors as cv
import j_lens
import steering.extract as sext


def _overlap_share(vr: torch.Tensor, diag: torch.Tensor, basis: torch.Tensor) -> float:
    v64 = vr.detach().to(device="cpu", dtype=torch.float64)
    d64 = diag.detach().to(device="cpu", dtype=torch.float64).flatten().clamp(0.0, 1.0)
    b64 = basis.detach().to(device="cpu", dtype=torch.float64)
    tot = float(d64.sum().item())
    if tot <= 1e-12 or b64.numel() == 0:
        return 0.0
    proj = v64 @ b64.T
    in_b = float(((proj ** 2).sum(dim=-1) * d64).sum().item())
    return in_b / tot


def de_scaffold_dir(
    vec_dir: Path,
    *,
    basis_dir: Path | None = None,
    rank: int = 16,
    target_buses: tuple[str, ...] = ("audio", "motion"),
    apply: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    src_basis_dir = basis_dir if basis_dir is not None else vec_dir
    report: dict[str, list[dict[str, Any]]] = {}

    for fam in ("fl2va", "ref2va", "h3_image"):
        look_ers: list[tuple[torch.Tensor, torch.Tensor]] = []
        for f in sorted(src_basis_dir.glob(f"*__{fam}__*.safetensors")):
            tensors, meta = cv.load_vector(f)
            if "erasure.vr" not in tensors or "erasure.diag" not in tensors:
                continue
            bus = str((meta.get("routing") or {}).get("bus", "look")).strip().lower()
            if bus == "look":
                look_ers.append((tensors["erasure.vr"], tensors["erasure.diag"]))
        if not look_ers:
            continue
        basis = sext.compute_bus_erasure_basis(look_ers, rank=rank)
        fam_rows: list[dict[str, Any]] = []

        for f in sorted(vec_dir.glob(f"*__{fam}__*.safetensors")):
            tensors, meta = cv.load_vector(f)
            if "erasure.vr" not in tensors or "erasure.diag" not in tensors:
                continue
            bus = str((meta.get("routing") or {}).get("bus", "look")).strip().lower()
            if bus not in target_buses:
                continue
            vr0 = tensors["erasure.vr"]
            dg0 = tensors["erasure.diag"]
            ov0 = _overlap_share(vr0, dg0, basis)
            res = sext.project_erasure_orthogonal_to_basis(vr0, dg0, basis)
            if res is None:
                continue
            vr1, dg1 = res
            ov1 = _overlap_share(vr1, dg1, basis)
            gram_err = float((vr1.double() @ vr1.double().T - torch.eye(vr1.shape[0], dtype=torch.float64)).abs().max().item())
            row = {
                "file": f.name,
                "stem": str(meta.get("name", f.stem.split("__")[0])),
                "bus": bus,
                "family": fam,
                "overlap_before": round(ov0, 4),
                "overlap_after": round(ov1, 6),
                "rank_before": int(vr0.shape[0]),
                "rank_after": int(vr1.shape[0]),
                "trace_before": round(float(dg0.sum().item()), 3),
                "trace_after": round(float(dg1.sum().item()), 3),
                "gram_err": round(gram_err, 9),
                "applied": False,
            }
            if apply and ov0 > 1e-4:
                tensors["erasure.vr"] = vr1
                tensors["erasure.diag"] = dg1
                qrep = meta.setdefault("quality_report", {})
                jl = qrep.get("j_lens_readout")
                if isinstance(jl, dict) and j_lens.bundle_available() and "vector.post_refiner" in tensors:
                    try:
                        jl["erasure_readout"] = j_lens.decode_erasure_payload(
                            tensors["vector.post_refiner"],
                            vr1,
                            dg1,
                            erasure_mu_d=tensors.get("erasure.mu_d"),
                            v1d_readout=jl,
                            family=fam,
                        )
                    except Exception:
                        pass
                cv.save_vector(f, tensors, meta)
                try:
                    os.chmod(f, stat.S_IMODE(f.stat().st_mode) | 0o664)
                except OSError:
                    pass
                row["applied"] = True
            fam_rows.append(row)
        report[fam] = fam_rows
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Project Look-bus top-16 visual PCs out of audio/motion erasure.vr")
    ap.add_argument("--dir", type=Path, required=True, help="Target directory of .safetensors control vectors")
    ap.add_argument("--basis-dir", type=Path, default=None, help="Directory holding Look-bus vectors (defaults to --dir)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--apply", action="store_true", help="Write de-scaffolded erasure.vr/diag back to disk (default: dry-run)")
    args = ap.parse_args()

    rep = de_scaffold_dir(args.dir, basis_dir=args.basis_dir, rank=args.rank, apply=args.apply)
    mode_lbl = "APPLIED" if args.apply else "DRY-RUN"
    total = 0
    for fam, rows in rep.items():
        print(f"\n=== [{mode_lbl}] {args.dir} family={fam} ({len(rows)} audio/motion vectors) ===")
        for r in rows:
            total += 1
            print(
                f"  [{r['bus']:6s}] {r['stem']:32s} LookPC{args.rank}: {r['overlap_before']*100:5.1f}% -> {r['overlap_after']*100:4.2f}%  "
                f"rank={r['rank_before']}->{r['rank_after']}  trace={r['trace_before']:.2f}->{r['trace_after']:.2f}  gram={r['gram_err']:.1e}"
            )
    print(f"\nTotal processed: {total} vector file(s) ({mode_lbl}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
