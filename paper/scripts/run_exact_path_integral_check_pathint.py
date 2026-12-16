#!/usr/bin/env python3
"""Exact Hobolth-Stone CTMC path-integral verification for Stage-B PathInt checkpoint on TPK1 & FOXP3."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

PAPER_SCRIPTS = Path(__file__).resolve().parent
DATA_ROOT = PAPER_SCRIPTS.parent / "data"
sys.path.insert(0, str(PAPER_SCRIPTS))

from _paper_contracts import dump_strict_json, preflight_require_paths  # noqa: E402
from run_exact_path_integral_check import evaluate_gene_cherries_pi  # noqa: E402
from run_mg94_rungs3_4 import ASSETS, load_mg94_model  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    r3_ckpt = ASSETS / "hyphaeon_gen_mg94_site_best.pt"
    pi_ckpt = ASSETS / "hyphaeon_gen_mg94_pathint_best.pt"
    preflight_require_paths(
        [("legacy_mg94_site_checkpoint", r3_ckpt), ("legacy_mg94_pathint_checkpoint", pi_ckpt)],
        script_name="run_exact_path_integral_check_pathint.py",
    )

    gen3, _, _, pi_cf3, pi_aa_cf3, Q_syn3, Q_nsyn3 = load_mg94_model(r3_ckpt, device)
    gen4, _, _, pi_cf4, _, Q_syn4, Q_nsyn4 = load_mg94_model(pi_ckpt, device)

    print("=== Running TPK1 & FOXP3 Exact Hobolth-Stone Path-Integral Check (v3_mg94_pathint) ===", flush=True)
    gammas = (0.0, 0.5, 1.0)
    tpk1_res, two_site = evaluate_gene_cherries_pi(
        "tpk1", gen3, gen4, pi_cf3, pi_aa_cf3, Q_syn3, Q_nsyn3, pi_cf4, Q_syn4, Q_nsyn4,
        device, n_bridges=64, gammas=gammas,
    )
    foxp3_res, _ = evaluate_gene_cherries_pi(
        "foxp3", gen3, gen4, pi_cf3, pi_aa_cf3, Q_syn3, Q_nsyn3, pi_cf4, Q_syn4, Q_nsyn4,
        device, n_bridges=64, gammas=gammas,
    )

    out = {
        "checkpoint": str(pi_ckpt),
        "elapsed_sec": round(time.time() - t0, 1),
        "two_site_3721_verification": two_site,
        "tpk1": tpk1_res,
        "foxp3": foxp3_res,
    }
    out_path = DATA_ROOT / "exact_path_integral_check_pathint.json"
    dump_strict_json(out, out_path)
    print(f"\nSAVED {out_path} in {out['elapsed_sec']}s", flush=True)

    for gname in ("tpk1", "foxp3"):
        s = out[gname]["all_cherries"]
        print(f"\n=== {gname.upper()} (16 cherries, {s['total_valid_sites']} sites, {s['total_diff_aa']} AA diffs) ===")
        for gk, v in s["gammas"].items():
            print(
                f"  gamma={gk}: PI d_vs_J0={v['delta_pi_vs_j0']:+7.2f} (+-{v['total_mc_se']:.2f}) "
                f"d_vs_R3={v['delta_pi_vs_r3']:+7.2f} | med_ESS={v['median_ess']:5.1f} "
                f"(mean {v['mean_ess']:4.1f}, min {v['min_ess']:4.1f}, >=10: {v['frac_ess_ge_10']*100:4.0f}%) | "
                f"PL d_vs_J0={v['delta_pl_vs_j0']:+7.2f}"
            )


if __name__ == "__main__":
    main()
