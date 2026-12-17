#!/usr/bin/env python3
"""Summarize orthogonal single-sequence OmegaFold (OmegaPLM + Geoformer; zero shared ESM-2 weights
or pretraining lineage) structure validation across unconditioned de novo stationary equilibrium draws
(s ~ pi(s)) on the 30-gene unseen (<30%-ID) mammalian benchmark plus flagship TPK1 and FOXP3 Forkhead.

Evaluates:
  1. Cross-predictor WT fold agreement between OmegaFold(WT) and ESMFold(WT) across all 30 genes
     and natively folded subsets.
  2. Purely OmegaFold-internal de novo equilibrium foldability (comparing OmegaFold(draw) against
     OmegaFold(WT) via Kabsch CA RMSD and Zhang-Skolnick TM-score, TM >= 0.70):
     - Across all 30 genes (n = 120 draws/model),
     - Across the matched 17-gene cohort (ESMFold WT pLDDT >= 75, n = 68 draws/model),
     - Across the purely OmegaFold-defined native-fold cohort (OmegaFold WT pLDDT >= 75, zero ESM usage),
     - Across flagship TPK1 (L = 243) and FOXP3 Forkhead (L = 85).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

import os

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = PAPER_DIR.parent if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir() else (PAPER_DIR.parent / "hyphaeon-gen")
ROOT = REPO_ROOT.parent
SCRATCH_DEFAULT = Path(os.environ.get("HYPHAEON_SCRATCH_DIR", str(ROOT / "hyphaeon_gen_toga" / "scratch")))

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _paper_contracts import dump_strict_json  # noqa: E402

MODEL_NAMES = [
    "Rung0_Rung1_FEL_FlatCF3x4",
    "Rung2a_K4ESM2",
    "Rung3_HyphAeon_Site",
    "Rung4_HyphAeon_SparseJ",
]


def parse_pdb_ca_and_plddt(pdb_path: Path):
    ca, bf = [], []
    for ln in pdb_path.read_text().splitlines():
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            b = float(ln[60:66])
            ca.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            bf.append(b if b > 1.5 else 100.0 * b)
    return np.array(ca, dtype=np.float64), np.array(bf, dtype=np.float64)


def kabsch_rmsd_and_tm(P: np.ndarray, Q: np.ndarray):
    L = len(Q)
    assert len(P) == L and L > 0
    P0 = P - P.mean(axis=0, keepdims=True)
    Q0 = Q - Q.mean(axis=0, keepdims=True)
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    Pa = P0 @ R.T
    d2 = np.sum((Pa - Q0) ** 2, axis=1)
    rmsd = float(np.sqrt(np.mean(d2)))
    d0 = max(1.24 * ((max(L, 16) - 15.0) ** (1.0 / 3.0)) - 1.8, 0.5)
    tm = float(np.mean(1.0 / (1.0 + d2 / (d0 * d0))))
    return rmsd, tm


def summarize_group(recs: List[dict]) -> dict:
    n = len(recs)
    if n == 0:
        return {"n": 0}

    def st(key: str):
        arr = np.array([float(r[key]) for r in recs], dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    tms = np.array([float(r["tm_score"]) for r in recs], dtype=np.float64)
    pls = np.array([float(r["mean_plddt"]) for r in recs], dtype=np.float64)
    rms = np.array([float(r["ca_rmsd"]) for r in recs], dtype=np.float64)
    out = {
        "n": n,
        "mean_plddt": st("mean_plddt"),
        "ca_rmsd": st("ca_rmsd"),
        "tm_score": st("tm_score"),
        "n_tm_ge_07": int(np.sum(tms >= 0.70)),
        "frac_tm_ge_07": float(np.mean(tms >= 0.70)),
        "n_tm_ge_05": int(np.sum(tms >= 0.50)),
        "frac_tm_ge_05": float(np.mean(tms >= 0.50)),
        "frac_plddt_ge_70": float(np.mean(pls >= 70.0)),
        "frac_rmsd_le_5": float(np.mean(rms <= 5.0)),
    }
    if "seq_identity" in recs[0]:
        out["seq_identity"] = st("seq_identity")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-dir", default=str(SCRATCH_DEFAULT))
    ap.add_argument("--out-json", default=str(PAPER_DIR / "data" / "eval_30gene_omegafold.json"))
    args = ap.parse_args()

    sc = Path(args.scratch_dir)
    of_map = json.loads((sc / "_omegafold_all_results.json").read_text())
    man30 = json.loads((sc / "_30gene_esmfold_manifest.json").read_text())
    ef30 = json.loads((ROOT / "hyphaeon_gen_toga/results_v4_overnight/eval_30gene_esmfold.json").read_text())
    dn_tf = json.loads((ROOT / "hyphaeon_gen_paper/data/v4_denovo_fold_targets.json").read_text())

    ef_by_gid = {g["gene_id"]: g for g in ef30["per_gene"]}
    wt_esmf_dir = sc / "wt_esmfold_pdbs"

    denovo_all: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}
    denovo_esmf_wt75: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}
    denovo_of_wt75: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}
    denovo_both_wt75: Dict[str, List[dict]] = {m: [] for m in MODEL_NAMES}

    wt_cross_records = []
    per_gene_out = []

    for g in man30["genes"]:
        gid = g["gene_id"]
        wt_sha = g["wt"]["sha16"]
        wt_seq = g["wt"]["seq"]
        wt_of = of_map[wt_sha]
        wt_ca_of = np.array(wt_of["ca"], dtype=np.float64)
        wt_plddt_of = float(wt_of["mean_plddt"])

        ef_g = ef_by_gid[gid]
        wt_plddt_ef = float(ef_g["wt"]["mean_plddt"])
        is_ef75 = bool(ef_g["wt"]["is_native_folded_plddt_ge_75"])
        is_of75 = wt_plddt_of >= 75.0

        cross_rmsd, cross_tm = None, None
        esmf_pdb = wt_esmf_dir / f"{wt_sha}.pdb"
        if esmf_pdb.exists():
            wt_ca_ef, _ = parse_pdb_ca_and_plddt(esmf_pdb)
            cross_rmsd, cross_tm = kabsch_rmsd_and_tm(wt_ca_of, wt_ca_ef)
            wt_cross_records.append({
                "gene_id": gid,
                "L_folded": int(g["L_folded"]),
                "omegafold_wt_plddt": wt_plddt_of,
                "esmfold_wt_plddt": wt_plddt_ef,
                "is_esmfold_wt75": is_ef75,
                "is_omegafold_wt75": is_of75,
                "cross_wt_rmsd": cross_rmsd,
                "cross_wt_tm": cross_tm,
            })

        g_models = {}
        has_all_draws = all(
            all(r["sha16"] in of_map for r in g["denovo_groups"][m])
            for m in MODEL_NAMES
        )
        if has_all_draws:
            for m in MODEL_NAMES:
                m_recs = []
                for r in g["denovo_groups"][m]:
                    r_sha = r["sha16"]
                    r_seq = r["seq"]
                    r_of = of_map[r_sha]
                    r_ca = np.array(r_of["ca"], dtype=np.float64)
                    rmsd, tm = kabsch_rmsd_and_tm(r_ca, wt_ca_of)
                    seq_id = float(sum(a == b for a, b in zip(r_seq, wt_seq)) / len(wt_seq))
                    entry = {
                        "gene_id": gid,
                        "sample_idx": int(r["sample_idx"]),
                        "sha16": r_sha,
                        "seq_identity": seq_id,
                        "mean_plddt": float(r_of["mean_plddt"]),
                        "ca_rmsd": rmsd,
                        "tm_score": tm,
                    }
                    m_recs.append(entry)
                    denovo_all[m].append(entry)
                    if is_ef75:
                        denovo_esmf_wt75[m].append(entry)
                    if is_of75:
                        denovo_of_wt75[m].append(entry)
                    if is_ef75 and is_of75:
                        denovo_both_wt75[m].append(entry)
                g_models[m] = summarize_group(m_recs)

        per_gene_out.append({
            "gene_idx": int(g["gene_idx"]),
            "gene_id": gid,
            "L_core": int(g["L_core"]),
            "L_folded": int(g["L_folded"]),
            "omegafold_wt_plddt": wt_plddt_of,
            "esmfold_wt_plddt": wt_plddt_ef,
            "is_omegafold_wt_plddt_ge_75": is_of75,
            "is_esmfold_wt_plddt_ge_75": is_ef75,
            "cross_wt_rmsd_vs_esmfold": cross_rmsd,
            "cross_wt_tm_vs_esmfold": cross_tm,
            "denovo_summary": g_models,
        })

    # Flagship TPK1 and FOXP3 Forkhead de novo records from v4_denovo_fold_targets.json
    flagship_out = {}
    for fg_name, fg_rec in dn_tf["denovo_records"].items():
        wt_sha = fg_rec["wt"]["sha16"]
        wt_seq = fg_rec["wt"]["seq"]
        wt_of = of_map[wt_sha]
        wt_ca = np.array(wt_of["ca"], dtype=np.float64)
        fg_entry = {
            "L": len(wt_seq),
            "omegafold_wt_plddt": float(wt_of["mean_plddt"]),
            "groups": {},
        }
        for grp_k, grp_list in fg_rec.items():
            if grp_k == "wt" or not isinstance(grp_list, list):
                continue
            g_items = []
            for idx_s, srec in enumerate(grp_list):
                s_sha = srec["sha16"]
                s_seq = srec["seq"]
                s_of = of_map[s_sha]
                s_ca = np.array(s_of["ca"], dtype=np.float64)
                rmsd, tm = kabsch_rmsd_and_tm(s_ca, wt_ca)
                seq_id = float(sum(a == b for a, b in zip(s_seq, wt_seq)) / len(wt_seq))
                g_items.append({
                    "sample_idx": idx_s,
                    "sha16": s_sha,
                    "seq_identity": seq_id,
                    "mean_plddt": float(s_of["mean_plddt"]),
                    "ca_rmsd": rmsd,
                    "tm_score": tm,
                })
            fg_entry["groups"][grp_k] = summarize_group(g_items)
        flagship_out[fg_name] = fg_entry

    wt_ef75_cross = [x for x in wt_cross_records if x["is_esmfold_wt75"]]
    wt_of75_cross = [x for x in wt_cross_records if x["is_omegafold_wt75"]]

    payload = {
        "benchmark": "30_gene_unseen_lt30pct_id_orthogonal_omegafold_single_sequence",
        "omegafold_model": "OmegaFold_release1 (OmegaPLM + Geoformer, single-sequence, zero ESM-2 shared weights)",
        "n_genes_total": len(per_gene_out),
        "n_genes_esmfold_wt_plddt_ge_75": sum(1 for g in per_gene_out if g["is_esmfold_wt_plddt_ge_75"]),
        "n_genes_omegafold_wt_plddt_ge_75": sum(1 for g in per_gene_out if g["is_omegafold_wt_plddt_ge_75"]),
        "n_genes_both_wt_plddt_ge_75": sum(1 for g in per_gene_out if g["is_esmfold_wt_plddt_ge_75"] and g["is_omegafold_wt_plddt_ge_75"]),
        "wt_cross_predictor_agreement": {
            "all_30_genes_mean_tm": float(np.mean([x["cross_wt_tm"] for x in wt_cross_records])) if wt_cross_records else None,
            "esmfold_wt75_mean_tm": float(np.mean([x["cross_wt_tm"] for x in wt_ef75_cross])) if wt_ef75_cross else None,
            "esmfold_wt75_median_tm": float(np.median([x["cross_wt_tm"] for x in wt_ef75_cross])) if wt_ef75_cross else None,
            "omegafold_wt75_mean_tm": float(np.mean([x["cross_wt_tm"] for x in wt_of75_cross])) if wt_of75_cross else None,
            "omegafold_wt75_median_tm": float(np.median([x["cross_wt_tm"] for x in wt_of75_cross])) if wt_of75_cross else None,
        },
        "denovo_stationary_all_30_genes": {m: summarize_group(denovo_all[m]) for m in MODEL_NAMES},
        "denovo_stationary_matched_esmfold_wt_plddt_ge_75": {m: summarize_group(denovo_esmf_wt75[m]) for m in MODEL_NAMES},
        "denovo_stationary_pure_omegafold_wt_plddt_ge_75": {m: summarize_group(denovo_of_wt75[m]) for m in MODEL_NAMES},
        "denovo_stationary_both_wt_plddt_ge_75": {m: summarize_group(denovo_both_wt75[m]) for m in MODEL_NAMES},
        "flagship_tpk1_and_foxp3_forkhead": flagship_out,
        "per_gene": per_gene_out,
    }
    dump_strict_json(payload, Path(args.out_json))
    print(json.dumps({k: v for k, v in payload.items() if k != "per_gene"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
