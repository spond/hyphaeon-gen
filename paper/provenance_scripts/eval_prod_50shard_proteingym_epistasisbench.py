#!/usr/bin/env python3
"""Production 50-Shard Benchmark Suite (Part B):
All 69 ProteinGym v1.3 Multi-Mutant Assays (1,840,084 variants) & All 50 EpistasisBench Domains (50,812 doubles).

Evaluates head-to-head with ZERO per-assay oracle metadata flags (`0` `--observation-link` flags):
  1. Raw Zero-Shot Models:
     - `rung2a_esm2`: K=4 Dispersed ESM-2 (`beta_0 * w_esm`)
     - `rung3_site`: HyphAeon-Gen v4 Rung 3 (`w_site`)
     - `rank4_50shard_raw`: Rung 4 Pure-Pairwise Sparse-J Rank-4 (50-shard production)
     - `rank6_50shard_raw`: Rung 4 Unified Distilled Pure-Pairwise Sparse-J Rank-6 (50-shard production)
  2. 100% Blind, Zero-Assay-Flag ACL Empirical-Bayes Variant Scoring (`observation_link = "identity"` on ALL 69 assays):
     - `rank4_50shard_blind_acl_eb`: Rank-4 + ACL inverse-Simpson EB + Potts-gauge-invariant `(2/k)` contact-WT unary damping at `k >= 3`
     - `rank6_50shard_blind_acl_eb`: Rank-6 + ACL inverse-Simpson EB + Potts-gauge-invariant `(2/k)` contact-WT unary damping at `k >= 3`
     - `rank6_50shard_blind_acl_eb_no_2overk`: Ablation of `(2/k)` damping at `k >= 3` on Rank-6

Outputs strict RFC-8259 JSON (`allow_nan=False`).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR / "local_hyphaeon_repo" / "src"))

from hyphaeon_gen.inference import prepare_alignment_bundle  # noqa: E402
from hyphaeon_gen.primitives import AA_TO_IDX  # noqa: E402
from hyphaeon_gen.rung5 import (  # noqa: E402
    compute_acl_effective_polymorphism,
    hierarchical_selection_balanced_bootstrap,
)
from hyphaeon_gen.sparsej import SparseJRung4Head  # noqa: E402
from rank6_distill_primitives import (  # noqa: E402
    SparseJRung4Rank6Head,
    install_numpy_pickle_shim,
)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    r = float(spearmanr(x, y).correlation)
    return 0.0 if (not math.isfinite(r)) else r


def safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(labels) < 4:
        return 0.5
    n_pos = int(np.sum(labels))
    if n_pos == 0 or n_pos == len(labels) or float(np.std(scores)) < 1e-12:
        return 0.5
    v = float(roc_auc_score(labels, scores))
    return 0.5 if (not math.isfinite(v)) else v


def sanitize_for_strict_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float encountered before JSON serialization: {fv!r}")
        return fv
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def dump_strict_json(payload: Any, out_path: Path) -> None:
    clean = sanitize_for_strict_json(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.parent / f".tmp_{os.getpid()}_{out_path.name}"
    tmp_p.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_p, out_path)


def build_landscape_tables(
    L: int,
    wt_aa: np.ndarray,
    es_p: np.ndarray,
    ed_p: np.ndarray,
    ef_p: np.ndarray,
    alpha_np: np.ndarray,
    u_np: np.ndarray,
    rho_np: np.ndarray,
    w_r3_np: np.ndarray,
    eff_poly_shared: np.ndarray,
    obs_frac: np.ndarray,
    aa_ent: np.ndarray,
) -> dict:
    """Precompute O(1) lookup tables for exact Raw Rung 4 AND 100% Blind ACL-EB + (2/k) contact-WT unary damping."""
    w_unary = rho_np[:, None] * w_r3_np
    pair_map: Dict[Tuple[int, int], np.ndarray] = {}

    for k in range(len(es_p)):
        i, j = int(es_p[k]), int(ed_p[k])
        if i < j:
            av = alpha_np[k]
            if float(np.sum(np.abs(av))) > 0.0:
                jm = np.einsum("r,ra,rb->ab", av, u_np[i], u_np[j])
                if float(np.linalg.norm(jm)) > 0.0:
                    pair_map[(i, j)] = jm
                    pair_map[(j, i)] = jm.T

    # Effective single-mutant Rung 4 field w_eff[i, a] = rho_i * w_r3[i, a] + sum_{j != i} J_{ij}[a, wt_j]
    # AND conserved-contact uniform-gauge WT-column shift (matching rung4b.py line 192 cons_w & rung5.py line 323):
    w_eff = w_unary.copy()
    added_contact_wt_unary = np.zeros((L, 20), dtype=np.float64)
    added_unweighted_wt_unary = np.zeros((L, 20), dtype=np.float64)
    cp_map: Dict[Tuple[int, int], float] = {}
    for k in range(len(es_p)):
        i, j = int(es_p[k]), int(ed_p[k])
        if i < j:
            cp_map[(i, j)] = max(float(ef_p[k, 0]), 0.0)

    for (i, j), jm in pair_map.items():
        if i < j:
            wi, wj = int(wt_aa[i]), int(wt_aa[j])
            w_eff[i] += jm[:, wj]
            w_eff[j] += jm[wi, :]
            jg = jm - jm.mean(axis=1, keepdims=True) - jm.mean(axis=0, keepdims=True) + jm.mean()
            di = jg[:, wj] - jg[wi, wj]
            dj = jg[wi, :] - jg[wi, wj]
            cp_v = cp_map.get((i, j), 0.0)
            cov_w = math.sqrt(max(float(obs_frac[i] * obs_frac[j]), 0.0))
            cons_w = cp_v * cov_w * math.exp(-0.5 * float(aa_ent[i] + aa_ent[j]))
            added_contact_wt_unary[i] += cons_w * di
            added_contact_wt_unary[j] += cons_w * dj
            added_unweighted_wt_unary[i] += di
            added_unweighted_wt_unary[j] += dj

    return {
        "w_unary": w_unary,
        "w_eff": w_eff,
        "pair_map": pair_map,
        "added_wt_unary": added_contact_wt_unary,
        "added_unweighted_wt_unary": added_unweighted_wt_unary,
        "eff_poly": eff_poly_shared,
        "n_active_undir_edges": len(pair_map) // 2,
    }


def score_assay_all_models(
    pos_1based: np.ndarray,
    wt_aa: np.ndarray,
    w_r2a: np.ndarray,
    w_r3: np.ndarray,
    t4: dict,
    t6: dict,
    mut_strings: List[str],
    eb_prior_k: float = 4.0,
) -> dict:
    """Score all variants in an assay simultaneously across R2a, R3, Raw R4/R6, and 100% Blind ACL-EB R4/R6."""
    pos_to_idx = {int(p): idx for idx, p in enumerate(pos_1based.tolist())}
    n_m = len(mut_strings)

    s_r2a = np.zeros(n_m, dtype=np.float64)
    s_r3 = np.zeros(n_m, dtype=np.float64)
    s_r4_raw = np.zeros(n_m, dtype=np.float64)
    s_r6_raw = np.zeros(n_m, dtype=np.float64)
    dde_r4 = np.zeros(n_m, dtype=np.float64)
    dde_r6 = np.zeros(n_m, dtype=np.float64)
    s_r4_eb = np.zeros(n_m, dtype=np.float64)
    s_r4_eb_nodamp = np.zeros(n_m, dtype=np.float64)
    s_r6_eb = np.zeros(n_m, dtype=np.float64)
    s_r6_eb_nodamp = np.zeros(n_m, dtype=np.float64)
    s_r6_eb_unw_damp = np.zeros(n_m, dtype=np.float64)
    depths = np.zeros(n_m, dtype=np.int32)

    weff4, pm4, add4, ep4 = t4["w_eff"], t4["pair_map"], t4["added_wt_unary"], t4["eff_poly"]
    weff6, pm6, add6, add6_unw, ep6 = (
        t6["w_eff"],
        t6["pair_map"],
        t6["added_wt_unary"],
        t6["added_unweighted_wt_unary"],
        t6["eff_poly"],
    )

    # Precompute d1_r2a, d1_r3, d1_r4, d1_r6 relative to wt_aa [L, 20]
    L = len(wt_aa)
    ar_L = np.arange(L)
    d1_2a_mat = w_r2a - w_r2a[ar_L, wt_aa][:, None]
    d1_r3_mat = w_r3 - w_r3[ar_L, wt_aa][:, None]
    d1_r4_mat = weff4 - weff4[ar_L, wt_aa][:, None]
    d1_r6_mat = weff6 - weff6[ar_L, wt_aa][:, None]

    # Precompute 1 - lam_i(k) for k = 1..64 -> [65, L]
    max_k_cache = 64
    one_minus_lam4 = np.zeros((max_k_cache + 1, L), dtype=np.float64)
    one_minus_lam6 = np.zeros((max_k_cache + 1, L), dtype=np.float64)
    for kd in range(1, max_k_cache + 1):
        dp = float(max(0, kd - 2) ** 2) * 4.0
        lam4 = 0.25 + 0.75 * ((ep4 + dp) / (ep4 + dp + eb_prior_k))
        lam6 = 0.25 + 0.75 * ((ep6 + dp) / (ep6 + dp + eb_prior_k))
        one_minus_lam4[kd] = 1.0 - lam4
        one_minus_lam6[kd] = 1.0 - lam6

    for mi, mstr in enumerate(mut_strings):
        parts = [p.strip() for p in mstr.split(":") if p.strip()]
        parsed: List[Tuple[int, int, int]] = []
        ok = True
        for p in parts:
            p_num = int(p[1:-1])
            dst_aa = AA_TO_IDX.get(p[-1], -1)
            idx = pos_to_idx.get(p_num, -1)
            if idx < 0 or dst_aa < 0:
                ok = False
                break
            parsed.append((idx, int(wt_aa[idx]), dst_aa))
        if not ok or not parsed:
            continue

        kd = len(parsed)
        depths[mi] = kd
        kd_c = min(kd, max_k_cache)
        oml4 = one_minus_lam4[kd_c]
        oml6 = one_minus_lam6[kd_c]
        if kd > max_k_cache:
            dp = float((kd - 2) ** 2) * 4.0
            oml4 = 1.0 - (0.25 + 0.75 * ((ep4 + dp) / (ep4 + dp + eb_prior_k)))
            oml6 = 1.0 - (0.25 + 0.75 * ((ep6 + dp) / (ep6 + dp + eb_prior_k)))

        u2a = 0.0
        u3 = 0.0
        u4 = 0.0
        u6 = 0.0
        ebc4 = 0.0
        ebc6 = 0.0
        au4 = 0.0
        au6 = 0.0
        au6_unw = 0.0

        for idx, _, ba in parsed:
            v2a = float(d1_2a_mat[idx, ba])
            v3 = float(d1_r3_mat[idx, ba])
            v4 = float(d1_r4_mat[idx, ba])
            v6 = float(d1_r6_mat[idx, ba])
            u2a += v2a
            u3 += v3
            u4 += v4
            u6 += v6
            ebc4 += float(oml4[idx]) * (v2a - v4)
            ebc6 += float(oml6[idx]) * (v2a - v6)
            if kd >= 3:
                au4 += float(add4[idx, ba])
                au6 += float(add6[idx, ba])
                au6_unw += float(add6_unw[idx, ba])

        epi4 = 0.0
        epi6 = 0.0
        if kd >= 2:
            for a_i in range(kd - 1):
                i, wi, bi = parsed[a_i]
                for b_i in range(a_i + 1, kd):
                    j, wj, bj = parsed[b_i]
                    jm4 = pm4.get((i, j))
                    if jm4 is not None:
                        epi4 += float(jm4[bi, bj] - jm4[bi, wj] - jm4[wi, bj] + jm4[wi, wj])
                    jm6 = pm6.get((i, j))
                    if jm6 is not None:
                        epi6 += float(jm6[bi, bj] - jm6[bi, wj] - jm6[wi, bj] + jm6[wi, wj])

        tot4 = u4 + epi4
        tot6 = u6 + epi6
        s_r2a[mi] = u2a
        s_r3[mi] = u3
        s_r4_raw[mi] = tot4
        s_r6_raw[mi] = tot6
        dde_r4[mi] = epi4
        dde_r6[mi] = epi6

        damp_mult = ((2.0 / float(kd)) - 1.0) if kd >= 3 else 0.0
        s_r4_eb_nodamp[mi] = tot4 + ebc4
        s_r4_eb[mi] = tot4 + ebc4 + damp_mult * au4
        s_r6_eb_nodamp[mi] = tot6 + ebc6
        s_r6_eb[mi] = tot6 + ebc6 + damp_mult * au6
        s_r6_eb_unw_damp[mi] = tot6 + ebc6 + damp_mult * au6_unw

    return {
        "depths": depths,
        "rung2a_esm2": s_r2a,
        "rung3_site": s_r3,
        "rank4_50shard_raw": s_r4_raw,
        "rank6_50shard_raw": s_r6_raw,
        "dde_rank4": dde_r4,
        "dde_rank6": dde_r6,
        "rank4_50shard_blind_acl_eb": s_r4_eb,
        "rank4_50shard_blind_acl_eb_no_2overk": s_r4_eb_nodamp,
        "rank6_50shard_blind_acl_eb": s_r6_eb,
        "rank6_50shard_blind_acl_eb_no_2overk": s_r6_eb_nodamp,
        "rank6_50shard_blind_acl_eb_unweighted_2overk": s_r6_eb_unw_damp,
    }


def aggregate_proteingym_cohort(assay_rows: List[dict], model_key: str) -> dict:
    """Compute exact ProteinGym cohort metrics matching `rung4b_rung5_ablation_summary.json` conventions."""
    if not assay_rows:
        return {}

    # 1) Selection-Balanced: Selection_Type -> UniProt_ID -> assay
    by_sel_up: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    # 2) Official ProteinGym UniProt-Avg: (UniProt_ID, Selection_Type) -> assay
    by_upsel: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    # 3) Pure UniProt_ID average: UniProt_ID -> assay
    by_up_pure: Dict[str, List[float]] = defaultdict(list)

    depth_keys = ("d1", "d2", "d3", "d4", "d5p")
    by_upsel_depth: Dict[str, Dict[Tuple[str, str], List[float]]] = {dk: defaultdict(list) for dk in depth_keys}

    for r in assay_rows:
        m = r["models"][model_key]
        sp = float(m["sp_all"])
        st = str(r["Selection_Type"])
        up = str(r["UniProt_ID"])
        by_sel_up[st][up].append(sp)
        by_upsel[(up, st)].append(sp)
        by_up_pure[up].append(sp)
        for dk in depth_keys:
            v_d = m.get(f"sp_{dk}")
            if v_d is not None:
                by_upsel_depth[dk][(up, st)].append(float(v_d))

    by_sel_means = {
        st: float(np.mean([np.mean(vals) for vals in up_map.values()]))
        for st, up_map in sorted(by_sel_up.items())
    }
    sel_bal = float(np.mean(list(by_sel_means.values())))
    uniprot_avg = float(np.mean([np.mean(v) for v in by_upsel.values()]))
    uniprot_pure_avg = float(np.mean([np.mean(v) for v in by_up_pure.values()]))
    flat_assay_avg = float(np.mean([float(r["models"][model_key]["sp_all"]) for r in assay_rows]))

    out = {
        "n_pg_assays": len(assay_rows),
        "n_uniprot_selection_groups": len(by_upsel),
        "n_unique_uniprots": len(by_up_pure),
        "pg_selection_balanced_sp": round(sel_bal, 5),
        "pg_uniprot_avg_sp": round(uniprot_avg, 5),
        "pg_uniprot_pure66_avg_sp": round(uniprot_pure_avg, 5),
        "pg_flat_assay_avg_sp": round(flat_assay_avg, 5),
        "by_selection_type": {k: round(v, 5) for k, v in by_sel_means.items()},
    }
    for dk, label in (("d1", "pg_depth1_sp"), ("d2", "pg_depth2_sp"), ("d3", "pg_depth3_sp"), ("d4", "pg_depth4_sp"), ("d5p", "pg_depth5p_sp")):
        gmap = by_upsel_depth[dk]
        out[label] = round(float(np.mean([np.mean(v) for v in gmap.values()])), 5) if gmap else 0.0
        out[f"n_groups_{dk}"] = len(gmap)
    return out


def domain_paired_bootstrap(
    eb_rows: List[dict],
    col_a: str,
    col_b: str,
    n_boot: int = 5000,
    seed: int = 20261218,
) -> dict:
    a = np.array([float(r[col_a]) for r in eb_rows], dtype=np.float64)
    b = np.array([float(r[col_b]) for r in eb_rows], dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n, size=(n_boot, n))
    ma = np.mean(a[picks], axis=1)
    mb = np.mean(b[picks], axis=1)
    md = ma - mb
    return {
        "n_domains": n,
        "estimate_a": round(float(np.mean(a)), 5),
        "ci95_a": [round(float(np.percentile(ma, 2.5)), 5), round(float(np.percentile(ma, 97.5)), 5)],
        "estimate_b": round(float(np.mean(b)), 5),
        "ci95_b": [round(float(np.percentile(mb, 2.5)), 5), round(float(np.percentile(mb, 97.5)), 5)],
        "delta_a_minus_b": round(float(np.mean(a - b)), 5),
        "delta_ci95": [round(float(np.percentile(md, 2.5)), 5), round(float(np.percentile(md, 97.5)), 5)],
        "prob_a_gt_b": round(float(np.mean(md > 0.0)), 4),
    }


def uniprot_paired_bootstrap(
    assay_rows: List[dict],
    model_a: str,
    model_b: str,
    n_boot: int = 5000,
    seed: int = 20261219,
) -> dict:
    """Two-stage (UniProt_ID, Selection_Type) -> assay 5,000-rep bootstrap for UniProt-Avg Spearman."""
    groups: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    for r in assay_rows:
        va = float(r["models"][model_a]["sp_all"])
        vb = float(r["models"][model_b]["sp_all"])
        groups[(str(r["UniProt_ID"]), str(r["Selection_Type"]))].append((va, vb))
    gkeys = sorted(groups.keys())
    G = len(gkeys)
    rng = np.random.default_rng(seed)
    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_d = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        gp = rng.integers(0, G, size=G)
        sa, sd = 0.0, 0.0
        for gi in gp:
            al = groups[gkeys[int(gi)]]
            ap = rng.integers(0, len(al), size=len(al))
            ma = sum(al[int(ai)][0] for ai in ap) / len(al)
            mb = sum(al[int(ai)][1] for ai in ap) / len(al)
            sa += ma
            sd += (ma - mb)
        boot_a[bi] = sa / G
        boot_d[bi] = sd / G
    pt_a = float(np.mean([np.mean([x[0] for x in groups[k]]) for k in gkeys]))
    pt_b = float(np.mean([np.mean([x[1] for x in groups[k]]) for k in gkeys]))
    return {
        "n_groups": G,
        "estimate": round(pt_a, 5),
        "ci95_low": round(float(np.percentile(boot_a, 2.5)), 5),
        "ci95_high": round(float(np.percentile(boot_a, 97.5)), 5),
        "baseline_estimate": round(pt_b, 5),
        "delta_vs_baseline": round(pt_a - pt_b, 5),
        "delta_ci95_low": round(float(np.percentile(boot_d, 2.5)), 5),
        "delta_ci95_high": round(float(np.percentile(boot_d, 97.5)), 5),
        "prob_gt_baseline": round(float(np.mean(boot_d > 0.0)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=str, default=str(THIS_DIR / "local_bench_inputs" / "experiments"))
    ap.add_argument("--dms-zip", type=str, default=str(THIS_DIR / "local_bench_inputs" / "DMS_ProteinGym_substitutions.zip"))
    ap.add_argument("--bench-cache-pt", type=str, default=str(THIS_DIR / "local_bench_k4_r3_cache.pt"))
    ap.add_argument("--rank4-ckpt", type=str, default=str(THIS_DIR / "local_ckpts" / "hyphaeon_gen_v4_rung4_sparsej_best.pt"))
    ap.add_argument("--rank6-ckpt", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--device", type=str, default="")
    args = ap.parse_args()

    t_start = time.perf_counter()
    install_numpy_pickle_shim()
    dev = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Evaluating All 69 ProteinGym Assays & 50 EpistasisBench Domains on {dev} ===", flush=True)

    c4_raw = torch.load(args.rank4_ckpt, map_location="cpu", weights_only=False)
    c6_raw = torch.load(args.rank6_ckpt, map_location="cpu", weights_only=False)
    beta_0 = float(c6_raw.get("calib", c4_raw["calib"])["beta_0"])
    r4_cfg = c4_raw["r4_cfg"]
    r6_cfg = c6_raw["r4_cfg"]

    r4_head_4 = SparseJRung4Head(
        in_dim=int(r4_cfg["in_dim"]),
        node_dim=int(r4_cfg.get("node_dim", 64)),
        edge_feat_dim=int(r4_cfg.get("edge_feat_dim", 6)),
        rank=int(r4_cfg.get("rank", 4)),
        init_gate_bias=float(r4_cfg.get("init_gate_bias", 0.25)),
    ).to(dev)
    r4_head_4.load_state_dict(c4_raw["r4_state_dict"], strict=True)
    r4_head_4.eval()

    r4_head_6 = SparseJRung4Rank6Head(
        in_dim=int(r6_cfg["in_dim"]),
        node_dim=int(r6_cfg.get("node_dim", 64)),
        edge_feat_dim=int(r6_cfg.get("edge_feat_dim", 6)),
        rank=int(r6_cfg.get("rank", 6)),
        init_gate_bias=float(r6_cfg.get("init_gate_bias", 0.25)),
    ).to(dev)
    r4_head_6.load_state_dict(c6_raw["r4_state_dict"], strict=True)
    r4_head_6.eval()

    bench_dir = Path(args.bench_dir)
    pg_csv = bench_dir / "proteingym" / "data" / "proteingym_69_per_assay_by_rung.csv"
    eb_csv = bench_dir / "proteingym" / "data" / "epistasisbench_50_per_domain_by_rung.csv"
    aln_dir = bench_dir / "proteingym" / "data" / "alignments"
    pg_meta_rows = list(csv.DictReader(pg_csv.open("r", encoding="utf-8")))
    eb_meta_rows = list(csv.DictReader(eb_csv.open("r", encoding="utf-8")))
    eb_meta_by_dms = {r["DMS_id"]: r for r in eb_meta_rows}

    precache_map: Dict[str, dict] = torch.load(args.bench_cache_pt, map_location="cpu", weights_only=False)
    aln_stems = sorted(precache_map.keys())
    assert len(aln_stems) == 66, f"Expected 66 targets in {args.bench_cache_pt}, got {len(aln_stems)}"

    # Warmup MPS kernels on 3 targets so single-pass latency reflects true steady-state Metal execution
    with torch.inference_mode():
        for w_tid in aln_stems[:3]:
            ent_w = precache_map[w_tid]
            sf_w = ent_w["site_feat"].float().to(dev)
            w_w = ent_w["w_site"].float().to(dev)
            pi_w = ent_w["pi_site"].float().to(dev)
            es_w = torch.from_numpy(ent_w["es_p"]).long().to(dev)
            ed_w = torch.from_numpy(ent_w["ed_p"]).long().to(dev)
            ef_w = torch.from_numpy(ent_w["ef_p"]).float().to(dev)
            _ = r4_head_4(sf_w, es_w, ed_w, ef_w, pi_site=pi_w)
            _ = r4_head_6(sf_w, es_w, ed_w, ef_w, pi_site=pi_w, w_site=w_w)
        if dev.type == "mps":
            torch.mps.synchronize()

    # Precompute landscapes + ACL effective polymorphism across all 66 targets & measure MPS inference latency
    target_landscapes: Dict[str, dict] = {}
    lat_r4_ms: List[float] = []
    lat_r6_ms: List[float] = []
    b1b_r4_list: List[float] = []
    b1b_r6_list: List[float] = []

    print(f"Precomputing Rank-4 & Rank-6 landscapes across all {len(aln_stems)} targets...", flush=True)
    for tid in aln_stems:
        ent = precache_map[tid]
        L = int(ent["L"])
        fa_p = aln_dir / f"{tid}.fasta"
        nw_p = aln_dir / f"{tid}.nwk"
        bnd = prepare_alignment_bundle(str(fa_p), str(nw_p) if nw_p.exists() else None, gene_id=tid)
        enc_aas = bnd["enc_aas"]
        eff_poly_raw = compute_acl_effective_polymorphism(
            enc_aas, dist_mat=bnd["dist_mat"], enc_codons=bnd["enc_codons"]
        )
        n_taxa = max(1, int(enc_aas.shape[1]))
        obs_frac = np.zeros(L, dtype=np.float64)
        aa_ent = np.zeros(L, dtype=np.float64)
        for ii in range(L):
            valid_col = enc_aas[ii][enc_aas[ii] < 20]
            obs_frac[ii] = float(len(valid_col)) / float(n_taxa)
            if len(valid_col) > 1:
                cnts = np.bincount(valid_col, minlength=20).astype(np.float64)
                p_col = cnts[cnts > 0] / float(len(valid_col))
                aa_ent[ii] = float(-np.sum(p_col * np.log(p_col)))

        sf_t = ent["site_feat"].float().to(dev)
        w_t = ent["w_site"].float().to(dev)
        pi_t = ent["pi_site"].float().to(dev)
        es_p, ed_p, ef_p = ent["es_p"], ent["ed_p"], ent["ef_p"]
        deg_c_struct = np.zeros(L, dtype=np.float64)
        for k_e in range(len(es_p)):
            u_e, v_e = int(es_p[k_e]), int(ed_p[k_e])
            if u_e < v_e:
                cp_e = max(float(ef_p[k_e, 0]), 0.0)
                deg_c_struct[u_e] += cp_e
                deg_c_struct[v_e] += cp_e
        eff_poly_shared = np.maximum(eff_poly_raw * (1.0 - 0.40 * np.exp(-0.5 * deg_c_struct)), 0.0)
        es_t = torch.from_numpy(es_p).long().to(dev)
        ed_t = torch.from_numpy(ed_p).long().to(dev)
        ef_t = torch.from_numpy(ef_p).float().to(dev)

        with torch.inference_mode():
            if dev.type == "mps":
                torch.mps.synchronize()
            t0_4 = time.perf_counter()
            h4 = r4_head_4(sf_t, es_t, ed_t, ef_t, pi_site=pi_t)
            if dev.type == "mps":
                torch.mps.synchronize()
            ms4 = (time.perf_counter() - t0_4) * 1000.0

            t0_6 = time.perf_counter()
            h6 = r4_head_6(sf_t, es_t, ed_t, ef_t, pi_site=pi_t, w_site=w_t)
            if dev.type == "mps":
                torch.mps.synchronize()
            ms6 = (time.perf_counter() - t0_6) * 1000.0

        lat_r4_ms.append(ms4)
        lat_r6_ms.append(ms6)

        # Bucket 1b conserved 3D contact recall on this target
        pi_clean = pi_t / torch.clamp(pi_t.sum(dim=-1, keepdim=True), min=1e-12)
        pur = (pi_clean * pi_clean).sum(dim=-1)
        b1b_mask = (es_t < ed_t) & (ef_t[:, 0] >= 0.50) & ((pur[es_t] * pur[ed_t]) >= 0.70)
        if bool(b1b_mask.any()):
            act4 = (h4["alpha_e"].abs().sum(dim=-1) > 0) & (h4["fro_e"] > 0.05)
            act6 = (h6["alpha_e"].abs().sum(dim=-1) > 0) & (h6["fro_e"] > 0.05)
            b1b_r4_list.append(float(act4[b1b_mask].float().mean().item()))
            b1b_r6_list.append(float(act6[b1b_mask].float().mean().item()))

        w_r3_np = ent["w_site"].numpy().astype(np.float64)
        w_esm_np = ent["site_feat"][:, 768:788].numpy().astype(np.float64)
        w_r2a_np = beta_0 * w_esm_np
        wt_aa = ent["ref_aa"]

        t4_tab = build_landscape_tables(
            L, wt_aa, es_p, ed_p, ef_p,
            h4["alpha_e"].cpu().numpy().astype(np.float64),
            h4["u_fac"].cpu().numpy().astype(np.float64),
            h4["rho_i"].cpu().numpy().astype(np.float64),
            w_r3_np, eff_poly_shared, obs_frac, aa_ent,
        )
        t6_tab = build_landscape_tables(
            L, wt_aa, es_p, ed_p, ef_p,
            h6["alpha_e"].cpu().numpy().astype(np.float64),
            h6["u_fac"].cpu().numpy().astype(np.float64),
            h6["rho_i"].cpu().numpy().astype(np.float64),
            w_r3_np, eff_poly_shared, obs_frac, aa_ent,
        )
        target_landscapes[tid] = {
            "L": L,
            "pos_1based": ent["orig_codon_pos_1based"],
            "wt_aa": wt_aa,
            "w_r2a": w_r2a_np,
            "w_r3": w_r3_np,
            "t4": t4_tab,
            "t6": t6_tab,
            "head_ms_r4": ms4,
            "head_ms_r6": ms6,
        }

    # Resolve target_id for each of the 69 ProteinGym assays
    def resolve_tid(dms_id: str, uniprot_id: str) -> str:
        if dms_id in eb_meta_by_dms:
            return eb_meta_by_dms[dms_id]["target_id"]
        cands = [s for s in aln_stems if s.startswith(uniprot_id + "_L")]
        assert cands, f"No alignment target found for {dms_id} ({uniprot_id})"
        return sorted(cands, key=len)[0]

    zf = zipfile.ZipFile(args.dms_zip)
    model_names = (
        "rung2a_esm2",
        "rung3_site",
        "rank4_50shard_raw",
        "rank6_50shard_raw",
        "rank4_50shard_blind_acl_eb",
        "rank4_50shard_blind_acl_eb_no_2overk",
        "rank6_50shard_blind_acl_eb",
        "rank6_50shard_blind_acl_eb_no_2overk",
        "rank6_50shard_blind_acl_eb_unweighted_2overk",
    )

    pg_assay_results: List[dict] = []
    eb_domain_results: List[dict] = []
    non_tsub_results: List[dict] = []
    total_variants_scored = 0
    total_eb_doubles_scored = 0

    print(f"Scoring all {len(pg_meta_rows)} ProteinGym multi-mutant assays...", flush=True)
    for idx_a, row in enumerate(pg_meta_rows):
        dms_id = row["DMS_id"]
        up_id = row["UniProt_ID"]
        sel_type = row["Selection_Type"]
        taxon = row["Taxon"]
        sp_tag = row["split"]
        w2_tag = row["wave2_split"]
        tid = resolve_tid(dms_id, up_id)
        tl = target_landscapes[tid]

        csv_bytes = zf.read(f"DMS_ProteinGym_substitutions/{dms_id}.csv").decode("utf-8")
        vrows = list(csv.DictReader(io.StringIO(csv_bytes)))
        muts_all = [r["mutant"] for r in vrows]
        y_all = np.array([float(r["DMS_score"]) for r in vrows], dtype=np.float64)
        total_variants_scored += len(y_all)

        sc = score_assay_all_models(
            tl["pos_1based"], tl["wt_aa"], tl["w_r2a"], tl["w_r3"], tl["t4"], tl["t6"], muts_all
        )
        dep = sc["depths"]
        m_d1 = dep == 1
        m_d2 = dep == 2
        m_d3 = dep == 3
        m_d4 = dep == 4
        m_d5p = dep >= 5

        per_model: Dict[str, dict] = {}
        for mk in model_names:
            sv = sc[mk]
            per_model[mk] = {
                "sp_all": safe_spearman(y_all, sv),
                "sp_d1": safe_spearman(y_all[m_d1], sv[m_d1]) if int(np.sum(m_d1)) >= 10 else None,
                "sp_d2": safe_spearman(y_all[m_d2], sv[m_d2]) if int(np.sum(m_d2)) >= 10 else None,
                "sp_d3": safe_spearman(y_all[m_d3], sv[m_d3]) if int(np.sum(m_d3)) >= 10 else None,
                "sp_d4": safe_spearman(y_all[m_d4], sv[m_d4]) if int(np.sum(m_d4)) >= 10 else None,
                "sp_d5p": safe_spearman(y_all[m_d5p], sv[m_d5p]) if int(np.sum(m_d5p)) >= 10 else None,
            }

        assay_rec = {
            "DMS_id": dms_id,
            "target_id": tid,
            "UniProt_ID": up_id,
            "Selection_Type": sel_type,
            "Selection Type": sel_type,  # compatibility with hierarchical_selection_balanced_bootstrap
            "Taxon": taxon,
            "split": sp_tag,
            "wave2_split": w2_tag,
            "n_variants": int(len(y_all)),
            "n_d1": int(np.sum(m_d1)),
            "n_d2": int(np.sum(m_d2)),
            "n_d3": int(np.sum(m_d3)),
            "n_d4": int(np.sum(m_d4)),
            "n_d5p": int(np.sum(m_d5p)),
            "n_active_edges_r4": tl["t4"]["n_active_undir_edges"],
            "n_active_edges_r6": tl["t6"]["n_active_undir_edges"],
            "sp_rung4b_only_ref": float(row["sp_rung4b_only"] or 0.0),
            "models": per_model,
        }
        pg_assay_results.append(assay_rec)

        # Measure pairwise double-mutant epistasis ddG_int = y_12 - y_1 - y_2 where singles exist
        s1_map = {r["mutant"]: float(r["DMS_score"]) for r in vrows if ":" not in r["mutant"]}
        if dms_id in eb_meta_by_dms:
            eb_ref = eb_meta_by_dms[dms_id]
            exp_ddg, p4_dde, p6_dde = [], [], []
            exp_unc, p4_unc, p6_unc = [], [], []
            exp_sig, p4_sig, p6_sig = [], [], []
            for vi, mstr in enumerate(muts_all):
                if dep[vi] == 2 and mstr.count(":") == 1:
                    m1, m2 = mstr.split(":")
                    if m1 in s1_map and m2 in s1_map:
                        y1, y2, y12 = s1_map[m1], s1_map[m2], float(y_all[vi])
                        ddg = y12 - y1 - y2
                        d4v = float(sc["dde_rank4"][vi])
                        d6v = float(sc["dde_rank6"][vi])
                        exp_ddg.append(ddg)
                        p4_dde.append(d4v)
                        p6_dde.append(d6v)
                        if y1 > -2.0 and y2 > -2.0:
                            exp_unc.append(ddg)
                            p4_unc.append(d4v)
                            p6_unc.append(d6v)
                        if abs(ddg) >= 0.5:
                            exp_sig.append(ddg)
                            p4_sig.append(d4v)
                            p6_sig.append(d6v)

            exp_arr = np.array(exp_ddg, dtype=np.float64)
            p4_arr = np.array(p4_dde, dtype=np.float64)
            p6_arr = np.array(p6_dde, dtype=np.float64)
            pos_lbl = (exp_arr > 0.5).astype(np.int32)
            total_eb_doubles_scored += len(exp_arr)

            eb_domain_results.append({
                "DMS_id": dms_id,
                "target_id": tid,
                "split": sp_tag,
                "wave2_split": w2_tag,
                "n_doubles": int(len(exp_arr)),
                "n_uncensored_doubles": int(len(exp_unc)),
                "n_active_edges_r4": tl["t4"]["n_active_undir_edges"],
                "n_active_edges_r6": tl["t6"]["n_active_undir_edges"],
                # Note: under 100% blind identity link, E_R5(12) - E_R5(1) - E_R5(2) === ddE_R4(12) identically!
                "ddg_sp_rank4": safe_spearman(exp_arr, p4_arr),
                "ddg_sp_rank6": safe_spearman(exp_arr, p6_arr),
                "ddg_sp_rung4b_ref": float(eb_ref["ddG_sp_rung4b_only"] or 0.0),
                "uncens_ddg_sp_rank4": safe_spearman(np.array(exp_unc), np.array(p4_unc)),
                "uncens_ddg_sp_rank6": safe_spearman(np.array(exp_unc), np.array(p6_unc)),
                "sig_ddg_sp_rank4": safe_spearman(np.array(exp_sig), np.array(p4_sig)),
                "sig_ddg_sp_rank6": safe_spearman(np.array(exp_sig), np.array(p6_sig)),
                "auroc_rank4": safe_auroc(pos_lbl, p4_arr),
                "auroc_rank6": safe_auroc(pos_lbl, p6_arr),
                "auroc_rung4b_ref": float(eb_ref["auc_rung4b_only"] or 0.5),
                "total_sp_rung3": per_model["rung3_site"]["sp_all"],
                "total_sp_rank4_raw": per_model["rank4_50shard_raw"]["sp_all"],
                "total_sp_rank6_raw": per_model["rank6_50shard_raw"]["sp_all"],
                "total_sp_rank4_blind_acl_eb": per_model["rank4_50shard_blind_acl_eb"]["sp_all"],
                "total_sp_rank6_blind_acl_eb": per_model["rank6_50shard_blind_acl_eb"]["sp_all"],
            })
        else:
            rec_nt = {
                "DMS_id": dms_id,
                "target_id": tid,
                "UniProt_ID": up_id,
                "Selection_Type": sel_type,
                "split": sp_tag,
                "wave2_split": w2_tag,
                "n_variants": int(len(y_all)),
                "sp_all_rung3": per_model["rung3_site"]["sp_all"],
                "sp_all_rank4_raw": per_model["rank4_50shard_raw"]["sp_all"],
                "sp_all_rank6_raw": per_model["rank6_50shard_raw"]["sp_all"],
                "sp_all_rung4b_ref": float(row["sp_rung4b_only"] or 0.0),
                "sp_all_rank4_blind_acl_eb": per_model["rank4_50shard_blind_acl_eb"]["sp_all"],
                "sp_all_rank6_blind_acl_eb": per_model["rank6_50shard_blind_acl_eb"]["sp_all"],
                "sp_all_rank6_blind_acl_eb_no_2overk": per_model["rank6_50shard_blind_acl_eb_no_2overk"]["sp_all"],
                "sp_d2_rank4_raw": per_model["rank4_50shard_raw"]["sp_d2"],
                "sp_d2_rank6_raw": per_model["rank6_50shard_raw"]["sp_d2"],
                "sp_d2_rank4_blind_acl_eb": per_model["rank4_50shard_blind_acl_eb"]["sp_d2"],
                "sp_d2_rank6_blind_acl_eb": per_model["rank6_50shard_blind_acl_eb"]["sp_d2"],
                "sp_d5p_rank4_raw": per_model["rank4_50shard_raw"]["sp_d5p"],
                "sp_d5p_rank6_raw": per_model["rank6_50shard_raw"]["sp_d5p"],
                "sp_d5p_rank4_blind_acl_eb": per_model["rank4_50shard_blind_acl_eb"]["sp_d5p"],
                "sp_d5p_rank6_blind_acl_eb": per_model["rank6_50shard_blind_acl_eb"]["sp_d5p"],
                "sp_d5p_rank6_blind_acl_eb_no_2overk": per_model["rank6_50shard_blind_acl_eb_no_2overk"]["sp_d5p"],
            }
            if len(s1_map) >= 20 and int(np.sum(m_d2)) >= 50:
                eddg, p4d, p6d = [], [], []
                for vi, mstr in enumerate(muts_all):
                    if dep[vi] == 2 and mstr.count(":") == 1:
                        m1, m2 = mstr.split(":")
                        if m1 in s1_map and m2 in s1_map:
                            eddg.append(float(y_all[vi]) - s1_map[m1] - s1_map[m2])
                            p4d.append(float(sc["dde_rank4"][vi]))
                            p6d.append(float(sc["dde_rank6"][vi]))
                if len(eddg) >= 50:
                    rec_nt["ddE_int_sp_rank4"] = safe_spearman(np.array(eddg), np.array(p4d))
                    rec_nt["ddE_int_sp_rank6"] = safe_spearman(np.array(eddg), np.array(p6d))
            non_tsub_results.append(rec_nt)

        if (idx_a + 1) % 15 == 0 or (idx_a + 1) == len(pg_meta_rows):
            print(f"  Scored {idx_a + 1}/{len(pg_meta_rows)} assays ({total_variants_scored:,} variants)...", flush=True)

    # Cohort splits for ProteinGym-69
    pg_splits = {
        "all_69": pg_assay_results,
        "dev_22": [r for r in pg_assay_results if r["split"] == "dev"],
        "holdout_47": [r for r in pg_assay_results if r["split"] == "holdout"],
        "holdout_a_24": [r for r in pg_assay_results if r["wave2_split"] == "holdout_a"],
        "confirm_b_23": [r for r in pg_assay_results if r["wave2_split"] == "confirm_b"],
        "nonviral_65": [r for r in pg_assay_results if r["Taxon"] != "Virus"],
    }

    proteingym_summary: Dict[str, dict] = {}
    for mk in model_names:
        proteingym_summary[mk] = {
            sp_k: aggregate_proteingym_cohort(sub_r, mk)
            for sp_k, sub_r in pg_splits.items()
        }

    # 5,000-replicate Two-Stage Hierarchical Bootstraps (Selection_Type -> UniProt_ID -> DMS_id)
    def run_hier_boot(sub_r: List[dict], mod_a: str, mod_b: str, seed_b: int) -> dict:
        rows_a = [
            {"DMS_id": r["DMS_id"], "UniProt_ID": r["UniProt_ID"], "Selection Type": r["Selection_Type"], "sp_all": r["models"][mod_a]["sp_all"]}
            for r in sub_r
        ]
        rows_b = [
            {"DMS_id": r["DMS_id"], "UniProt_ID": r["UniProt_ID"], "Selection Type": r["Selection_Type"], "sp_all": r["models"][mod_b]["sp_all"]}
            for r in sub_r
        ]
        return hierarchical_selection_balanced_bootstrap(
            rows_a, rows_b, metric_col="sp_all", n_boot=args.n_boot, seed=seed_b
        )

    print(f"Running {args.n_boot}-replicate two-stage hierarchical bootstraps...", flush=True)
    hier_bootstraps = {}
    for sp_k, sub_r in (("all_69", pg_splits["all_69"]), ("holdout_47", pg_splits["holdout_47"]), ("confirm_b_23", pg_splits["confirm_b_23"]), ("nonviral_65", pg_splits["nonviral_65"])):
        hier_bootstraps[sp_k] = {
            "selection_balanced": {
                "rank6_blind_acl_eb_vs_rank4_blind_acl_eb": run_hier_boot(sub_r, "rank6_50shard_blind_acl_eb", "rank4_50shard_blind_acl_eb", 42),
                "rank6_blind_acl_eb_vs_rank4_raw": run_hier_boot(sub_r, "rank6_50shard_blind_acl_eb", "rank4_50shard_raw", 43),
                "rank6_blind_acl_eb_vs_rank6_raw": run_hier_boot(sub_r, "rank6_50shard_blind_acl_eb", "rank6_50shard_raw", 44),
                "rank6_raw_vs_rank4_raw": run_hier_boot(sub_r, "rank6_50shard_raw", "rank4_50shard_raw", 45),
                "rank6_raw_vs_rung3": run_hier_boot(sub_r, "rank6_50shard_raw", "rung3_site", 46),
                "rank6_blind_acl_eb_vs_no_2overk_damping": run_hier_boot(sub_r, "rank6_50shard_blind_acl_eb", "rank6_50shard_blind_acl_eb_no_2overk", 47),
            },
            "uniprot_avg": {
                "rank6_blind_acl_eb_vs_rank4_blind_acl_eb": uniprot_paired_bootstrap(sub_r, "rank6_50shard_blind_acl_eb", "rank4_50shard_blind_acl_eb", args.n_boot, 142),
                "rank6_blind_acl_eb_vs_rank4_raw": uniprot_paired_bootstrap(sub_r, "rank6_50shard_blind_acl_eb", "rank4_50shard_raw", args.n_boot, 143),
                "rank6_raw_vs_rank4_raw": uniprot_paired_bootstrap(sub_r, "rank6_50shard_raw", "rank4_50shard_raw", args.n_boot, 145),
                "rank6_raw_vs_rung3": uniprot_paired_bootstrap(sub_r, "rank6_50shard_raw", "rung3_site", args.n_boot, 146),
            },
        }

    # Summarize EpistasisBench-50
    def summarize_eb(sub_eb: List[dict]) -> dict:
        assert len(sub_eb) > 0
        return {
            "n_domains": len(sub_eb),
            "total_doubles": sum(int(r["n_doubles"]) for r in sub_eb),
            "mean_active_edges_rank4": round(float(np.mean([r["n_active_edges_r4"] for r in sub_eb])), 3),
            "mean_active_edges_rank6": round(float(np.mean([r["n_active_edges_r6"] for r in sub_eb])), 3),
            "ddg_int_sp_rank4": round(float(np.mean([r["ddg_sp_rank4"] for r in sub_eb])), 5),
            "ddg_int_sp_rank6": round(float(np.mean([r["ddg_sp_rank6"] for r in sub_eb])), 5),
            "ddg_int_sp_rung4b_ref": round(float(np.mean([r["ddg_sp_rung4b_ref"] for r in sub_eb])), 5),
            "uncens_ddg_int_sp_rank4": round(float(np.mean([r["uncens_ddg_sp_rank4"] for r in sub_eb])), 5),
            "uncens_ddg_int_sp_rank6": round(float(np.mean([r["uncens_ddg_sp_rank6"] for r in sub_eb])), 5),
            "sig_ddg_int_sp_rank4": round(float(np.mean([r["sig_ddg_sp_rank4"] for r in sub_eb])), 5),
            "sig_ddg_int_sp_rank6": round(float(np.mean([r["sig_ddg_sp_rank6"] for r in sub_eb])), 5),
            "auroc_rank4": round(float(np.mean([r["auroc_rank4"] for r in sub_eb])), 5),
            "auroc_rank6": round(float(np.mean([r["auroc_rank6"] for r in sub_eb])), 5),
            "auroc_rung4b_ref": round(float(np.mean([r["auroc_rung4b_ref"] for r in sub_eb])), 5),
            "total_sp_rung3": round(float(np.mean([r["total_sp_rung3"] for r in sub_eb])), 5),
            "total_sp_rank4_raw": round(float(np.mean([r["total_sp_rank4_raw"] for r in sub_eb])), 5),
            "total_sp_rank6_raw": round(float(np.mean([r["total_sp_rank6_raw"] for r in sub_eb])), 5),
            "total_sp_rank4_blind_acl_eb": round(float(np.mean([r["total_sp_rank4_blind_acl_eb"] for r in sub_eb])), 5),
            "total_sp_rank6_blind_acl_eb": round(float(np.mean([r["total_sp_rank6_blind_acl_eb"] for r in sub_eb])), 5),
            "domain_wins_rank6_over_rank4_ddg_sp": int(sum(r["ddg_sp_rank6"] > r["ddg_sp_rank4"] for r in sub_eb)),
            "domain_win_rate_rank6_over_rank4_ddg_sp": round(float(np.mean([r["ddg_sp_rank6"] > r["ddg_sp_rank4"] for r in sub_eb])), 4),
            "domain_wins_rank6_over_rank4_auroc": int(sum(r["auroc_rank6"] > r["auroc_rank4"] for r in sub_eb)),
            "bootstrap_5000_ddg_sp_rank6_vs_rank4": domain_paired_bootstrap(sub_eb, "ddg_sp_rank6", "ddg_sp_rank4", args.n_boot, 301),
            "bootstrap_5000_auroc_rank6_vs_rank4": domain_paired_bootstrap(sub_eb, "auroc_rank6", "auroc_rank4", args.n_boot, 302),
            "bootstrap_5000_uncens_ddg_sp_rank6_vs_rank4": domain_paired_bootstrap(sub_eb, "uncens_ddg_sp_rank6", "uncens_ddg_sp_rank4", args.n_boot, 303),
        }

    eb_summary = {
        "all_50": summarize_eb(eb_domain_results),
        "dev_18": summarize_eb([r for r in eb_domain_results if r["split"] == "dev"]),
        "holdout_32": summarize_eb([r for r in eb_domain_results if r["split"] == "holdout"]),
        "confirm_b_13": summarize_eb([r for r in eb_domain_results if r["wave2_split"] == "confirm_b"]),
    }

    # Summarize Non-Tsuboyama 19 Combinatorial Multi-Mutant Assays
    def _mean_nonnull(rows_in: List[dict], key: str) -> float:
        vals = [float(r[key]) for r in rows_in if r.get(key) is not None]
        return round(float(np.mean(vals)), 5) if vals else 0.0

    non_tsub_summary = {
        "n_assays": len(non_tsub_results),
        "mean_sp_all_rung3": _mean_nonnull(non_tsub_results, "sp_all_rung3"),
        "mean_sp_all_rank4_raw": _mean_nonnull(non_tsub_results, "sp_all_rank4_raw"),
        "mean_sp_all_rank6_raw": _mean_nonnull(non_tsub_results, "sp_all_rank6_raw"),
        "mean_sp_all_rung4b_ref": _mean_nonnull(non_tsub_results, "sp_all_rung4b_ref"),
        "mean_sp_all_rank4_blind_acl_eb": _mean_nonnull(non_tsub_results, "sp_all_rank4_blind_acl_eb"),
        "mean_sp_all_rank6_blind_acl_eb": _mean_nonnull(non_tsub_results, "sp_all_rank6_blind_acl_eb"),
        "mean_sp_all_rank6_blind_acl_eb_no_2overk": _mean_nonnull(non_tsub_results, "sp_all_rank6_blind_acl_eb_no_2overk"),
        "mean_sp_d2_rank4_raw": _mean_nonnull(non_tsub_results, "sp_d2_rank4_raw"),
        "mean_sp_d2_rank6_raw": _mean_nonnull(non_tsub_results, "sp_d2_rank6_raw"),
        "mean_sp_d2_rank4_blind_acl_eb": _mean_nonnull(non_tsub_results, "sp_d2_rank4_blind_acl_eb"),
        "mean_sp_d2_rank6_blind_acl_eb": _mean_nonnull(non_tsub_results, "sp_d2_rank6_blind_acl_eb"),
        "mean_sp_d5p_rank4_raw": _mean_nonnull(non_tsub_results, "sp_d5p_rank4_raw"),
        "mean_sp_d5p_rank6_raw": _mean_nonnull(non_tsub_results, "sp_d5p_rank6_raw"),
        "mean_sp_d5p_rank4_blind_acl_eb": _mean_nonnull(non_tsub_results, "sp_d5p_rank4_blind_acl_eb"),
        "mean_sp_d5p_rank6_blind_acl_eb": _mean_nonnull(non_tsub_results, "sp_d5p_rank6_blind_acl_eb"),
        "mean_sp_d5p_rank6_blind_acl_eb_no_2overk": _mean_nonnull(non_tsub_results, "sp_d5p_rank6_blind_acl_eb_no_2overk"),
        "mean_ddE_int_sp_rank4": _mean_nonnull(non_tsub_results, "ddE_int_sp_rank4"),
        "mean_ddE_int_sp_rank6": _mean_nonnull(non_tsub_results, "ddE_int_sp_rank6"),
    }

    latency_summary = {
        "device": str(dev),
        "n_targets": len(lat_r6_ms),
        "rank4_rung4_head_ms": {
            "median": round(float(np.median(lat_r4_ms)), 3),
            "mean": round(float(np.mean(lat_r4_ms)), 3),
            "p25": round(float(np.percentile(lat_r4_ms, 25)), 3),
            "p75": round(float(np.percentile(lat_r4_ms, 75)), 3),
            "p95": round(float(np.percentile(lat_r4_ms, 95)), 3),
        },
        "rank6_rung4_head_ms": {
            "median": round(float(np.median(lat_r6_ms)), 3),
            "mean": round(float(np.mean(lat_r6_ms)), 3),
            "p25": round(float(np.percentile(lat_r6_ms, 25)), 3),
            "p75": round(float(np.percentile(lat_r6_ms, 75)), 3),
            "p95": round(float(np.percentile(lat_r6_ms, 95)), 3),
        },
        "proteingym_66targets_bucket1b_conserved_contact_active_frac": {
            "rank4": round(float(np.mean(b1b_r4_list)), 5) if b1b_r4_list else 0.0,
            "rank6": round(float(np.mean(b1b_r6_list)), 5) if b1b_r6_list else 0.0,
        },
    }

    out_doc = {
        "schema": "hyphaeon_rank6_50shard_proteingym69_epistasisbench50_v1",
        "scientific_integrity": {
            "zero_dms_training_supervision": True,
            "zero_observation_link_oracle_flags": True,
            "observation_link_on_all_69_assays": "identity",
            "potts_gauge_invariant_2_over_k_damping_at_k_ge_3": True,
        },
        "rank4_ckpt": str(Path(args.rank4_ckpt).resolve()),
        "rank6_ckpt": str(Path(args.rank6_ckpt).resolve()),
        "rank6_cfg": r6_cfg,
        "total_variants_scored": int(total_variants_scored),
        "total_epistasisbench_doubles_scored": int(total_eb_doubles_scored),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "single_pass_mps_latency": latency_summary,
        "proteingym_69_summary_by_model": proteingym_summary,
        "hierarchical_bootstraps_5000": hier_bootstraps,
        "epistasisbench_50_summary": eb_summary,
        "non_tsuboyama_19_summary": non_tsub_summary,
        "proteingym_69_per_assay": pg_assay_results,
        "epistasisbench_50_per_domain": eb_domain_results,
        "non_tsuboyama_19_per_assay": non_tsub_results,
    }

    out_p = Path(args.out_json)
    dump_strict_json(out_doc, out_p)

    print("\n================ PROTEINGYM-69 HEADLINE SUMMARY (ALL-69) ================", flush=True)
    for mk in model_names:
        s = proteingym_summary[mk]["all_69"]
        sh = proteingym_summary[mk]["holdout_47"]
        scb = proteingym_summary[mk]["confirm_b_23"]
        print(
            f"  {mk:<38s} | UniProt={s['pg_uniprot_avg_sp']:.4f} SelBal={s['pg_selection_balanced_sp']:.4f} "
            f"| D1={s['pg_depth1_sp']:.4f} D2={s['pg_depth2_sp']:.4f} D3={s['pg_depth3_sp']:.4f} D4={s['pg_depth4_sp']:.4f} D5+={s['pg_depth5p_sp']:.4f} "
            f"| Hold47(UP/SB)={sh['pg_uniprot_avg_sp']:.4f}/{sh['pg_selection_balanced_sp']:.4f} "
            f"| ConfB23(UP/SB)={scb['pg_uniprot_avg_sp']:.4f}/{scb['pg_selection_balanced_sp']:.4f}",
            flush=True,
        )
    print("\nHierarchical Bootstrap (All-69 SelBal, Rank-6 Blind ACL-EB vs Rank-4 Blind ACL-EB):",
          json.dumps(hier_bootstraps["all_69"]["selection_balanced"]["rank6_blind_acl_eb_vs_rank4_blind_acl_eb"]), flush=True)
    print("Hierarchical Bootstrap (All-69 UniProt, Rank-6 Blind ACL-EB vs Rank-4 Blind ACL-EB):",
          json.dumps(hier_bootstraps["all_69"]["uniprot_avg"]["rank6_blind_acl_eb_vs_rank4_blind_acl_eb"]), flush=True)
    print("EpistasisBench-50:", json.dumps(eb_summary["all_50"], indent=2), flush=True)
    print("Non-Tsuboyama-19 :", json.dumps(non_tsub_summary, indent=2), flush=True)
    print("Single-pass MPS latency:", json.dumps(latency_summary), flush=True)
    print(f"SAVED strict RFC-8259 JSON -> {out_p} ({out_doc['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
