#!/usr/bin/env python3
"""Fine-grained event-level stratification of Zero-Shot HyphAeon-Gen (Rungs 3 & 4)
versus In-Family Fine-Tuned Pinion across all 4,657 plant rbcL and 2,329 bacterial S9
held-out nonsynonymous substitutions.

Decomposes:
  1. Exact additive information gain: IG_AA = IG_site + IG_AA|site, plus Top-1 / Top-3
     site-conditional amino-acid ranking among the 19 non-wild-type residues.
  2. Event-by-event win rates of zero-shot Rung 3 and Rank-6 Rung 4 against Pinion
     (primary in-family fine-tuned ESM-C 600M, context-free mutsel, and alignment PSSM).
  3. Stratification by training-MSA observation count of the target amino acid at the
     focal column: novel unseen target residues (count == 0, split into invariant vs.
     polymorphic training columns) vs. singleton/rare (1-2), moderate (3-10), and
     recurrent/convergent toggles (>= 11 observations in the training MSA).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = (
    PAPER_DIR.parent
    if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir()
    else (PAPER_DIR.parent / "hyphaeon-gen")
)

for _p in (SCRIPTS_DIR, REPO_ROOT / "src"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_methodology_sensitivity_controls as sw  # noqa: E402
from _paper_contracts import dump_strict_json, preflight_require_paths  # noqa: E402
from hyphaeon_gen.inference import load_hyphaeon_gen  # noqa: E402
from hyphaeon_gen.primitives import log_phi_cap_np  # noqa: E402


def score_detailed_events(
    te: Dict[str, np.ndarray],
    mu12: np.ndarray,
    spec: Dict[str, Any],
    m_max: float = 15.0,
) -> Dict[str, np.ndarray]:
    up_L = te["up_L"]
    up_aligned_aa = te["up_aligned_aa"]
    up_ref_flat = te["up_ref_flat"]
    up_ref_off = te["up_ref_off"]
    cand_k = te["cand_k"]
    cand_col = te["cand_col"]
    cand_ref = te["cand_ref"]
    cand_var = te["cand_var"]
    cand_cfrom = te["cand_cfrom"]
    cand_cto = te["cand_cto"]
    cand_mutype = te["cand_mutype"]
    cand_off = te["cand_off"]
    ev_upidx = te["ev_upidx"]
    ev_k_obs = te["ev_k_obs"]
    ev_a_obs = te["ev_a_obs"]

    n_up = len(up_L)
    n_ev = len(ev_upidx)
    dna_mode = spec.get("dna_mode", "qmut")
    Q_mut = spec.get("Q_mut", None)
    w_site = spec["w_site"]
    log_rate_site = spec.get("log_rate_site", None)
    epistatic_mode = spec.get("epistatic_mode", "none")
    nbrs = spec.get("nbrs", None)
    W = w_site.shape[0]

    parent_cell_sums: List[Any] = [None] * n_up
    parent_col_map: List[Any] = [None] * n_up

    for upi in range(n_up):
        s0, s1 = int(cand_off[upi]), int(cand_off[upi + 1])
        ks = cand_k[s0:s1]
        cols = cand_col[s0:s1]
        refs = cand_ref[s0:s1]
        vars_ = cand_var[s0:s1]

        Lp = int(up_L[upi])
        k2col = np.full(Lp, -1, dtype=np.int64)
        k2col[ks] = cols
        parent_col_map[upi] = k2col

        if dna_mode == "mu12":
            logw = np.log(np.clip(mu12[cand_mutype[s0:s1]], 1e-30, None))
        else:
            logw = np.log(np.clip(Q_mut[cand_cfrom[s0:s1], cand_cto[s0:s1]], 1e-30, None))

        if epistatic_mode == "none":
            de = w_site[cols, vars_] - w_site[cols, refs]
        else:
            al_aa = up_aligned_aa[upi]
            w_loc = w_site.copy()
            for ii in range(W):
                for jj, Jm in nbrs[ii]:
                    aj = int(al_aa[jj])
                    if aj < 20:
                        w_loc[ii] += Jm[:, aj]
            de = w_loc[cols, vars_] - w_loc[cols, refs]

        logw = logw + log_phi_cap_np(de, m_max=m_max)
        if log_rate_site is not None:
            logw = logw + log_rate_site[cols]

        w_ns = np.exp(logw - np.max(logw))
        p_ns = w_ns / float(w_ns.sum())

        cell_sums = np.zeros((Lp, 20), dtype=np.float64)
        np.add.at(cell_sums, (ks, vars_), p_ns)
        parent_cell_sums[upi] = cell_sums

    ig_aa = np.empty(n_ev, dtype=np.float64)
    ig_site = np.empty(n_ev, dtype=np.float64)
    ig_aa_given_site = np.empty(n_ev, dtype=np.float64)
    rank_at_site = np.empty(n_ev, dtype=np.int64)
    ev_cols = np.empty(n_ev, dtype=np.int64)

    for i in range(n_ev):
        upi = int(ev_upidx[i])
        Lp = int(up_L[upi])
        k_i = int(ev_k_obs[i])
        a_i = int(ev_a_obs[i])
        cs_i = parent_cell_sums[upi]
        r0 = int(up_ref_off[upi])
        wt_a = int(up_ref_flat[r0 + k_i])
        ev_cols[i] = int(parent_col_map[upi][k_i])

        p_obs = float(cs_i[k_i, a_i])
        p_site = float(cs_i[k_i].sum())
        p_cond = p_obs / max(p_site, 1e-30)

        ig_aa[i] = math.log(max(p_obs, 1e-30) * (19 * Lp))
        ig_site[i] = math.log(max(p_site, 1e-30) * Lp)
        ig_aa_given_site[i] = math.log(max(p_cond, 1e-30) * 19.0)

        row19 = [cs_i[k_i, aa] for aa in range(20) if aa != wt_a]
        rank_at_site[i] = 1 + sum(1 for v in row19 if v > p_obs + 1e-15)

    return {
        "ig_aa": ig_aa,
        "ig_site": ig_site,
        "ig_aa_given_site": ig_aa_given_site,
        "rank_at_site": rank_at_site,
        "ev_cols": ev_cols,
        "ev_a_obs": ev_a_obs.copy(),
    }


def main() -> None:
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--toga-root",
        type=str,
        default=os.environ.get("HYPHAEON_TOGA_ROOT", os.path.expanduser("~/hyphaeon_gen_toga")),
    )
    ap.add_argument("--out-json", type=str, default=str(PAPER_DIR / "data" / "eval_pinion_finegrained_strata.json"))
    args = ap.parse_args()

    toga_root = Path(args.toga_root)
    ckpt_p = REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"
    pinion_b_p = toga_root / "v4_overnight" / "m4" / "bundles" / "pinion_k4_bundle.npz"
    preflight_require_paths(
        [("promoted_v4_sparsej_ckpt", ckpt_p), ("pinion_k4_bundle_npz", pinion_b_p)],
        script_name="eval_pinion_finegrained_strata.py",
        note="Precomputed summary paper/data/eval_pinion_finegrained_strata.json is bundled in paper/data/.",
    )
    sw._ensure_external_helpers(toga_root)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    loaded = load_hyphaeon_gen(str(ckpt_p), device=str(dev))
    r3_model, r4_head, cal, r4_cfg, m_max = (
        loaded["r3_model"], loaded["r4_head"], loaded["calib"], loaded["r4_cfg"], float(loaded["m_max"])
    )

    z = np.load(pinion_b_p, allow_pickle=False)
    meta = json.loads(bytes(z["meta_json_bytes"]).decode("utf-8"))
    ds_events: Dict[str, Dict[str, List[np.ndarray]]] = {
        "rubisco": defaultdict(list),
        "s9": defaultdict(list),
    }

    for fr_obj in meta["frames"]:
        ds = fr_obj["dataset"]
        frame = fr_obj["frame"]
        p = f"{frame}_"
        enc_cod = z[p + "enc_codons"].astype(np.int64)
        enc_aa = z[p + "enc_aas"].astype(np.int64)
        dmat = z[p + "dist_mat"].astype(np.float64)
        f_esm = z[p + "f_esm"].astype(np.float32)
        sig_esm = z[p + "sigma_esm"].astype(np.float32)
        e_src, e_dst, e_rev, e_feat = z[p + "edge_src"], z[p + "edge_dst"], z[p + "edge_rev"], z[p + "edge_feat"]
        mu12 = z[p + "mu12"].astype(np.float64)

        land = sw.infer_full_gene_sparsej_landscape(
            enc_cod, enc_aa, dmat, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, r4_cfg, m_max, dev,
        )
        te = {
            "up_L": z[p + "te_up_L"],
            "up_aligned_aa": z[p + "te_up_aligned_aa"],
            "up_ref_flat": z[p + "te_up_ref_aa_flat"],
            "up_ref_off": z[p + "te_up_ref_offsets"],
            "cand_k": z[p + "te_cand_k"].astype(np.int64),
            "cand_col": z[p + "te_cand_col"].astype(np.int64),
            "cand_ref": z[p + "te_cand_ref"].astype(np.int64),
            "cand_var": z[p + "te_cand_var"].astype(np.int64),
            "cand_cfrom": z[p + "te_cand_cfrom"].astype(np.int64),
            "cand_cto": z[p + "te_cand_cto"].astype(np.int64),
            "cand_mutype": z[p + "te_cand_mutype"].astype(np.int64),
            "cand_off": z[p + "te_cand_offsets"].astype(np.int64),
            "ev_upidx": z[p + "te_ev_upidx"].astype(np.int64),
            "ev_k_obs": z[p + "te_ev_k_obs"].astype(np.int64),
            "ev_a_obs": z[p + "te_ev_a_obs"].astype(np.int64),
        }

        W = enc_aa.shape[0]
        col_counts = np.zeros((W, 20), dtype=np.int64)
        col_n_uniq = np.zeros(W, dtype=np.int64)
        for c_i in range(W):
            va = enc_aa[c_i, enc_aa[c_i] < 20]
            if len(va) > 0:
                bc = np.bincount(va, minlength=20)
                col_counts[c_i] = bc
                col_n_uniq[c_i] = int((bc > 0).sum())

        r3_log_ao = np.log(np.clip(land["alpha_r3"] * land["omega_r3"], 1e-6, 50.0))
        q_mut_land = land["Q_syn"] + land["Q_nsyn"]
        land_potts = {**land, "kappa_glob": 0.0}

        sc_r3 = score_detailed_events(
            te, mu12, {"dna_mode": "qmut", "Q_mut": q_mut_land, "w_site": land["w_r3"], "log_rate_site": r3_log_ao}, m_max=m_max
        )
        sc_r4 = score_detailed_events(
            te, mu12, {
                "dna_mode": "qmut", "Q_mut": q_mut_land, "w_site": land["w_r4_unary"], "log_rate_site": r3_log_ao,
                "epistatic_mode": "potts", "nbrs": land["nbrs"], "land": land_potts,
            }, m_max=m_max
        )

        ev_cols = sc_r4["ev_cols"]
        ev_a = sc_r4["ev_a_obs"]
        train_target_cnt = np.array([col_counts[c_i, a_i] if c_i >= 0 else 0 for c_i, a_i in zip(ev_cols, ev_a)], dtype=np.int64)
        train_col_uniq = np.array([col_n_uniq[c_i] if c_i >= 0 else 1 for c_i in ev_cols], dtype=np.int64)

        for k_s, arr in sc_r3.items():
            ds_events[ds]["r3_" + k_s].append(arr)
        for k_s, arr in sc_r4.items():
            ds_events[ds]["r4_" + k_s].append(arr)
        ds_events[ds]["train_target_cnt"].append(train_target_cnt)
        ds_events[ds]["train_col_uniq"].append(train_col_uniq)
    z.close()

    out_payload: Dict[str, Any] = {
        "benchmark": "pinion_finegrained_event_decomposition_rank6_50shard",
        "datasets": {},
    }
    scores_map = {"rubisco": meta["scores_rubisco"], "s9": meta["scores_s9"]}
    for ds in ("rubisco", "s9"):
        ref = scores_map[ds]
        pin_ig = np.asarray(ref["primary"]["ig_aa"], dtype=np.float64)
        cf_ig = np.asarray(ref["arms"]["context_free"]["ig_aa"], dtype=np.float64)
        pssm_ig = np.asarray(ref["arms"]["pssm"]["ig_aa"], dtype=np.float64)

        r3_ig = np.concatenate(ds_events[ds]["r3_ig_aa"])
        r4_ig = np.concatenate(ds_events[ds]["r4_ig_aa"])
        r3_site = np.concatenate(ds_events[ds]["r3_ig_site"])
        r3_cond = np.concatenate(ds_events[ds]["r3_ig_aa_given_site"])
        r4_site = np.concatenate(ds_events[ds]["r4_ig_site"])
        r4_cond = np.concatenate(ds_events[ds]["r4_ig_aa_given_site"])
        r3_rank = np.concatenate(ds_events[ds]["r3_rank_at_site"])
        r4_rank = np.concatenate(ds_events[ds]["r4_rank_at_site"])
        tcnt = np.concatenate(ds_events[ds]["train_target_cnt"])
        cuniq = np.concatenate(ds_events[ds]["train_col_uniq"])

        n_tot = int(len(pin_ig))
        strata_defs = [
            ("all_events", np.ones(n_tot, dtype=bool)),
            ("unseen_target_aa_all_cnt_eq_0", tcnt == 0),
            ("unseen_target_aa_invariant_col_cnt0_uniq1", (tcnt == 0) & (cuniq == 1)),
            ("unseen_target_aa_polymorphic_col_cnt0_uniq_ge2", (tcnt == 0) & (cuniq >= 2)),
            ("rare_target_aa_cnt_1_to_2", (tcnt >= 1) & (tcnt <= 2)),
            ("moderate_target_aa_cnt_3_to_10", (tcnt >= 3) & (tcnt <= 10)),
            ("recurrent_target_aa_cnt_ge_11", tcnt >= 11),
        ]
        strata_out: Dict[str, Any] = {}
        for s_name, msk in strata_defs:
            n_s = int(msk.sum())
            if n_s == 0:
                continue
            strata_out[s_name] = {
                "n_events": n_s,
                "frac_of_dataset": float(n_s / n_tot),
                "pinion_primary_mean_ig_aa": float(pin_ig[msk].mean()),
                "pinion_context_free_mean_ig_aa": float(cf_ig[msk].mean()),
                "pinion_pssm_mean_ig_aa": float(pssm_ig[msk].mean()),
                "rung3_mean_ig_aa": float(r3_ig[msk].mean()),
                "rung3_mean_ig_site": float(r3_site[msk].mean()),
                "rung3_mean_ig_aa_given_site": float(r3_cond[msk].mean()),
                "rung3_top1_aa_given_site_frac": float((r3_rank[msk] == 1).mean()),
                "rung3_top3_aa_given_site_frac": float((r3_rank[msk] <= 3).mean()),
                "rung4_mean_ig_aa": float(r4_ig[msk].mean()),
                "rung4_mean_ig_site": float(r4_site[msk].mean()),
                "rung4_mean_ig_aa_given_site": float(r4_cond[msk].mean()),
                "rung4_top1_aa_given_site_frac": float((r4_rank[msk] == 1).mean()),
                "rung4_top3_aa_given_site_frac": float((r4_rank[msk] <= 3).mean()),
                "rung4_beats_pinion_primary_count": int((r4_ig[msk] > pin_ig[msk]).sum()),
                "rung4_beats_pinion_primary_frac": float((r4_ig[msk] > pin_ig[msk]).mean()),
                "rung3_beats_pinion_primary_count": int((r3_ig[msk] > pin_ig[msk]).sum()),
                "rung3_beats_pinion_primary_frac": float((r3_ig[msk] > pin_ig[msk]).mean()),
                "rung4_beats_pinion_context_free_frac": float((r4_ig[msk] > cf_ig[msk]).mean()),
                "rung4_beats_pinion_pssm_frac": float((r4_ig[msk] > pssm_ig[msk]).mean()),
            }

        out_payload["datasets"][ds] = {
            "n_events": n_tot,
            "quantiles_ig_aa": {
                f"p{q:02d}": {
                    "pinion_primary": float(np.percentile(pin_ig, q)),
                    "pinion_context_free": float(np.percentile(cf_ig, q)),
                    "rung3": float(np.percentile(r3_ig, q)),
                    "rung4": float(np.percentile(r4_ig, q)),
                }
                for q in (1, 5, 10, 25, 50, 75, 90)
            },
            "strata": strata_out,
        }

    dump_strict_json(out_payload, Path(args.out_json))
    print(f"WROTE {args.out_json}")


if __name__ == "__main__":
    main()
