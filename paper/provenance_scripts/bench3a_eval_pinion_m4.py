#!/usr/bin/env python3
"""Benchmark 3A (workstation): Head-to-Head vs. Pinion (holotypebio/pinion, Bedford et al. 2026).

Evaluates across all 6 Pinion datasets:
  - rubisco/rbcL (W=492, 4,657 held-out nonsynonymous events across 257 clades; 250-taxon training MSA)
  - S9 5 bacterial phyla: actino, bacillota, bacter, cyano, pseudo (2,329 held-out nonsynonymous events
    across 435 clades; 180-taxon training MSA per phylum)

Runs:
  1. Zero-corpus-training phylogenetic & Zero-Shot Cross-Kingdom HyphAeon-Gen v4 hierarchy
     (trained 100% on mammalian TOGA alignments -> tested zero-shot on plant chloroplasts & 5 bacterial phyla!):
       - Rung 0 (MG94+MultiHit), Rung 1 (+FEL), Rung 2a (+K4 Dispersed ESM-2), Rung 2b (+K4 ESM-2 + ExcessFEL)
       - Rung 3: HyphAeon-Gen v4 (Site, Zero-Shot Cross-Kingdom) with BOTH CF3x4 Q_mut AND train-syn mu12
       - Rung 4: HyphAeon-Gen v4 (Site + Epistatic J_ij [+ Unified Cliff], Zero-Shot Cross-Kingdom) with exact
         parent-background-dependent Delta E(s_parent -> s') for every held-out parent ORF
  2. Direct head-to-head comparison against Pinion upstream models (pinion_pssm, ESMC-600M zeroshot,
     ESMC-600M frozen, pinion_context_free, pinion_antigen_e64, pinion_primary_esmc600m) and Track B CF0-CF4,
     with 2,000-rep clade-cluster bootstrap (seed=0), distance stratification (d=0, 1-2, 3-5, >=6 AA),
     entropy quartiles, S9 per-phylum breakdown, and Rubisco C3/C4/CAM pathways.
  3. Exact Felsenstein Tree Log-Likelihood + BIC + Rung 4 Hobolth-Stone cherry gain across all 6 training MSAs.
"""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from shared_m4_v4_helpers import (  # noqa: E402
    compile_newick_to_level_tree,
    evaluate_full_tree_ladder_and_hs,
    infer_v4_landscape,
    load_v4_models_offline,
)
from v4_primitives import UnifiedRung4Head, log_phi_cap_np  # noqa: E402

RECALL_Q = 0.10


def np_log_phi_unbounded(gamma: np.ndarray) -> np.ndarray:
    """Pinion / Track-B standard unbounded Halpern-Bruno log(g / (1 - exp(-g)))."""
    g = np.asarray(gamma, dtype=np.float64)
    ag = np.abs(g)
    a = np.clip(ag, 0.01, None)
    ordinary = np.log(a) - np.log(-np.expm1(-a)) + np.minimum(g, 0.0)
    s = np.clip(g, -0.01, 0.01)
    series = s / 2.0 - s * s / 24.0 + (s ** 4) / 2880.0
    return np.where(ag < 0.01, series, ordinary)


def torch_log_phi_unbounded(gamma: torch.Tensor) -> torch.Tensor:
    ag = gamma.abs()
    a = ag.clamp_min(0.01)
    ordinary = a.log() - torch.log(-torch.expm1(-a)) + gamma.clamp_max(0.0)
    s = gamma.clamp(-0.01, 0.01)
    series = s / 2.0 - s.square() / 24.0 + s.pow(4) / 2880.0
    return torch.where(ag < 0.01, series, ordinary)


class CladeBootstrap:
    def __init__(self, clade_idx: np.ndarray, reps: int = 2000, seed: int = 0):
        self.clade = clade_idx
        self.n_clades = int(clade_idx.max()) + 1
        rng = np.random.default_rng(seed)
        self.pick = rng.integers(0, self.n_clades, size=(reps, self.n_clades))

    def summarize(self, vals: np.ndarray) -> Tuple[float, float, float]:
        sums = np.bincount(self.clade, weights=vals, minlength=self.n_clades)
        cnts = np.bincount(self.clade, minlength=self.n_clades).astype(np.float64)
        means = sums[self.pick].sum(1) / cnts[self.pick].sum(1)
        return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


class CompactTrainPool:
    """Reconstructed FactorizedTrainPool from compact bundle arrays for Track B CF0-CF4 fitting."""

    def __init__(self, z, pref: str, width: int, n_parents: int, n_states: int):
        self.n_parents = n_parents
        self.n_sites = width
        self.n_states = n_states
        self.parent_sc = torch.from_numpy(z[pref + "pool_parent_sc"].astype(np.int64))
        self.c_sc_id = torch.from_numpy(z[pref + "pool_c_sc_id"].astype(np.int64))
        self.c_site = torch.from_numpy(z[pref + "pool_c_site"].astype(np.int64))
        self.c_ref = torch.from_numpy(z[pref + "pool_c_ref"].astype(np.int64))
        self.c_var = torch.from_numpy(z[pref + "pool_c_var"].astype(np.int64))
        self.c_logmu = torch.from_numpy(z[pref + "pool_c_logmu"].astype(np.float64))
        self.c_nonsyn = torch.from_numpy(z[pref + "pool_c_nonsyn"].astype(bool))
        self.ns_idx = torch.where(self.c_nonsyn)[0]
        self.site_ns = self.c_site[self.ns_idx]
        self.ref_ns = self.c_ref[self.ns_idx]
        self.var_ns = self.c_var[self.ns_idx]
        self.ev_obs_cidx = z[pref + "pool_ev_obs_cidx"].astype(np.int64)
        self.ev_par = z[pref + "pool_ev_par"].astype(np.int64)
        self.val_mask = z[pref + "pool_val_mask"].astype(bool)
        self.fit_mask = ~self.val_mask


def fit_context_free_model(
    pool: CompactTrainPool,
    fit_mask: np.ndarray,
    mode: str,
    lam: float,
    esm_mat: Optional[np.ndarray] = None,
    steps: int = 60,
) -> dict:
    W = pool.n_sites
    par_weights_np = np.bincount(pool.ev_par[fit_mask], minlength=pool.n_parents).astype(np.float64)
    active_p = np.where(par_weights_np > 0)[0]
    p_sc_act = pool.parent_sc[active_p]
    p_w_act = torch.from_numpy(par_weights_np[active_p])
    cand_weights_np = np.bincount(pool.ev_obs_cidx[fit_mask], minlength=len(pool.c_sc_id)).astype(np.float64)
    c_w_t = torch.from_numpy(cand_weights_np)
    n_fit = float(fit_mask.sum())

    params: List[torch.Tensor] = []
    beta = torch.zeros(W, 20, dtype=torch.float64, requires_grad=True)
    params.append(beta)

    use_omega = mode in ("CF1", "CF1_loglin", "CF2", "CF3", "CF4")
    use_exch = mode in ("CF2", "CF3", "CF4")
    use_esm = mode in ("CF3", "CF4")
    use_pair = mode == "CF4"
    use_loglin = mode == "CF1_loglin"

    omega_site = torch.zeros(W, dtype=torch.float64, requires_grad=use_omega)
    if use_omega:
        params.append(omega_site)
    exch_raw = torch.zeros(20, 20, dtype=torch.float64, requires_grad=use_exch)
    if use_exch:
        params.append(exch_raw)
    beta_scale = torch.tensor(0.8, dtype=torch.float64, requires_grad=use_esm)
    esm_t = torch.tensor(esm_mat, dtype=torch.float64) if esm_mat is not None else None
    if use_esm:
        assert esm_t is not None
        params.append(beta_scale)
    u_pair = torch.zeros(W, 20, 20, dtype=torch.float64, requires_grad=use_pair)
    if use_pair:
        params.append(u_pair)

    opt = torch.optim.LBFGS(params, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

    def build_effective_beta():
        bc = beta - beta.mean(dim=1, keepdim=True)
        if use_esm:
            return beta_scale * esm_t + bc, bc
        return bc, bc

    def closure():
        opt.zero_grad()
        b_eff, delta_b = build_effective_beta()
        gamma_ns = b_eff[pool.site_ns, pool.var_ns] - b_eff[pool.site_ns, pool.ref_ns]
        sel_ns = gamma_ns if use_loglin else torch_log_phi_unbounded(gamma_ns)
        if use_omega:
            oc = omega_site - omega_site.mean()
            sel_ns = sel_ns + oc[pool.site_ns]
        if use_exch:
            s_sym = 0.5 * (exch_raw + exch_raw.t())
            s_sym = s_sym - torch.diag(torch.diag(s_sym))
            s_sym = s_sym - s_sym.mean()
            sel_ns = sel_ns + s_sym[pool.ref_ns, pool.var_ns]
        if use_pair:
            sel_ns = sel_ns + u_pair[pool.site_ns, pool.ref_ns, pool.var_ns]

        logw = pool.c_logmu.index_add(0, pool.ns_idx, sel_ns)
        z_sc = torch.zeros(pool.n_states, dtype=torch.float64)
        z_sc.index_add_(0, pool.c_sc_id, torch.exp(logw))
        Z_p = z_sc[p_sc_act].sum(dim=1)
        logZ_sum = (p_w_act * torch.log(Z_p.clamp_min(1e-300))).sum()
        obs_sum = (c_w_t * logw).sum()
        nll = (logZ_sum - obs_sum) / n_fit

        reg = lam * (delta_b * delta_b).mean()
        if use_omega:
            reg = reg + 1e-3 * (omega_site * omega_site).mean()
        if use_exch:
            reg = reg + 1e-3 * (exch_raw * exch_raw).mean()
        if use_pair:
            reg = reg + lam * (u_pair * u_pair).sum() / float(W * 20)
        loss = nll + reg
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        b_eff, _ = build_effective_beta()
        b_np = b_eff.numpy()
        o_np = (omega_site - omega_site.mean()).numpy() if use_omega else np.zeros(W, dtype=np.float64)
        if use_exch:
            s_sym = 0.5 * (exch_raw + exch_raw.t())
            s_sym = s_sym - torch.diag(torch.diag(s_sym))
            s_sym = s_sym - s_sym.mean()
            s_np = s_sym.numpy()
        else:
            s_np = np.zeros((20, 20), dtype=np.float64)
        u_np = u_pair.numpy() if use_pair else None

    return {
        "mode": mode,
        "lam": float(lam),
        "beta": b_np,
        "omega_site": o_np,
        "exch": s_np,
        "u_pair": u_np,
        "use_loglin": use_loglin,
    }


def eval_pool_nll(pool: CompactTrainPool, val_mask: np.ndarray, fitted: dict) -> float:
    b_eff = fitted["beta"]
    s_ns = pool.site_ns.numpy()
    r_ns = pool.ref_ns.numpy()
    v_ns = pool.var_ns.numpy()
    g_ns = b_eff[s_ns, v_ns] - b_eff[s_ns, r_ns]
    sel_ns = g_ns if fitted["use_loglin"] else np_log_phi_unbounded(g_ns)
    sel_ns = sel_ns + fitted["omega_site"][s_ns] + fitted["exch"][r_ns, v_ns]
    if fitted["u_pair"] is not None:
        sel_ns = sel_ns + fitted["u_pair"][s_ns, r_ns, v_ns]
    logw = pool.c_logmu.numpy().copy()
    logw[pool.ns_idx.numpy()] += sel_ns
    z_sc = np.zeros(pool.n_states, dtype=np.float64)
    np.add.at(z_sc, pool.c_sc_id.numpy(), np.exp(logw))
    par_w = np.bincount(pool.ev_par[val_mask], minlength=pool.n_parents).astype(np.float64)
    act = par_w > 0
    Z_p = z_sc[pool.parent_sc.numpy()[act]].sum(axis=1)
    logZ_sum = float(np.sum(par_w[act] * np.log(np.maximum(Z_p, 1e-300))))
    cand_w = np.bincount(pool.ev_obs_cidx[val_mask], minlength=len(logw)).astype(np.float64)
    obs_sum = float(np.sum(cand_w * logw))
    return (logZ_sum - obs_sum) / float(val_mask.sum())


def score_compact_test_events(
    te: dict,
    mu12: np.ndarray,
    spec: dict,
    m_max: float = 15.0,
) -> Dict[str, np.ndarray]:
    """Exact Pinion 19L AA / 9L NT candidate evaluator over pre-indexed unique test parents.

    Because candidate probabilities p_ns depend ONLY on the unique parent ORF `upi`, we compute
    (p_ns, cell_sums) ONCE per unique test parent (`~4,917` parents total) and score all test events!
    """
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
    ev_obs_nspos = te["ev_obs_nspos"]
    ev_k_obs = te["ev_k_obs"]
    ev_a_obs = te["ev_a_obs"]

    n_up = len(up_L)
    n_ev = len(ev_upidx)

    dna_mode = spec.get("dna_mode", "mu12")  # "code_only", "mu12", or "qmut"
    Q_mut = spec.get("Q_mut")
    phi_mode = spec.get("phi_mode", "phi_cap")  # "none", "phi_cap", "hb_unbounded", "loglin"
    w_site = spec.get("w_site")  # [W, 20]
    log_rate_site = spec.get("log_rate_site")  # [W] e.g. log(alpha_i * omega_i)
    exch = spec.get("exch")
    u_pair = spec.get("u_pair")
    epistatic_mode = spec.get("epistatic_mode", "none")  # "none", "potts", "unified"
    nbrs = spec.get("nbrs")
    land = spec.get("land")

    parent_p_ns: List[np.ndarray] = [None] * n_up
    parent_cell_sums: List[np.ndarray] = [None] * n_up
    parent_nonwt_probs: List[np.ndarray] = [None] * n_up

    W = w_site.shape[0] if w_site is not None else 0

    for upi in range(n_up):
        s0, s1 = int(cand_off[upi]), int(cand_off[upi + 1])
        ks = cand_k[s0:s1]
        cols = cand_col[s0:s1]
        refs = cand_ref[s0:s1]
        vars_ = cand_var[s0:s1]

        if dna_mode == "code_only":
            logw = np.zeros(s1 - s0, dtype=np.float64)
        elif dna_mode == "mu12":
            logw = np.log(np.clip(mu12[cand_mutype[s0:s1]], 1e-30, None))
        elif dna_mode == "qmut":
            cf = cand_cfrom[s0:s1]
            ct = cand_cto[s0:s1]
            logw = np.log(np.clip(Q_mut[cf, ct], 1e-30, None))
        else:
            raise ValueError(f"Unknown dna_mode: {dna_mode}")

        if phi_mode != "none":
            if epistatic_mode == "none":
                de = w_site[cols, vars_] - w_site[cols, refs]
            else:
                al_aa = up_aligned_aa[upi]  # [W], 0..19 or 20 (gap)
                w_loc = w_site.copy()
                u2 = 0.0
                valid_w = al_aa < 20
                u1 = float(np.sum(w_site[np.nonzero(valid_w)[0], al_aa[valid_w]]))
                for ii in range(W):
                    ai = int(al_aa[ii])
                    for jj, Jm in nbrs[ii]:
                        aj = int(al_aa[jj])
                        if aj < 20:
                            col_j = Jm[:, aj]
                            w_loc[ii] += col_j
                            if ai < 20:
                                u2 += 0.5 * float(col_j[ai])
                du = w_loc[cols, vars_] - w_loc[cols, refs]
                if epistatic_mode == "potts" or land["kappa_glob"] <= 0.0:
                    de = du
                elif epistatic_mode == "unified":
                    u_cur = u1 + u2
                    kg, sg, u_th = land["kappa_glob"], land["sigma_glob"], land["u_thresh"]
                    e_cur = float(UnifiedRung4Head.apply_stability_cliff_np(u_cur, u_th, float(W), kg, sg))
                    de = UnifiedRung4Head.apply_stability_cliff_np(u_cur + du, u_th, float(W), kg, sg) - e_cur
                else:
                    raise ValueError(f"Unknown epistatic_mode: {epistatic_mode}")

            if phi_mode == "phi_cap":
                sel = log_phi_cap_np(de, m_max=m_max)
            elif phi_mode == "hb_unbounded":
                sel = np_log_phi_unbounded(de)
            elif phi_mode == "loglin":
                sel = de
            else:
                raise ValueError(f"Unknown phi_mode: {phi_mode}")
            logw = logw + sel

        if log_rate_site is not None:
            logw = logw + log_rate_site[cols]
        if exch is not None:
            logw = logw + exch[refs, vars_]
        if u_pair is not None:
            logw = logw + u_pair[cols, refs, vars_]

        lw_shift = logw - np.max(logw)
        w_ns = np.exp(lw_shift)
        p_ns = w_ns / float(w_ns.sum())
        parent_p_ns[upi] = p_ns

        Lp = int(up_L[upi])
        cell_sums = np.zeros((Lp, 20), dtype=np.float64)
        np.add.at(cell_sums, (ks, vars_), p_ns)
        parent_cell_sums[upi] = cell_sums

        r0, r1 = int(up_ref_off[upi]), int(up_ref_off[upi + 1])
        ref_per_k = up_ref_flat[r0:r1]
        wt_mask = np.zeros((Lp, 20), dtype=bool)
        wt_mask[np.arange(Lp), ref_per_k] = True
        parent_nonwt_probs[upi] = cell_sums[~wt_mask]

    ig_aa = np.empty(n_ev, dtype=np.float64)
    rq_aa = np.empty(n_ev, dtype=np.float64)
    ig_ns = np.empty(n_ev, dtype=np.float64)
    rq_ns = np.empty(n_ev, dtype=np.float64)

    for i in range(n_ev):
        upi = int(ev_upidx[i])
        p_ns = parent_p_ns[upi]
        p_obs_ns = float(p_ns[int(ev_obs_nspos[i])])
        n_cands_ns = len(p_ns)
        ig_ns[i] = math.log(max(p_obs_ns, 1e-30) * n_cands_ns)
        n_abv_ns = int((p_ns > p_obs_ns).sum())
        n_eq_ns = int((p_ns == p_obs_ns).sum())
        rq_ns[i] = (n_abv_ns + (n_eq_ns + 1.0) / 2.0) / n_cands_ns

        Lp = int(up_L[upi])
        grid = 19 * Lp
        p_obs_aa = float(parent_cell_sums[upi][int(ev_k_obs[i]), int(ev_a_obs[i])])
        nonwt = parent_nonwt_probs[upi]
        n_abv_aa = int((nonwt > p_obs_aa).sum())
        n_eq_aa = int((nonwt == p_obs_aa).sum())
        ig_aa[i] = math.log(max(p_obs_aa, 1e-30) * grid)
        rq_aa[i] = (n_abv_aa + (n_eq_aa + 1.0) / 2.0) / grid

    return {"ig_aa": ig_aa, "rq_aa": rq_aa, "ig_ns": ig_ns, "rq_ns": rq_ns}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--r3-ckpt", type=str, required=True)
    parser.add_argument("--r4-ckpt", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--hs-bridges", type=int, default=48)
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Benchmark 3A: Pinion Head-to-Head] Running on {device}...", flush=True)

    r3_model, r4_head, cal, m_max = load_v4_models_offline(args.r3_ckpt, args.r4_ckpt, device)
    z = np.load(args.bundle, allow_pickle=False)
    meta = json.loads(bytes(z["meta_json_bytes"]).decode("utf-8"))

    dataset_models: Dict[str, Dict[str, Dict[str, List[np.ndarray]]]] = {
        "rubisco": defaultdict(lambda: defaultdict(list)),
        "s9": defaultdict(lambda: defaultdict(list)),
    }
    test_meta_rows: Dict[str, List[dict]] = {"rubisco": [], "s9": []}
    tree_likelihood_by_frame: Dict[str, dict] = {}
    s9_frame_scores: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    for fr_obj in meta["frames"]:
        ds = fr_obj["dataset"]
        frame = fr_obj["frame"]
        width = int(fr_obj["width"])
        tf = time.time()
        p = f"{frame}_"
        fmeta = meta["frame_meta"][frame]
        print(f"\n==================== {ds}/{frame} (W={width}, N_msa={len(fmeta['taxa'])}) ====================", flush=True)

        enc_cod = z[p + "enc_codons"].astype(np.int64)
        enc_aa = z[p + "enc_aas"].astype(np.int64)
        dmat = z[p + "dist_mat"].astype(np.float64)
        f_esm = z[p + "f_esm"].astype(np.float32)
        sig_esm = z[p + "sigma_esm"].astype(np.float32)
        e_src = z[p + "edge_src"]
        e_dst = z[p + "edge_dst"]
        e_rev = z[p + "edge_rev"]
        e_feat = z[p + "edge_feat"]
        mu12 = z[p + "mu12"].astype(np.float64)

        # 1. Zero-shot Cross-Kingdom HyphAeon-Gen v4 landscape + exact Newick tree Felsenstein ladder + Hobolth-Stone
        tree_spec = compile_newick_to_level_tree(fmeta["newick_nt"], fmeta["taxa"])
        land = infer_v4_landscape(
            enc_cod, enc_aa, dmat, f_esm, sig_esm, e_src, e_dst, e_rev, e_feat,
            r3_model, r4_head, cal, m_max, device,
        )
        ladder_sum, fitted = evaluate_full_tree_ladder_and_hs(
            enc_cod, dmat, tree_spec, land, cal, m_max, device, n_hs_bridges=args.hs_bridges
        )
        tree_likelihood_by_frame[frame] = ladder_sum
        print(
            f"  [TreeLogL {frame}] R0(5p)={ladder_sum['Rung0_MG94_MultiHit_5p']['logL']:.1f} (BIC={ladder_sum['Rung0_MG94_MultiHit_5p']['BIC']:.1f}) | "
            f"R1_FEL={ladder_sum['Rung1_FEL']['logL']:.1f} (BIC={ladder_sum['Rung1_FEL']['BIC']:.1f}) | "
            f"R2a(6p)={ladder_sum['Rung2a_K4_ESM2']['logL']:.1f} (BIC={ladder_sum['Rung2a_K4_ESM2']['BIC']:.1f}) | "
            f"R2b_ExFEL={ladder_sum['Rung2b_K4_ESM2_ExcessFEL']['logL']:.1f} | "
            f"R3_ZS(1p)={ladder_sum['Rung3_HyphAeonGen_v4_ZeroShot']['logL_1p_locked_qmut']:.1f} "
            f"(BIC={ladder_sum['Rung3_HyphAeonGen_v4_ZeroShot']['BIC_1p_locked_qmut']:.1f}, Qml={ladder_sum['Rung3_HyphAeonGen_v4_ZeroShot']['logL_5p_dataset_qmut']:.1f}) | "
            f"R4_HS_gain={ladder_sum['Rung4_HyphAeonGen_v4_ZeroShot_HobolthStone']['r4_hobolth_stone_delta_total_nats']:+.2f} nats",
            flush=True,
        )

        # 2. Prepare test event dictionary & metadata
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
            "ev_obs_nspos": z[p + "te_ev_obs_nspos"].astype(np.int64),
            "ev_k_obs": z[p + "te_ev_k_obs"].astype(np.int64),
            "ev_a_obs": z[p + "te_ev_a_obs"].astype(np.int64),
        }
        nnham_arr = z[p + "te_ev_nnham"].astype(np.int64)
        siteent_arr = z[p + "te_ev_siteent"].astype(np.float64)
        for ei in range(len(nnham_arr)):
            test_meta_rows[ds].append({
                "frame": frame,
                "nn_hamming": int(nnham_arr[ei]),
                "site_entropy": float(siteent_arr[ei]),
                "pathway": fmeta["te_ev_pathways"][ei],
                "clade": fmeta["te_ev_clades"][ei],
            })

        # Physical CTMC nonsynonymous site rates for Rung 1, Rung 2b, Rung 3, and Stage-2 hyphy3
        r1_beta = np.clip(fitted["alphas1"] * fitted["omegas1"], 0.01, 50.0)
        r1_beta_eb = np.clip(0.9 * (fitted["alphas1"] * fitted["omegas1"]) + 0.1 * float(np.mean(fitted["alphas1"] * fitted["omegas1"])), 1e-4, 50.0)
        r2b_beta = np.clip(fitted["alphas2b"] * fitted["omegas2b"], 0.01, 50.0)
        r2b_beta_eb = np.clip(0.9 * (fitted["alphas2b"] * fitted["omegas2b"]) + 0.1 * float(np.mean(fitted["alphas2b"] * fitted["omegas2b"])), 1e-4, 50.0)
        r3_log_ao = np.log(np.clip(land["alpha_r3"] * land["omega_r3"], 1e-6, 50.0))

        # Stage-2 hyphy3 reference arrays
        single_esm = z[p + "single_founder_esm2"].astype(np.float64)
        ef_m = fmeta["hyphy3_esmfel"]
        ef_ord = np.argsort(np.asarray(ef_m["site"], dtype=int))
        ef_alpha = np.asarray(ef_m["alpha"], dtype=np.float64)[ef_ord]
        ef_oe = np.asarray(ef_m["omega_e"], dtype=np.float64)[ef_ord]
        ef_raw = np.clip(ef_alpha * ef_oe, 0.0, 50.0)
        ef_eb = np.clip(0.9 * ef_raw + 0.1 * float(np.mean(ef_raw)), 1e-4, 50.0)

        zero_c_specs = {
            "code_only": {"dna_mode": "code_only", "phi_mode": "none"},
            "Rung0_MG94_MultiHit_CF3x4": {"dna_mode": "qmut", "Q_mut": fitted["Q_mut_ml"], "phi_mode": "none"},
            "Rung0_MG94_mu12": {"dna_mode": "mu12", "phi_mode": "none"},
            "Rung1_FEL_CF3x4": {"dna_mode": "qmut", "Q_mut": fitted["Q_mut_ml"], "phi_mode": "none", "log_rate_site": np.log(r1_beta)},
            "Rung1_FEL_EB_mu12": {"dna_mode": "mu12", "phi_mode": "none", "log_rate_site": np.log(r1_beta_eb)},
            "ESM2_K4_ZeroShot_CF3x4": {"dna_mode": "qmut", "Q_mut": land["Q_mut"], "phi_mode": "phi_cap", "w_site": land["w_esm"]},
            "Rung2a_K4_ESM2_CF3x4": {"dna_mode": "qmut", "Q_mut": fitted["Q_mut_ml"], "phi_mode": "phi_cap", "w_site": fitted["beta_2a"] * land["w_esm"]},
            "Rung2a_K4_ESM2_mu12": {"dna_mode": "mu12", "phi_mode": "phi_cap", "w_site": fitted["beta_2a"] * land["w_esm"]},
            "Rung2b_K4_ESM2_ExcessFEL_CF3x4": {
                "dna_mode": "qmut", "Q_mut": fitted["Q_mut_ml"], "phi_mode": "phi_cap",
                "w_site": fitted["beta_2a"] * land["w_esm"], "log_rate_site": np.log(r2b_beta_eb),
            },
            "Rung2b_K4_ESM2_ExcessFEL_mu12": {
                "dna_mode": "mu12", "phi_mode": "phi_cap",
                "w_site": fitted["beta_2a"] * land["w_esm"], "log_rate_site": np.log(r2b_beta_eb),
            },
            "Rung3_HyphAeonGen_v4_Site_ZS_CF3x4": {
                "dna_mode": "qmut", "Q_mut": land["Q_mut"], "phi_mode": "phi_cap",
                "w_site": land["w_r3"], "log_rate_site": r3_log_ao,
            },
            "Rung3_HyphAeonGen_v4_Site_ZS_mu12": {
                "dna_mode": "mu12", "phi_mode": "phi_cap",
                "w_site": land["w_r3"], "log_rate_site": r3_log_ao,
            },
            "Rung3_HyphAeonGen_v4_FieldOnly_ZS_mu12": {
                "dna_mode": "mu12", "phi_mode": "phi_cap", "w_site": land["w_r3"],
            },
            "Rung4_HyphAeonGen_v4_PottsJij_ZS_CF3x4": {
                "dna_mode": "qmut", "Q_mut": land["Q_mut"], "phi_mode": "phi_cap",
                "w_site": land.get("w_r4_unary", land["w_r3"]), "log_rate_site": r3_log_ao,
                "epistatic_mode": "potts", "nbrs": land["nbrs"], "land": land,
            },
            "Rung4_HyphAeonGen_v4_PottsJij_ZS_mu12": {
                "dna_mode": "mu12", "phi_mode": "phi_cap",
                "w_site": land.get("w_r4_unary", land["w_r3"]), "log_rate_site": r3_log_ao,
                "epistatic_mode": "potts", "nbrs": land["nbrs"], "land": land,
            },
            "Rung4_HyphAeonGen_v4_Unified_ZS_CF3x4": {
                "dna_mode": "qmut", "Q_mut": land["Q_mut"], "phi_mode": "phi_cap",
                "w_site": land.get("w_r4_unary", land["w_r3"]), "log_rate_site": r3_log_ao,
                "epistatic_mode": "unified", "nbrs": land["nbrs"], "land": land,
            },
            "Rung4_HyphAeonGen_v4_Unified_ZS_mu12": {
                "dna_mode": "mu12", "phi_mode": "phi_cap",
                "w_site": land.get("w_r4_unary", land["w_r3"]), "log_rate_site": r3_log_ao,
                "epistatic_mode": "unified", "nbrs": land["nbrs"], "land": land,
            },
            "hyphy3_esmfel_ctmc_eb_mu12": {
                "dna_mode": "mu12", "phi_mode": "hb_unbounded",
                "w_site": float(ef_m["beta_0"]) * single_esm, "log_rate_site": np.log(ef_eb),
            },
        }

        frame_res = {}
        for mname, sp_cfg in zero_c_specs.items():
            sc = score_compact_test_events(te, mu12, sp_cfg, m_max=m_max)
            frame_res[mname] = sc
            for k, arr in sc.items():
                dataset_models[ds][mname][k].append(arr)
            if mname in (
                "Rung0_MG94_MultiHit_CF3x4", "Rung1_FEL_EB_mu12", "Rung2a_K4_ESM2_mu12",
                "Rung2b_K4_ESM2_ExcessFEL_mu12", "Rung3_HyphAeonGen_v4_Site_ZS_CF3x4",
                "Rung3_HyphAeonGen_v4_Site_ZS_mu12", "Rung4_HyphAeonGen_v4_PottsJij_ZS_CF3x4",
                "Rung4_HyphAeonGen_v4_PottsJij_ZS_mu12",
            ):
                print(
                    f"  ZeroCorpus {mname:40s}: IG_AA={sc['ig_aa'].mean():.4f} Rec_AA={(sc['rq_aa']<=RECALL_Q).mean():.4f} "
                    f"IG_ns={sc['ig_ns'].mean():.4f} Rec_ns={(sc['rq_ns']<=RECALL_Q).mean():.4f}",
                    flush=True,
                )

        # 3. Fit Track B strictly context-free corpus models (CF0-CF4) on split == 'train'
        pool = CompactTrainPool(z, p, width, fmeta["n_parents_pool"], fmeta["n_states_pool"])
        all_train_mask = np.ones(len(pool.ev_obs_cidx), dtype=bool)
        lam_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        best_lam_cf0 = min(lam_grid, key=lambda l: eval_pool_nll(pool, pool.val_mask, fit_context_free_model(pool, pool.fit_mask, "CF0", l, steps=60)))
        lam_grid_esm = [1e-3, 1e-2, 1e-1]
        best_lam_cf3 = min(lam_grid_esm, key=lambda l: eval_pool_nll(pool, pool.val_mask, fit_context_free_model(pool, pool.fit_mask, "CF3", l, esm_mat=single_esm, steps=60)))
        lam_grid_cf4 = [0.05, 0.25, 1.0]
        best_lam_cf4 = min(lam_grid_cf4, key=lambda l: eval_pool_nll(pool, pool.val_mask, fit_context_free_model(pool, pool.fit_mask, "CF4", l, esm_mat=single_esm, steps=60)))

        cf_configs = [
            ("CF0_mutsel", "CF0", best_lam_cf0, None),
            ("CF1_mutsel_siterate", "CF1", best_lam_cf0, None),
            ("CF1_loglin", "CF1_loglin", best_lam_cf0, None),
            ("CF2_mutsel_siterate_exch", "CF2", best_lam_cf0, None),
            ("CF3_mutsel_siterate_exch_esm2", "CF3", best_lam_cf3, single_esm),
            ("CF4_site_pair_rate", "CF4", best_lam_cf4, single_esm),
        ]
        for label, mode, lam, em in cf_configs:
            ft_full = fit_context_free_model(pool, all_train_mask, mode, lam, esm_mat=em, steps=60)
            phi_m = "loglin" if ft_full["use_loglin"] else "hb_unbounded"
            sp_cf = {
                "dna_mode": "mu12",
                "phi_mode": phi_m,
                "w_site": ft_full["beta"],
                "log_rate_site": ft_full["omega_site"],
                "exch": ft_full["exch"],
                "u_pair": ft_full["u_pair"],
            }
            sc = score_compact_test_events(te, mu12, sp_cf, m_max=m_max)
            frame_res[label] = sc
            for k, arr in sc.items():
                dataset_models[ds][label][k].append(arr)

        if ds == "s9":
            s9_frame_scores[frame] = frame_res
        print(f"  Finished {frame} in {time.time() - tf:.1f}s", flush=True)

    # 4. Aggregate dataset-level bootstrap results, stratifications, and upstream Pinion comparisons
    scores_map = {"rubisco": meta["scores_rubisco"], "s9": meta["scores_s9"]}
    ablation_map = {"rubisco": meta["ablation_rubisco"], "s9": meta["ablation_s9"]}

    main_results: Dict[str, List[dict]] = {"rubisco": [], "s9": []}
    distance_stratification: Dict[str, List[dict]] = {"rubisco": [], "s9": []}
    entropy_stratification: Dict[str, List[dict]] = {"rubisco": [], "s9": []}
    rubisco_pathway_stratification: List[dict] = []
    s9_by_phylum: List[dict] = []

    for ds in ["rubisco", "s9"]:
        ref_scores = scores_map[ds]
        ab_arms = {a["id"]: a for a in ablation_map[ds]["arms"]}
        clade_idx = np.asarray(ref_scores["clade"], dtype=np.int64)
        boot = CladeBootstrap(clade_idx, reps=2000, seed=0)

        pin_primary_ig = np.asarray(ref_scores["primary"]["ig_aa"], dtype=np.float64)
        pin_primary_rq = (np.asarray(ref_scores["primary"]["rq_aa"], dtype=np.float64) <= RECALL_Q).astype(np.float64)
        pin_cf_ig = np.asarray(ref_scores["arms"]["context_free"]["ig_aa"], dtype=np.float64)
        pin_cf_rq = (np.asarray(ref_scores["arms"]["context_free"]["rq_aa"], dtype=np.float64) <= RECALL_Q).astype(np.float64)

        our_co = np.concatenate(dataset_models[ds]["code_only"]["ig_aa"])
        ref_co = np.asarray(ref_scores["code_only"]["ig_aa"], dtype=np.float64)
        assert float(np.max(np.abs(our_co - ref_co))) < 1e-4

        # Add Pinion per-row upstream arms
        upstream_row_arms = [
            ("pinion_primary_esmc600m", pin_primary_ig, pin_primary_rq, ab_arms["primary"]["values"]["ig_ns"], ab_arms["primary"]["values"]["recall_ns"]),
            ("pinion_antigen_e64", np.asarray(ref_scores["arms"]["antigen"]["ig_aa"], float), (np.asarray(ref_scores["arms"]["antigen"]["rq_aa"], float) <= RECALL_Q).astype(float), None, None),
            ("pinion_context_free", pin_cf_ig, pin_cf_rq, None, None),
            ("pinion_pssm", np.asarray(ref_scores["arms"]["pssm"]["ig_aa"], float), (np.asarray(ref_scores["arms"]["pssm"]["rq_aa"], float) <= RECALL_Q).astype(float), None, None),
        ]
        for mid, ig_arr, rec_arr, igns_v, recns_v in upstream_row_arms:
            ig_m, ig_lo, ig_hi = boot.summarize(ig_arr)
            rc_m, rc_lo, rc_hi = boot.summarize(rec_arr)
            dig_p, dig_plo, dig_phi = boot.summarize(ig_arr - pin_primary_ig)
            dig_c, dig_clo, dig_chi = boot.summarize(ig_arr - pin_cf_ig)
            main_results[ds].append({
                "track": "Pinion_Upstream",
                "model": mid,
                "ig_aa": ig_m, "ig_aa_ci95": [ig_lo, ig_hi],
                "recall_aa_at_10pct": rc_m, "recall_aa_ci95": [rc_lo, rc_hi],
                "ig_ns": igns_v, "recall_ns_at_10pct": recns_v,
                "delta_ig_aa_vs_pinion_primary": dig_p, "delta_vs_primary_ci95": [dig_plo, dig_phi],
                "delta_ig_aa_vs_pinion_cf": dig_c, "delta_vs_cf_ci95": [dig_clo, dig_chi],
                "n_rows": len(ig_arr),
            })

        # Add published ablation arms (ESMC-600M zeroshot, ESMC-600M frozen, loglinear, mu_uniform)
        for ab_id, label in [
            ("zeroshot", "ESMC_600M_zeroshot"),
            ("frozen", "ESMC_600M_frozen_readout"),
            ("loglinear", "pinion_loglinear_no_kimura"),
            ("mu_uniform", "pinion_mu_uniform"),
        ]:
            if ab_id in ab_arms:
                arm = ab_arms[ab_id]
                v = arm["values"]
                iv = arm["interval"]
                dl = arm["delta"]
                main_results[ds].append({
                    "track": "Pinion_Ablation",
                    "model": label,
                    "ig_aa": v["ig_aa"], "ig_aa_ci95": [iv["ig_aa"]["lo"], iv["ig_aa"]["hi"]],
                    "recall_aa_at_10pct": v["recall_aa"], "recall_aa_ci95": [iv["recall_aa"]["lo"], iv["recall_aa"]["hi"]],
                    "ig_ns": v["ig_ns"], "recall_ns_at_10pct": v["recall_ns"],
                    "delta_ig_aa_vs_pinion_primary": dl["ig_aa"]["d"] if dl and dl.get("ig_aa") else None,
                    "delta_vs_primary_ci95": [dl["ig_aa"]["lo"], dl["ig_aa"]["hi"]] if dl and dl.get("ig_aa") else None,
                    "delta_ig_aa_vs_pinion_cf": v["ig_aa"] - float(pin_cf_ig.mean()),
                    "delta_vs_cf_ci95": None,
                    "n_rows": len(pin_primary_ig),
                })

        # Add our executed models
        for mname, arrays in dataset_models[ds].items():
            ig_arr = np.concatenate(arrays["ig_aa"])
            rec_arr = (np.concatenate(arrays["rq_aa"]) <= RECALL_Q).astype(np.float64)
            igns_arr = np.concatenate(arrays["ig_ns"])
            recns_arr = (np.concatenate(arrays["rq_ns"]) <= RECALL_Q).astype(np.float64)
            ig_m, ig_lo, ig_hi = boot.summarize(ig_arr)
            rc_m, rc_lo, rc_hi = boot.summarize(rec_arr)
            igns_m, igns_lo, igns_hi = boot.summarize(igns_arr)
            rcns_m, rcns_lo, rcns_hi = boot.summarize(recns_arr)
            dig_p, dig_plo, dig_phi = boot.summarize(ig_arr - pin_primary_ig)
            dig_c, dig_clo, dig_chi = boot.summarize(ig_arr - pin_cf_ig)
            if mname.startswith("CF"):
                trk = "TrackB_Corpus_ContextFree"
            elif "HyphAeonGen" in mname:
                trk = "HyphAeonGen_v4_ZeroShot_CrossKingdom"
            else:
                trk = "ZeroCorpus_Phylogenetic_Hierarchy"
            main_results[ds].append({
                "track": trk,
                "model": mname,
                "ig_aa": ig_m, "ig_aa_ci95": [ig_lo, ig_hi],
                "recall_aa_at_10pct": rc_m, "recall_aa_ci95": [rc_lo, rc_hi],
                "ig_ns": igns_m, "ig_ns_ci95": [igns_lo, igns_hi],
                "recall_ns_at_10pct": rcns_m, "recall_ns_ci95": [rcns_lo, rcns_hi],
                "delta_ig_aa_vs_pinion_primary": dig_p, "delta_vs_primary_ci95": [dig_plo, dig_phi],
                "delta_ig_aa_vs_pinion_cf": dig_c, "delta_vs_cf_ci95": [dig_clo, dig_chi],
                "n_rows": len(ig_arr),
            })

        # Build row-level stratification dataframe
        meta_df = pd.DataFrame(test_meta_rows[ds])
        strat_models = {
            "pinion_primary_esmc600m": (pin_primary_ig, pin_primary_rq),
            "pinion_antigen_e64": (np.asarray(ref_scores["arms"]["antigen"]["ig_aa"], float), (np.asarray(ref_scores["arms"]["antigen"]["rq_aa"], float) <= RECALL_Q).astype(float)),
            "pinion_context_free": (pin_cf_ig, pin_cf_rq),
            "pinion_pssm": (np.asarray(ref_scores["arms"]["pssm"]["ig_aa"], float), (np.asarray(ref_scores["arms"]["pssm"]["rq_aa"], float) <= RECALL_Q).astype(float)),
        }
        for mname in [
            "Rung0_MG94_MultiHit_CF3x4",
            "Rung1_FEL_EB_mu12",
            "Rung2a_K4_ESM2_CF3x4",
            "Rung2a_K4_ESM2_mu12",
            "Rung2b_K4_ESM2_ExcessFEL_mu12",
            "Rung3_HyphAeonGen_v4_Site_ZS_CF3x4",
            "Rung3_HyphAeonGen_v4_Site_ZS_mu12",
            "Rung4_HyphAeonGen_v4_PottsJij_ZS_CF3x4",
            "Rung4_HyphAeonGen_v4_PottsJij_ZS_mu12",
            "Rung4_HyphAeonGen_v4_Unified_ZS_mu12",
            "hyphy3_esmfel_ctmc_eb_mu12",
            "CF0_mutsel",
            "CF1_mutsel_siterate",
            "CF2_mutsel_siterate_exch",
            "CF3_mutsel_siterate_exch_esm2",
            "CF4_site_pair_rate",
        ]:
            strat_models[mname] = (
                np.concatenate(dataset_models[ds][mname]["ig_aa"]),
                (np.concatenate(dataset_models[ds][mname]["rq_aa"]) <= RECALL_Q).astype(np.float64),
            )

        dvals = meta_df["nn_hamming"].to_numpy()
        bins = [
            ("d=0 (exact train AA)", lambda d: d == 0),
            ("d=1-2 AA", lambda d: (d >= 1) & (d <= 2)),
            ("d=3-5 AA", lambda d: (d >= 3) & (d <= 5)),
            ("d>=6 AA", lambda d: d >= 6),
        ]
        for blabel, bfn in bins:
            bm = bfn(dvals)
            if int(bm.sum()) == 0:
                continue
            row_d = {"bin": blabel, "n_rows": int(bm.sum()), "models": {}}
            for mname, (ig_v, rc_v) in strat_models.items():
                row_d["models"][mname] = {
                    "ig_aa": float(ig_v[bm].mean()),
                    "recall_aa_at_10pct": float(rc_v[bm].mean()),
                    "delta_vs_pinion_primary": float((ig_v[bm] - pin_primary_ig[bm]).mean()),
                }
            distance_stratification[ds].append(row_d)

        ent_vals = meta_df["site_entropy"].to_numpy()
        qs = np.nanpercentile(ent_vals, [0, 25, 50, 75, 100])
        for qi in range(4):
            qm = (ent_vals >= qs[qi]) & (ent_vals < qs[qi + 1]) if qi < 3 else (ent_vals >= qs[qi]) & (ent_vals <= qs[qi + 1])
            row_e = {"quartile": f"Q{qi+1} ({qs[qi]:.2f}-{qs[qi+1]:.2f})", "n_rows": int(qm.sum()), "models": {}}
            for mname, (ig_v, rc_v) in strat_models.items():
                row_e["models"][mname] = {
                    "ig_aa": float(ig_v[qm].mean()),
                    "recall_aa_at_10pct": float(rc_v[qm].mean()),
                }
            entropy_stratification[ds].append(row_e)

        if ds == "rubisco":
            for pw in ["C3", "C4", "CAM"]:
                pm = (meta_df["pathway"] == pw).to_numpy()
                if int(pm.sum()) == 0:
                    continue
                row_p = {"pathway": pw, "n_rows": int(pm.sum()), "models": {}}
                for mname, (ig_v, rc_v) in strat_models.items():
                    row_p["models"][mname] = {
                        "ig_aa": float(ig_v[pm].mean()),
                        "recall_aa_at_10pct": float(rc_v[pm].mean()),
                        "delta_vs_pinion_primary": float((ig_v[pm] - pin_primary_ig[pm]).mean()),
                    }
                rubisco_pathway_stratification.append(row_p)

    # S9 per-phylum breakdown
    s9_frames_meta = np.asarray(meta["scores_s9"]["frame"])
    s9_p_ig = np.asarray(meta["scores_s9"]["primary"]["ig_aa"], float)
    s9_p_rq = (np.asarray(meta["scores_s9"]["primary"]["rq_aa"], float) <= RECALL_Q).astype(float)
    s9_cf_ig = np.asarray(meta["scores_s9"]["arms"]["context_free"]["ig_aa"], float)
    s9_cf_rq = (np.asarray(meta["scores_s9"]["arms"]["context_free"]["rq_aa"], float) <= RECALL_Q).astype(float)
    s9_pssm_ig = np.asarray(meta["scores_s9"]["arms"]["pssm"]["ig_aa"], float)
    s9_ag_ig = np.asarray(meta["scores_s9"]["arms"]["antigen"]["ig_aa"], float)
    for ph in ["actino", "bacillota", "bacter", "cyano", "pseudo"]:
        fm = s9_frames_meta == ph
        ph_obj = {
            "phylum": ph,
            "n_rows": int(fm.sum()),
            "models": {
                "pinion_primary_esmc600m": {"ig_aa": float(s9_p_ig[fm].mean()), "recall_aa_at_10pct": float(s9_p_rq[fm].mean())},
                "pinion_antigen_e64": {"ig_aa": float(s9_ag_ig[fm].mean())},
                "pinion_context_free": {"ig_aa": float(s9_cf_ig[fm].mean()), "recall_aa_at_10pct": float(s9_cf_rq[fm].mean())},
                "pinion_pssm": {"ig_aa": float(s9_pssm_ig[fm].mean())},
            },
        }
        for mname, sc in s9_frame_scores[ph].items():
            ph_obj["models"][mname] = {
                "ig_aa": float(sc["ig_aa"].mean()),
                "recall_aa_at_10pct": float((sc["rq_aa"] <= RECALL_Q).mean()),
                "ig_ns": float(sc["ig_ns"].mean()),
                "recall_ns_at_10pct": float((sc["rq_ns"] <= RECALL_Q).mean()),
            }
        s9_by_phylum.append(ph_obj)

    out_payload = {
        "benchmark": "3A_head_to_head_vs_pinion_bedford_2026",
        "device": str(device),
        "elapsed_sec": round(time.time() - t_all, 2),
        "zero_shot_transfer_regime": "100% mammalian TOGA training -> zero-shot plant chloroplast rbcL + 5 bacterial S9 phyla",
        "bootstrap_protocol": {"unit": "heldout_clade", "reps": 2000, "seed": 0, "recall_quantile": RECALL_Q},
        "main_results": main_results,
        "s9_by_phylum": s9_by_phylum,
        "distance_stratification": distance_stratification,
        "entropy_stratification": entropy_stratification,
        "rubisco_pathway_stratification": rubisco_pathway_stratification,
        "tree_log_likelihood_and_hobolth_stone": tree_likelihood_by_frame,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / f".tmp_{os.getpid()}_{out_p.name}"
    tmp_p.write_text(json.dumps(out_payload, indent=2) + "\n")
    os.replace(tmp_p, out_p)

    print(f"\n[Benchmark 3A] SAVED {out_p} in {out_payload['elapsed_sec']}s!", flush=True)
    for ds in ["rubisco", "s9"]:
        print(f"\n--- {ds.upper()} HEAD-TO-HEAD SUMMARY ---")
        for row in main_results[ds]:
            print(
                f"  {row['model']:42s} | IG_AA={row['ig_aa']:7.4f} [{row['ig_aa_ci95'][0]:7.4f}, {row['ig_aa_ci95'][1]:7.4f}] "
                f"| Rec@10%={row['recall_aa_at_10pct']:.4f} | IG_ns={str(round(row['ig_ns'],4)) if row['ig_ns'] is not None else 'NA':>7s}"
            )


if __name__ == "__main__":
    main()
