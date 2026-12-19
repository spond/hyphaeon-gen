"""Rung 6: Unified Reversible Coding-DNA (CDS) & Biophysical Macrostate Naturalness Layer.

Extends `HyphAeon-Gen` (`Rung 4 Sparse-J`) generative sequence evolution (`simulate --mode tree`
and `simulate --mode denovo`) over all 61^L sense-codon sequences while preserving exact 61^L
microscopic detailed balance (< 1e-12):

  1. Coding-DNA (CDS) Synonymous & Dinucleotide Sub-Hamiltonian (100% AA-marginal invariant):
     - Three-tier Empirical-Bayes synonymous codon hierarchy (`site i -> gene F61 -> intra-codon DF61`)
       weighted by O(L*N) clone-guarded Henikoff clade weights, ensuring even newly mutated or rare
       amino-acid boxes inherit gene-wide `NCG` (`pos2-3`) and `CGN/AGR` (`pos1-2`) `RSCU`.
     - Hoeffding-orthogonalized cross-codon boundary `pos3 -> pos1` (`C3pG1` / `UpA`) dinucleotide
       coupling `j_dinuc[4, 4]` with evidence-weighted local neighbor de-confounding.
     - Symmetric methylated-`5mCpG <-> TpG / CpA` kinetic transition acceleration `mu_cpg >= 1`
       plus exact 61-codon Felsenstein root pruning incorporating `h_syn_marginal`.
     - Optional branch-specific `GC3 / gBGC` synonymous `RSCU` drift (`phylo-ou` zero-peek
       Ornstein-Uhlenbeck drift, `clade-empirical` ancestral reconstruction, or `none`).

  2. Collective Biophysical Macrostate Sub-Hamiltonian (O(1) incremental updates):
     - Clade-calibrated harmonic potentials on global net charge (pH 7.4) and Kyte-Doolittle
       hydropathy, preventing `~5x` charge-variance runaway in long coupled-MH trajectories.
     - Excess non-conserved free-cysteine penalty and conserved disulfide even-Cys parity."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from .primitives import (
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA_NP,
    MIN_REL_LOG_FITNESS,
    SENSE_CODONS,
    compute_site_acl_tree_weights,
    phi_cap_np,
)

_NUC_TO_IDX = {"T": 0, "C": 1, "A": 2, "G": 3}
IDX_T, IDX_C, IDX_A, IDX_G = 0, 1, 2, 3

CODON_POS1_NUC = np.array([_NUC_TO_IDX[s[0]] for s in SENSE_CODONS], dtype=np.int64)
CODON_POS2_NUC = np.array([_NUC_TO_IDX[s[1]] for s in SENSE_CODONS], dtype=np.int64)
CODON_POS3_NUC = np.array([_NUC_TO_IDX[s[2]] for s in SENSE_CODONS], dtype=np.int64)
CODON_IS_GC3 = np.array([1.0 if s[2] in ("G", "C") else 0.0 for s in SENSE_CODONS], dtype=np.float64)
AA_TO_CODONS = [np.flatnonzero(CODON_TO_AA_NP == a) for a in range(20)]

# AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_CHARGE_74 = np.array(
    [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, +0.1, 0.0, +1.0, 0.0, 0.0, 0.0, 0.0, 0.0, +1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float64,
)
AA_KD_HYDRO = np.array(
    [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3],
    dtype=np.float64,
)
IDX_CYS = AA_TO_IDX["C"]


def _build_symmetric_codon_kinetic_masks() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute strictly symmetric 61x61 single-nt masks (`M[c, c'] == M[c', c]`):
      - `intra_cpg`: intra-codon `CGN <-> TGN/CAN` (`pos1-2`) or `NCG <-> NTG/NCA` (`pos2-3`).
      - `p1_ga`: `pos1` `G <-> A` transition (cross-codon `C3|G1 <-> C3|A1` when prev `pos3 == C`).
      - `p3_ct`: `pos3` `C <-> T` transition (cross-codon `C3|G1 <-> T3|G1` when next `pos1 == G`).
      - `gc3_flip`: `pos3` `AT <-> GC` flip (symmetric recombination/gBGC hotspot turnover)."""
    intra = np.zeros((61, 61), dtype=bool)
    p1_ga = np.zeros((61, 61), dtype=bool)
    p3_ct = np.zeros((61, 61), dtype=bool)
    gc3_flip = np.zeros((61, 61), dtype=bool)
    for c1, s1 in enumerate(SENSE_CODONS):
        for c2, s2 in enumerate(SENSE_CODONS):
            diffs = [k for k in range(3) if s1[k] != s2[k]]
            if len(diffs) != 1:
                continue
            k = diffs[0]
            pair_12 = {s1[0:2], s2[0:2]}
            pair_23 = {s1[1:3], s2[1:3]}
            if ("CG" in pair_12 and ("TG" in pair_12 or "CA" in pair_12)) or (
                "CG" in pair_23 and ("TG" in pair_23 or "CA" in pair_23)
            ):
                intra[c1, c2] = True
            if k == 0 and {s1[0], s2[0]} == {"G", "A"}:
                p1_ga[c1, c2] = True
            if k == 2 and {s1[2], s2[2]} == {"C", "T"}:
                p3_ct[c1, c2] = True
            if k == 2 and ((s1[2] in "GC") != (s2[2] in "GC")):
                gc3_flip[c1, c2] = True
    return intra, p1_ga, p3_ct, gc3_flip


INTRA_CPG_TRANS_MASK, POS1_GA_TRANS_MASK, POS3_CT_TRANS_MASK, POS3_GC_FLIP_MASK = _build_symmetric_codon_kinetic_masks()


def compute_fast_henikoff_clade_weights(enc_codons: np.ndarray) -> Tuple[np.ndarray, float]:
    """O(L * N) clone-guarded Henikoff-Henikoff sequence weights and effective sample size N_eff."""
    cod = np.asarray(enc_codons, dtype=np.int64)
    L, N = cod.shape
    if N <= 1:
        return np.ones(max(N, 1), dtype=np.float64), float(max(N, 1))
    valid = (cod >= 0) & (cod < 61)
    seq_scores = np.zeros(N, dtype=np.float64)
    n_active_sites = 0
    for i in range(L):
        vm = valid[i]
        if not np.any(vm):
            continue
        ci = cod[i, vm]
        cnts = np.bincount(ci, minlength=61)
        k_types = int(np.sum(cnts > 0))
        if k_types > 0:
            n_active_sites += 1
            seq_scores[vm] += 1.0 / (float(k_types) * cnts[ci].astype(np.float64))
    tot = float(np.sum(seq_scores))
    w = (seq_scores / tot) if (tot > 1e-12 and n_active_sites > 0) else np.full(N, 1.0 / float(N), dtype=np.float64)
    neff_raw = 1.0 / max(float(np.sum(w * w)), 1e-12)

    het_list = []
    for i in range(L):
        vm = valid[i]
        if np.any(vm):
            p_i = np.bincount(cod[i, vm], weights=w[vm], minlength=61)
            s_pi = float(np.sum(p_i))
            if s_pi > 1e-12:
                p_i /= s_pi
                het_list.append(1.0 - float(np.sum(p_i * p_i)))
    mean_het = float(np.mean(het_list)) if het_list else 0.0
    neff = 1.0 + (neff_raw - 1.0) * min(1.0, mean_het / 0.08)
    return w, neff


def _compute_df61_intracodon_prior_cond(gene_cnt_61: np.ndarray, p_cf_cond: np.ndarray) -> np.ndarray:
    """Shared 16-parameter intra-codon `pos1 -> pos2 -> pos3` dinucleotide Markov prior `p_df61(c | a)`.
    Pools `pos1-2` and `pos2-3` CpG/UpA biases across all 20 amino acids so even absent AA boxes on
    short (L < 80) domains inherit accurate vertebrate intra-codon NCG/CGN suppression."""
    t12 = np.full((4, 4), 0.25, dtype=np.float64)
    t23 = np.full((4, 4), 0.25, dtype=np.float64)
    p1 = np.full(4, 0.25, dtype=np.float64)
    for c_idx in range(61):
        v = float(gene_cnt_61[c_idx])
        b1, b2, b3 = int(CODON_POS1_NUC[c_idx]), int(CODON_POS2_NUC[c_idx]), int(CODON_POS3_NUC[c_idx])
        p1[b1] += v
        t12[b1, b2] += v
        t23[b2, b3] += v
    p1 /= np.sum(p1)
    t12 /= np.sum(t12, axis=1, keepdims=True)
    t23 /= np.sum(t23, axis=1, keepdims=True)

    raw_61 = p1[CODON_POS1_NUC] * t12[CODON_POS1_NUC, CODON_POS2_NUC] * t23[CODON_POS2_NUC, CODON_POS3_NUC]
    p_df_cond = np.zeros(61, dtype=np.float64)
    tot_cods = float(np.sum(gene_cnt_61))
    w_df = tot_cods / (tot_cods + 12.0)
    for a in range(20):
        cs = AA_TO_CODONS[a]
        if len(cs) <= 1:
            p_df_cond[cs] = 1.0
            continue
        sub = raw_61[cs]
        s_sub = float(np.sum(sub))
        p_d = (sub / s_sub) if s_sub > 1e-30 else p_cf_cond[cs]
        p_df_cond[cs] = w_df * p_d + (1.0 - w_df) * p_cf_cond[cs]
        p_df_cond[cs] /= np.sum(p_df_cond[cs])
    return p_df_cond


def _estimate_whole_cds_cpg_oe(cod: np.ndarray, adj_contig: np.ndarray, w_seq: np.ndarray) -> float:
    L, N = cod.shape
    valid = (cod >= 0) & (cod < 61)
    cnt_61 = np.zeros(61, dtype=np.float64)
    for i in range(L):
        vm = valid[i]
        if np.any(vm):
            cnt_61 += np.bincount(cod[i, vm], weights=w_seq[vm], minlength=61)
    tot_cod = float(np.sum(cnt_61))
    if tot_cod <= 1.0:
        return 1.0
    n_c = sum(float(cnt_61[c]) * s.count("C") for c, s in enumerate(SENSE_CODONS))
    n_g = sum(float(cnt_61[c]) * s.count("G") for c, s in enumerate(SENSE_CODONS))
    n_cg_in = sum(
        float(cnt_61[c]) * ((1 if s[0:2] == "CG" else 0) + (1 if s[1:3] == "CG" else 0))
        for c, s in enumerate(SENSE_CODONS)
    )
    n_cg_31 = 0.0
    n_junc = 0.0
    idx_l = np.flatnonzero(adj_contig)
    if idx_l.size > 0:
        cl = cod[idx_l]
        cr = cod[idx_l + 1]
        vm = (cl >= 0) & (cl < 61) & (cr >= 0) & (cr < 61)
        if np.any(vm):
            w_broad = np.broadcast_to(w_seq[None, :], cl.shape)[vm]
            n_junc = float(np.sum(w_broad))
            is_cg = (CODON_POS3_NUC[cl[vm]] == IDX_C) & (CODON_POS1_NUC[cr[vm]] == IDX_G)
            n_cg_31 = float(np.sum(w_broad[is_cg]))
    p_c = n_c / max(3.0 * tot_cod, 1e-12)
    p_g = n_g / max(3.0 * tot_cod, 1e-12)
    denom = max(p_c * p_g, 1e-6)
    return float(((n_cg_in + n_cg_31) / max(2.0 * tot_cod + n_junc, 1.0)) / denom)


def _infer_macrostate_targets(
    enc_aas: np.ndarray,
    w_unit: np.ndarray,
    *,
    dist_mat: Optional[np.ndarray] = None,
    kappa_q: float = 0.65,
    kappa_h: float = 0.50,
    kappa_cys: float = 0.80,
) -> dict:
    aas = np.asarray(enc_aas, dtype=np.int64)
    L, N = aas.shape
    valid = (aas >= 0) & (aas < 20)
    cov_by_tax = np.mean(valid, axis=0)
    keep_t = np.flatnonzero(cov_by_tax >= 0.80)
    if keep_t.size == 0:
        keep_t = np.arange(N)

    if dist_mat is not None and dist_mat.shape == (N, N) and N <= 96:
        w_site = compute_site_acl_tree_weights(dist_mat, valid)
        w_tax = np.mean(w_site[:, keep_t], axis=0).astype(np.float64)
    else:
        w_tax = w_unit[keep_t].astype(np.float64)
    w_tax = w_tax / max(float(np.sum(w_tax)), 1e-12)

    cys_freq = np.zeros(L, dtype=np.float64)
    for i in range(L):
        vm = valid[i]
        if np.any(vm):
            cys_freq[i] = float(np.sum(w_unit[vm] * (aas[i, vm] == IDX_CYS)) / max(float(np.sum(w_unit[vm])), 1e-12))
    cons_cys = cys_freq >= 0.50

    q_vals, h_vals, free_cys_vals, even_flags = [], [], [], []
    for t in keep_t.tolist():
        col = aas[:, t]
        vm = (col >= 0) & (col < 20)
        scale = float(L) / max(float(np.sum(vm)), 1.0)
        q_vals.append(float(np.sum(AA_CHARGE_74[col[vm]])) * scale)
        h_vals.append(float(np.sum(AA_KD_HYDRO[col[vm]])) * scale)
        free_cys_vals.append(float(np.sum((col == IDX_CYS) & (~cons_cys))))
        if float(np.mean(vm)) >= 0.95:
            even_flags.append(1.0 if (int(np.sum(col[vm] == IDX_CYS)) % 2 == 0) else 0.0)

    q_arr = np.asarray(q_vals, dtype=np.float64)
    h_arr = np.asarray(h_vals, dtype=np.float64)
    fc_arr = np.asarray(free_cys_vals, dtype=np.float64)

    mu_q = float(np.sum(w_tax * q_arr))
    var_q = max(float(np.sum(w_tax * ((q_arr - mu_q) ** 2))), max(1.5, 0.015 * L))
    mu_h = float(np.sum(w_tax * h_arr))
    var_h = max(float(np.sum(w_tax * ((h_arr - mu_h) ** 2))), max(4.0, 0.08 * L))
    p90_fc = float(np.percentile(fc_arr, 90.0)) if fc_arr.size > 0 else 2.0
    enforce_even = (len(even_flags) >= 4) and (float(np.mean(even_flags)) >= 0.85)

    return {
        "mu_q": mu_q,
        "var_q": var_q,
        "mu_h": mu_h,
        "var_h": var_h,
        "cons_cys": cons_cys,
        "max_free_cys": max(1.0, p90_fc),
        "enforce_even_cys": bool(enforce_even),
        "kappa_q": float(kappa_q),
        "kappa_h": float(kappa_h),
        "kappa_cys": float(kappa_cys),
    }


def infer_rung6_naturalness(
    enc_codons: np.ndarray,
    orig_codon_pos_1based: np.ndarray,
    pi_cf: np.ndarray,
    *,
    enc_aas: Optional[np.ndarray] = None,
    dist_mat: Optional[np.ndarray] = None,
    include_macrostate: bool = True,
    gene_prior_tau: float = 2.5,
    site_prior_tau: float = 8.0,
    dinuc_prior_alpha: float = 6.0,
) -> dict:
    """Infer unified Rung 6 coding-DNA (`F61/DF61` RSCU, `C3pG1` junction, `CpG` hypermutability) and
    optional biophysical macrostate (`charge`, `hydropathy`, `Cys` parity) potentials in O(L * N) time."""
    cod = np.asarray(enc_codons, dtype=np.int64)
    pos_1b = np.asarray(orig_codon_pos_1based, dtype=np.int64)
    pi_c = np.asarray(pi_cf, dtype=np.float64)
    L, N = cod.shape
    valid_mask = (cod >= 0) & (cod < 61)

    w_unit, neff_global = compute_fast_henikoff_clade_weights(cod)
    w_neff_seq = w_unit * neff_global

    p_cf_cond = np.zeros(61, dtype=np.float64)
    for a in range(20):
        cs = AA_TO_CODONS[a]
        tot_a = float(np.sum(pi_c[cs]))
        p_cf_cond[cs] = (pi_c[cs] / tot_a) if tot_a > 1e-30 else (1.0 / len(cs))

    site_cnt_61 = np.zeros((L, 61), dtype=np.float64)
    for i in range(L):
        vm = valid_mask[i]
        if np.any(vm):
            obs_frac = float(np.sum(w_unit[vm]))
            site_cnt_61[i] = np.bincount(cod[i, vm], weights=w_neff_seq[vm] * obs_frac, minlength=61)
    gene_cnt_61 = np.sum(site_cnt_61, axis=0)

    # Bottom tier: shared intra-codon pos1->2->3 DF61 dinucleotide Markov prior (handles short L<80 domains!)
    p_df61_cond = _compute_df61_intracodon_prior_cond(gene_cnt_61, p_cf_cond)

    # Middle tier: gene-wide F61 / RSCU shrunk toward p_df61_cond
    p_gene_cond = np.zeros(61, dtype=np.float64)
    h_gene = np.zeros(61, dtype=np.float64)
    tau_g = float(gene_prior_tau)
    for a in range(20):
        cs = AA_TO_CODONS[a]
        if len(cs) <= 1:
            p_gene_cond[cs] = 1.0
            continue
        n_ga = float(np.sum(gene_cnt_61[cs]))
        pg = (gene_cnt_61[cs] + tau_g * p_df61_cond[cs]) / max(n_ga + tau_g, 1e-12)
        pg = np.maximum(pg, 1e-12)
        pg /= np.sum(pg)
        p_gene_cond[cs] = pg
        h_gene[cs] = np.log(pg / np.maximum(p_cf_cond[cs], 1e-12))

    p_aa_pos1 = np.zeros((20, 4), dtype=np.float64)
    p_aa_pos3 = np.zeros((20, 4), dtype=np.float64)
    for a in range(20):
        for c_idx in AA_TO_CODONS[a].tolist():
            p_aa_pos1[a, CODON_POS1_NUC[c_idx]] += p_gene_cond[c_idx]
            p_aa_pos3[a, CODON_POS3_NUC[c_idx]] += p_gene_cond[c_idx]

    # Top tier: site-specific synonymous posterior shrunk toward p_gene_cond
    p_site_post = np.zeros((L, 61), dtype=np.float64)
    h_syn_marginal = np.zeros((L, 61), dtype=np.float64)
    tau_s = float(site_prior_tau)
    for i in range(L):
        for a in range(20):
            cs = AA_TO_CODONS[a]
            if len(cs) <= 1:
                p_site_post[i, cs] = 1.0
                continue
            n_ia = float(np.sum(site_cnt_61[i, cs]))
            pp = (site_cnt_61[i, cs] + tau_s * p_gene_cond[cs]) / max(n_ia + tau_s, 1e-12)
            pp = np.maximum(pp, 1e-12)
            pp /= np.sum(pp)
            p_site_post[i, cs] = pp
            h_syn_marginal[i, cs] = np.log(pp / np.maximum(p_cf_cond[cs], 1e-12))

    # Cross-codon boundary (pos3 -> pos1) Hoeffding-orthogonalized coupling j_dinuc[4, 4]
    adj_contig = ((pos_1b[1:] - pos_1b[:-1]) == 1) if L >= 2 else np.zeros(0, dtype=bool)
    obs_di = np.zeros((4, 4), dtype=np.float64)
    exp_di = np.zeros((4, 4), dtype=np.float64)
    for i in np.flatnonzero(adj_contig):
        both = valid_mask[i] & valid_mask[i + 1]
        if not np.any(both):
            continue
        c_left = cod[i, both]
        c_right = cod[i + 1, both]
        w_pair = w_neff_seq[both]
        np.add.at(obs_di, (CODON_POS3_NUC[c_left], CODON_POS1_NUC[c_right]), w_pair)
        exp_di += (w_pair[:, None] * p_aa_pos3[CODON_TO_AA_NP[c_left]]).T @ p_aa_pos1[CODON_TO_AA_NP[c_right]]

    tot_obs = float(np.sum(obs_di))
    tot_exp = float(np.sum(exp_di))
    if tot_obs > 1.0 and tot_exp > 1.0:
        p0 = (exp_di + 1e-3) / float(np.sum(exp_di + 1e-3))
        al = float(dinuc_prior_alpha)
        num = np.maximum(obs_di + al * p0, 1e-12)
        den = np.maximum(exp_di * (tot_obs / tot_exp) + al * p0, 1e-12)
        j_raw = np.log(num / den)
        bar_p3 = np.sum(exp_di, axis=1) + 1e-6
        bar_p3 /= float(np.sum(bar_p3))
        bar_p1 = np.sum(exp_di, axis=0) + 1e-6
        bar_p1 /= float(np.sum(bar_p1))
        row_m = j_raw @ bar_p1
        col_m = bar_p3 @ j_raw
        grand_m = float(bar_p3 @ row_m)
        j_dinuc = np.clip(j_raw - row_m[:, None] - col_m[None, :] + grand_m, -2.0, 2.0)
    else:
        j_dinuc = np.zeros((4, 4), dtype=np.float64)

    if L >= 2:
        bar_p1_g = np.bincount(CODON_POS1_NUC, weights=gene_cnt_61 + 1e-3, minlength=4)
        bar_p1_g /= float(np.sum(bar_p1_g))
        bar_p3_g = np.bincount(CODON_POS3_NUC, weights=gene_cnt_61 + 1e-3, minlength=4)
        bar_p3_g /= float(np.sum(bar_p3_g))
        emp_p1 = np.zeros((L, 4), dtype=np.float64)
        emp_p3 = np.zeros((L, 4), dtype=np.float64)
        for i in range(L):
            vm = valid_mask[i]
            if np.any(vm):
                p1_i = np.bincount(CODON_POS1_NUC[cod[i, vm]], weights=w_unit[vm], minlength=4)
                p3_i = np.bincount(CODON_POS3_NUC[cod[i, vm]], weights=w_unit[vm], minlength=4)
                emp_p1[i] = 0.5 * (p1_i / max(float(np.sum(p1_i)), 1e-12)) + 0.5 * bar_p1_g
                emp_p3[i] = 0.5 * (p3_i / max(float(np.sum(p3_i)), 1e-12)) + 0.5 * bar_p3_g
            else:
                emp_p1[i] = bar_p1_g
                emp_p3[i] = bar_p3_g

        h_syn = np.zeros((L, 61), dtype=np.float64)
        for i in range(L):
            psi_bar = np.zeros(61, dtype=np.float64)
            if i > 0 and bool(adj_contig[i - 1]):
                psi_bar += (emp_p3[i - 1] @ j_dinuc)[CODON_POS1_NUC]
            if i + 1 < L and bool(adj_contig[i]):
                psi_bar += (j_dinuc @ emp_p1[i + 1])[CODON_POS3_NUC]
            for a in range(20):
                cs = AA_TO_CODONS[a]
                if len(cs) <= 1:
                    continue
                n_ia = float(np.sum(site_cnt_61[i, cs]))
                w_obs_a = n_ia / max(n_ia + tau_s, 1e-12)
                log_u = h_syn_marginal[i, cs] - w_obs_a * psi_bar[cs]
                log_u -= np.max(log_u)
                u = np.exp(log_u)
                z_box = float(np.sum(p_cf_cond[cs] * u))
                h_syn[i, cs] = log_u - math.log(max(z_box, 1e-300))
    else:
        h_syn = h_syn_marginal.copy()

    cpg_oe_whole = _estimate_whole_cds_cpg_oe(cod, adj_contig, w_unit)
    mu_cpg = float(np.clip(1.0 / max(cpg_oe_whole, 0.18), 1.0, 5.5)) if cpg_oe_whole < 0.85 else 1.0

    macro = None
    if include_macrostate:
        aas_use = enc_aas if enc_aas is not None else np.where(valid_mask, CODON_TO_AA_NP[np.clip(cod, 0, 60)], 20)
        macro = _infer_macrostate_targets(aas_use, w_unit, dist_mat=dist_mat)

    return {
        "h_syn": h_syn,
        "h_syn_marginal": h_syn_marginal,
        "h_gene": h_gene,
        "p_cf_cond": p_cf_cond,
        "p_site_post": p_site_post,
        "j_dinuc": j_dinuc,
        "adj_contiguous": adj_contig.astype(bool),
        "cpg_oe_empirical": round(cpg_oe_whole, 4),
        "mu_cpg_kinetic": round(mu_cpg, 4),
        "macrostate": macro,
    }


def apply_gc3_gbgc_shift_to_h_syn(h_syn_base: np.ndarray, p_cf_cond: np.ndarray, gamma_gc3: float) -> np.ndarray:
    """Tilt `h_syn_base[L, 61]` by branch GC3/gBGC bias `gamma_gc3` inside each AA codon box `C_a`."""
    if abs(float(gamma_gc3)) <= 1e-9:
        return h_syn_base
    out = h_syn_base + float(gamma_gc3) * CODON_IS_GC3[None, :]
    for a in range(20):
        cs = AA_TO_CODONS[a]
        if len(cs) <= 1:
            out[:, cs] = 0.0
            continue
        mx = np.max(out[:, cs], axis=1, keepdims=True)
        u = np.exp(out[:, cs] - mx)
        z = np.sum(p_cf_cond[None, cs] * u, axis=1, keepdims=True)
        out[:, cs] = (out[:, cs] - mx) - np.log(np.maximum(z, 1e-300))
    return out


def infer_branch_gc3_gbgc_map(
    root,
    taxa: List[str],
    enc_codons: np.ndarray,
    c_scale: float = 1.0,
    *,
    mode: str = "phylo-ou",
    seed: int = 42,
) -> Dict[int, float]:
    """Assign branch-specific GC3/gBGC log-odds shift `gamma_b` (`id(child) -> gamma`) across `root`."""
    if mode == "none" or root is None:
        return {}
    cod = np.asarray(enc_codons, dtype=np.int64)
    L, N = cod.shape
    taxa_idx = {t: i for i, t in enumerate(taxa)}

    deg_site = np.array([len(AA_TO_CODONS[a]) > 1 for a in range(20)], dtype=bool)
    tip_gc3 = np.full(N, 0.5, dtype=np.float64)
    tip_n = np.zeros(N, dtype=np.float64)
    for ti in range(N):
        col = cod[:, ti]
        vm = (col >= 0) & (col < 61)
        if np.any(vm):
            c_obs = col[vm]
            c_deg = c_obs[deg_site[CODON_TO_AA_NP[c_obs]]]
            if c_deg.size > 0:
                tip_n[ti] = float(c_deg.size)
                tip_gc3[ti] = float(np.mean(CODON_IS_GC3[c_deg]))
    mean_gc3 = float(np.clip(np.average(tip_gc3, weights=np.maximum(tip_n, 1.0)), 0.08, 0.92))
    logit_mean = math.log(mean_gc3 / (1.0 - mean_gc3))

    tip_eta: Dict[str, float] = {}
    for tname, ti in taxa_idx.items():
        nt = tip_n[ti]
        shrunk_p = float(np.clip((nt * tip_gc3[ti] + 15.0 * mean_gc3) / (nt + 15.0), 0.05, 0.95))
        tip_eta[tname] = math.log(shrunk_p / (1.0 - shrunk_p)) - logit_mean

    postorder = []
    stack = [root]
    while stack:
        u = stack.pop()
        postorder.append(u)
        for ch in u.children:
            stack.append(ch)

    if mode == "clade-empirical":
        node_eta: Dict[int, float] = {}
        node_prec: Dict[int, float] = {}
        for u in reversed(postorder):
            if not u.children:
                node_eta[id(u)] = tip_eta.get(u.name, 0.0)
                node_prec[id(u)] = 50.0
            else:
                w_sum = 0.0
                eta_sum = 0.0
                for ch in u.children:
                    tb = max(float(c_scale) * max(float(ch.length), 0.0), 1e-4)
                    w_ch = 1.0 / (tb + 1.0 / max(node_prec[id(ch)], 1e-6))
                    w_sum += w_ch
                    eta_sum += w_ch * node_eta[id(ch)]
                node_eta[id(u)] = eta_sum / max(w_sum, 1e-8)
                node_prec[id(u)] = max(w_sum, 1e-6)
        branch_gamma: Dict[int, float] = {}
        for u in postorder:
            for ch in u.children:
                tb = max(float(c_scale) * max(float(ch.length), 0.0), 1e-4)
                if ch.children:
                    w_p = 1.0 / tb
                    node_eta[id(ch)] = (node_prec[id(ch)] * node_eta[id(ch)] + w_p * node_eta[id(u)]) / (node_prec[id(ch)] + w_p)
                d_eta = node_eta[id(ch)] - node_eta[id(u)]
                lead = d_eta / max(1.0 - math.exp(-1.5 * tb), 0.22)
                branch_gamma[id(ch)] = float(np.clip(node_eta[id(u)] + lead, -3.0, 3.0))
        return branch_gamma

    if mode == "phylo-ou":
        l_deg_eff = max(float(np.median(tip_n[tip_n > 0])) if np.any(tip_n > 0) else 0.85 * L, 10.0)
        logit_samp_var = 1.0 / max(l_deg_eff * mean_gc3 * (1.0 - mean_gc3), 2.5)
        emp_var = max(float(np.var(list(tip_eta.values()))) - logit_samp_var, 0.0)
        if emp_var <= 2e-3:
            return {}
        depth_map: Dict[int, float] = {id(root): 0.0}
        leaf_depths = []
        for u in postorder:
            du = depth_map[id(u)]
            if not u.children:
                leaf_depths.append(du)
            for ch in u.children:
                depth_map[id(ch)] = du + max(float(c_scale) * max(float(ch.length), 0.0), 0.0)
        med_depth = max(float(np.median(leaf_depths)) if leaf_depths else 0.3, 0.05)
        relax_frac = max(1.0 - math.exp(-1.8 * med_depth), 0.25)
        target_gamma_sd = min(math.sqrt(emp_var) / relax_frac, 2.4)
        theta_ou = 0.50
        sigma_ou = target_gamma_sd * math.sqrt(2.0 * theta_ou / max(1.0 - math.exp(-2.0 * theta_ou * med_depth), 0.15))
        rng = np.random.default_rng(seed + 911)
        node_g: Dict[int, float] = {id(root): 0.0}
        branch_gamma = {}
        for u in postorder:
            gu = node_g[id(u)]
            for ch in u.children:
                tb = max(float(c_scale) * max(float(ch.length), 0.0), 0.0)
                decay = math.exp(-theta_ou * tb)
                sd_step = sigma_ou * math.sqrt(max((1.0 - decay * decay) / (2.0 * theta_ou), 0.0))
                g_ch = float(np.clip(decay * gu + float(rng.normal(0.0, sd_step)), -3.0, 3.0))
                node_g[id(ch)] = g_ch
                d_g = g_ch - gu
                branch_gamma[id(ch)] = float(np.clip(gu + d_g / max(1.0 - math.exp(-1.5 * max(tb, 1e-3)), 0.28), -3.0, 3.0))
        return branch_gamma

    raise ValueError(f"Unsupported gc3_drift_mode={mode!r}; expected 'none', 'phylo-ou', or 'clade-empirical'.")


def eval_macrostate_energy_from_sums(
    q_sum: float, h_sum: float, n_free_cys: int, n_tot_cys: int, macro: dict
) -> float:
    dq = q_sum - float(macro["mu_q"])
    dh = h_sum - float(macro["mu_h"])
    e = -0.5 * float(macro["kappa_q"]) * (dq * dq) / float(macro["var_q"]) - 0.5 * float(macro["kappa_h"]) * (
        dh * dh
    ) / float(macro["var_h"])
    excess_fc = max(0.0, float(n_free_cys) - float(macro["max_free_cys"]))
    if excess_fc > 0.0:
        e -= float(macro["kappa_cys"]) * (excess_fc * excess_fc)
    if bool(macro["enforce_even_cys"]) and (int(n_tot_cys) % 2 == 1):
        e -= 1.5 * float(macro["kappa_cys"])
    return e


def total_energy_rung6_cds(c_seq: np.ndarray, r6: dict, *, h_syn_override: Optional[np.ndarray] = None) -> float:
    L = len(c_seq)
    h_s = h_syn_override if h_syn_override is not None else r6["h_syn"]
    e = float(np.sum(h_s[np.arange(L), c_seq]))
    if L >= 2:
        idx = np.flatnonzero(r6["adj_contiguous"])
        if idx.size > 0:
            e += float(np.sum(r6["j_dinuc"][CODON_POS3_NUC[c_seq[idx]], CODON_POS1_NUC[c_seq[idx + 1]]]))
    return e


def total_energy_rung6_macrostate(a_seq: np.ndarray, macro: Optional[dict]) -> float:
    if macro is None:
        return 0.0
    a = np.asarray(a_seq, dtype=np.int64)
    return eval_macrostate_energy_from_sums(
        float(np.sum(AA_CHARGE_74[a])),
        float(np.sum(AA_KD_HYDRO[a])),
        int(np.sum((a == IDX_CYS) & (~macro["cons_cys"]))),
        int(np.sum(a == IDX_CYS)),
        macro,
    )


def total_energy_rung6(c_seq: np.ndarray, r6: dict, *, h_syn_override: Optional[np.ndarray] = None) -> float:
    return total_energy_rung6_cds(c_seq, r6, h_syn_override=h_syn_override) + total_energy_rung6_macrostate(
        CODON_TO_AA_NP[c_seq], r6.get("macrostate")
    )


def compute_rung6_conditional_cds_log_likelihood(
    c_seq: np.ndarray,
    pi_cf: np.ndarray,
    r6: dict,
    *,
    h_syn_override: Optional[np.ndarray] = None,
) -> float:
    """Exact normalized conditional coding-DNA log-likelihood `log P_{Rung6}(c | a)` in nats,
    computed in O(L) time via exact forward transfer-matrix dynamic programming over the 1D codon chain."""
    c_arr = np.asarray(c_seq, dtype=np.int64)
    L = int(c_arr.size)
    if L == 0:
        return 0.0
    a_seq = CODON_TO_AA_NP[c_arr]
    log_pi_cf = np.log(np.maximum(np.asarray(pi_cf, dtype=np.float64), 1e-300))
    h_s = h_syn_override if h_syn_override is not None else r6["h_syn"]
    log_num = float(np.sum(log_pi_cf[c_arr])) + total_energy_rung6_cds(c_arr, r6, h_syn_override=h_s)

    box0 = AA_TO_CODONS[int(a_seq[0])]
    lw_prev = log_pi_cf[box0] + h_s[0, box0]
    c_prev = box0
    adj = r6["adj_contiguous"]
    j_di = r6["j_dinuc"]

    for i in range(1, L):
        box_i = AA_TO_CODONS[int(a_seq[i])]
        u_i = log_pi_cf[box_i] + h_s[i, box_i]
        if bool(adj[i - 1]):
            trans = j_di[CODON_POS3_NUC[c_prev][:, None], CODON_POS1_NUC[box_i][None, :]]
            mat = lw_prev[:, None] + trans + u_i[None, :]
            mx = np.max(mat, axis=0)
            lw_prev = mx + np.log(np.sum(np.exp(mat - mx[None, :]), axis=0))
        else:
            mx_p = float(np.max(lw_prev))
            lz_p = mx_p + math.log(float(np.sum(np.exp(lw_prev - mx_p))))
            lw_prev = lz_p + u_i
        c_prev = box_i

    mx_end = float(np.max(lw_prev))
    log_z = mx_end + math.log(float(np.sum(np.exp(lw_prev - mx_end))))
    return float(log_num - log_z)


def compute_rung6_sequence_pll(c_seq: np.ndarray, land: dict, r6: Optional[dict] = None) -> Dict[str, float]:
    """Compute exact site-normalized 61-codon pseudo-log-likelihood (`pll_61_nats`, `pll_61_per_codon`),
    20-AA marginal PLL (`pll_aa_per_codon`), and exact conditional CDS log-likelihood (`cds_cond_ll_per_codon`)."""
    c_arr = np.asarray(c_seq, dtype=np.int64)
    L = int(c_arr.size)
    if L == 0:
        raise ValueError("c_seq must be non-empty.")
    a_seq = CODON_TO_AA_NP[c_arr]
    pi_cf = land["pi_cf"].astype(np.float64)
    log_pi_cf = np.log(np.maximum(pi_cf, 1e-300))
    w_u = land["w_r4_unary"].astype(np.float64)
    nbrs = land["nbrs"]
    macro = r6.get("macrostate") if r6 is not None else None

    q_tot = float(np.sum(AA_CHARGE_74[a_seq]))
    h_tot = float(np.sum(AA_KD_HYDRO[a_seq]))
    nt_cys = int(np.sum(a_seq == IDX_CYS))
    cons_cys = macro["cons_cys"] if macro is not None else np.zeros(L, dtype=bool)
    nf_cys = int(np.sum((a_seq == IDX_CYS) & (~cons_cys)))

    pll_61 = 0.0
    pll_aa = 0.0
    for i in range(L):
        h_aa = w_u[i].copy()
        for jj, Jm in nbrs[i]:
            h_aa += Jm[:, int(a_seq[jj])]
        if macro is not None:
            ao = int(a_seq[i])
            for b in range(20):
                qn = q_tot + float(AA_CHARGE_74[b] - AA_CHARGE_74[ao])
                hn = h_tot + float(AA_KD_HYDRO[b] - AA_KD_HYDRO[ao])
                dc = (1 if b == IDX_CYS else 0) - (1 if ao == IDX_CYS else 0)
                h_aa[b] += eval_macrostate_energy_from_sums(
                    qn, hn, nf_cys + (0 if bool(cons_cys[i]) else dc), nt_cys + dc, macro
                )

        lw_61 = log_pi_cf + h_aa[CODON_TO_AA_NP]
        if r6 is not None:
            lw_61 = lw_61 + r6["h_syn"][i]
            if i > 0 and bool(r6["adj_contiguous"][i - 1]):
                lw_61 = lw_61 + r6["j_dinuc"][int(CODON_POS3_NUC[int(c_arr[i - 1])]), CODON_POS1_NUC]
            if i + 1 < L and bool(r6["adj_contiguous"][i]):
                lw_61 = lw_61 + r6["j_dinuc"][CODON_POS3_NUC, int(CODON_POS1_NUC[int(c_arr[i + 1])])]

        mx = float(np.max(lw_61))
        p_61 = np.exp(lw_61 - mx)
        p_61 /= float(np.sum(p_61))
        pll_61 += math.log(max(float(p_61[int(c_arr[i])]), 1e-300))
        pll_aa += math.log(max(float(np.sum(p_61[AA_TO_CODONS[int(a_seq[i])]])), 1e-300))

    if r6 is not None:
        cds_ll = compute_rung6_conditional_cds_log_likelihood(c_arr, pi_cf, r6)
    else:
        cds_ll = 0.0
        for c in c_arr.tolist():
            box = AA_TO_CODONS[int(CODON_TO_AA_NP[c])]
            if box.size > 1:
                pb = pi_cf[box] / float(np.sum(pi_cf[box]))
                cds_ll += math.log(max(float(pb[int(np.searchsorted(box, c))]), 1e-300))

    return {
        "pll_61_nats": round(pll_61, 5),
        "pll_61_per_codon": round(pll_61 / float(L), 5),
        "pll_aa_per_codon": round(pll_aa / float(L), 5),
        "cds_cond_ll_per_codon": round(cds_ll / float(L), 5),
    }


def delta_energy_rung6_cds(
    c_seq: np.ndarray, site_i: int, c_old: int, c_new: int, r6: dict, *, h_syn_override: Optional[np.ndarray] = None
) -> float:
    h_s = h_syn_override if h_syn_override is not None else r6["h_syn"]
    j_di = r6["j_dinuc"]
    adj = r6["adj_contiguous"]
    de = float(h_s[site_i, c_new] - h_s[site_i, c_old])
    if site_i > 0 and bool(adj[site_i - 1]):
        b3_prev = int(CODON_POS3_NUC[int(c_seq[site_i - 1])])
        de += float(j_di[b3_prev, int(CODON_POS1_NUC[c_new])] - j_di[b3_prev, int(CODON_POS1_NUC[c_old])])
    if site_i + 1 < len(c_seq) and bool(adj[site_i]):
        b1_next = int(CODON_POS1_NUC[int(c_seq[site_i + 1])])
        de += float(j_di[int(CODON_POS3_NUC[c_new]), b1_next] - j_di[int(CODON_POS3_NUC[c_old]), b1_next])
    return de


def _vectorized_site_delta_cds(
    c_seq: np.ndarray, site_i: int, r6: dict, *, h_syn_override: Optional[np.ndarray] = None
) -> np.ndarray:
    c_old = int(c_seq[site_i])
    h_s = h_syn_override if h_syn_override is not None else r6["h_syn"]
    j_di = r6["j_dinuc"]
    adj = r6["adj_contiguous"]
    de = h_s[site_i] - float(h_s[site_i, c_old])
    if site_i > 0 and bool(adj[site_i - 1]):
        row = j_di[int(CODON_POS3_NUC[int(c_seq[site_i - 1])]), CODON_POS1_NUC]
        de = de + (row - float(row[c_old]))
    if site_i + 1 < len(c_seq) and bool(adj[site_i]):
        col = j_di[CODON_POS3_NUC, int(CODON_POS1_NUC[int(c_seq[site_i + 1])])]
        de = de + (col - float(col[c_old]))
    return de


def vectorized_site_cpg_kinetic_multiplier(
    c_seq: np.ndarray, site_i: int, r6: dict, *, gamma_gc3: float = 0.0
) -> np.ndarray:
    """Symmetric [61] kinetic rate prefactor `K(s, s') == K(s', s)`."""
    mu = float(r6.get("mu_cpg_kinetic", 1.0))
    g_abs = abs(float(gamma_gc3))
    if mu <= 1.0 + 1e-6 and g_abs <= 1e-6:
        return np.ones(61, dtype=np.float64)
    c_old = int(c_seq[site_i])
    mult = np.ones(61, dtype=np.float64)
    if mu > 1.0 + 1e-6:
        adj = r6["adj_contiguous"]
        is_cpg_jump = INTRA_CPG_TRANS_MASK[c_old].copy()
        if site_i > 0 and bool(adj[site_i - 1]) and int(CODON_POS3_NUC[int(c_seq[site_i - 1])]) == IDX_C:
            is_cpg_jump |= POS1_GA_TRANS_MASK[c_old]
        if site_i + 1 < len(c_seq) and bool(adj[site_i]) and int(CODON_POS1_NUC[int(c_seq[site_i + 1])]) == IDX_G:
            is_cpg_jump |= POS3_CT_TRANS_MASK[c_old]
        mult = np.where(is_cpg_jump, mu, mult)
    if g_abs > 1e-6:
        mult = np.where(POS3_GC_FLIP_MASK[c_old], mult * (1.0 + 1.25 * g_abs), mult)
    return mult


def check_61L_detailed_balance_rung6(
    c_init: np.ndarray,
    w_unary: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    pi_cf: np.ndarray,
    q_mut: np.ndarray,
    r6: dict,
    *,
    gamma_gc3: float = 0.0,
    m_max: float = 15.0,
    n_moves: int = 50,
    seed: int = 17,
) -> float:
    """Verify exact 61^L continuous-time CTMC microscopic detailed balance (< 1e-12) under Rung 6."""
    rng = np.random.default_rng(seed)
    L = len(c_init)
    log_pi_cf = np.log(np.maximum(pi_cf.astype(np.float64), 1e-300))
    h_syn_eff = apply_gc3_gbgc_shift_to_h_syn(r6["h_syn"], r6["p_cf_cond"], gamma_gc3)

    def _full_log_pi(c_seq: np.ndarray) -> float:
        a_seq = CODON_TO_AA_NP[c_seq]
        lp = float(np.sum(log_pi_cf[c_seq])) + float(np.sum(w_unary[np.arange(L), a_seq]))
        for ii in range(L):
            ai = int(a_seq[ii])
            for jj, Jm in nbrs[ii]:
                lp += 0.5 * float(Jm[ai, int(a_seq[jj])])
        return lp + total_energy_rung6(c_seq, r6, h_syn_override=h_syn_eff)

    c_cur = c_init.astype(np.int64).copy()
    max_err = 0.0
    for _ in range(int(n_moves)):
        i = int(rng.integers(0, L))
        c_old = int(c_cur[i])
        nz = np.flatnonzero(q_mut[c_old] > 1e-15)
        nz = nz[nz != c_old]
        if nz.size == 0:
            continue
        c_new = int(rng.choice(nz))
        c_nxt = c_cur.copy()
        c_nxt[i] = c_new

        lpi_s = _full_log_pi(c_cur)
        lpi_sp = _full_log_pi(c_nxt)
        de_sel = (lpi_sp - lpi_s) - float(log_pi_cf[c_new] - log_pi_cf[c_old])

        k_fwd = float(vectorized_site_cpg_kinetic_multiplier(c_cur, i, r6, gamma_gc3=gamma_gc3)[c_new])
        k_rev = float(vectorized_site_cpg_kinetic_multiplier(c_nxt, i, r6, gamma_gc3=gamma_gc3)[c_old])
        q_fwd = k_fwd * float(q_mut[c_old, c_new]) * float(phi_cap_np(np.array(de_sel), m_max=m_max))
        q_rev = k_rev * float(q_mut[c_new, c_old]) * float(phi_cap_np(np.array(-de_sel), m_max=m_max))
        err = abs((lpi_s + math.log(q_fwd)) - (lpi_sp + math.log(q_rev)))
        if err > max_err:
            max_err = float(err)
        c_cur = c_nxt
    return max_err


def _compute_felsenstein_root_posterior_rung6(
    root,
    taxa: List[str],
    enc_codons_LxN: np.ndarray,
    c_scale: float,
    w_site: np.ndarray,
    h_syn_marginal: np.ndarray,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    pi_cf: np.ndarray,
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    m_max: float = 15.0,
) -> np.ndarray:
    from .inference import _safe_eigh_np_f64

    L = enc_codons_LxN.shape[0]
    w_c_raw = w_site.astype(np.float64)[:, CODON_TO_AA_NP] + h_syn_marginal.astype(np.float64)
    w_c = np.maximum(w_c_raw - np.max(w_c_raw, axis=-1, keepdims=True), MIN_REL_LOG_FITNESS)
    pi_b = pi_cf.astype(np.float64)[None, :] * np.exp(w_c)
    pi_b /= np.sum(pi_b, axis=-1, keepdims=True)

    delta_c = w_c[:, None, :] - w_c[:, :, None]
    phi_dc = phi_cap_np(delta_c, m_max=m_max)
    Q_b = alpha_vec.astype(np.float64)[:, None, None] * (
        Q_syn.astype(np.float64)[None, :, :] * phi_dc
        + omega_vec.astype(np.float64)[:, None, None] * Q_nsyn.astype(np.float64)[None, :, :] * phi_dc
    )
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = 0.0
    Q_b[:, idx61, idx61] = -np.sum(Q_b, axis=-1)

    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S_b = 0.5 * (
        (sq_pi[:, :, None] * Q_b * isq_pi[:, None, :])
        + (sq_pi[:, :, None] * Q_b * isq_pi[:, None, :]).transpose(0, 2, 1)
    )
    evals, evecs = _safe_eigh_np_f64(S_b)
    evals = np.minimum(evals, 0.0)

    taxa_to_idx = {t: idx for idx, t in enumerate(taxa)}
    postorder = []
    stack = [root]
    while stack:
        u = stack.pop()
        postorder.append(u)
        for ch in u.children:
            stack.append(ch)

    lik_map: Dict[int, np.ndarray] = {}
    for node in reversed(postorder):
        if not node.children:
            col = enc_codons_LxN[:, taxa_to_idx[node.name]]
            lik = np.zeros((L, 61), dtype=np.float64)
            obs = (col >= 0) & (col < 61)
            lik[obs, col[obs]] = 1.0
            lik[~obs, :] = 1.0
            lik_map[id(node)] = lik
        else:
            lik = np.ones((L, 61), dtype=np.float64)
            for ch in node.children:
                ch_lik = lik_map[id(ch)]
                tb = float(c_scale * max(ch.length, 0.0))
                if tb <= 1e-12:
                    msg = ch_lik
                else:
                    v = sq_pi * ch_lik
                    proj = np.einsum("lca,lc->la", evecs, v) * np.exp(tb * evals)
                    msg = np.maximum(isq_pi * np.einsum("lca,la->lc", evecs, proj), 0.0)
                lik *= msg
                mx = np.max(lik, axis=1, keepdims=True)
                lik = lik / np.where(mx > 1e-300, mx, 1.0)
            lik_map[id(node)] = lik

    unnorm = pi_b * lik_map[id(root)]
    Z = np.sum(unnorm, axis=1, keepdims=True)
    P_root = np.where(Z > 1e-300, unnorm / np.maximum(Z, 1e-300), pi_b)
    P_root /= np.sum(P_root, axis=1, keepdims=True)
    return P_root


def sample_denovo_equilibrium_rung6(
    land: dict,
    r6: dict,
    *,
    n_samples: int = 5,
    mh_steps_per_site: int = 40,
    seed: int = 101,
) -> List[dict]:
    """Exact O(1)-per-jump coupled Metropolis-Hastings sampler over 61^L sense codons under Rung 6."""
    if int(n_samples) < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if int(mh_steps_per_site) < 0:
        raise ValueError(f"mh_steps_per_site must be >= 0, got {mh_steps_per_site}.")
    rng = np.random.default_rng(seed)
    L = int(land["L_core"])
    w_s = land["w_r4_unary"].astype(np.float64)
    nbrs = land["nbrs"]
    pi_cf = land["pi_cf"].astype(np.float64)
    log_pi_cf = np.log(np.maximum(pi_cf, 1e-300))
    macro = r6.get("macrostate")

    w_c_raw = w_s[:, CODON_TO_AA_NP] + r6["h_syn_marginal"]
    w_c = np.maximum(w_c_raw - np.max(w_c_raw, axis=-1, keepdims=True), MIN_REL_LOG_FITNESS)
    pi_indep = pi_cf[None, :] * np.exp(w_c)
    pi_indep /= pi_indep.sum(axis=-1, keepdims=True)
    cdf_indep = np.cumsum(pi_indep, axis=1)
    cdf_indep[:, -1] = 1.0

    n_steps = int(mh_steps_per_site) * L
    out_rows: List[dict] = []

    for s_idx in range(int(n_samples)):
        c_seq = np.argmax(rng.random((L, 1)) < cdf_indep, axis=1).astype(np.int64)
        a_seq = CODON_TO_AA_NP[c_seq].copy()

        w_loc = w_s.copy()
        for ii in range(L):
            for jj, Jm in nbrs[ii]:
                w_loc[ii] += Jm[:, int(a_seq[jj])]

        q_sum = float(np.sum(AA_CHARGE_74[a_seq]))
        h_sum = float(np.sum(AA_KD_HYDRO[a_seq]))
        n_tot_cys = int(np.sum(a_seq == IDX_CYS))
        cons_cys = macro["cons_cys"] if macro is not None else np.zeros(L, dtype=bool)
        n_free_cys = int(np.sum((a_seq == IDX_CYS) & (~cons_cys)))
        e_macro = eval_macrostate_energy_from_sums(q_sum, h_sum, n_free_cys, n_tot_cys, macro) if macro is not None else 0.0

        sites = rng.integers(0, L, size=n_steps)
        offsets = rng.integers(1, 61, size=n_steps)
        log_u = np.log(np.maximum(rng.random(n_steps), 1e-300))
        n_acc = 0

        for step in range(n_steps):
            i = int(sites[step])
            c_old = int(c_seq[i])
            c_new = (c_old + int(offsets[step])) % 61
            a_old = int(a_seq[i])
            a_new = int(CODON_TO_AA_NP[c_new])

            dl_cf = float(log_pi_cf[c_new] - log_pi_cf[c_old])
            de_sel = 0.0 if a_new == a_old else float(w_loc[i, a_new] - w_loc[i, a_old])
            de_sel += delta_energy_rung6_cds(c_seq, i, c_old, c_new, r6)

            if macro is not None and a_new != a_old:
                q_n = q_sum + float(AA_CHARGE_74[a_new] - AA_CHARGE_74[a_old])
                h_n = h_sum + float(AA_KD_HYDRO[a_new] - AA_KD_HYDRO[a_old])
                dcys = (1 if a_new == IDX_CYS else 0) - (1 if a_old == IDX_CYS else 0)
                nt_n = n_tot_cys + dcys
                nf_n = n_free_cys + (0 if bool(cons_cys[i]) else dcys)
                e_m_new = eval_macrostate_energy_from_sums(q_n, h_n, nf_n, nt_n, macro)
                de_sel += e_m_new - e_macro
            else:
                q_n, h_n, nt_n, nf_n, e_m_new = q_sum, h_sum, n_tot_cys, n_free_cys, e_macro

            log_acc = dl_cf + de_sel
            if log_acc >= 0.0 or float(log_u[step]) < log_acc:
                n_acc += 1
                c_seq[i] = c_new
                if a_new != a_old:
                    a_seq[i] = a_new
                    for jj, Jm in nbrs[i]:
                        w_loc[jj] += Jm[a_new, :] - Jm[a_old, :]
                    q_sum, h_sum, n_tot_cys, n_free_cys, e_macro = q_n, h_n, nt_n, nf_n, e_m_new

        if macro is not None and abs(e_macro - total_energy_rung6_macrostate(a_seq, macro)) >= 1e-7:
            raise RuntimeError("Rung 6 incremental macrostate drift detected.")

        e_r4 = float(np.sum(w_s[np.arange(L), a_seq])) + 0.5 * sum(
            float(Jm[int(a_seq[ii]), int(a_seq[jj])]) for ii in range(L) for jj, Jm in nbrs[ii]
        )
        out_rows.append(
            {
                "sample_id": f"denovo_{s_idx + 1}",
                "nt_seq": "".join(SENSE_CODONS[int(c)] for c in c_seq),
                "aa_seq": "".join(AA_ORDER[int(a)] for a in a_seq),
                "aa_identity_vs_ref": round(float(np.mean(a_seq == land["ref_complete_aa"])), 4),
                "sampling_regime": "finite_coupled_mh_rung6",
                "convergence_verified": False,
                "mh_accept_rate": round(float(n_acc / max(n_steps, 1)), 4),
                "e_final": round(e_r4 + total_energy_rung6_cds(c_seq, r6) + e_macro, 4),
            }
        )
    return out_rows


def simulate_coupled_tree_rung6(
    root,
    taxa: List[str],
    enc_codons_obs: np.ndarray,
    land: dict,
    c_scale: float,
    r6: dict,
    *,
    gc3_drift_mode: str = "phylo-ou",
    m_max: Optional[float] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, dict]:
    """Vectorized 61^L reversible continuous-time Gillespie tree simulator under Rung 6."""
    from .inference import _sample_categorical_rows
    from .sparsej import run_ancestral_posterior_coupled_mh

    eff_m_max = float(m_max if m_max is not None else land.get("m_max", 15.0))
    rng = np.random.default_rng(seed)
    L = int(land["L_core"])
    macro = r6.get("macrostate")

    P_root = _compute_felsenstein_root_posterior_rung6(
        root,
        taxa,
        enc_codons_obs,
        c_scale,
        land["w_r3"],
        r6["h_syn_marginal"],
        land["alpha_r3"],
        land["omega_r3"],
        land["pi_cf"],
        land["Q_syn"],
        land["Q_nsyn"],
        m_max=eff_m_max,
    )
    c_init = _sample_categorical_rows(P_root, rng)
    c_root, mh_info = run_ancestral_posterior_coupled_mh(
        c_init, P_root, land["rho_i"], land["w_r3"], land["nbrs"], n_steps=15 * L, rng=rng
    )

    # Polish root strictly on zero-marginal interaction residuals (never double-counting h_syn_marginal!)
    log_p_root = np.log(np.maximum(P_root, 1e-300))
    h_resid = r6["h_syn"] - r6["h_syn_marginal"]
    a_rt = CODON_TO_AA_NP[c_root].copy()
    for _ in range(8 * L):
        ii = int(rng.integers(0, L))
        co = int(c_root[ii])
        cn = (co + int(rng.integers(1, 61))) % 61
        ao, an = int(a_rt[ii]), int(CODON_TO_AA_NP[cn])
        dl = float(log_p_root[ii, cn] - log_p_root[ii, co])
        if an != ao:
            for jj, Jm in land["nbrs"][ii]:
                dl += float(Jm[an, int(a_rt[jj])] - Jm[ao, int(a_rt[jj])])
        dl += delta_energy_rung6_cds(c_root, ii, co, cn, r6, h_syn_override=h_resid)
        if macro is not None and an != ao:
            a_tmp = a_rt.copy()
            a_tmp[ii] = an
            dl += total_energy_rung6_macrostate(a_tmp, macro) - total_energy_rung6_macrostate(a_rt, macro)
        if dl >= 0.0 or math.log(max(float(rng.random()), 1e-300)) < dl:
            c_root[ii] = cn
            a_rt[ii] = an

    branch_gamma_map = infer_branch_gc3_gbgc_map(
        root, taxa, enc_codons_obs, c_scale=c_scale, mode=gc3_drift_mode, seed=seed
    )

    Q_syn, Q_nsyn = land["Q_syn"].astype(np.float64), land["Q_nsyn"].astype(np.float64)
    alpha_vec, omega_vec = land["alpha_r3"].astype(np.float64), land["omega_r3"].astype(np.float64)
    w_unary, nbrs = land["w_r4_unary"].astype(np.float64), land["nbrs"]
    cons_cys = macro["cons_cys"] if macro is not None else np.zeros(L, dtype=bool)
    dcys_61 = (CODON_TO_AA_NP == IDX_CYS).astype(np.int64)
    dq_61 = AA_CHARGE_74[CODON_TO_AA_NP]
    dh_61 = AA_KD_HYDRO[CODON_TO_AA_NP]
    arange61 = np.arange(61, dtype=np.int64)

    def site_rates_vec61(
        c_s: np.ndarray,
        a_s: np.ndarray,
        w_l: np.ndarray,
        h_syn_br: np.ndarray,
        gamma_br: float,
        q_s: float,
        h_s: float,
        nf_c: int,
        nt_c: int,
        e_mc: float,
        ii: int,
    ) -> Tuple[np.ndarray, float]:
        co = int(c_s[ii])
        ao = int(a_s[ii])
        base_q = float(alpha_vec[ii]) * (Q_syn[co] + float(omega_vec[ii]) * Q_nsyn[co])
        base_q[co] = 0.0
        if not np.any(base_q > 0.0):
            return np.zeros(61, dtype=np.float64), 0.0

        de_tot = (w_l[ii, CODON_TO_AA_NP] - float(w_l[ii, ao])) + _vectorized_site_delta_cds(
            c_s, ii, r6, h_syn_override=h_syn_br
        )
        base_q = base_q * vectorized_site_cpg_kinetic_multiplier(c_s, ii, r6, gamma_gc3=gamma_br)

        if macro is not None:
            qn_vec = q_s + (dq_61 - float(AA_CHARGE_74[ao]))
            hn_vec = h_s + (dh_61 - float(AA_KD_HYDRO[ao]))
            dc_vec = dcys_61 - (1 if ao == IDX_CYS else 0)
            nt_vec = nt_c + dc_vec
            nf_vec = nf_c + (0 if bool(cons_cys[ii]) else dc_vec)
            dq_v = qn_vec - float(macro["mu_q"])
            dh_v = hn_vec - float(macro["mu_h"])
            e_m_vec = -0.5 * float(macro["kappa_q"]) * (dq_v * dq_v) / float(macro["var_q"]) - 0.5 * float(
                macro["kappa_h"]
            ) * (dh_v * dh_v) / float(macro["var_h"])
            ex_fc = np.maximum(0.0, np.asarray(nf_vec, dtype=np.float64) - float(macro["max_free_cys"]))
            e_m_vec = e_m_vec - float(macro["kappa_cys"]) * (ex_fc * ex_fc)
            if bool(macro["enforce_even_cys"]):
                e_m_vec = e_m_vec - np.where((nt_vec % 2) == 1, 1.5 * float(macro["kappa_cys"]), 0.0)
            de_tot = de_tot + np.where(CODON_TO_AA_NP == ao, 0.0, e_m_vec - e_mc)

        rates = base_q * phi_cap_np(de_tot, m_max=eff_m_max)
        rates[co] = 0.0
        return rates, float(np.sum(rates))

    aa0 = CODON_TO_AA_NP[c_root].copy()
    w0 = w_unary.copy()
    for ii in range(L):
        for jj, Jm in nbrs[ii]:
            w0[ii] += Jm[:, int(aa0[jj])]

    syn_cnt, nsyn_cnt = [0], [0]
    leaf_seqs: Dict[str, np.ndarray] = {}

    def sim_branch(c_anc: np.ndarray, a_anc: np.ndarray, w_anc: np.ndarray, tb: float, gamma_br: float):
        c_s, a_s, w_l = c_anc.copy(), a_anc.copy(), w_anc.copy()
        if tb <= 1e-9:
            return c_s, a_s, w_l
        h_syn_br = apply_gc3_gbgc_shift_to_h_syn(r6["h_syn"], r6["p_cf_cond"], gamma_br)
        q_s = float(np.sum(AA_CHARGE_74[a_s]))
        h_s = float(np.sum(AA_KD_HYDRO[a_s]))
        nt_c = int(np.sum(a_s == IDX_CYS))
        nf_c = int(np.sum((a_s == IDX_CYS) & (~cons_cys)))
        e_mc = eval_macrostate_energy_from_sums(q_s, h_s, nf_c, nt_c, macro) if macro is not None else 0.0

        row_rates = np.zeros((L, 61), dtype=np.float64)
        d_tot = np.zeros(L, dtype=np.float64)
        for ii in range(L):
            row_rates[ii], d_tot[ii] = site_rates_vec61(
                c_s, a_s, w_l, h_syn_br, gamma_br, q_s, h_s, nf_c, nt_c, e_mc, ii
            )
        R_tot = float(d_tot.sum())
        tc = 0.0
        while R_tot > 1e-12:
            dt = float(rng.exponential(1.0 / R_tot))
            if tc + dt > tb:
                break
            tc += dt
            ii = int(rng.choice(L, p=d_tot / R_tot))
            rr = row_rates[ii]
            sr = float(rr.sum())
            if sr <= 0.0:
                continue
            cn = int(rng.choice(arange61, p=rr / sr))
            ao, an = int(a_s[ii]), int(CODON_TO_AA_NP[cn])
            c_s[ii] = cn
            if an == ao:
                syn_cnt[0] += 1
                touched = [ii]
                if ii > 0:
                    touched.append(ii - 1)
                if ii + 1 < L:
                    touched.append(ii + 1)
                for u in touched:
                    row_rates[u], d_tot[u] = site_rates_vec61(
                        c_s, a_s, w_l, h_syn_br, gamma_br, q_s, h_s, nf_c, nt_c, e_mc, u
                    )
                R_tot = float(d_tot.sum())
            else:
                a_s[ii] = an
                nsyn_cnt[0] += 1
                for jj, Jm in nbrs[ii]:
                    w_l[jj] += Jm[an, :] - Jm[ao, :]
                if macro is not None:
                    q_s += float(AA_CHARGE_74[an] - AA_CHARGE_74[ao])
                    h_s += float(AA_KD_HYDRO[an] - AA_KD_HYDRO[ao])
                    dc = (1 if an == IDX_CYS else 0) - (1 if ao == IDX_CYS else 0)
                    nt_c += dc
                    if not bool(cons_cys[ii]):
                        nf_c += dc
                    e_mc = eval_macrostate_energy_from_sums(q_s, h_s, nf_c, nt_c, macro)
                    for u in range(L):
                        row_rates[u], d_tot[u] = site_rates_vec61(
                            c_s, a_s, w_l, h_syn_br, gamma_br, q_s, h_s, nf_c, nt_c, e_mc, u
                        )
                else:
                    touched_set = {ii} | {jj for jj, _ in nbrs[ii]}
                    if ii > 0:
                        touched_set.add(ii - 1)
                    if ii + 1 < L:
                        touched_set.add(ii + 1)
                    for u in touched_set:
                        row_rates[u], d_tot[u] = site_rates_vec61(
                            c_s, a_s, w_l, h_syn_br, gamma_br, q_s, h_s, nf_c, nt_c, e_mc, u
                        )
                R_tot = float(d_tot.sum())
        return c_s, a_s, w_l

    sim_stack = [(root, c_root, aa0, w0)]
    while sim_stack:
        node, c_p, a_p, w_p = sim_stack.pop()
        if not node.children:
            leaf_seqs[node.name] = c_p
            continue
        child_states = []
        for ch in node.children:
            gamma_br = float(branch_gamma_map.get(id(ch), 0.0))
            c_n, a_n, w_n = sim_branch(c_p, a_p, w_p, c_scale * ch.length, gamma_br)
            child_states.append((ch, c_n, a_n, w_n))
        for item in reversed(child_states):
            sim_stack.append(item)

    sim_LxN = np.stack([leaf_seqs[t] for t in taxa], axis=1)
    sim_aa = CODON_TO_AA_NP[sim_LxN]
    eps = 1e-3
    jsds, jsds_unmatched = [], []
    for ii in range(L):
        obs_mask = enc_codons_obs[ii] < 61
        obs = CODON_TO_AA_NP[enc_codons_obs[ii, obs_mask]]
        if obs.size >= 4:
            pt = np.bincount(obs, minlength=20).astype(np.float64) + eps
            pt /= pt.sum()
            ps = np.bincount(sim_aa[ii, obs_mask], minlength=20).astype(np.float64) + eps
            ps /= ps.sum()
            mm = 0.5 * (pt + ps)
            jsds.append(float(0.5 * np.sum(pt * np.log(pt / mm)) + 0.5 * np.sum(ps * np.log(ps / mm))))

            ps_all = np.bincount(sim_aa[ii], minlength=20).astype(np.float64) + eps
            ps_all /= ps_all.sum()
            m_all = 0.5 * (pt + ps_all)
            jsds_unmatched.append(
                float(0.5 * np.sum(pt * np.log(pt / m_all)) + 0.5 * np.sum(ps_all * np.log(ps_all / m_all)))
            )

    has_jsd = len(jsds) > 0
    return sim_LxN, {
        "jsd_status": "ok" if has_jsd else "no_observations",
        "jsd_tip_support": "matched_non_gap_observed_taxa",
        "n_jsd_eligible_sites": len(jsds),
        "n_jsd_excluded_sparse_sites": int(L - len(jsds)),
        "mean_site_jsd": round(float(np.mean(jsds)), 5) if has_jsd else None,
        "median_site_jsd": round(float(np.median(jsds)), 5) if has_jsd else None,
        "mean_site_jsd_all_tips_unmatched": round(float(np.mean(jsds_unmatched)), 5) if has_jsd else None,
        "n_synonymous_jumps": int(syn_cnt[0]),
        "n_nonsynonymous_jumps": int(nsyn_cnt[0]),
        "nsyn_to_syn_jump_ratio": round(float(nsyn_cnt[0] / max(syn_cnt[0], 1)), 4),
        "m_max_used": eff_m_max,
        "rung6_active": True,
        "rung6_macrostate_active": macro is not None,
        "gc3_drift_mode": gc3_drift_mode,
        "mu_cpg_kinetic": r6["mu_cpg_kinetic"],
        "cpg_oe_empirical": r6["cpg_oe_empirical"],
        "root_sampling_regime": "rung6_felsenstein_hsyn_root_reweighted_by_potts_and_junction_surrogate",
        "root_mh": mh_info,
    }
