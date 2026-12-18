#!/usr/bin/env python3
"""Branch-Length and Divergence-Matched Structural Deterioration Experiment for HyphAeon-Gen.

Evaluates how 3D structural fidelity (TM-score, Kabsch CA RMSD, long-range 3D contact F1,
and pLDDT in both ESMFold v1 and orthogonal non-ESM OmegaFold release1) deteriorates as
coding sequences evolve away from a shared root sequence across:

  1. Longitudinal continuous-time Markov trajectories over phylogenetic branch lengths
     t_tree in [0.10, 0.25, 0.50, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0, inf] on:
       - TPK1 (L = 243 codons, globular alpha/beta enzyme)
       - FOXP3 Forkhead domain (L_fold = 85, codons 337-421 evolved inside full L = 431 FOXP3)
     comparing 8 evolutionary models on an identical neutral MultiHit DNA baseline (Rung 0M):
       - M0_Neutral       : Naive neutral codon drift (MG94 + MultiHit, omega = 1.0, E = 0)
       - R0_MG94          : Homogeneous purifying codon model (fitted global omega_0, E = 0)
       - R1_FEL           : Sitewise rate-heterogeneous codon model (2L+1 ML rates, E = 0)
       - R2a_ESM2         : Dispersed K=4 ESM-2 prior + Kimura-HB fixation (3 scalars)
       - R2b_ExcessFEL    : Dispersed K=4 ESM-2 prior + sitewise ExcessFEL rates (2L+2 params)
       - R3_HyphAeon_Site : Zero-shot alignment-updated site profiles & rates (1 tree scalar)
       - R4a_Unary_RhoW   : Rung-4 unary-attenuated control (rho_i * w_r3, J_ij = 0)
       - R4_SparseJ       : Full coupled 61^L epistatic CTMC (rho_i * w_r3 + J_ij)

  2. Stationary Mixing & Ancestral-Root Controls:
       - Coupled Rung-4 Metropolis-Hastings initialized from BOTH wild-type (0% divergence)
         and uniform random sense codons (~94% divergence) to verify stationary mixing.
       - Ancestral-root trajectories initialized from the mammalian posterior MAP root on TPK1.

  3. Selection-Relaxation / Matched-Divergence Phase Transition Sweep (TPK1):
       - Stationary draws from pi_beta(s) propto pi_0(s) * exp(beta_scale * E(s)) across
         beta_scale in [1.0, 0.65, 0.45, 0.30, 0.18, 0.10] for R2a, R3, R4a, and R4_SparseJ,
         mapping the exact sequence-divergence horizon where native topology breaks down when
         preference-aware models are forced past their natural mammalian divergence asymptotes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hyphaeon_gen import (
    evaluate_alignment_ladder,
    extract_k4_esm2_and_graph,
    infer_sparsej_landscape,
    load_hyphaeon_gen,
    prepare_alignment_bundle,
)
from hyphaeon_gen.inference import _safe_eigh_np_f64, compute_felsenstein_root_posterior_tree
from hyphaeon_gen.primitives import (
    AA_ORDER,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    MIN_REL_LOG_FITNESS,
    SENSE_CODONS,
    phi_cap_np,
)
from hyphaeon_gen.sparsej import run_stationary_coupled_mh_sparsej

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
CODE_REPO = EXP_DIR.parent.parent
RESULTS_DIR = EXP_DIR / "data" / "structural_deterioration"
CACHE_DIR = EXP_DIR / "cache" / "structural_deterioration"
ESMFOLD_CACHE_DIR = CACHE_DIR / "esmfold_npz"
OMEGAFOLD_CACHE_DIR = CACHE_DIR / "omegafold_npz"

TPK1_T_GRID: List[float] = [0.10, 0.25, 0.50, 1.0, 2.0, 4.0, 16.0, 256.0]
FOXP3_T_GRID: List[float] = [0.10, 0.25, 0.50, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0]
BETA_RELAX_GRID: List[float] = [0.65, 0.45, 0.28, 0.14]

MODEL_SPECS_ORDER = [
    "M0_Neutral",
    "R0_MG94",
    "R1_FEL",
    "R2a_ESM2",
    "R2b_ExcessFEL",
    "R3_HyphAeon_Site",
    "R4a_Unary_RhoW",
    "R4_SparseJ",
]

MODEL_LABELS = {
    "M0_Neutral": "Naive Neutral (MG94, omega=1)",
    "R0_MG94": "Rung 0: MG94 + MultiHit (global omega)",
    "R1_FEL": "Rung 1: + Sitewise FEL (2L+1 rates)",
    "R2a_ESM2": "Rung 2a: + K=4 Dispersed ESM-2",
    "R2b_ExcessFEL": "Rung 2b: + Sitewise ExcessFEL",
    "R3_HyphAeon_Site": "Rung 3: HyphAeon-Gen Site",
    "R4a_Unary_RhoW": "Rung 4a: Unary Attenuated (J=0)",
    "R4_SparseJ": "Rung 4: HyphAeon-Gen Sparse-J",
}


def seq_sha16(seq: str) -> str:
    """Deterministic 16-hex SHA-256 digest of an amino-acid sequence."""
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()[:16]


def codons_to_aa_str(codons: np.ndarray) -> str:
    return "".join(AA_ORDER[int(CODON_TO_AA_NP[int(c)])] for c in codons)


def codons_to_nt_str(codons: np.ndarray) -> str:
    return "".join(SENSE_CODONS[int(c)] for c in codons)


def atomic_write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# =============================================================================
# 1. Exact Reversible Site-Independent & Coupled 61^L Evolvers
# =============================================================================


class SiteIndependentEvolver:
    """Exact float64 reversible 61-codon CTMC evolver via symmetric eigendecomposition."""

    def __init__(
        self,
        Q_syn: np.ndarray,
        Q_nsyn: np.ndarray,
        pi_cf: np.ndarray,
        w_site: np.ndarray,
        alpha_vec: np.ndarray,
        omega_vec: np.ndarray,
        c_tree: float,
        m_max: float = 15.0,
    ):
        self.L = int(w_site.shape[0])
        self.c_tree = float(c_tree)
        self.m_max = float(m_max)
        self.w_site = np.asarray(w_site, dtype=np.float64)
        self.alpha_vec = np.asarray(alpha_vec, dtype=np.float64)
        self.omega_vec = np.asarray(omega_vec, dtype=np.float64)

        w_c_raw = self.w_site[:, CODON_TO_AA_NP]
        w_c = np.maximum(w_c_raw - np.max(w_c_raw, axis=-1, keepdims=True), MIN_REL_LOG_FITNESS)
        pi_b = np.asarray(pi_cf, dtype=np.float64)[None, :] * np.exp(w_c)
        pi_b /= np.sum(pi_b, axis=-1, keepdims=True)
        self.pi_b = pi_b

        delta_c = w_c[:, None, :] - w_c[:, :, None]
        phi_mat = phi_cap_np(delta_c, m_max=self.m_max) if np.any(self.w_site != 0.0) else np.ones_like(delta_c)
        Q_b = self.alpha_vec[:, None, None] * (
            np.asarray(Q_syn, dtype=np.float64)[None, :, :]
            + self.omega_vec[:, None, None] * np.asarray(Q_nsyn, dtype=np.float64)[None, :, :] * phi_mat
        )
        idx = np.arange(61)
        Q_b[:, idx, idx] = 0.0
        Q_b[:, idx, idx] = -np.sum(Q_b, axis=-1)
        self.Q_b = Q_b

        flux = pi_b[:, :, None] * Q_b
        self.max_db_err = float(np.max(np.abs(flux - flux.transpose(0, 2, 1))))
        if self.max_db_err >= 1e-11:
            raise RuntimeError(f"SiteIndependentEvolver detailed-balance error {self.max_db_err:.3e} >= 1e-11")

        sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
        isq_pi = 1.0 / sq_pi
        S_b = 0.5 * (
            (sq_pi[:, :, None] * Q_b * isq_pi[:, None, :])
            + (sq_pi[:, :, None] * Q_b * isq_pi[:, None, :]).transpose(0, 2, 1)
        )
        evals, evecs = _safe_eigh_np_f64(S_b)
        self.evals = np.minimum(evals, 0.0)
        self.evecs = evecs
        self.sq_pi = sq_pi
        self.isq_pi = isq_pi

    def transition_probs_from_states(self, c_cur: np.ndarray, dt_tree: float) -> np.ndarray:
        """Exact P_i(c_next | c_cur[i], c_tree * dt_tree) [L, 61]."""
        tb = self.c_tree * float(dt_tree)
        if tb <= 0.0:
            out = np.zeros((self.L, 61), dtype=np.float64)
            out[np.arange(self.L), c_cur] = 1.0
            return out
        ar = np.arange(self.L)
        exp_t = np.exp(tb * self.evals)  # [L, 61]
        u0 = self.evecs[ar, c_cur, :] * self.isq_pi[ar, c_cur, None]  # [L, 61]
        probs = np.maximum(np.einsum("la,lca->lc", u0 * exp_t, self.evecs) * self.sq_pi, 0.0)
        s = np.sum(probs, axis=1, keepdims=True)
        probs = np.where(s > 1e-300, probs / np.maximum(s, 1e-300), self.pi_b)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    def sample_trajectory(
        self,
        c_root: np.ndarray,
        t_grid: Sequence[float],
        rng: np.random.Generator,
    ) -> Dict[float, np.ndarray]:
        """Exact longitudinal Markov path s(t_1), ..., s(t_K) starting at c_root."""
        c_cur = np.asarray(c_root, dtype=np.int64).copy()
        out: Dict[float, np.ndarray] = {}
        t_prev = 0.0
        for t_now in t_grid:
            dt = float(t_now) - t_prev
            if dt < -1e-12:
                raise ValueError("t_grid must be non-decreasing.")
            if dt > 1e-15:
                probs = self.transition_probs_from_states(c_cur, dt)
                cdf = np.cumsum(probs, axis=1)
                cdf[:, -1] = 1.0
                u = rng.random((self.L, 1))
                c_cur = np.argmax(u < cdf, axis=1).astype(np.int64)
            out[float(t_now)] = c_cur.copy()
            t_prev = float(t_now)
        return out

    def sample_stationary(self, rng: np.random.Generator) -> np.ndarray:
        """Exact i.i.d. draw from the sitewise Boltzmann equilibrium pi_b [L, 61]."""
        cdf = np.cumsum(self.pi_b, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((self.L, 1))
        return np.argmax(u < cdf, axis=1).astype(np.int64)


class CoupledSparseJEvolver:
    """Fast, exact continuous-time 61^L Gillespie evolver + stationary MH for Rung 4 Sparse-J."""

    def __init__(
        self,
        Q_syn: np.ndarray,
        Q_nsyn: np.ndarray,
        pi_cf: np.ndarray,
        w_unary: np.ndarray,
        nbrs: List[List[Tuple[int, np.ndarray]]],
        alpha_vec: np.ndarray,
        omega_vec: np.ndarray,
        c_tree: float,
        m_max: float = 15.0,
    ):
        self.L = int(w_unary.shape[0])
        self.Q_syn = np.asarray(Q_syn, dtype=np.float64)
        self.Q_nsyn = np.asarray(Q_nsyn, dtype=np.float64)
        self.pi_cf = np.asarray(pi_cf, dtype=np.float64)
        self.w_unary = np.asarray(w_unary, dtype=np.float64)
        self.nbrs = nbrs
        self.alpha_vec = np.asarray(alpha_vec, dtype=np.float64)
        self.omega_vec = np.asarray(omega_vec, dtype=np.float64)
        self.ao_scale = self.alpha_vec * self.omega_vec
        self.c_tree = float(c_tree)
        self.m_max = float(m_max)

        self.q_syn_sum = self.Q_syn.sum(axis=1)
        self.syn_nbrs: List[np.ndarray] = []
        self.syn_cdfs: List[np.ndarray] = []
        for c in range(61):
            nb = np.nonzero(self.Q_syn[c] > 0.0)[0]
            self.syn_nbrs.append(nb)
            if nb.size > 0:
                p = self.Q_syn[c, nb] / float(self.q_syn_sum[c])
                cdf = np.cumsum(p)
                cdf[-1] = 1.0
                self.syn_cdfs.append(cdf)
            else:
                self.syn_cdfs.append(np.zeros(0, dtype=np.float64))

        self.q_nsyn_aa = self.Q_nsyn @ CODON_TO_AA_ONEHOT  # [61, 20]
        self.aa_cods = [np.nonzero(CODON_TO_AA_NP == b)[0] for b in range(20)]
        self.cond_cod_cdfs: List[List[Optional[np.ndarray]]] = [[None] * 20 for _ in range(61)]
        for c in range(61):
            for b in range(20):
                if float(self.q_nsyn_aa[c, b]) > 0.0:
                    p_cb = self.Q_nsyn[c, self.aa_cods[b]].copy()
                    p_cb /= p_cb.sum()
                    cdf = np.cumsum(p_cb)
                    cdf[-1] = 1.0
                    self.cond_cod_cdfs[c][b] = cdf

        self.touched_indices = [
            np.asarray([i] + [j for j, _ in self.nbrs[i]], dtype=np.int64)
            for i in range(self.L)
        ]

    def energy(self, c_seq: np.ndarray) -> float:
        aa = CODON_TO_AA_NP[c_seq]
        e = float(np.sum(self.w_unary[np.arange(self.L), aa]))
        for i in range(self.L):
            ai = int(aa[i])
            for j, Jm in self.nbrs[i]:
                if i < j:
                    e += float(Jm[ai, int(aa[j])])
        return e

    def sample_trajectory(
        self,
        c_root: np.ndarray,
        t_grid: Sequence[float],
        rng: np.random.Generator,
    ) -> Tuple[Dict[float, np.ndarray], Dict[float, Tuple[int, int]]]:
        """Exact continuous-time 61^L Gillespie path across t_grid using O(deg) local updates."""
        L = self.L
        l_ar = np.arange(L)
        c_s = np.asarray(c_root, dtype=np.int64).copy()
        a_s = CODON_TO_AA_NP[c_s].copy()
        w_l = self.w_unary.copy()
        for i in range(L):
            for j, Jm in self.nbrs[i]:
                w_l[i] += Jm[:, int(a_s[j])]

        r_syn = self.alpha_vec * self.q_syn_sum[c_s]
        de_mat = w_l - w_l[l_ar, a_s][:, None]
        r_nsyn_mat = self.ao_scale[:, None] * self.q_nsyn_aa[c_s] * phi_cap_np(de_mat, m_max=self.m_max)
        d_tot = r_syn + r_nsyn_mat.sum(axis=1)
        R_tot = float(d_tot.sum())

        out_seq: Dict[float, np.ndarray] = {}
        out_jumps: Dict[float, Tuple[int, int]] = {}
        n_syn = 0
        n_nsyn = 0
        tc = 0.0

        for t_target_raw in t_grid:
            tb = self.c_tree * float(t_target_raw)
            if tb < tc - 1e-12:
                raise ValueError("t_grid must be non-decreasing.")
            while R_tot > 1e-12:
                dt = float(rng.exponential(1.0 / R_tot))
                if tc + dt > tb:
                    break
                tc += dt
                # Fast O(L) inverse-CDF site draw (avoids rng.choice array overhead)
                csum = np.cumsum(d_tot)
                R_tot = float(csum[-1])
                if R_tot <= 1e-12:
                    break
                i = int(np.searchsorted(csum, rng.random() * R_tot, side="right"))
                if i >= L:
                    i = L - 1
                ti = float(d_tot[i])
                if ti <= 0.0:
                    continue
                c_old = int(c_s[i])
                if rng.random() * ti < float(r_syn[i]) and self.syn_nbrs[c_old].size > 0:
                    nb_arr = self.syn_nbrs[c_old]
                    k_idx = int(np.searchsorted(self.syn_cdfs[c_old], rng.random(), side="right"))
                    c_new = int(nb_arr[min(k_idx, nb_arr.size - 1)])
                    c_s[i] = c_new
                    n_syn += 1
                    r_syn[i] = self.alpha_vec[i] * self.q_syn_sum[c_new]
                    r_nsyn_mat[i] = self.ao_scale[i] * self.q_nsyn_aa[c_new] * phi_cap_np(de_mat[i], m_max=self.m_max)
                    d_tot[i] = r_syn[i] + float(r_nsyn_mat[i].sum())
                else:
                    p_b = r_nsyn_mat[i]
                    b_csum = np.cumsum(p_b)
                    s_pb = float(b_csum[-1])
                    if s_pb <= 0.0:
                        continue
                    b_new = int(np.searchsorted(b_csum, rng.random() * s_pb, side="right"))
                    if b_new >= 20:
                        b_new = 19
                    cands_c = self.aa_cods[b_new]
                    if cands_c.size == 1:
                        c_new = int(cands_c[0])
                    else:
                        cdf_cb = self.cond_cod_cdfs[c_old][b_new]
                        assert cdf_cb is not None
                        c_idx = int(np.searchsorted(cdf_cb, rng.random(), side="right"))
                        c_new = int(cands_c[min(c_idx, cands_c.size - 1)])
                    a_old = int(a_s[i])
                    c_s[i] = c_new
                    a_s[i] = b_new
                    n_nsyn += 1
                    for j, Jm in self.nbrs[i]:
                        w_l[j] += Jm[b_new, :] - Jm[a_old, :]
                    t_arr = self.touched_indices[i]
                    r_syn[t_arr] = self.alpha_vec[t_arr] * self.q_syn_sum[c_s[t_arr]]
                    de_mat[t_arr] = w_l[t_arr] - w_l[t_arr, a_s[t_arr]][:, None]
                    r_nsyn_mat[t_arr] = (
                        self.ao_scale[t_arr, None]
                        * self.q_nsyn_aa[c_s[t_arr]]
                        * phi_cap_np(de_mat[t_arr], m_max=self.m_max)
                    )
                    d_tot[t_arr] = r_syn[t_arr] + r_nsyn_mat[t_arr].sum(axis=1)
                R_tot = float(d_tot.sum())

            tc = tb
            out_seq[float(t_target_raw)] = c_s.copy()
            out_jumps[float(t_target_raw)] = (n_syn, n_nsyn)

        return out_seq, out_jumps

    def sample_stationary_mh(
        self,
        rng: np.random.Generator,
        init_mode: str = "unary_boltzmann",
        c_wt: Optional[np.ndarray] = None,
        sweeps_per_site: int = 300,
    ) -> Tuple[np.ndarray, dict]:
        """Sample from coupled stationary distribution pi(s) with explicit initialization control."""
        if init_mode == "wt":
            if c_wt is None:
                raise ValueError("c_wt required when init_mode='wt'")
            c_init = np.asarray(c_wt, dtype=np.int64).copy()
        elif init_mode == "random":
            c_init = rng.integers(0, 61, size=self.L, dtype=np.int64)
        elif init_mode == "unary_boltzmann":
            w_c = np.maximum(
                self.w_unary[:, CODON_TO_AA_NP] - np.max(self.w_unary[:, CODON_TO_AA_NP], axis=-1, keepdims=True),
                MIN_REL_LOG_FITNESS,
            )
            pi_u = self.pi_cf[None, :] * np.exp(w_c)
            pi_u /= pi_u.sum(axis=-1, keepdims=True)
            cdf = np.cumsum(pi_u, axis=1)
            cdf[:, -1] = 1.0
            c_init = np.argmax(rng.random((self.L, 1)) < cdf, axis=1).astype(np.int64)
        else:
            raise ValueError(f"Unknown init_mode={init_mode!r}")

        c_eq, stats = run_stationary_coupled_mh_sparsej(
            c_init, self.w_unary, self.nbrs, self.pi_cf, n_steps=int(sweeps_per_site) * self.L, rng=rng
        )
        return c_eq, stats


# =============================================================================
# 2. Structural Alignment & Superposition-Free Contact Metrics
# =============================================================================


def kabsch_superpose(P: np.ndarray, Q: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Proper-rotation Kabsch superposition (det(R) = +1) aligning mobile P [L,3] onto Q [L,3]."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"Incompatible coordinate shapes {P.shape} vs {Q.shape}")
    if weights is None:
        w = np.full(P.shape[0], 1.0 / float(P.shape[0]), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.maximum(np.sum(w), 1e-12)
    p_mean = np.sum(w[:, None] * P, axis=0)
    q_mean = np.sum(w[:, None] * Q, axis=0)
    P_c = P - p_mean
    Q_c = Q - q_mean
    H = (w[:, None] * P_c).T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    sign = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, sign]) @ U.T
    return P_c @ R.T, Q_c


def compute_tm_and_structural_fidelity(
    ca_mob: np.ndarray,
    plddt_mob: np.ndarray,
    ca_ref: np.ndarray,
    wt_lr_contact_mask: Optional[np.ndarray] = None,
    wt_core_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute unweighted Kabsch RMSD, single-Kabsch TM, fragment-seeded iterative TM-score, and contact F1."""
    L = int(ca_ref.shape[0])
    if ca_mob.shape != (L, 3):
        raise ValueError(f"Expected mobile CA shape {(L, 3)}, got {ca_mob.shape}")

    d0 = max(1.24 * ((max(L, 16) - 15.0) ** (1.0 / 3.0)) - 1.8, 0.5)
    d0_sq = d0 * d0

    # 1. Global unweighted Kabsch superposition -> RMSD and single-pass TM
    P_al, Q_c = kabsch_superpose(ca_mob, ca_ref, weights=None)
    d2_global = np.sum((P_al - Q_c) ** 2, axis=1)
    rmsd = float(np.sqrt(np.mean(d2_global)))
    tm_single = float(np.mean(1.0 / (1.0 + d2_global / d0_sq)))

    # 2. Zhang-Skolnick fragment-seeded iterative TM-weighted superposition
    # Seeds: full chain + sliding contiguous fragments of lengths L, L//2, L//4, max(4, L//8)
    seeds: List[np.ndarray] = [np.ones(L, dtype=np.float64)]
    for frag_len in sorted({max(4, L // 2), max(4, L // 4), max(4, L // 8)}, reverse=True):
        if frag_len >= L:
            continue
        step = max(4, frag_len // 2)
        for start in range(0, L - frag_len + 1, step):
            w0 = np.zeros(L, dtype=np.float64)
            w0[start : start + frag_len] = 1.0
            seeds.append(w0)

    best_tm = tm_single
    for w_init in seeds:
        w = w_init
        for _ in range(6):
            Pa, Qc = kabsch_superpose(ca_mob, ca_ref, weights=w)
            d2 = np.sum((Pa - Qc) ** 2, axis=1)
            scores = 1.0 / (1.0 + d2 / d0_sq)
            tm_val = float(np.mean(scores))
            if tm_val > best_tm:
                best_tm = tm_val
            w_next = scores
            if np.max(np.abs(w_next - w)) < 1e-6:
                break
            w = w_next

    # 3. Superposition-free long-range (|i - j| >= 6, < 8.0 A) CA contact F1 & recall
    diff_m = ca_mob[:, None, :] - ca_mob[None, :, :]
    dist_m = np.sqrt(np.sum(diff_m * diff_m, axis=-1))
    idx_i, idx_j = np.triu_indices(L, k=6)
    mob_lr = dist_m[idx_i, idx_j] < 8.0
    if wt_lr_contact_mask is None:
        diff_r = ca_ref[:, None, :] - ca_ref[None, :, :]
        dist_r = np.sqrt(np.sum(diff_r * diff_r, axis=-1))
        ref_lr = dist_r[idx_i, idx_j] < 8.0
    else:
        ref_lr = wt_lr_contact_mask

    tp = int(np.sum(mob_lr & ref_lr))
    n_ref = int(np.sum(ref_lr))
    n_mob = int(np.sum(mob_lr))
    contact_recall = float(tp / n_ref) if n_ref > 0 else 1.0
    contact_f1 = float(2 * tp / (n_ref + n_mob)) if (n_ref + n_mob) > 0 else 1.0

    plddt_arr = np.asarray(plddt_mob, dtype=np.float64)
    core_plddt = float(np.mean(plddt_arr[wt_core_mask])) if (wt_core_mask is not None and np.any(wt_core_mask)) else float(np.mean(plddt_arr))

    return {
        "tm_score": best_tm,
        "tm_score_single_kabsch": tm_single,
        "ca_rmsd": rmsd,
        "contact_recall_8A": contact_recall,
        "contact_f1_8A": contact_f1,
        "mean_plddt": float(np.mean(plddt_arr)),
        "core_plddt": core_plddt,
    }


def compute_wt_structural_masks(ca_wt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (upper-triangle |i-j|>=6 <8A contact mask, per-residue buried/core mask with >=3 LR <8A contacts)."""
    L = ca_wt.shape[0]
    diff = ca_wt[:, None, :] - ca_wt[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    idx_i, idx_j = np.triu_indices(L, k=6)
    lr_mask = dist[idx_i, idx_j] < 8.0

    lr_adj = (dist < 8.0) & (np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) >= 6)
    deg_lr = np.sum(lr_adj, axis=1)
    # Core residues: top half or >= 2 long-range CA < 8A contacts
    thresh = max(2, int(np.median(deg_lr)))
    core_mask = deg_lr >= thresh
    return lr_mask, core_mask


# =============================================================================
# 3. Stage 1: Simulate Trajectories & Stationary/Relaxation Ensembles
# =============================================================================


def build_protein_models_and_landscape(gid: str, sub: str, device: str = "mps") -> dict:
    models = load_hyphaeon_gen(
        checkpoint_path=str(CODE_REPO / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"),
        device=device,
    )
    ex_dir = CODE_REPO / "examples" / sub
    bundle = prepare_alignment_bundle(
        str(ex_dir / f"{sub}_64mammals.fasta"),
        tree_path=str(ex_dir / f"{sub}_64mammals.nwk"),
        gene_id=gid,
    )
    k4 = extract_k4_esm2_and_graph(
        gid,
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=ex_dir / f"{sub}_k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, models)
    ladder = evaluate_alignment_ladder(bundle, land, models, run_fel=True, n_bridges=32)

    L = land["L_core"]
    zeros = np.zeros((L, 20), dtype=np.float64)
    ones = np.ones(L, dtype=np.float64)
    r0 = ladder["rungs"]["Rung0_MG94_CF3x4_MultiHit"]
    r2a = ladder["rungs"]["Rung2a_Dispersed_K4_ESM2"]
    fel = ladder["fel_info"]
    efel = ladder["efel_info"]
    m_max = float(models["m_max"])

    evolvers: Dict[str, Any] = {
        "M0_Neutral": SiteIndependentEvolver(
            land["Q_syn"], land["Q_nsyn"], land["pi_cf"], zeros, ones, ones, r0["c_tree"], m_max=m_max
        ),
        "R0_MG94": SiteIndependentEvolver(
            land["Q_syn"], land["Q_nsyn"], land["pi_cf"], zeros, ones, ones * r0["omega_0"], r0["c_tree"], m_max=m_max
        ),
        "R1_FEL": SiteIndependentEvolver(
            land["Q_syn"], land["Q_nsyn"], land["pi_cf"], zeros, fel["alpha"], fel["omega"], r0["c_tree"], m_max=m_max
        ),
        "R2a_ESM2": SiteIndependentEvolver(
            land["Q_syn"],
            land["Q_nsyn"],
            land["pi_cf"],
            r2a["beta_0"] * land["w_esm"],
            ones,
            ones * r2a["omega_2a"],
            r2a["c_tree"],
            m_max=m_max,
        ),
        "R2b_ExcessFEL": SiteIndependentEvolver(
            land["Q_syn"],
            land["Q_nsyn"],
            land["pi_cf"],
            r2a["beta_0"] * land["w_esm"],
            efel["alpha"],
            efel["omega"],
            r2a["c_tree"],
            m_max=m_max,
        ),
        "R3_HyphAeon_Site": SiteIndependentEvolver(
            land["Q_syn"],
            land["Q_nsyn"],
            land["pi_cf"],
            land["w_r3"],
            land["alpha_r3"],
            land["omega_r3"],
            ladder["c_r3"],
            m_max=m_max,
        ),
        "R4a_Unary_RhoW": SiteIndependentEvolver(
            land["Q_syn"],
            land["Q_nsyn"],
            land["pi_cf"],
            land["w_r4_unary"],
            land["alpha_r3"],
            land["omega_r3"],
            ladder["c_r4"],
            m_max=m_max,
        ),
        "R4_SparseJ": CoupledSparseJEvolver(
            land["Q_syn"],
            land["Q_nsyn"],
            land["pi_cf"],
            land["w_r4_unary"],
            land["nbrs"],
            land["alpha_r3"],
            land["omega_r3"],
            ladder["c_r4"],
            m_max=m_max,
        ),
    }

    # Reconstruct Rung-3 posterior MAP ancestral root sequence for ancestral-root sensitivity check
    P_root_r3, _ = compute_felsenstein_root_posterior_tree(
        bundle["tree_root"],
        bundle["taxa"],
        bundle["enc_codons"],
        ladder["c_r3"],
        land["w_r3"],
        land["alpha_r3"],
        land["omega_r3"],
        land["pi_cf"],
        land["Q_syn"],
        land["Q_nsyn"],
        m_max=m_max,
    )
    c_anc_map = np.argmax(P_root_r3, axis=1).astype(np.int64)

    return {
        "gid": gid,
        "sub": sub,
        "bundle": bundle,
        "land": land,
        "ladder": ladder,
        "evolvers": evolvers,
        "c_wt": bundle["enc_codons"][:, 0].astype(np.int64).copy(),
        "c_anc_map": c_anc_map,
    }


def score_sequence_energies(c_seq: np.ndarray, land: dict, r4_evolver: CoupledSparseJEvolver) -> Tuple[float, float]:
    """Return (Rung-3 additive site log-fitness, Rung-4 coupled Sparse-J log-fitness) on full L."""
    aa = CODON_TO_AA_NP[c_seq]
    e_r3 = float(np.sum(land["w_r3"][np.arange(len(c_seq)), aa]))
    e_r4 = r4_evolver.energy(c_seq)
    return e_r3, e_r4


def run_stage_simulate(seed: int = 20261218, n_reps_tpk1: int = 3, n_reps_foxp3: int = 4) -> Path:
    t0 = time.time()
    configs = [
        ("TPK1", "tpk1", slice(0, 243), [0, 243], TPK1_T_GRID, n_reps_tpk1),
        ("FOXP3_Forkhead", "foxp3", slice(336, 421), [336, 421], FOXP3_T_GRID, n_reps_foxp3),
    ]

    records: List[Dict[str, Any]] = []
    wt_references: Dict[str, Dict[str, Any]] = {}
    ladder_summaries: Dict[str, Any] = {}
    unique_esmfold_seqs: Dict[str, Dict[str, Any]] = {}
    unique_omegafold_seqs: Dict[str, Dict[str, Any]] = {}

    for target_id, sub, sl_fold, fold_bounds, t_grid, n_reps in configs:
        print(f"[simulate] Building locked v4 ladder & evolvers for {target_id}...", flush=True)
        ctx = build_protein_models_and_landscape(target_id, sub)
        land = ctx["land"]
        r4_ev: CoupledSparseJEvolver = ctx["evolvers"]["R4_SparseJ"]
        c_wt = ctx["c_wt"]
        c_anc = ctx["c_anc_map"]
        dmat = ctx["bundle"]["dist_mat"]
        triu = np.triu_indices_from(dmat, k=1)

        wt_fold_seq = codons_to_aa_str(c_wt[sl_fold])
        wt_sha = seq_sha16(wt_fold_seq)
        e3_wt, e4_wt = score_sequence_energies(c_wt, land, r4_ev)
        anc_fold_seq = codons_to_aa_str(c_anc[sl_fold])
        anc_sha = seq_sha16(anc_fold_seq)

        wt_references[target_id] = {
            "target_id": target_id,
            "gene_sub": sub,
            "L_full": int(land["L_core"]),
            "L_fold": len(wt_fold_seq),
            "fold_codon_slice_0based": fold_bounds,
            "wt_taxon": ctx["bundle"]["taxa"][0],
            "wt_aa_seq": wt_fold_seq,
            "wt_sha16": wt_sha,
            "wt_energy_r3": e3_wt,
            "wt_energy_r4": e4_wt,
            "anc_map_aa_seq": anc_fold_seq,
            "anc_map_sha16": anc_sha,
            "anc_map_aa_div_from_wt_fold": float(
                np.mean(CODON_TO_AA_NP[c_anc[sl_fold]] != CODON_TO_AA_NP[c_wt[sl_fold]])
            ),
            "tree_patristic_median": float(np.median(dmat[triu])),
            "tree_patristic_p90": float(np.percentile(dmat[triu], 90)),
            "tree_patristic_max": float(np.max(dmat[triu])),
        }
        ladder_summaries[target_id] = ctx["ladder"]["rungs"]
        unique_esmfold_seqs[wt_sha] = {"sha16": wt_sha, "target_id": target_id, "seq": wt_fold_seq}
        unique_omegafold_seqs[wt_sha] = {"sha16": wt_sha, "target_id": target_id, "seq": wt_fold_seq}
        unique_esmfold_seqs[anc_sha] = {"sha16": anc_sha, "target_id": target_id, "seq": anc_fold_seq}

        def record_snapshot(
            experiment_arm: str,
            model_key: str,
            root_mode: str,
            c_root_ref: np.ndarray,
            rep: int,
            t_tree_val: Optional[float],
            horizon_label: str,
            c_tree_val: float,
            c_seq: np.ndarray,
            beta_scale: float = 1.0,
            include_omegafold: bool = False,
            extra: Optional[Dict[str, Any]] = None,
        ):
            aa_root_f = CODON_TO_AA_NP[c_root_ref[sl_fold]]
            aa_wt_f = CODON_TO_AA_NP[c_wt[sl_fold]]
            aa_cur_f = CODON_TO_AA_NP[c_seq[sl_fold]]
            seq_str = codons_to_aa_str(c_seq[sl_fold])
            h = seq_sha16(seq_str)
            e3, e4 = score_sequence_energies(c_seq, land, r4_ev)
            unique_esmfold_seqs[h] = {"sha16": h, "target_id": target_id, "seq": seq_str}
            if include_omegafold:
                unique_omegafold_seqs[h] = {"sha16": h, "target_id": target_id, "seq": seq_str}

            rec = {
                "target_id": target_id,
                "experiment_arm": experiment_arm,
                "model_key": model_key,
                "model_label": MODEL_LABELS.get(model_key, model_key),
                "root_mode": root_mode,
                "rep": int(rep),
                "horizon_label": horizon_label,
                "t_tree": float(t_tree_val) if t_tree_val is not None else None,
                "t_neutral_codon_jumps": (float(c_tree_val) * float(t_tree_val)) if t_tree_val is not None else None,
                "c_tree": float(c_tree_val),
                "beta_scale": float(beta_scale),
                "sha16": h,
                "aa_seq": seq_str,
                "nt_seq": codons_to_nt_str(c_seq[sl_fold]),
                "nt_seq_full": codons_to_nt_str(c_seq),
                "aa_div_from_root": float(np.mean(aa_cur_f != aa_root_f)),
                "aa_id_to_root": float(np.mean(aa_cur_f == aa_root_f)),
                "aa_div_from_wt": float(np.mean(aa_cur_f != aa_wt_f)),
                "codon_div_from_root": float(np.mean(c_seq[sl_fold] != c_root_ref[sl_fold])),
                "aa_div_full_gene_from_root": float(
                    np.mean(CODON_TO_AA_NP[c_seq] != CODON_TO_AA_NP[c_root_ref])
                ),
                "energy_r3_full": e3,
                "energy_r4_full": e4,
                "include_omegafold": bool(include_omegafold),
            }
            if extra:
                rec.update(extra)
            records.append(rec)

        # Arm 1: Primary longitudinal branch-length trajectories from shared WT root
        omega_models = {"R0_MG94", "R1_FEL", "R2a_ESM2", "R3_HyphAeon_Site", "R4_SparseJ"}
        omega_t_set = {0.25, 1.0, 4.0, 256.0} if target_id == "FOXP3_Forkhead" else {0.50, 4.0}
        max_omega_reps = 2 if target_id == "FOXP3_Forkhead" else 1

        for m_idx, m_key in enumerate(MODEL_SPECS_ORDER):
            ev = ctx["evolvers"][m_key]
            rng = np.random.default_rng(seed + (1000 if target_id == "TPK1" else 2000) + m_idx * 37)
            for rep in range(n_reps):
                if isinstance(ev, SiteIndependentEvolver):
                    traj = ev.sample_trajectory(c_wt, t_grid, rng)
                    for t_val in t_grid:
                        inc_of = (m_key in omega_models) and (t_val in omega_t_set) and (rep < max_omega_reps)
                        record_snapshot(
                            "branch_length_wt_root",
                            m_key,
                            "wt_hg38",
                            c_wt,
                            rep,
                            t_val,
                            f"{t_val:g}",
                            ev.c_tree,
                            traj[t_val],
                            include_omegafold=inc_of,
                        )
                    c_inf = ev.sample_stationary(rng)
                    inc_of_inf = (m_key in omega_models) and (rep < max_omega_reps)
                    record_snapshot(
                        "branch_length_wt_root",
                        m_key,
                        "wt_hg38",
                        c_wt,
                        rep,
                        None,
                        "inf",
                        ev.c_tree,
                        c_inf,
                        include_omegafold=inc_of_inf,
                        extra={"stationary_sampler": "exact_site_categorical"},
                    )
                else:
                    # Coupled Rung-4 Sparse-J: exact Gillespie up to t = 16.0 (and 64.0 on FOXP3),
                    # plus coupled Gillespie at t = 64/256 OR verified long-burn-in stationary MH!
                    # Let's run exact continuous-time Gillespie across ALL finite t_grid points up to 64.0,
                    # and for 256.0 ( ~560 neutral codon turnovers/site, far past mixing!) run exact Gillespie
                    # up to t=32 followed by 250*L reversible MH sweeps (identical stationary law, O(L)).
                    finite_gillespie = [t for t in t_grid if t <= 64.0]
                    traj, jmps = ev.sample_trajectory(c_wt, finite_gillespie, rng)
                    for t_val in t_grid:
                        inc_of = (m_key in omega_models) and (t_val in omega_t_set) and (rep < max_omega_reps)
                        if t_val <= 64.0:
                            ns, nn = jmps[t_val]
                            record_snapshot(
                                "branch_length_wt_root",
                                m_key,
                                "wt_hg38",
                                c_wt,
                                rep,
                                t_val,
                                f"{t_val:g}",
                                ev.c_tree,
                                traj[t_val],
                                include_omegafold=inc_of,
                                extra={"n_syn_jumps": ns, "n_nsyn_jumps": nn},
                            )
                        else:
                            # Continue from the t=max_finite Gillespie state with 250*L reversible MH steps
                            c_deep, st_deep = run_stationary_coupled_mh_sparsej(
                                traj[finite_gillespie[-1]].copy(),
                                ev.w_unary,
                                ev.nbrs,
                                ev.pi_cf,
                                n_steps=250 * ev.L,
                                rng=rng,
                            )
                            record_snapshot(
                                "branch_length_wt_root",
                                m_key,
                                "wt_hg38",
                                c_wt,
                                rep,
                                t_val,
                                f"{t_val:g}",
                                ev.c_tree,
                                c_deep,
                                include_omegafold=inc_of,
                                extra={"deep_continuation": "gillespie_plus_250L_coupled_mh", **st_deep},
                            )

                    # Stationary t = inf from WT vs from Uniform Random Sense Codons (mixing verification!)
                    c_inf_wt, st_wt = ev.sample_stationary_mh(rng, init_mode="wt", c_wt=c_wt, sweeps_per_site=350)
                    inc_of_inf = (m_key in omega_models) and (rep < max_omega_reps)
                    record_snapshot(
                        "branch_length_wt_root",
                        m_key,
                        "wt_hg38",
                        c_wt,
                        rep,
                        None,
                        "inf",
                        ev.c_tree,
                        c_inf_wt,
                        include_omegafold=inc_of_inf,
                        extra={"stationary_sampler": "coupled_mh_350L_from_wt", **st_wt},
                    )
                    c_inf_rnd, st_rnd = ev.sample_stationary_mh(rng, init_mode="random", sweeps_per_site=350)
                    record_snapshot(
                        "mixing_check_random_init",
                        m_key,
                        "uniform_random_codons",
                        c_wt,
                        rep,
                        None,
                        "inf_from_random",
                        ev.c_tree,
                        c_inf_rnd,
                        include_omegafold=False,
                        extra={"stationary_sampler": "coupled_mh_350L_from_random", **st_rnd},
                    )

        # Arm 2 (TPK1): Ancestral-Root Sensitivity Check (verifying non-human/ancestral starting root)
        if target_id == "TPK1":
            anc_t_sub = [0.50, 2.0, 16.0]
            for m_idx, m_key in enumerate(["R0_MG94", "R1_FEL", "R3_HyphAeon_Site", "R4_SparseJ"]):
                ev = ctx["evolvers"][m_key]
                rng_a = np.random.default_rng(seed + 5000 + m_idx * 41)
                for rep in range(2):
                    if isinstance(ev, SiteIndependentEvolver):
                        traj_a = ev.sample_trajectory(c_anc, anc_t_sub, rng_a)
                    else:
                        traj_a, _ = ev.sample_trajectory(c_anc, anc_t_sub, rng_a)
                    for t_val in anc_t_sub:
                        record_snapshot(
                            "ancestral_root_sensitivity",
                            m_key,
                            "mammalian_ancestral_map",
                            c_anc,
                            rep,
                            t_val,
                            f"{t_val:g}",
                            ev.c_tree,
                            traj_a[t_val],
                        )

            # Arm 3 (TPK1): Selection-Relaxation / Matched-Divergence Phase Transition Sweep
            # Scales E(s) -> beta_scale * E(s) across beta_scale in [0.65, 0.45, 0.30, 0.18, 0.10]
            r2a_b0 = ctx["ladder"]["rungs"]["Rung2a_Dispersed_K4_ESM2"]["beta_0"]
            for b_idx, beta_sc in enumerate(BETA_RELAX_GRID):
                rng_b = np.random.default_rng(seed + 8000 + b_idx * 53)
                for m_key, w_base in [
                    ("R2a_ESM2", r2a_b0 * land["w_esm"]),
                    ("R3_HyphAeon_Site", land["w_r3"]),
                    ("R4a_Unary_RhoW", land["w_r4_unary"]),
                ]:
                    ev_b = SiteIndependentEvolver(
                        land["Q_syn"],
                        land["Q_nsyn"],
                        land["pi_cf"],
                        beta_sc * w_base,
                        np.ones(land["L_core"]),
                        np.ones(land["L_core"]),
                        1.0,
                        m_max=float(land["m_max"]),
                    )
                    for rep in range(n_reps):
                        c_b = ev_b.sample_stationary(rng_b)
                        record_snapshot(
                            "selection_relaxation_matched_divergence",
                            m_key,
                            "stationary_relaxed_beta",
                            c_wt,
                            rep,
                            None,
                            f"beta_{beta_sc:.2f}",
                            1.0,
                            c_b,
                            beta_scale=beta_sc,
                        )

                # Coupled Rung-4 Sparse-J scaled by beta_sc (both unary and J_ij scaled together!)
                nbrs_scaled = [
                    [(jj, beta_sc * Jm) for jj, Jm in land["nbrs"][ii]]
                    for ii in range(land["L_core"])
                ]
                ev_r4_b = CoupledSparseJEvolver(
                    land["Q_syn"],
                    land["Q_nsyn"],
                    land["pi_cf"],
                    beta_sc * land["w_r4_unary"],
                    nbrs_scaled,
                    land["alpha_r3"],
                    land["omega_r3"],
                    1.0,
                    m_max=float(land["m_max"]),
                )
                for rep in range(n_reps):
                    c_b4, st_b4 = ev_r4_b.sample_stationary_mh(rng_b, init_mode="random", sweeps_per_site=350)
                    record_snapshot(
                        "selection_relaxation_matched_divergence",
                        "R4_SparseJ",
                        "stationary_relaxed_beta",
                        c_wt,
                        rep,
                        None,
                        f"beta_{beta_sc:.2f}",
                        1.0,
                        c_b4,
                        beta_scale=beta_sc,
                        extra=st_b4,
                    )

    payload = {
        "schema": "hyphaeon_structural_deterioration_trajectories_v1",
        "seed": int(seed),
        "elapsed_simulate_sec": round(time.time() - t0, 2),
        "n_total_records": len(records),
        "n_unique_esmfold_targets": len(unique_esmfold_seqs),
        "n_unique_omegafold_targets": len(unique_omegafold_seqs),
        "wt_references": wt_references,
        "ladder_summaries": ladder_summaries,
        "unique_esmfold_targets": list(unique_esmfold_seqs.values()),
        "unique_omegafold_targets": list(unique_omegafold_seqs.values()),
        "records": records,
    }
    out_path = RESULTS_DIR / "simulated_trajectories.json"
    atomic_write_json(payload, out_path)
    print(
        f"[simulate] Saved {len(records)} snapshots ({len(unique_esmfold_seqs)} unique ESMFold, "
        f"{len(unique_omegafold_seqs)} unique OmegaFold) to {out_path} in {payload['elapsed_simulate_sec']}s",
        flush=True,
    )
    return out_path


# =============================================================================
# 4. Stage 2: Local ESMFold v1 & Orthogonal OmegaFold Folding (Cached + Sharded)
# =============================================================================


def parse_pdb_ca_and_plddt(pdb_text: str) -> Tuple[np.ndarray, np.ndarray]:
    coords: List[List[float]] = []
    plddts: List[float] = []
    seen = set()
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        alt = line[16] if len(line) > 16 else " "
        if alt not in (" ", "A"):
            continue
        key = (line[21] if len(line) > 21 else "A", int(line[22:26].strip()))
        if key in seen:
            continue
        seen.add(key)
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        b = float(line[60:66])
        plddts.append(b * 100.0 if b <= 1.05 else b)
    if not coords:
        raise ValueError("No CA atoms parsed from PDB")
    return np.asarray(coords, dtype=np.float64), np.asarray(plddts, dtype=np.float64)


def parse_shard_spec(shard: str) -> Tuple[int, int]:
    parts = shard.split("/")
    if len(parts) != 2:
        raise ValueError(f"Expected shard format 'k/K', got {shard!r}")
    idx, total = int(parts[0]), int(parts[1])
    if not (0 <= idx < total):
        raise ValueError(f"Invalid shard {idx}/{total}")
    return idx, total


def save_fold_npz_atomic(cache_dir: Path, sha16: str, seq: str, ca: np.ndarray, plddt: np.ndarray) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_p = cache_dir / f"{sha16}.npz"
    if final_p.exists():
        return
    tmp_p = cache_dir / f"{sha16}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        tmp_p,
        sha16=np.array(sha16),
        seq=np.array(seq),
        ca=ca.astype(np.float32),
        plddt=plddt.astype(np.float32),
    )
    tmp_p.replace(final_p)


def load_fold_npz(cache_dir: Path, sha16: str, expected_len: int) -> Tuple[np.ndarray, np.ndarray]:
    p = cache_dir / f"{sha16}.npz"
    if not p.exists():
        raise FileNotFoundError(f"Missing cached structure {p}")
    with np.load(p, allow_pickle=False) as z:
        ca = z["ca"].astype(np.float64)
        plddt = z["plddt"].astype(np.float64)
    if ca.shape != (expected_len, 3) or plddt.shape != (expected_len,):
        raise ValueError(f"Corrupt structure cache {p}: shapes {ca.shape}, {plddt.shape} vs L={expected_len}")
    return ca, plddt


def run_stage_fold_esmfold(device: str = "mps", shard: str = "0/1") -> None:
    import torch
    from transformers import EsmForProteinFolding

    traj_p = RESULTS_DIR / "simulated_trajectories.json"
    doc = json.loads(traj_p.read_text(encoding="utf-8"))
    targets = sorted(doc["unique_esmfold_targets"], key=lambda x: (len(x["seq"]), x["sha16"]))
    s_idx, s_tot = parse_shard_spec(shard)
    my_targets = [t for i, t in enumerate(targets) if (i % s_tot) == s_idx]

    ESMFOLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    todo = [t for t in my_targets if not (ESMFOLD_CACHE_DIR / f"{t['sha16']}.npz").exists()]
    print(
        f"[esmfold shard {shard}] {len(todo)}/{len(my_targets)} sequences to fold ({len(my_targets)-len(todo)} cached)...",
        flush=True,
    )
    if not todo:
        return

    t0 = time.time()
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=False).eval().to(device)
    print(f"[esmfold shard {shard}] Loaded facebook/esmfold_v1 on {device} in {time.time()-t0:.1f}s", flush=True)

    t_start = time.time()
    with torch.no_grad():
        for idx, item in enumerate(todo, 1):
            h = item["sha16"]
            if (ESMFOLD_CACHE_DIR / f"{h}.npz").exists():
                continue
            seq = item["seq"]
            t1 = time.time()
            pdb_str = model.infer_pdb(seq)
            if device == "mps":
                torch.mps.synchronize()
            ca, plddt = parse_pdb_ca_and_plddt(pdb_str)
            if len(ca) != len(seq):
                raise RuntimeError(f"Length mismatch on {h}: {len(ca)} != {len(seq)}")
            save_fold_npz_atomic(ESMFOLD_CACHE_DIR, h, seq, ca, plddt)
            if idx == 1 or idx % 20 == 0 or idx == len(todo):
                elapsed = time.time() - t_start
                rate = elapsed / idx
                eta = rate * (len(todo) - idx)
                print(
                    f"  [esmfold {shard}] {idx}/{len(todo)} (L={len(seq)}, {time.time()-t1:.2f}s, "
                    f"pLDDT={plddt.mean():.1f}) | ETA {eta:.0f}s",
                    flush=True,
                )


def run_stage_fold_omegafold(device: str = "mps", shard: str = "0/1") -> None:
    import urllib.request
    import torch

    warnings.filterwarnings("ignore", message="Using torch.cross without specifying the dim arg")
    import omegafold as of
    from omegafold import pipeline

    traj_p = RESULTS_DIR / "simulated_trajectories.json"
    doc = json.loads(traj_p.read_text(encoding="utf-8"))
    targets = sorted(doc["unique_omegafold_targets"], key=lambda x: (len(x["seq"]), x["sha16"]))
    s_idx, s_tot = parse_shard_spec(shard)
    my_targets = [t for i, t in enumerate(targets) if (i % s_tot) == s_idx]

    OMEGAFOLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    todo = [t for t in my_targets if not (OMEGAFOLD_CACHE_DIR / f"{t['sha16']}.npz").exists()]
    print(
        f"[omegafold shard {shard}] {len(todo)}/{len(my_targets)} sequences to fold ({len(my_targets)-len(todo)} cached)...",
        flush=True,
    )
    if not todo:
        return

    ckpt_dir = Path.home() / ".cache" / "omegafold_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = ckpt_dir / "release1.pt"
    if not ckpt_p.exists():
        urllib.request.urlretrieve("https://helixon.s3.amazonaws.com/release1.pt", ckpt_p)

    sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if "model" in sd:
        sd = sd["model"]
    model = of.OmegaFold(of.make_config(1))
    model.load_state_dict(sd)
    model.eval().to(device)
    fwd_cfg = argparse.Namespace(subbatch_size=None, num_recycle=10)

    t_start = time.time()
    with tempfile.TemporaryDirectory() as td:
        fa_p = Path(td) / "batch.fasta"
        fa_p.write_text("".join(f">{it['sha16']}\n{it['seq']}\n" for it in todo), encoding="utf-8")
        with torch.no_grad():
            for idx, ((inp_data, _), item) in enumerate(
                zip(
                    pipeline.fasta2inputs(
                        str(fa_p),
                        num_pseudo_msa=15,
                        output_dir=td,
                        device=device,
                        mask_rate=0.12,
                        num_cycle=10,
                    ),
                    todo,
                ),
                1,
            ):
                h = item["sha16"]
                seq = item["seq"]
                if (OMEGAFOLD_CACHE_DIR / f"{h}.npz").exists():
                    continue
                t1 = time.time()
                out = model(inp_data, predict_with_confidence=True, fwd_cfg=fwd_cfg)
                if device == "mps":
                    torch.mps.synchronize()
                ca = out["final_atom_positions"][:, 1, :].detach().cpu().numpy().astype(np.float64)
                plddt = (out["confidence"] * 100.0).detach().cpu().numpy().astype(np.float64)
                if len(ca) != len(seq):
                    raise RuntimeError(f"OmegaFold length mismatch on {h}: {len(ca)} != {len(seq)}")
                save_fold_npz_atomic(OMEGAFOLD_CACHE_DIR, h, seq, ca, plddt)
                if idx == 1 or idx % 5 == 0 or idx == len(todo):
                    elapsed = time.time() - t_start
                    eta = (elapsed / idx) * (len(todo) - idx)
                    print(
                        f"  [omegafold {shard}] {idx}/{len(todo)} (L={len(seq)}, {time.time()-t1:.2f}s, "
                        f"pLDDT={plddt.mean():.1f}) | ETA {eta:.0f}s",
                        flush=True,
                    )


# =============================================================================
# 5. Stage 3: Analyze Structural Deterioration, Critical Horizons & Concordance
# =============================================================================


def interpolate_crossing(xs: Sequence[float], ys: Sequence[float], threshold: float) -> Optional[float]:
    """First x where y drops strictly below threshold (log-linear interpolation if x > 0)."""
    if not xs:
        return None
    if ys[0] < threshold:
        return float(xs[0])
    for i in range(1, len(xs)):
        y0, y1 = float(ys[i - 1]), float(ys[i])
        x0, x1 = float(xs[i - 1]), float(xs[i])
        if y0 >= threshold > y1:
            frac = (y0 - threshold) / max(y0 - y1, 1e-12)
            if x0 > 0.0 and x1 > 0.0:
                return float(math.exp(math.log(x0) + frac * (math.log(x1) - math.log(x0))))
            return float(x0 + frac * (x1 - x0))
    return None


def summarize_metric_list(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_stage_analyze(require_omegafold: bool = True) -> Path:
    traj_p = RESULTS_DIR / "simulated_trajectories.json"
    doc = json.loads(traj_p.read_text(encoding="utf-8"))
    wt_refs = doc["wt_references"]

    # Load WT reference structures and structural core/surface & contact masks
    wt_struct: Dict[str, Dict[str, Any]] = {}
    for tid, wmeta in wt_refs.items():
        L_f = int(wmeta["L_fold"])
        wsha = wmeta["wt_sha16"]
        ca_ef, pl_ef = load_fold_npz(ESMFOLD_CACHE_DIR, wsha, L_f)
        lr_mask_ef, core_mask_ef = compute_wt_structural_masks(ca_ef)
        entry: Dict[str, Any] = {
            "esmfold_ca": ca_ef,
            "esmfold_plddt": pl_ef,
            "esmfold_lr_mask": lr_mask_ef,
            "core_mask": core_mask_ef,
            "wt_esmfold_mean_plddt": float(np.mean(pl_ef)),
            "n_core_residues": int(np.sum(core_mask_ef)),
            "n_surface_residues": int(np.sum(~core_mask_ef)),
            "n_wt_lr_contacts_8A": int(np.sum(lr_mask_ef)),
        }
        of_p = OMEGAFOLD_CACHE_DIR / f"{wsha}.npz"
        if of_p.exists() or require_omegafold:
            ca_of, pl_of = load_fold_npz(OMEGAFOLD_CACHE_DIR, wsha, L_f)
            lr_mask_of, _ = compute_wt_structural_masks(ca_of)
            cross = compute_tm_and_structural_fidelity(ca_of, pl_of, ca_ef, lr_mask_ef, core_mask_ef)
            entry.update(
                {
                    "omegafold_ca": ca_of,
                    "omegafold_plddt": pl_of,
                    "omegafold_lr_mask": lr_mask_of,
                    "wt_omegafold_mean_plddt": float(np.mean(pl_of)),
                    "wt_cross_predictor_tm": cross["tm_score"],
                    "wt_cross_predictor_rmsd": cross["ca_rmsd"],
                }
            )
        wt_struct[tid] = entry

    # Score every simulated snapshot
    esm_metrics_cache: Dict[Tuple[str, str], Dict[str, float]] = {}
    of_metrics_cache: Dict[Tuple[str, str], Dict[str, float]] = {}
    scored_rows: List[Dict[str, Any]] = []
    concordance_rows: List[Dict[str, Any]] = []

    for rec in doc["records"]:
        tid = rec["target_id"]
        L_f = int(wt_refs[tid]["L_fold"])
        h = rec["sha16"]
        ws = wt_struct[tid]

        if (tid, h) not in esm_metrics_cache:
            ca_m, pl_m = load_fold_npz(ESMFOLD_CACHE_DIR, h, L_f)
            esm_metrics_cache[(tid, h)] = compute_tm_and_structural_fidelity(
                ca_m, pl_m, ws["esmfold_ca"], ws["esmfold_lr_mask"], ws["core_mask"]
            )
        em = esm_metrics_cache[(tid, h)]

        # Core vs surface realized AA divergence relative to WT
        wt_seq = wt_refs[tid]["wt_aa_seq"]
        cur_seq = rec["aa_seq"]
        diff_arr = np.array([a != b for a, b in zip(cur_seq, wt_seq)], dtype=bool)
        cmask = ws["core_mask"]
        core_div = float(np.mean(diff_arr[cmask])) if np.any(cmask) else 0.0
        surf_div = float(np.mean(diff_arr[~cmask])) if np.any(~cmask) else 0.0

        row = {
            **{k: v for k, v in rec.items() if k not in ("aa_seq", "nt_seq", "nt_seq_full")},
            "core_aa_div_from_wt": core_div,
            "surface_aa_div_from_wt": surf_div,
            "esmfold_tm": em["tm_score"],
            "esmfold_tm_single_kabsch": em["tm_score_single_kabsch"],
            "esmfold_rmsd": em["ca_rmsd"],
            "esmfold_contact_f1_8A": em["contact_f1_8A"],
            "esmfold_contact_recall_8A": em["contact_recall_8A"],
            "esmfold_plddt": em["mean_plddt"],
            "esmfold_core_plddt": em["core_plddt"],
            "omegafold_tm": None,
            "omegafold_rmsd": None,
            "omegafold_contact_f1_8A": None,
            "omegafold_plddt": None,
        }

        of_path = OMEGAFOLD_CACHE_DIR / f"{h}.npz"
        if rec.get("include_omegafold") and (of_path.exists() or require_omegafold):
            if (tid, h) not in of_metrics_cache:
                ca_o, pl_o = load_fold_npz(OMEGAFOLD_CACHE_DIR, h, L_f)
                of_metrics_cache[(tid, h)] = compute_tm_and_structural_fidelity(
                    ca_o, pl_o, ws["omegafold_ca"], ws["omegafold_lr_mask"], ws["core_mask"]
                )
            om = of_metrics_cache[(tid, h)]
            row.update(
                {
                    "omegafold_tm": om["tm_score"],
                    "omegafold_rmsd": om["ca_rmsd"],
                    "omegafold_contact_f1_8A": om["contact_f1_8A"],
                    "omegafold_plddt": om["mean_plddt"],
                }
            )
            concordance_rows.append(
                {
                    "target_id": tid,
                    "model_key": rec["model_key"],
                    "horizon_label": rec["horizon_label"],
                    "rep": rec["rep"],
                    "aa_div_from_root": rec["aa_div_from_root"],
                    "esmfold_tm": em["tm_score"],
                    "omegafold_tm": om["tm_score"],
                    "esmfold_plddt": em["mean_plddt"],
                    "omegafold_plddt": om["mean_plddt"],
                    "esmfold_rmsd": em["ca_rmsd"],
                    "omegafold_rmsd": om["ca_rmsd"],
                }
            )

        scored_rows.append(row)

    # Aggregate primary branch-length curves & critical horizons per model
    branch_curves: Dict[str, Dict[str, Any]] = {}
    horizon_table_rows: List[Dict[str, Any]] = []

    for tid in wt_refs:
        branch_curves[tid] = {}
        sub_rows = [r for r in scored_rows if r["target_id"] == tid and r["experiment_arm"] == "branch_length_wt_root"]
        horizons_ordered = (
            [f"{t:g}" for t in (TPK1_T_GRID if tid == "TPK1" else FOXP3_T_GRID)] + ["inf"]
        )
        for m_key in MODEL_SPECS_ORDER:
            m_rows = [r for r in sub_rows if r["model_key"] == m_key]
            by_h: Dict[str, Any] = {}
            for h_lbl in horizons_ordered:
                hr = [r for r in m_rows if r["horizon_label"] == h_lbl]
                if not hr:
                    continue
                tms = [r["esmfold_tm"] for r in hr]
                of_tms = [r["omegafold_tm"] for r in hr if r["omegafold_tm"] is not None]
                by_h[h_lbl] = {
                    "t_tree": hr[0]["t_tree"],
                    "t_neutral_codon_jumps": hr[0]["t_neutral_codon_jumps"],
                    "aa_div": summarize_metric_list([r["aa_div_from_root"] for r in hr]),
                    "core_aa_div": summarize_metric_list([r["core_aa_div_from_wt"] for r in hr]),
                    "surface_aa_div": summarize_metric_list([r["surface_aa_div_from_wt"] for r in hr]),
                    "esmfold_tm": summarize_metric_list(tms),
                    "esmfold_tm_single_kabsch_mean": float(np.mean([r["esmfold_tm_single_kabsch"] for r in hr])),
                    "esmfold_frac_tm_ge_07": float(np.mean(np.asarray(tms) >= 0.70)),
                    "esmfold_frac_tm_ge_05": float(np.mean(np.asarray(tms) >= 0.50)),
                    "esmfold_rmsd": summarize_metric_list([r["esmfold_rmsd"] for r in hr]),
                    "esmfold_contact_f1": summarize_metric_list([r["esmfold_contact_f1_8A"] for r in hr]),
                    "esmfold_plddt": summarize_metric_list([r["esmfold_plddt"] for r in hr]),
                    "energy_r4": summarize_metric_list([r["energy_r4_full"] for r in hr]),
                    "omegafold_tm": summarize_metric_list(of_tms) if of_tms else None,
                    "omegafold_frac_tm_ge_07": float(np.mean(np.asarray(of_tms) >= 0.70)) if of_tms else None,
                }

            # Per-replicate longitudinal crossing times tau_0.70, tau_0.50 and divergence D*_0.70, D*_0.50
            reps = sorted({r["rep"] for r in m_rows})
            tau70_list, tau50_list, div70_list, div50_list = [], [], [], []
            for rep in reps:
                rr = [
                    r for r in m_rows
                    if r["rep"] == rep and r["t_tree"] is not None
                ]
                rr.sort(key=lambda x: float(x["t_tree"]))
                xs_t = [0.0] + [float(x["t_tree"]) for x in rr]
                xs_d = [0.0] + [float(x["aa_div_from_root"]) for x in rr]
                ys_tm = [1.0] + [float(x["esmfold_tm"]) for x in rr]
                t70 = interpolate_crossing(xs_t, ys_tm, 0.70)
                t50 = interpolate_crossing(xs_t, ys_tm, 0.50)
                d70 = interpolate_crossing(xs_d, ys_tm, 0.70)
                d50 = interpolate_crossing(xs_d, ys_tm, 0.50)
                if t70 is not None:
                    tau70_list.append(t70)
                if t50 is not None:
                    tau50_list.append(t50)
                if d70 is not None:
                    div70_list.append(d70)
                if d50 is not None:
                    div50_list.append(d50)

            inf_block = by_h["inf"]
            branch_curves[tid][m_key] = {
                "model_label": MODEL_LABELS[m_key],
                "horizons": by_h,
                "n_reps_total": len(reps),
                "n_reps_crossed_tm07_by_t256": len(tau70_list),
                "tau_tm07_median_if_crossed": float(np.median(tau70_list)) if tau70_list else None,
                "tau_tm05_median_if_crossed": float(np.median(tau50_list)) if tau50_list else None,
                "div_aa_at_tm07_median_if_crossed": float(np.median(div70_list)) if div70_list else None,
                "div_aa_at_tm05_median_if_crossed": float(np.median(div50_list)) if div50_list else None,
            }

            horizon_table_rows.append(
                {
                    "target_id": tid,
                    "model_key": m_key,
                    "model_label": MODEL_LABELS[m_key],
                    "tm_at_t05_mean": by_h["0.5"]["esmfold_tm"]["mean"],
                    "tm_at_t2_mean": by_h["2"]["esmfold_tm"]["mean"],
                    "tm_at_t16_mean": by_h["16"]["esmfold_tm"]["mean"],
                    "tm_at_t256_mean": by_h["256"]["esmfold_tm"]["mean"],
                    "tm_at_inf_mean": inf_block["esmfold_tm"]["mean"],
                    "frac_tm_ge_07_inf": inf_block["esmfold_frac_tm_ge_07"],
                    "omegafold_tm_inf_mean": (
                        inf_block["omegafold_tm"]["mean"] if inf_block["omegafold_tm"] else None
                    ),
                    "aa_div_at_inf_mean": inf_block["aa_div"]["mean"],
                    "core_div_at_inf_mean": inf_block["core_aa_div"]["mean"],
                    "surface_div_at_inf_mean": inf_block["surface_aa_div"]["mean"],
                    "tau_tm07_tree_units": (
                        f"{np.median(tau70_list):.2f}" if len(tau70_list) >= (len(reps) + 1) // 2 else ">256 (stable)"
                    ),
                    "tau_tm05_tree_units": (
                        f"{np.median(tau50_list):.2f}" if len(tau50_list) >= (len(reps) + 1) // 2 else ">256 (stable)"
                    ),
                    "crit_aa_div_tm07": (
                        f"{np.median(div70_list):.3f}" if len(div70_list) >= (len(reps) + 1) // 2 else "never (<asymptote)"
                    ),
                }
            )

    # Summarize Rung-4 WT-vs-Random mixing check
    mixing_summary: Dict[str, Any] = {}
    for tid in wt_refs:
        wt_inf = [
            r for r in scored_rows
            if r["target_id"] == tid and r["experiment_arm"] == "branch_length_wt_root"
            and r["model_key"] == "R4_SparseJ" and r["horizon_label"] == "inf"
        ]
        rnd_inf = [
            r for r in scored_rows
            if r["target_id"] == tid and r["experiment_arm"] == "mixing_check_random_init"
            and r["model_key"] == "R4_SparseJ"
        ]
        mixing_summary[tid] = {
            "from_wt_350L": {
                "aa_div_from_wt": summarize_metric_list([r["aa_div_from_wt"] for r in wt_inf]),
                "energy_r4": summarize_metric_list([r["energy_r4_full"] for r in wt_inf]),
                "esmfold_tm": summarize_metric_list([r["esmfold_tm"] for r in wt_inf]),
                "esmfold_plddt": summarize_metric_list([r["esmfold_plddt"] for r in wt_inf]),
            },
            "from_uniform_random_350L": {
                "aa_div_from_wt": summarize_metric_list([r["aa_div_from_wt"] for r in rnd_inf]),
                "energy_r4": summarize_metric_list([r["energy_r4_full"] for r in rnd_inf]),
                "esmfold_tm": summarize_metric_list([r["esmfold_tm"] for r in rnd_inf]),
                "esmfold_plddt": summarize_metric_list([r["esmfold_plddt"] for r in rnd_inf]),
            },
        }

    # Summarize TPK1 Selection-Relaxation / Matched-Divergence Phase Transition
    relaxation_summary: Dict[str, Any] = {}
    rel_rows = [
        r for r in scored_rows
        if r["target_id"] == "TPK1" and r["experiment_arm"] == "selection_relaxation_matched_divergence"
    ]
    for m_key in ["R2a_ESM2", "R3_HyphAeon_Site", "R4a_Unary_RhoW", "R4_SparseJ"]:
        # Prepend beta=1.0 ("inf" stationary point) and append beta=0.0 (R0_MG94 "inf" flat point)
        b1_rows = [
            r for r in scored_rows
            if r["target_id"] == "TPK1" and r["experiment_arm"] == "branch_length_wt_root"
            and r["model_key"] == m_key and r["horizon_label"] == "inf"
        ]
        b0_rows = [
            r for r in scored_rows
            if r["target_id"] == "TPK1" and r["experiment_arm"] == "branch_length_wt_root"
            and r["model_key"] == "R0_MG94" and r["horizon_label"] == "inf"
        ]
        pts = []
        for b_val, grp in (
            [(1.0, b1_rows)]
            + [(b, [r for r in rel_rows if r["model_key"] == m_key and abs(r["beta_scale"] - b) < 1e-6]) for b in BETA_RELAX_GRID]
            + [(0.0, b0_rows)]
        ):
            if not grp:
                continue
            tms = [r["esmfold_tm"] for r in grp]
            pts.append(
                {
                    "beta_scale": float(b_val),
                    "aa_div": summarize_metric_list([r["aa_div_from_wt"] for r in grp]),
                    "core_aa_div": summarize_metric_list([r["core_aa_div_from_wt"] for r in grp]),
                    "esmfold_tm": summarize_metric_list(tms),
                    "frac_tm_ge_07": float(np.mean(np.asarray(tms) >= 0.70)),
                    "frac_tm_ge_05": float(np.mean(np.asarray(tms) >= 0.50)),
                    "esmfold_plddt": summarize_metric_list([r["esmfold_plddt"] for r in grp]),
                    "esmfold_contact_f1": summarize_metric_list([r["esmfold_contact_f1_8A"] for r in grp]),
                }
            )
        xs_div = [p["aa_div"]["mean"] for p in pts]
        ys_tm = [p["esmfold_tm"]["mean"] for p in pts]
        relaxation_summary[m_key] = {
            "points": pts,
            "crit_aa_div_tm07": interpolate_crossing(xs_div, ys_tm, 0.70),
            "crit_aa_div_tm05": interpolate_crossing(xs_div, ys_tm, 0.50),
        }

    # Summarize TPK1 Ancestral-Root Sensitivity Check
    anc_summary: Dict[str, Any] = {}
    anc_rows = [
        r for r in scored_rows
        if r["target_id"] == "TPK1" and r["experiment_arm"] == "ancestral_root_sensitivity"
    ]
    for m_key in ["R0_MG94", "R1_FEL", "R3_HyphAeon_Site", "R4_SparseJ"]:
        anc_summary[m_key] = {}
        for h_lbl in ["0.5", "2", "16"]:
            grp = [r for r in anc_rows if r["model_key"] == m_key and r["horizon_label"] == h_lbl]
            if grp:
                anc_summary[m_key][h_lbl] = {
                    "aa_div_from_anc_root": summarize_metric_list([r["aa_div_from_root"] for r in grp]),
                    "esmfold_tm_vs_wt": summarize_metric_list([r["esmfold_tm"] for r in grp]),
                    "esmfold_plddt": summarize_metric_list([r["esmfold_plddt"] for r in grp]),
                }

    # Summarize ESMFold vs OmegaFold concordance
    concordance_summary: Dict[str, Any] = {}
    if concordance_rows:
        from scipy.stats import pearsonr, spearmanr

        ef_arr = np.array([r["esmfold_tm"] for r in concordance_rows], dtype=np.float64)
        of_arr = np.array([r["omegafold_tm"] for r in concordance_rows], dtype=np.float64)
        concordance_summary = {
            "n_paired_structures": len(concordance_rows),
            "pearson_r_tm": float(pearsonr(ef_arr, of_arr).statistic),
            "spearman_rho_tm": float(spearmanr(ef_arr, of_arr).statistic),
            "agree_tm_ge_07_frac": float(np.mean((ef_arr >= 0.70) == (of_arr >= 0.70))),
            "agree_tm_ge_05_frac": float(np.mean((ef_arr >= 0.50) == (of_arr >= 0.50))),
        }

    # Write CSVs for transparent downstream auditing
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if scored_rows:
        all_fields = list(dict.fromkeys(k for r in scored_rows for k in r.keys()))
        with (RESULTS_DIR / "trajectory_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=all_fields)
            writer.writeheader()
            writer.writerows(scored_rows)

    if horizon_table_rows:
        with (RESULTS_DIR / "model_horizon_table.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(horizon_table_rows[0].keys()))
            writer.writeheader()
            writer.writerows(horizon_table_rows)

    if concordance_rows:
        with (RESULTS_DIR / "predictor_concordance.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(concordance_rows[0].keys()))
            writer.writeheader()
            writer.writerows(concordance_rows)

    summary_payload = {
        "schema": "hyphaeon_structural_deterioration_summary_v1",
        "wt_references": {
            tid: {
                **wt_refs[tid],
                "wt_esmfold_mean_plddt": wt_struct[tid]["wt_esmfold_mean_plddt"],
                "wt_omegafold_mean_plddt": wt_struct[tid].get("wt_omegafold_mean_plddt"),
                "wt_cross_predictor_tm": wt_struct[tid].get("wt_cross_predictor_tm"),
                "wt_cross_predictor_rmsd": wt_struct[tid].get("wt_cross_predictor_rmsd"),
                "n_core_residues": wt_struct[tid]["n_core_residues"],
                "n_surface_residues": wt_struct[tid]["n_surface_residues"],
                "n_wt_lr_contacts_8A": wt_struct[tid]["n_wt_lr_contacts_8A"],
            }
            for tid in wt_refs
        },
        "branch_length_deterioration": branch_curves,
        "model_horizon_table": horizon_table_rows,
        "stationary_mixing_verification": mixing_summary,
        "selection_relaxation_phase_transition_tpk1": relaxation_summary,
        "ancestral_root_sensitivity_tpk1": anc_summary,
        "predictor_concordance_esmfold_vs_omegafold": concordance_summary,
    }
    out_p = RESULTS_DIR / "structural_deterioration_summary.json"
    atomic_write_json(summary_payload, out_p)
    print(f"[analyze] Wrote full summary to {out_p}", flush=True)
    return out_p


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=["simulate", "fold-esmfold", "fold-omegafold", "analyze", "all"],
        default="all",
    )
    p.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    p.add_argument("--shard", default="0/1", help="Optional process shard k/K for parallel folding")
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--n-reps-tpk1", type=int, default=3)
    p.add_argument("--n-reps-foxp3", type=int, default=4)
    p.add_argument("--skip-omegafold-require", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_cli().parse_args(argv)
    if args.stage in ("simulate", "all"):
        run_stage_simulate(seed=args.seed, n_reps_tpk1=args.n_reps_tpk1, n_reps_foxp3=args.n_reps_foxp3)
    if args.stage in ("fold-esmfold", "all"):
        run_stage_fold_esmfold(device=args.device, shard=args.shard)
    if args.stage in ("fold-omegafold", "all"):
        run_stage_fold_omegafold(device=args.device, shard=args.shard)
    if args.stage in ("analyze", "all"):
        run_stage_analyze(require_omegafold=not args.skip_omegafold_require)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
