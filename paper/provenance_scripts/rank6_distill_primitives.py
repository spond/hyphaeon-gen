#!/usr/bin/env python3
"""Distilled Rank-6 Pure-Pairwise Sparse-J Rung 4 Primitives (`rank6_distill_primitives.py`).

Unifies phylogenetic path-integral co-evolution and conserved 3D contact epistasis inside a single
fast (`~0.1-1 s`), low-rank, zero-magic-number Rung 4 energy landscape:
    E(s) = sum_{i=1}^L rho_i * w_i(a_i) + sum_{(i,j) in E, i < j} J_{ij}(a_i, a_j),
    J_{ij}(a, b) = sum_{r=1}^6 alpha_{ij,r} * u_{i,r}(a) * u_{j,r}(b),

Key architectural properties:
1. Exact pi_i-centering: sum_a pi_i(a) u_{i,r}(a) == 0 for every channel r = 1..6.
   - On invariant sites (pi_i(a_i*) -> 1), this automatically reduces to exact 4-point wild-type
     epistasis gauge (J_{ij}(a, a_j*) == 0), leaving Rung 3 single-mutant fitness untouched while
     capturing double-mutant contact clashes and compensatory rescues.
2. Threshold-free 6-channel physical skip basis Phi_i^{phys}(pi_i) [L, 6, 20]:
   - Channels 0..2: Z-scored formal charge, hydropathy, aromaticity.
   - Channels 3..5: Rung-3 equilibrium-referenced excess/deficit volume basis
       b_3 = v_i^+,  b_4 = (v_i^+ + v_i^-)/sqrt(2),  b_5 = (v_i^+ - v_i^-)/sqrt(2),
     which spans exact diagonal one-sided `Large + Large` steric clash (-c1 * b_{i,3} b_{j,3}) AND
     `Large + Small` knob-into-hole rescue (+c2 * (b_{i,4} b_{j,4} - b_{i,5} b_{j,5})) with ZERO
     `Small + Small` artifact and ZERO arbitrary slack/cap magic numbers.
3. Equilibrium-gated SiteFieldAttenuationHeadRank6:
   - Gates unary attenuation rho_i on the equilibrium on-tree coupling norm
     ||J_e||_{pi_i x pi_j} = sqrt(alpha_e^T (G_i^{(pi)} o G_j^{(pi)}) alpha_e) rather than uniform ||J_e||_F,
     so conserved-contact couplings never dilute single-site purifying selection w_i at invariant sites.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    THIS_DIR.parent / "v4_overnight" / "m3",
    THIS_DIR.parent / "v4_overnight",
    THIS_DIR.parent / "v4",
    THIS_DIR.parent / "scripts",
    THIS_DIR.parent,
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from v4_primitives import (  # noqa: E402
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    CODON_TO_IDX,
    HAMMING_NT_NP,
    SENSE_CODONS,
    HyphAeonGenV4Rung3,
    build_leaf_liks,
    build_multihit_qmut,
    build_reversible_codon_q_and_sym_torch,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    compute_w_esm_and_entropy_torch,
    felsenstein_tree_lls_torch,
    install_numpy_pickle_shim,
    load_pretrained_aeon,
    log_phi_cap_np,
    log_phi_cap_torch,
    neighbor_joining_from_dist,
    phi_cap_np,
    phi_cap_torch,
    sample_lco_clade_split,
    save_atomic,
    select_k_dispersed_medoids,
)

# Canonical biophysical amino-acid scales in AA_ORDER = "ACDEFGHIKLMNPQRSTVWY", z-scored across 20 AAs:
_RAW_CHARGE = np.array(
    [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float64,
)
_RAW_HYDRO = np.array(
    [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3],
    dtype=np.float64,
)
_RAW_AROM = np.array(
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    dtype=np.float64,
)
_RAW_VOL = np.array(
    [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6],
    dtype=np.float64,
)


def _zscore_20(x: np.ndarray) -> np.ndarray:
    return ((x - float(np.mean(x))) / max(float(np.std(x)), 1e-12)).astype(np.float32)


Z_CHARGE_20 = _zscore_20(_RAW_CHARGE)
Z_HYDRO_20 = _zscore_20(_RAW_HYDRO)
Z_AROM_20 = _zscore_20(_RAW_AROM)
Z_VOL_20 = _zscore_20(_RAW_VOL)
INV_SQRT2 = float(1.0 / math.sqrt(2.0))


def tighten_candidate_graph(
    L: int,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_rev: np.ndarray,
    edge_feat: np.ndarray,
    k_esm_lr: int = 6,
    k_coevo_lr: int = 4,
    coevo_z_min: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Tighten candidate contact graph E to ~8-10 undirected physical/co-evolving edges per site."""
    es = np.asarray(edge_src, dtype=np.int64)
    ed = np.asarray(edge_dst, dtype=np.int64)
    ef = np.asarray(edge_feat, dtype=np.float32)

    if es.size == 0 or L <= 1:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 6), dtype=np.float32),
            0,
            0,
        )

    mask_u = es < ed
    u_a = es[mask_u]
    u_b = ed[mask_u]
    u_f = ef[mask_u]
    n_orig_undir = int(u_a.size)
    if n_orig_undir == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 6), dtype=np.float32),
            0,
            0,
        )

    order_ab = np.lexsort((u_b, u_a))
    u_a = u_a[order_ab]
    u_b = u_b[order_ab]
    u_f = u_f[order_ab]

    sep = np.rint(np.expm1(u_f[:, 2].astype(np.float64))).astype(np.int64)
    idx_sep = np.abs(u_a - u_b)
    c_esm = u_f[:, 0]
    z_apc = np.maximum(u_f[:, 3], u_f[:, 4]) * 5.0

    keep_mask = (sep <= 2) | (idx_sep <= 2)

    lr_indices = np.nonzero(sep >= 5)[0]
    lr_by_site: List[List[int]] = [[] for _ in range(L)]
    for idx in lr_indices.tolist():
        a_i = int(u_a[idx])
        b_i = int(u_b[idx])
        if 0 <= a_i < L and 0 <= b_i < L:
            lr_by_site[a_i].append(idx)
            lr_by_site[b_i].append(idx)

    for i in range(L):
        cands = lr_by_site[i]
        if not cands:
            continue
        c_arr = np.asarray(cands, dtype=np.int64)

        if k_esm_lr > 0:
            esm_cands = c_arr[c_esm[c_arr] > 0.0]
            if esm_cands.size > 0:
                ord_e = np.argsort(-c_esm[esm_cands], kind="mergesort")
                keep_mask[esm_cands[ord_e[:k_esm_lr]]] = True

        if k_coevo_lr > 0:
            co_cands = c_arr[z_apc[c_arr] >= float(coevo_z_min)]
            if co_cands.size > 0:
                ord_c = np.argsort(-z_apc[co_cands], kind="mergesort")
                keep_mask[co_cands[ord_c[:k_coevo_lr]]] = True

    kept_idx = np.nonzero(keep_mask)[0]
    n_kept_undir = int(kept_idx.size)
    if n_kept_undir == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 6), dtype=np.float32),
            n_orig_undir,
            0,
        )

    ka = u_a[kept_idx].astype(np.int32)
    kb = u_b[kept_idx].astype(np.int32)
    kf = u_f[kept_idx].astype(np.float32)

    n_dir = 2 * n_kept_undir
    new_src = np.empty(n_dir, dtype=np.int32)
    new_dst = np.empty(n_dir, dtype=np.int32)
    new_rev = np.empty(n_dir, dtype=np.int32)
    new_feat = np.empty((n_dir, kf.shape[1]), dtype=np.float32)

    new_src[0::2] = ka
    new_src[1::2] = kb
    new_dst[0::2] = kb
    new_dst[1::2] = ka
    new_rev[0::2] = np.arange(1, n_dir, 2, dtype=np.int32)
    new_rev[1::2] = np.arange(0, n_dir, 2, dtype=np.int32)
    new_feat[0::2] = kf
    new_feat[1::2] = kf

    return new_src, new_dst, new_rev, new_feat, n_orig_undir, n_kept_undir


def project_matrix_pi_gauge_torch(
    M: torch.Tensor,
    pi_i: torch.Tensor,
    pi_j: torch.Tensor,
) -> torch.Tensor:
    """Project [..., 20, 20] coupling matrix M into exact (pi_i x pi_j)-zero-marginal gauge:
        M_proj = (I - 1 pi_i^T) M (I - pi_j 1^T).
    Satisfies sum_a pi_i(a) M_proj(..., a, b) == 0 and sum_b pi_j(b) M_proj(..., a, b) == 0.
    """
    pi_u = pi_i / torch.clamp(pi_i.sum(dim=-1, keepdim=True), min=1e-12)
    pi_v = pi_j / torch.clamp(pi_j.sum(dim=-1, keepdim=True), min=1e-12)
    row_mean = (pi_u.unsqueeze(-1) * M).sum(dim=-2, keepdim=True)          # [..., 1, 20]
    col_mean = (M * pi_v.unsqueeze(-2)).sum(dim=-1, keepdim=True)          # [..., 20, 1]
    grand_mean = (pi_u.unsqueeze(-1) * col_mean).sum(dim=-2, keepdim=True) # [..., 1, 1]
    return M - row_mean - col_mean + grand_mean


class SparseSymmetricEpistasisHeadRank6(nn.Module):
    """Sparse symmetric ReLU-gated Rank-6 Potts head with equilibrium-referenced physical skip basis."""

    def __init__(
        self,
        in_dim: int = 810,
        node_dim: int = 64,
        edge_feat_dim: int = 6,
        rank: int = 6,
        init_gate_bias: float = 0.25,
    ):
        super().__init__()
        if rank < 6:
            raise ValueError(f"SparseSymmetricEpistasisHeadRank6 requires rank >= 6, got {rank}")
        self.in_dim = int(in_dim)
        self.node_in_dim = int(in_dim) + 42  # [LayerNorm(site_feat), pi_site(20), tanh(w_site/4)(20), purity(1), norm_H(1)]
        self.node_dim = int(node_dim)
        self.edge_feat_dim = int(edge_feat_dim)
        self.rank = int(rank)
        self.init_gate_bias = float(init_gate_bias)

        self.register_buffer("z_charge", torch.from_numpy(Z_CHARGE_20), persistent=False)
        self.register_buffer("z_hydro", torch.from_numpy(Z_HYDRO_20), persistent=False)
        self.register_buffer("z_arom", torch.from_numpy(Z_AROM_20), persistent=False)
        self.register_buffer("z_vol", torch.from_numpy(Z_VOL_20), persistent=False)

        self.norm = nn.LayerNorm(self.in_dim)
        self.z_proj = nn.Sequential(
            nn.Linear(self.node_in_dim, self.node_dim),
            nn.GELU(),
        )
        self.u_proj = nn.Linear(self.node_in_dim, self.rank * 20)
        # Learnable mixing of the 6 parameter-free physical skip channels into the Rank-R site factors
        self.phys_mix = nn.Parameter(torch.eye(self.rank, 6))

        # Symmetric edge MLP over [0.5*(zi+zj) (64), |zi-zj| (64), pi_i*pi_j (20), phys_compat (6), edge_feat (6)]
        edge_in_dim = 2 * self.node_dim + 20 + 6 + self.edge_feat_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
        )
        self.alpha_out = nn.Linear(64, self.rank)
        self.gate_out = nn.Linear(64, 1)

        # Exact Step-0 Rung-3 identity: alpha_out == 0 -> J_ij == 0 identically
        nn.init.zeros_(self.alpha_out.weight)
        nn.init.zeros_(self.alpha_out.bias)
        nn.init.normal_(self.gate_out.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_out.bias, float(init_gate_bias))

    def build_physical_skip_basis(self, pi_w: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Construct threshold-free site-specific physical basis Phi_i^{phys} [L, 6, 20] and expected site moments."""
        L = pi_w.shape[0]
        q_bar = (pi_w * self.z_charge.unsqueeze(0)).sum(dim=-1, keepdim=True)  # [L, 1]
        h_bar = (pi_w * self.z_hydro.unsqueeze(0)).sum(dim=-1, keepdim=True)   # [L, 1]
        r_bar = (pi_w * self.z_arom.unsqueeze(0)).sum(dim=-1, keepdim=True)    # [L, 1]
        v_bar = (pi_w * self.z_vol.unsqueeze(0)).sum(dim=-1, keepdim=True)     # [L, 1]

        dv = self.z_vol.unsqueeze(0) - v_bar                                   # [L, 20]
        v_pos = torch.relu(dv)                                                 # [L, 20]: excess volume > E_pi[v]
        v_neg = torch.relu(-dv)                                                # [L, 20]: cavity deficit < E_pi[v]

        ch0 = self.z_charge.unsqueeze(0).expand(L, -1)
        ch1 = self.z_hydro.unsqueeze(0).expand(L, -1)
        ch2 = self.z_arom.unsqueeze(0).expand(L, -1)
        ch3 = v_pos
        ch4 = INV_SQRT2 * (v_pos + v_neg)
        ch5 = INV_SQRT2 * (v_pos - v_neg)

        phi6 = torch.stack([ch0, ch1, ch2, ch3, ch4, ch5], dim=1)              # [L, 6, 20]
        moments = {
            "q_bar": q_bar.squeeze(-1),
            "h_bar": h_bar.squeeze(-1),
            "r_bar": r_bar.squeeze(-1),
            "v_bar": v_bar.squeeze(-1),
        }
        return phi6, moments

    def compute_alpha_u(
        self,
        site_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        pi_site: torch.Tensor,
        w_site: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (alpha_e [E, R], u_fac [L, R, 20], gate_e [E], fro_e [E], fro_eq_e [E], nf [L, in_dim], purity_i [L])."""
        L = site_feat.shape[0]
        nf = self.norm(site_feat.float())

        pi_clean = pi_site.detach().float()
        pi_clean = pi_clean / torch.clamp(pi_clean.sum(dim=-1, keepdim=True), min=1e-12)
        purity_i = (pi_clean * pi_clean).sum(dim=-1)  # [L] in [0.05, 1.0]: exact inverse-Simpson homozygosity
        ent_i = -(pi_clean * torch.log(torch.clamp(pi_clean, min=1e-12))).sum(dim=-1) / math.log(20.0)

        if w_site is not None:
            w_in = w_site.detach().float()
            w_in = w_in - w_in.mean(dim=-1, keepdim=True)
        else:
            w_in = torch.log(torch.clamp(pi_clean, min=1e-6))
            w_in = w_in - w_in.mean(dim=-1, keepdim=True)
        w_scaled = torch.tanh(0.25 * w_in)

        node_x = torch.cat(
            [
                nf,
                pi_clean,
                w_scaled,
                purity_i.unsqueeze(-1),
                ent_i.unsqueeze(-1),
            ],
            dim=-1,
        )  # [L, in_dim + 42]

        z = self.z_proj(node_x)  # [L, node_dim]
        phi6, mom = self.build_physical_skip_basis(pi_clean)  # [L, 6, 20]
        u_phys = torch.einsum("rc,lca->lra", self.phys_mix, phi6)
        u_raw = self.u_proj(node_x).view(L, self.rank, 20) + u_phys

        # Strict centering on Rung 3 equilibrium AA marginal pi_i(a): sum_a pi_i(a) u_{i,r}(a) == 0
        pi_w = pi_clean.unsqueeze(1)  # [L, 1, 20]
        u = u_raw - (u_raw * pi_w).sum(dim=-1, keepdim=True)

        if edge_src.numel() == 0:
            empty_a = nf.new_zeros((0, self.rank))
            empty_1 = nf.new_zeros((0,))
            return empty_a, u, empty_1, empty_1, empty_1, nf, purity_i

        zi, zj = z[edge_src], z[edge_dst]
        pi_prod = pi_clean[edge_src] * pi_clean[edge_dst]  # [E, 20], symmetric
        phys_compat = torch.stack(
            [
                mom["q_bar"][edge_src] * mom["q_bar"][edge_dst],
                mom["h_bar"][edge_src] * mom["h_bar"][edge_dst],
                mom["r_bar"][edge_src] * mom["r_bar"][edge_dst],
                0.5 * (mom["v_bar"][edge_src] + mom["v_bar"][edge_dst]),
                torch.abs(mom["v_bar"][edge_src] - mom["v_bar"][edge_dst]),
                purity_i[edge_src] * purity_i[edge_dst],
            ],
            dim=-1,
        )  # [E, 6], bit-exact symmetric under i <-> j

        ef = torch.cat(
            [
                0.5 * (zi + zj),
                torch.abs(zi - zj),
                pi_prod,
                phys_compat,
                edge_feat.float(),
            ],
            dim=-1,
        )
        h_e = self.edge_mlp(ef)
        gate_e = torch.relu(self.gate_out(h_e).squeeze(-1))  # [E] >= 0
        alpha_raw = self.alpha_out(h_e)                      # [E, R]
        alpha_e = alpha_raw * gate_e.unsqueeze(-1)           # [E, R]

        # 1) Full-alphabet Frobenius norm ||J_e||_F
        G_full = torch.einsum("lra,lqa->lrq", u, u)  # [L, R, R]
        raw_fro_sq = torch.einsum("er,eq,erq,erq->e", alpha_raw, alpha_raw, G_full[edge_src], G_full[edge_dst])
        raw_fro = torch.sqrt(torch.clamp(raw_fro_sq, min=0.0) + 1e-12) - 1e-6
        fro_e = gate_e * torch.clamp(raw_fro, min=0.0)

        # 2) Equilibrium (on-tree) norm ||J_e||_{pi_i x pi_j}: vanishes identically on invariant pairs!
        u_sqrt_pi = u * torch.sqrt(torch.clamp(pi_w, min=0.0))
        G_eq = torch.einsum("lra,lqa->lrq", u_sqrt_pi, u_sqrt_pi)  # [L, R, R]
        raw_eq_sq = torch.einsum("er,eq,erq,erq->e", alpha_raw, alpha_raw, G_eq[edge_src], G_eq[edge_dst])
        raw_eq = torch.sqrt(torch.clamp(raw_eq_sq, min=0.0) + 1e-12) - 1e-6
        fro_eq_e = gate_e * torch.clamp(raw_eq, min=0.0)

        return alpha_e, u, gate_e, fro_e, fro_eq_e, nf, purity_i


class SiteFieldAttenuationHeadRank6(nn.Module):
    """Equilibrium-gated per-site unary field attenuation head predicting rho_i in [0.55, 1.05].

    Gates couple_gate = tanh(0.75 * sum_j ||J_ij||_{pi_i x pi_j}) on the equilibrium on-tree
    coupling norm so that:
      - Step-0 identity holds bit-exactly (rho_i == 1.000 when alpha == 0),
      - Invariant sites (||J_ij||_{pi_i x pi_j} == 0) retain 100% of Rung 3's single-mutant field w_i,
      - Polymorphic co-evolving sites smoothly attenuate w_i to prevent double-counting.
    """

    def __init__(
        self,
        in_dim: int = 810,
        hidden_dim: int = 32,
        rho_min: float = 0.55,
        rho_max: float = 1.05,
        init_delta_rho: float = -0.10,
    ):
        super().__init__()
        assert rho_min < 1.0 < rho_max
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.span = float(rho_max - rho_min)
        self.low_delta = float(rho_min - 1.0)

        target_sig = float((init_delta_rho - self.low_delta) / self.span)
        target_sig = min(max(target_sig, 0.02), 0.98)
        self.logit_offset = math.log(target_sig / (1.0 - target_sig))

        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim + 3, self.hidden_dim),
            nn.GELU(),
        )
        self.rho_out = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.rho_out.weight)
        nn.init.zeros_(self.rho_out.bias)

    def forward(
        self,
        norm_site_feat: torch.Tensor,
        edge_src: torch.Tensor,
        fro_e: torch.Tensor,
        fro_eq_e: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (rho_i [L], deg_active_hard [L], sum_fro_i [L], sum_fro_eq_i [L])."""
        L = norm_site_feat.shape[0]
        sum_fro = norm_site_feat.new_zeros((L,))
        sum_fro_eq = norm_site_feat.new_zeros((L,))
        deg_soft_eq = norm_site_feat.new_zeros((L,))
        deg_hard = norm_site_feat.new_zeros((L,))

        if edge_src.numel() > 0:
            sum_fro.index_add_(0, edge_src, fro_e)
            sum_fro_eq.index_add_(0, edge_src, fro_eq_e)
            soft_eq = fro_eq_e / (fro_eq_e + 0.05)
            deg_soft_eq.index_add_(0, edge_src, soft_eq)
            deg_hard.index_add_(0, edge_src, (fro_e.detach() > 0.0).to(norm_site_feat.dtype))

        x = torch.cat(
            [
                norm_site_feat,
                (deg_soft_eq / 8.0).unsqueeze(-1),
                (sum_fro_eq / 2.0).unsqueeze(-1),
                (sum_fro / 4.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        raw = self.rho_out(self.mlp(x)).squeeze(-1)
        delta_rho = self.low_delta + self.span * torch.sigmoid(raw + self.logit_offset)
        couple_gate = torch.tanh(1.5 * sum_fro_eq)  # 0.0 bit-exactly when sum_fro_eq == 0.0!
        rho = 1.0 + couple_gate * delta_rho
        return rho, deg_hard, sum_fro, sum_fro_eq


class SparseJRung4Rank6Head(nn.Module):
    """Unified Distilled Rank-6 Pure-Pairwise Sparse-J Rung 4 potential:
        E(s) = sum_{i=1}^L rho_i * w_i(a_i) + sum_{(i,j) in E, i < j} J_{ij}(a_i, a_j).
    """

    def __init__(
        self,
        in_dim: int = 810,
        node_dim: int = 64,
        edge_feat_dim: int = 6,
        rank: int = 6,
        init_gate_bias: float = 0.25,
        rho_hidden: int = 32,
        rho_min: float = 0.55,
        rho_max: float = 1.05,
    ):
        super().__init__()
        self.epi_head = SparseSymmetricEpistasisHeadRank6(
            in_dim=in_dim,
            node_dim=node_dim,
            edge_feat_dim=edge_feat_dim,
            rank=rank,
            init_gate_bias=init_gate_bias,
        )
        self.rho_head = SiteFieldAttenuationHeadRank6(
            in_dim=in_dim,
            hidden_dim=rho_hidden,
            rho_min=rho_min,
            rho_max=rho_max,
        )

    def forward(
        self,
        site_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        pi_site: torch.Tensor,
        w_site: Optional[torch.Tensor] = None,
    ) -> dict:
        alpha_e, u_fac, gate_e, fro_e, fro_eq_e, nf, purity_i = self.epi_head.compute_alpha_u(
            site_feat, edge_src, edge_dst, edge_feat, pi_site=pi_site, w_site=w_site
        )
        rho_i, deg_hard, sum_fro_i, sum_fro_eq_i = self.rho_head(nf, edge_src, fro_e, fro_eq_e)
        return {
            "alpha_e": alpha_e,
            "u_fac": u_fac,
            "gate_e": gate_e,
            "fro_e": fro_e,
            "fro_eq_e": fro_eq_e,
            "purity_i": purity_i,
            "rho_i": rho_i,
            "deg_active_i": deg_hard,
            "sum_fro_i": sum_fro_i,
            "sum_fro_eq_i": sum_fro_eq_i,
        }
