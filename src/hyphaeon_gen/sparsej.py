"""Pure-Pairwise Sparse-J Rung 4 Primitives (Calibrated Site-Field Attenuation + Sparse Potts Couplings).

Implements the Rung 4 Sparse-J protein-coding sequence energy landscape:
    E(s) = sum_{i=1}^L rho_i * w_i(a_i) + sum_{(i,j) in E, i < j} J_{ij}(a_i, a_j)
with:
1. Tightened physical/co-evolutionary candidate contact graph E (~8-10 undirected candidate edges/site):
   - Local sequence neighbors: |pos_i - pos_j| <= 2 or |i - j| <= 2
   - Top-6 ESM-2 structural attention/contact pairs per site (sep >= 5, c_esm > 0)
   - Top-4 tree-whitened APC co-evolving pairs per site with z >= 2.0 (sep >= 5)
2. SparseSymmetricEpistasisHeadSparseJ:
   - Factored Frobenius norm ||J_e||_F = gate_e * ||J_{raw,e}||_F for exact ReLU structural zeros
   - Strict centering of u_{i,r}(a) on Rung 3's equilibrium AA marginal pi_i(a)
3. SiteFieldAttenuationHead:
   - Predicts rho_i in [0.55, 1.05] from (norm(site_feat_i), degree_active_i, sum_j ||J_ij||_F)
   - Bit-exact rho_i == 1.000 at isolated sites with 0 active edges
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .primitives import CODON_TO_AA_NP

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


class SparseSymmetricEpistasisHeadSparseJ(nn.Module):
    """Sparse symmetric ReLU-gated rank-4 Potts head centered on Rung-3 pi_i(a)."""

    def __init__(
        self,
        in_dim: int = 810,
        node_dim: int = 64,
        edge_feat_dim: int = 6,
        rank: int = 4,
        init_gate_bias: float = 0.25,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.node_dim = node_dim
        self.edge_feat_dim = edge_feat_dim
        self.rank = rank
        self.init_gate_bias = float(init_gate_bias)

        self.norm = nn.LayerNorm(in_dim)
        self.z_proj = nn.Sequential(nn.Linear(in_dim, node_dim), nn.GELU())
        self.u_proj = nn.Linear(in_dim, rank * 20)
        self.edge_mlp = nn.Sequential(nn.Linear(2 * node_dim + edge_feat_dim, 64), nn.GELU())
        self.alpha_out = nn.Linear(64, rank)
        self.gate_out = nn.Linear(64, 1)

        nn.init.zeros_(self.alpha_out.weight)
        nn.init.zeros_(self.alpha_out.bias)
        nn.init.normal_(self.gate_out.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_out.bias, float(init_gate_bias))

    def compute_alpha_u(
        self,
        site_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        pi_site: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        L = site_feat.shape[0]
        nf = self.norm(site_feat.float())
        z = self.z_proj(nf)
        u = self.u_proj(nf).view(L, self.rank, 20)

        pi_w = pi_site.detach().float().unsqueeze(1)
        pi_w = pi_w / torch.clamp(pi_w.sum(dim=-1, keepdim=True), min=1e-12)
        u = u - (u * pi_w).sum(dim=-1, keepdim=True)

        if edge_src.numel() == 0:
            empty_a = nf.new_zeros((0, self.rank))
            empty_1 = nf.new_zeros((0,))
            return empty_a, u, empty_1, empty_1, nf

        zi, zj = z[edge_src], z[edge_dst]
        ef = torch.cat([0.5 * (zi + zj), torch.abs(zi - zj), edge_feat.float()], dim=-1)
        h_e = self.edge_mlp(ef)
        gate_e = torch.relu(self.gate_out(h_e).squeeze(-1))
        alpha_raw = self.alpha_out(h_e)
        alpha_e = alpha_raw * gate_e.unsqueeze(-1)

        G_mat = torch.einsum("lra,lqa->lrq", u, u)
        raw_fro_sq = torch.einsum("er,eq,erq,erq->e", alpha_raw, alpha_raw, G_mat[edge_src], G_mat[edge_dst])
        raw_fro = torch.sqrt(torch.clamp(raw_fro_sq, min=0.0) + 1e-12) - 1e-6
        fro_e = gate_e * torch.clamp(raw_fro, min=0.0)
        return alpha_e, u, gate_e, fro_e, nf


class SiteFieldAttenuationHead(nn.Module):
    """Lightweight per-site unary field attenuation head predicting rho_i in [0.55, 1.05]."""

    def __init__(
        self,
        in_dim: int = 810,
        hidden_dim: int = 32,
        rho_min: float = 0.55,
        rho_max: float = 1.05,
        init_delta_rho: float = -0.10,
    ):
        super().__init__()
        if not (rho_min < 1.0 < rho_max):
            raise ValueError(f"Expected rho_min < 1.0 < rho_max, got rho_min={rho_min}, rho_max={rho_max}.")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.span = float(rho_max - rho_min)
        self.low_delta = float(rho_min - 1.0)

        target_sig = float((init_delta_rho - self.low_delta) / self.span)
        target_sig = min(max(target_sig, 0.02), 0.98)
        self.logit_offset = math.log(target_sig / (1.0 - target_sig))

        self.mlp = nn.Sequential(
            nn.Linear(in_dim + 2, hidden_dim),
            nn.GELU(),
        )
        self.rho_out = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.rho_out.weight)
        nn.init.zeros_(self.rho_out.bias)

    def forward(
        self,
        norm_site_feat: torch.Tensor,
        edge_src: torch.Tensor,
        fro_e: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L = norm_site_feat.shape[0]
        sum_fro = norm_site_feat.new_zeros((L,))
        deg_soft = norm_site_feat.new_zeros((L,))
        deg_hard = norm_site_feat.new_zeros((L,))

        if edge_src.numel() > 0:
            sum_fro.index_add_(0, edge_src, fro_e)
            soft_e = fro_e / (fro_e + 0.15)
            deg_soft.index_add_(0, edge_src, soft_e)
            deg_hard.index_add_(0, edge_src, (fro_e.detach() > 0.0).to(norm_site_feat.dtype))

        x = torch.cat(
            [
                norm_site_feat,
                (deg_soft / 8.0).unsqueeze(-1),
                (sum_fro / 4.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        raw = self.rho_out(self.mlp(x)).squeeze(-1)
        delta_rho = self.low_delta + self.span * torch.sigmoid(raw + self.logit_offset)
        couple_gate = torch.tanh(0.75 * sum_fro)
        rho = 1.0 + couple_gate * delta_rho
        return rho, deg_hard, sum_fro


class SparseJRung4Head(nn.Module):
    """Pure-Pairwise Sparse-J Rung 4 potential:
        E(s) = sum_{i=1}^L rho_i * w_i(a_i) + sum_{(i,j) in E, i < j} J_{ij}(a_i, a_j).
    """

    def __init__(
        self,
        in_dim: int = 810,
        node_dim: int = 64,
        edge_feat_dim: int = 6,
        rank: int = 4,
        init_gate_bias: float = 0.25,
        rho_hidden: int = 32,
        rho_min: float = 0.55,
        rho_max: float = 1.05,
    ):
        super().__init__()
        self.epi_head = SparseSymmetricEpistasisHeadSparseJ(
            in_dim=in_dim,
            node_dim=node_dim,
            edge_feat_dim=edge_feat_dim,
            rank=rank,
            init_gate_bias=init_gate_bias,
        )
        self.rho_head = SiteFieldAttenuationHead(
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
        _ = w_site
        alpha_e, u_fac, gate_e, fro_e, nf = self.epi_head.compute_alpha_u(
            site_feat, edge_src, edge_dst, edge_feat, pi_site=pi_site
        )
        rho_i, deg_hard, sum_fro_i = self.rho_head(nf, edge_src, fro_e)
        return {
            "alpha_e": alpha_e,
            "u_fac": u_fac,
            "gate_e": gate_e,
            "fro_e": fro_e,
            "rho_i": rho_i,
            "deg_active_i": deg_hard,
            "sum_fro_i": sum_fro_i,
        }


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
        self.node_in_dim = int(in_dim) + 42
        self.node_dim = int(node_dim)
        self.edge_feat_dim = int(edge_feat_dim)
        self.rank = int(rank)
        self.init_gate_bias = float(init_gate_bias)

        self.register_buffer("z_charge", torch.from_numpy(Z_CHARGE_20), persistent=False)
        self.register_buffer("z_hydro", torch.from_numpy(Z_HYDRO_20), persistent=False)
        self.register_buffer("z_arom", torch.from_numpy(Z_AROM_20), persistent=False)
        self.register_buffer("z_vol", torch.from_numpy(Z_VOL_20), persistent=False)

        self.norm = nn.LayerNorm(self.in_dim)
        self.z_proj = nn.Sequential(nn.Linear(self.node_in_dim, self.node_dim), nn.GELU())
        self.u_proj = nn.Linear(self.node_in_dim, self.rank * 20)
        self.phys_mix = nn.Parameter(torch.eye(self.rank, 6))

        edge_in_dim = 2 * self.node_dim + 20 + 6 + self.edge_feat_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
        )
        self.alpha_out = nn.Linear(64, self.rank)
        self.gate_out = nn.Linear(64, 1)

        nn.init.zeros_(self.alpha_out.weight)
        nn.init.zeros_(self.alpha_out.bias)
        nn.init.normal_(self.gate_out.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_out.bias, float(init_gate_bias))

    def build_physical_skip_basis(self, pi_w: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = pi_w.shape[0]
        q_bar = (pi_w * self.z_charge.unsqueeze(0)).sum(dim=-1, keepdim=True)
        h_bar = (pi_w * self.z_hydro.unsqueeze(0)).sum(dim=-1, keepdim=True)
        r_bar = (pi_w * self.z_arom.unsqueeze(0)).sum(dim=-1, keepdim=True)
        v_bar = (pi_w * self.z_vol.unsqueeze(0)).sum(dim=-1, keepdim=True)

        dv = self.z_vol.unsqueeze(0) - v_bar
        v_pos = torch.relu(dv)
        v_neg = torch.relu(-dv)

        phi6 = torch.stack(
            [
                self.z_charge.unsqueeze(0).expand(L, -1),
                self.z_hydro.unsqueeze(0).expand(L, -1),
                self.z_arom.unsqueeze(0).expand(L, -1),
                v_pos,
                INV_SQRT2 * (v_pos + v_neg),
                INV_SQRT2 * (v_pos - v_neg),
            ],
            dim=1,
        )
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
        L = site_feat.shape[0]
        nf = self.norm(site_feat.float())

        pi_clean = pi_site.detach().float()
        pi_clean = pi_clean / torch.clamp(pi_clean.sum(dim=-1, keepdim=True), min=1e-12)
        purity_i = (pi_clean * pi_clean).sum(dim=-1)
        ent_i = -(pi_clean * torch.log(torch.clamp(pi_clean, min=1e-12))).sum(dim=-1) / math.log(20.0)

        if w_site is not None:
            w_in = w_site.detach().float()
            w_in = w_in - w_in.mean(dim=-1, keepdim=True)
        else:
            w_in = torch.log(torch.clamp(pi_clean, min=1e-6))
            w_in = w_in - w_in.mean(dim=-1, keepdim=True)
        w_scaled = torch.tanh(0.25 * w_in)

        node_x = torch.cat([nf, pi_clean, w_scaled, purity_i.unsqueeze(-1), ent_i.unsqueeze(-1)], dim=-1)
        z = self.z_proj(node_x)
        phi6, mom = self.build_physical_skip_basis(pi_clean)
        u_phys = torch.einsum("rc,lca->lra", self.phys_mix, phi6)
        u_raw = self.u_proj(node_x).view(L, self.rank, 20) + u_phys

        pi_w = pi_clean.unsqueeze(1)
        u = u_raw - (u_raw * pi_w).sum(dim=-1, keepdim=True)

        if edge_src.numel() == 0:
            empty_a = nf.new_zeros((0, self.rank))
            empty_1 = nf.new_zeros((0,))
            return empty_a, u, empty_1, empty_1, empty_1, nf, purity_i

        zi, zj = z[edge_src], z[edge_dst]
        pi_prod = pi_clean[edge_src] * pi_clean[edge_dst]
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
        )
        ef = torch.cat([0.5 * (zi + zj), torch.abs(zi - zj), pi_prod, phys_compat, edge_feat.float()], dim=-1)
        h_e = self.edge_mlp(ef)
        gate_e = torch.relu(self.gate_out(h_e).squeeze(-1))
        alpha_raw = self.alpha_out(h_e)
        alpha_e = alpha_raw * gate_e.unsqueeze(-1)

        G_full = torch.einsum("lra,lqa->lrq", u, u)
        raw_fro_sq = torch.einsum("er,eq,erq,erq->e", alpha_raw, alpha_raw, G_full[edge_src], G_full[edge_dst])
        raw_fro = torch.sqrt(torch.clamp(raw_fro_sq, min=0.0) + 1e-12) - 1e-6
        fro_e = gate_e * torch.clamp(raw_fro, min=0.0)

        u_sqrt_pi = u * torch.sqrt(torch.clamp(pi_w, min=0.0))
        G_eq = torch.einsum("lra,lqa->lrq", u_sqrt_pi, u_sqrt_pi)
        raw_eq_sq = torch.einsum("er,eq,erq,erq->e", alpha_raw, alpha_raw, G_eq[edge_src], G_eq[edge_dst])
        raw_eq = torch.sqrt(torch.clamp(raw_eq_sq, min=0.0) + 1e-12) - 1e-6
        fro_eq_e = gate_e * torch.clamp(raw_eq, min=0.0)

        return alpha_e, u, gate_e, fro_e, fro_eq_e, nf, purity_i


class SiteFieldAttenuationHeadRank6(nn.Module):
    """Equilibrium-gated per-site unary field attenuation head predicting rho_i in [0.55, 1.05]."""

    def __init__(
        self,
        in_dim: int = 810,
        hidden_dim: int = 32,
        rho_min: float = 0.55,
        rho_max: float = 1.05,
        init_delta_rho: float = -0.10,
    ):
        super().__init__()
        if not (rho_min < 1.0 < rho_max):
            raise ValueError(f"Expected rho_min < 1.0 < rho_max, got rho_min={rho_min}, rho_max={rho_max}.")
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.span = float(rho_max - rho_min)
        self.low_delta = float(rho_min - 1.0)

        target_sig = float((init_delta_rho - self.low_delta) / self.span)
        target_sig = min(max(target_sig, 0.02), 0.98)
        self.logit_offset = math.log(target_sig / (1.0 - target_sig))

        self.mlp = nn.Sequential(nn.Linear(self.in_dim + 3, self.hidden_dim), nn.GELU())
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
        couple_gate = torch.tanh(1.5 * sum_fro_eq)
        rho = 1.0 + couple_gate * delta_rho
        return rho, deg_hard, sum_fro, sum_fro_eq


class SparseJRung4Rank6Head(nn.Module):
    """Unified Distilled Rank-6 Pure-Pairwise Sparse-J Rung 4 potential."""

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


def build_sparsej_rung4_head(r4_cfg: dict) -> nn.Module:
    """Instantiate SparseJRung4Rank6Head or legacy SparseJRung4Head from checkpoint `r4_cfg`."""
    variant = str(r4_cfg.get("variant", ""))
    rank = int(r4_cfg.get("rank", 4))
    cls = SparseJRung4Rank6Head if ("rank6" in variant or rank >= 6) else SparseJRung4Head
    return cls(
        in_dim=int(r4_cfg["in_dim"]),
        node_dim=int(r4_cfg.get("node_dim", 64)),
        edge_feat_dim=int(r4_cfg.get("edge_feat_dim", 6)),
        rank=rank,
        init_gate_bias=float(r4_cfg.get("init_gate_bias", 0.25)),
        rho_hidden=int(r4_cfg.get("rho_hidden", 32)),
        rho_min=float(r4_cfg.get("rho_min", 0.55)),
        rho_max=float(r4_cfg.get("rho_max", 1.05)),
    )


def run_ancestral_posterior_coupled_mh(
    c_init: np.ndarray,
    P_root_r3: np.ndarray,
    rho_i: np.ndarray,
    w_r3: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    n_steps: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, dict]:
    """Leaf-conditioned coupled ancestral root posterior Metropolis-Hastings sampler."""
    L = len(c_init)
    c_seq = c_init.astype(np.int64).copy()
    a_seq = CODON_TO_AA_NP[c_seq].copy()
    log_p_r3 = np.log(np.maximum(P_root_r3.astype(np.float64), 1e-300))
    w_diff = (rho_i.astype(np.float64) - 1.0)[:, None] * w_r3.astype(np.float64)

    w_loc = w_diff.copy()
    u2 = 0.0
    for i in range(L):
        for j, J_ij in nbrs[i]:
            col = J_ij[:, int(a_seq[j])]
            w_loc[i] += col
            u2 += 0.5 * float(col[int(a_seq[i])])
    lp_cur = float(np.sum(log_p_r3[np.arange(L), c_seq])) + float(np.sum(w_diff[np.arange(L), a_seq])) + u2
    lp_init = lp_cur

    n_acc = 0
    if n_steps > 0:
        sites = rng.integers(0, L, size=n_steps)
        offsets = rng.integers(1, 61, size=n_steps)
        log_u = np.log(np.maximum(rng.random(n_steps), 1e-300))
        for step in range(n_steps):
            i = int(sites[step])
            c_old = int(c_seq[i])
            c_new = (c_old + int(offsets[step])) % 61
            a_old = int(a_seq[i])
            a_new = int(CODON_TO_AA_NP[c_new])
            dlp_tree = float(log_p_r3[i, c_new] - log_p_r3[i, c_old])
            de_coup = 0.0 if a_new == a_old else float(w_loc[i, a_new] - w_loc[i, a_old])
            log_acc = dlp_tree + de_coup
            if log_acc >= 0.0 or float(log_u[step]) < log_acc:
                n_acc += 1
                c_seq[i] = c_new
                lp_cur += log_acc
                if a_new != a_old:
                    a_seq[i] = a_new
                    for j, J_ij in nbrs[i]:
                        w_loc[j] += J_ij[a_new, :] - J_ij[a_old, :]

    return c_seq, {
        "n_steps": int(n_steps),
        "acc_rate": float(n_acc / max(n_steps, 1)),
        "e_init": float(lp_init),
        "e_final": float(lp_cur),
        "delta_e_relaxation": float(lp_cur - lp_init),
    }


def run_stationary_coupled_mh_sparsej(
    c_init: np.ndarray,
    w_unary: np.ndarray,
    nbrs: List[List[Tuple[int, np.ndarray]]],
    pi_cf: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, dict]:
    """Exact coupled stationary Metropolis-Hastings codon sampler targeting
    pi_theta(c) proportional to (prod_i pi_CF(c_i)) * exp(E(aa(c))) under pure-pairwise Sparse-J.
    """
    L = len(c_init)
    c_seq = c_init.astype(np.int64).copy()
    a_seq = CODON_TO_AA_NP[c_seq].copy()
    w_s = w_unary.astype(np.float64)
    log_pi_cf = np.log(np.maximum(pi_cf.astype(np.float64), 1e-300))

    w_loc = w_s.copy()
    u2 = 0.0
    for i in range(L):
        for j, J_ij in nbrs[i]:
            col = J_ij[:, int(a_seq[j])]
            w_loc[i] += col
            u2 += 0.5 * float(col[int(a_seq[i])])
    e_cur = float(np.sum(w_s[np.arange(L), a_seq])) + u2
    e_init = e_cur

    n_acc = 0
    if n_steps > 0:
        sites = rng.integers(0, L, size=n_steps)
        offsets = rng.integers(1, 61, size=n_steps)
        log_u = np.log(np.maximum(rng.random(n_steps), 1e-300))
        for step in range(n_steps):
            i = int(sites[step])
            c_old = int(c_seq[i])
            c_new = (c_old + int(offsets[step])) % 61
            a_old = int(a_seq[i])
            a_new = int(CODON_TO_AA_NP[c_new])
            dl_cf = float(log_pi_cf[c_new] - log_pi_cf[c_old])
            de = 0.0 if a_new == a_old else float(w_loc[i, a_new] - w_loc[i, a_old])
            log_acc = dl_cf + de
            if log_acc >= 0.0 or float(log_u[step]) < log_acc:
                n_acc += 1
                c_seq[i] = c_new
                if a_new != a_old:
                    a_seq[i] = a_new
                    e_cur += de
                    for j, J_ij in nbrs[i]:
                        w_loc[j] += J_ij[a_new, :] - J_ij[a_old, :]

    e_chk = float(np.sum(w_s[np.arange(L), a_seq])) + sum(
        0.5 * float(Jm[int(a_seq[ii]), int(a_seq[jj])]) for ii in range(L) for jj, Jm in nbrs[ii]
    )
    if abs(e_cur - e_chk) >= 1e-7:
        raise RuntimeError(f"Coupled MH incremental E drift: {e_cur} vs {e_chk}")
    return c_seq, {
        "n_steps": int(n_steps),
        "acc_rate": float(n_acc / max(n_steps, 1)),
        "e_init": float(e_init),
        "e_final": float(e_cur),
        "delta_e_relaxation": float(e_cur - e_init),
    }
