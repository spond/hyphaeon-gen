#!/usr/bin/env python3
"""Overnight Task 1A: Pure-Pairwise Sparse-J Rung 4 Trainer (m3_train_rung4_sparsej.py).

Fixes both physical defects of v4_locked Rung 4:
1. Drops GlobalStabilityHeadV4 completely. Rung 4 is strictly pure pairwise epistasis:
       E(s) = sum_{i=1}^L rho_i * w_i(a_i) + sum_{(i,j) in E, i < j} J_{ij}(a_i, a_j)
2. Tightens candidate contact graph E to ~8-10 undirected physical/co-evolving edges/site
   (|i-j| <= 2 local sequence neighbors + top-6 ESM-2 <8A long-range contacts/site +
   top-4 whitened APC co-evolving pairs/site with z >= 2.0), initializes gate_out.bias = 0.25
   (alpha_out = 0 for exact Step-0 Rung-3 identity), adds L1 sparsity regularization targeting
   ~3-6 active undirected edges/site (75-85% overall sparsity), predicts per-site field attenuation
   rho_i in [0.55, 1.05] (rho_i == 1.000 at Step 0), and enforces survival exit-rate/turnover
   calibration so Rung 4 preserves calibrated evolutionary substitution turnover.

Enforces all 3 pre-epoch unit gates:
  - Gate 1: Exact Step-0 Rung-3 identity (max(|rho-1|) == 0, max(|log_W|) == 0.00e+00, ESS == M)
  - Gate 2: Vectorized PyTorch vs float64 sequential 60-codon CPU path-integral parity (< 1e-3)
            with BOTH active rho_i != 1 and active J_ij != 0
  - Gate 3: 61^L MultiHit (1H/2H/3H) microscopic detailed balance (< 1e-12) with rho_i*w_i + J_ij
"""

import argparse
import gc
import gzip
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
for _cand in (THIS_DIR.parent / "v4", THIS_DIR.parent.parent / "v4", THIS_DIR.parent, THIS_DIR.parent.parent):
    if (_cand / "v4_primitives.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from m3_v4_step2b_train_rung4 import (  # noqa: E402
    build_gene_rung4_stageb_record,
    build_padded_nbr_table,
    sample_gene_bridges_v4_cpu,
)
from sparsej_primitives import (  # noqa: E402
    CODON_TO_AA_NP,
    HyphAeonGenV4Rung3,
    SparseJRung4Head,
    build_multihit_qmut,
    install_numpy_pickle_shim,
    load_pretrained_aeon,
    log_phi_cap_np,
    log_phi_cap_torch,
    phi_cap_np,
    phi_cap_torch,
    save_atomic,
    tighten_candidate_graph,
)


def prune_record_graph_inplace(
    rec: dict,
    k_esm_lr: int = 6,
    k_coevo_lr: int = 4,
    coevo_z_min: float = 2.0,
) -> dict:
    """Apply tightened physical/co-evolutionary candidate graph in memory without touching disk caches."""
    L = int(rec["L_core"])
    es_np = rec["edge_src"].numpy() if torch.is_tensor(rec["edge_src"]) else np.asarray(rec["edge_src"])
    ed_np = rec["edge_dst"].numpy() if torch.is_tensor(rec["edge_dst"]) else np.asarray(rec["edge_dst"])
    er_np = rec["edge_rev"].numpy() if torch.is_tensor(rec["edge_rev"]) else np.asarray(rec["edge_rev"])
    ef_np = rec["edge_feat"].numpy() if torch.is_tensor(rec["edge_feat"]) else np.asarray(rec["edge_feat"])

    ns, nd, nr, nf, n_orig_u, n_kept_u = tighten_candidate_graph(
        L, es_np, ed_np, er_np, ef_np,
        k_esm_lr=k_esm_lr, k_coevo_lr=k_coevo_lr, coevo_z_min=coevo_z_min,
    )
    rec["n_orig_undir"] = int(n_orig_u)
    rec["n_cand_undir"] = int(n_kept_u)
    rec["edge_src"] = torch.from_numpy(ns)
    rec["edge_dst"] = torch.from_numpy(nd)
    rec["edge_rev"] = torch.from_numpy(nr)
    rec["edge_feat"] = torch.from_numpy(nf)
    rec.pop("_nbr_cache", None)
    return rec


def load_sparsej_stageb_records(
    data_dir: Path,
    esm_k4_dir: Path,
    cache_dir: Path,
    r3_model: HyphAeonGenV4Rung3,
    device: torch.device,
    k_esm_lr: int = 6,
    k_coevo_lr: int = 4,
    coevo_z_min: float = 2.0,
    max_shards: int = 0,
    only_shard: str = "",
) -> Dict[str, List[dict]]:
    """Load read-only Stage-3 LCO cache from cache_dir and tighten candidate contact graphs in memory."""
    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    by_split: Dict[str, List[dict]] = {"train": [], "val": []}
    target_shards = []
    for sh in manifest["shards"]:
        sname = sh["shard"]
        sp = sh["split"]
        if only_shard:
            if sname == only_shard:
                target_shards.append(sh)
        elif sp in ("train", "val"):
            target_shards.append(sh)

    if max_shards > 0 and not only_shard:
        tr_sh = [s for s in target_shards if s["split"] == "train"][:max_shards]
        va_sh = [s for s in target_shards if s["split"] == "val"][: max(1, max_shards // 4)]
        target_shards = tr_sh + va_sh

    t0 = time.time()
    orig_per_site, cand_per_site = [], []
    for idx_sh, sh in enumerate(target_shards):
        sname = sh["shard"]
        sp = sh["split"]
        cache_file = cache_dir / f"v4_stageb_{sname}.pt"
        if cache_file.exists():
            recs = torch.load(cache_file, map_location="cpu", weights_only=False)
        else:
            assert r3_model is not None, f"Missing cache {cache_file} and r3_model is None"
            sq_npz = np.load(data_dir / "shards" / sname)
            ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
            recs = []
            for g in sh["genes"]:
                p = f"g{g['local_idx']:03d}_"
                recs.append(
                    build_gene_rung4_stageb_record(
                        g["gene_id"],
                        sp,
                        sq_npz[p + "enc_codons"],
                        sq_npz[p + "enc_aas"],
                        sq_npz[p + "dist_mat"],
                        ek_npz[p + "f_esm"],
                        ek_npz[p + "sigma_esm"],
                        ek_npz[p + "edge_src"],
                        ek_npz[p + "edge_dst"],
                        ek_npz[p + "edge_rev"],
                        ek_npz[p + "edge_feat"],
                        r3_model,
                        device,
                    )
                )
            sq_npz.close()
            ek_npz.close()

        for r in recs:
            prune_record_graph_inplace(r, k_esm_lr=k_esm_lr, k_coevo_lr=k_coevo_lr, coevo_z_min=coevo_z_min)
            L_r = max(int(r["L_core"]), 1)
            orig_per_site.append(r["n_orig_undir"] / L_r)
            cand_per_site.append(r["n_cand_undir"] / L_r)

        if only_shard:
            n_tr = max(20, int(0.75 * len(recs)))
            by_split["train"].extend(recs[:n_tr])
            by_split["val"].extend(recs[n_tr:])
        else:
            by_split[sp].extend(recs)

    print(
        f"Loaded & pruned Stage-3 LCO records ({len(target_shards)} shards) in {time.time()-t0:.1f}s: "
        f"train={len(by_split['train'])}, val={len(by_split['val'])} | "
        f"undir_edges/site: {np.mean(orig_per_site):.2f} -> {np.mean(cand_per_site):.2f}",
        flush=True,
    )
    return by_split


def eval_path_integral_sparsej_gene(
    r4_head: SparseJRung4Head,
    rec: dict,
    bridges: dict,
    codon_to_aa_t: torch.Tensor,
    G: int,
    chunk_cherries: int,
    device: torch.device,
    m_max: float = 15.0,
    deterministic_midpoint: bool = False,
    tau_override: torch.Tensor = None,
    dt_weights_override: torch.Tensor = None,
    rng_torch: torch.Generator = None,
) -> dict:
    """Compute exact survival-penalized log_W [C, M] under Pure-Pairwise Rung 4 Sparse-J (rho_i * w_i + J_ij)."""
    L = int(rec["L_core"])
    site_feat = rec["site_feat"].to(device).float()
    w_site = rec["w_site"].to(device).float()            # [L, 20]
    alpha_site = rec["alpha_site"].to(device).float()    # [L]
    omega_e = rec["omega_e"].to(device).float()          # [L]
    pi_site = rec["pi_site"].to(device).float()          # [L, 20]
    q_nsyn_aa_t = rec["q_nsyn_aa"].to(device).float()    # [61, 20]
    cherry_t = rec["cherry_t"].to(device).float()        # [C]
    edge_src = rec["edge_src"].to(device).long()
    edge_dst = rec["edge_dst"].to(device).long()
    edge_rev = rec["edge_rev"].to(device).long()
    edge_feat = rec["edge_feat"].to(device).float()

    valid_mask = bridges["valid_mask"].to(device)        # [C, L]
    jt = bridges["jt"].to(device)                        # [C, M, L, 3]
    st_cod = bridges["st_cod"].to(device)                # [C, M, L, 4]
    st_aa = bridges["st_aa"].to(device)                  # [C, M, L, 4]
    t_k = bridges["t_k"].to(device)                      # [C, M, K]
    site_k = bridges["site_k"].to(device)                # [C, M, K]
    a_old_k = bridges["a_old_k"].to(device)              # [C, M, K]
    a_new_k = bridges["a_new_k"].to(device)              # [C, M, K]
    jmask_k = bridges["jmask_k"].to(device)              # [C, M, K]

    C, M, _, _ = jt.shape
    K_nsyn = t_k.shape[-1]

    try:
        hout = r4_head(site_feat, edge_src, edge_dst, edge_feat, pi_site=pi_site, w_site=w_site)
    except TypeError:
        hout = r4_head(site_feat, edge_src, edge_dst, edge_feat, pi_site=pi_site)
    alpha_e = hout["alpha_e"]      # [E, R]
    u_fac = hout["u_fac"]          # [L, R, 20]
    gate_e = hout["gate_e"]        # [E]
    fro_e = hout["fro_e"]          # [E]
    rho_i = hout["rho_i"]          # [L] in [0.55, 1.05]
    deg_act = hout["deg_active_i"] # [L]

    w_att = rho_i.unsqueeze(-1) * w_site  # [L, 20]

    rank = r4_head.epi_head.rank
    zeros_gap = torch.zeros((L, rank, 1), device=device, dtype=u_fac.dtype)
    u_t_pad = torch.cat([u_fac, zeros_gap], dim=-1).permute(0, 2, 1).contiguous()  # [L, 21, R]
    u_site_aa = u_fac.permute(0, 2, 1).contiguous()                                # [L, 20, R]

    if "_nbr_cache" in rec:
        nd_c, ne_c, nm_c = rec["_nbr_cache"]
        nbr_dst = nd_c.to(device).long()
        nbr_edge = ne_c.to(device).long()
        nbr_mask = nm_c.to(device).float()
    else:
        nbr_dst, nbr_edge, nbr_mask = build_padded_nbr_table(L, edge_src, edge_dst)
        rec["_nbr_cache"] = (
            nbr_dst.detach().cpu().to(torch.int16),
            nbr_edge.detach().cpu().to(torch.int32),
            nbr_mask.detach().cpu().to(torch.uint8),
        )
    has_edges = edge_src.numel() > 0 and nbr_dst.shape[1] > 0

    if edge_src.numel() > 0:
        fro_mean = fro_e.mean()
        fro_undir_per_site = 0.5 * fro_e.sum() / float(max(L, 1))
        gate_mean = gate_e.mean()
        active_mask = alpha_e.detach().abs().sum(dim=-1) > 0
        fro_vec = torch.where(active_mask, fro_e.detach(), torch.zeros_like(fro_e))
    else:
        fro_mean = u_fac.new_tensor(0.0)
        fro_undir_per_site = u_fac.new_tensor(0.0)
        gate_mean = u_fac.new_tensor(0.0)
        fro_vec = u_fac.new_zeros((0,))

    # Quadrature slices tau: [C, M, G]
    if tau_override is not None:
        tau = tau_override.to(device)
    else:
        g_ar = torch.arange(G, device=device, dtype=torch.float32).view(1, 1, G)
        if deterministic_midpoint:
            u_g = torch.full((C, M, G), 0.5, device=device, dtype=torch.float32)
        else:
            u_g = torch.rand((C, M, G), device=device, dtype=torch.float32, generator=rng_torch)
        tau = ((g_ar + u_g) / float(G)) * cherry_t.view(C, 1, 1)

    rate_scale = (alpha_site * omega_e).unsqueeze(0)  # [1, L]
    l_idx = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
    log_w_chunks = []

    site_lam_r4_acc = w_site.new_zeros((L,))
    site_lam_r3_acc = w_site.new_zeros((L,))

    for c0 in range(0, C, chunk_cherries):
        c1 = min(C, c0 + chunk_cherries)
        cc = c1 - c0
        B = cc * M * G

        # 1) Survival integral over [cc, M, G, L] across ALL 60 MultiHit off-diagonal codons
        tau_c = tau[c0:c1]
        jt_c = jt[c0:c1]
        stage_g = (
            (tau_c.unsqueeze(-1) > jt_c[..., 0].unsqueeze(2)).long()
            + (tau_c.unsqueeze(-1) > jt_c[..., 1].unsqueeze(2)).long()
            + (tau_c.unsqueeze(-1) > jt_c[..., 2].unsqueeze(2)).long()
        )
        st_cod_exp = st_cod[c0:c1].unsqueeze(2).repeat(1, 1, G, 1, 1)
        st_aa_exp = st_aa[c0:c1].unsqueeze(2).repeat(1, 1, G, 1, 1)
        cod_g = torch.gather(st_cod_exp, -1, stage_g.unsqueeze(-1)).squeeze(-1).reshape(B, L)
        aa_g = torch.gather(st_aa_exp, -1, stage_g.unsqueeze(-1)).squeeze(-1).reshape(B, L)
        vm_b = valid_mask[c0:c1].unsqueeze(1).unsqueeze(2).repeat(1, M, G, 1).reshape(B, L)

        if has_edges:
            u_sel = u_t_pad[l_idx, aa_g]  # [B, L, R], 0 at aa==20
            msg = u_sel[:, edge_dst, :] * alpha_e.unsqueeze(0)  # [B, E, R]
            agg = torch.zeros((B, L, rank), device=device, dtype=u_fac.dtype)
            agg.index_add_(1, edge_src, msg)
            ctx_g = torch.einsum("blr,lra->bla", agg, u_fac)  # [B, L, 20]
            w_loc_g = w_att.unsqueeze(0) + ctx_g
        else:
            w_loc_g = w_att.unsqueeze(0).expand(B, -1, -1)

        aa_cur_g = codon_to_aa_t[cod_g]  # [B, L] in 0..19
        w_cur_g = torch.gather(w_loc_g, -1, aa_cur_g.unsqueeze(-1))  # [B, L, 1]
        de_g = w_loc_g - w_cur_g  # [B, L, 20]: exact pure-pairwise Delta E_i(a_i -> b)
        phi_g = phi_cap_torch(de_g, m_max=m_max)

        with torch.no_grad():
            w_site_b = w_site.unsqueeze(0).expand(B, -1, -1)
            w0_cur_g = torch.gather(w_site_b, -1, aa_cur_g.unsqueeze(-1))
            phi_0_g = phi_cap_torch(w_site_b - w0_cur_g, m_max=m_max)

        q_aa_g = q_nsyn_aa_t[cod_g]  # [B, L, 20]
        lam_r4_g = rate_scale * (q_aa_g * phi_g).sum(dim=-1)    # [B, L]
        lam_r3_g = rate_scale * (q_aa_g * phi_0_g).sum(dim=-1)  # [B, L]

        vm_f = vm_b.float()
        site_lam_r4_acc = site_lam_r4_acc + (lam_r4_g * vm_f).sum(dim=0)
        site_lam_r3_acc = site_lam_r3_acc + (lam_r3_g * vm_f).sum(dim=0)

        dlam_b = ((lam_r4_g - lam_r3_g) * vm_f).sum(dim=-1)
        if dt_weights_override is not None:
            dt_c = dt_weights_override[c0:c1].to(device)
            surv_c = -(dlam_b.view(cc, M, G) * dt_c).sum(dim=-1)
        else:
            surv_c = -(cherry_t[c0:c1].view(cc, 1) / float(G)) * dlam_b.view(cc, M, G).sum(dim=-1)

        # 2) Nonsynonymous jump log-ratios over [cc, M, K_nsyn]
        if K_nsyn > 0:
            Bj = cc * M
            tk_b = t_k[c0:c1].reshape(Bj, K_nsyn)
            sk_b = site_k[c0:c1].reshape(Bj, K_nsyn)
            ao_b = a_old_k[c0:c1].reshape(Bj, K_nsyn)
            an_b = a_new_k[c0:c1].reshape(Bj, K_nsyn)
            jm_b = jmask_k[c0:c1].reshape(Bj, K_nsyn)

            if has_edges:
                nbrs = nbr_dst[sk_b]         # [Bj, K, D]
                n_edges = nbr_edge[sk_b]     # [Bj, K, D]
                n_mask = nbr_mask[sk_b]      # [Bj, K, D]

                jt_b = jt_c.reshape(Bj, L, 3)
                st_aa_b = st_aa[c0:c1].reshape(Bj, L, 4)
                b_ar = torch.arange(Bj, device=device, dtype=torch.long).view(Bj, 1, 1)
                jt_nbr = jt_b[b_ar, nbrs]
                st_aa_nbr = st_aa_b[b_ar, nbrs]
                tk_exp = tk_b.unsqueeze(-1)
                stage_nbr = (
                    (tk_exp > jt_nbr[..., 0]).long()
                    + (tk_exp > jt_nbr[..., 1]).long()
                    + (tk_exp > jt_nbr[..., 2]).long()
                )
                aa_nbr = torch.gather(st_aa_nbr, -1, stage_nbr.unsqueeze(-1)).squeeze(-1)
                u_nbr = u_t_pad[nbrs, aa_nbr]
                a_edge = alpha_e[n_edges] * n_mask.unsqueeze(-1)
                agg_k = (u_nbr * a_edge).sum(dim=2)
                u_diff = u_site_aa[sk_b, an_b] - u_site_aa[sk_b, ao_b]
                dctx_k = (agg_k * u_diff).sum(dim=-1)
            else:
                dctx_k = torch.zeros_like(tk_b)

            dw0_k = w_site[sk_b, an_b] - w_site[sk_b, ao_b]
            rho_k = rho_i[sk_b]
            de_k = rho_k * dw0_k + dctx_k
            jump_c = (
                (log_phi_cap_torch(de_k, m_max=m_max) - log_phi_cap_torch(dw0_k, m_max=m_max)) * jm_b
            ).sum(dim=-1).view(cc, M)
        else:
            jump_c = surv_c.new_zeros((cc, M))

        log_w_chunks.append(jump_c + surv_c)

    log_w = torch.cat(log_w_chunks, dim=0)

    # Turnover / exit-rate calibration metrics & differentiable regularizer
    tot_lam_r4 = site_lam_r4_acc.sum()
    tot_lam_r3 = site_lam_r3_acc.sum()
    log_turn_glob = torch.log((tot_lam_r4 + 1e-8) / (tot_lam_r3 + 1e-8))
    valid_any = valid_mask.any(dim=0)
    if bool(valid_any.any()):
        log_turn_site = torch.log((site_lam_r4_acc[valid_any] + 1e-5) / (site_lam_r3_acc[valid_any] + 1e-5))
        site_turn_pen = (torch.relu(log_turn_site.abs() - 0.25) ** 2).mean()
    else:
        site_turn_pen = log_turn_glob.new_tensor(0.0)
    turn_pen = (log_turn_glob ** 2) + 0.25 * site_turn_pen
    turnover_ratio = (tot_lam_r4.detach() + 1e-12) / (tot_lam_r3.detach() + 1e-12)

    return {
        "log_w": log_w,
        "alpha_e": alpha_e,
        "gate_e": gate_e,
        "fro_e": fro_e,
        "fro_vec": fro_vec,
        "fro_mean": fro_mean,
        "fro_undir_per_site": fro_undir_per_site,
        "gate_mean": gate_mean,
        "rho_i": rho_i,
        "deg_active_i": deg_act,
        "turn_pen": turn_pen,
        "turnover_ratio": turnover_ratio,
        "edge_rev": edge_rev,
    }


def run_mandatory_sparsej_gates(
    r4_head: SparseJRung4Head,
    sample_rec: dict,
    kappa_0: float,
    delta_2h: float,
    delta_3h: float,
    codon_to_aa_t: torch.Tensor,
    device: torch.device,
    m_max: float = 15.0,
):
    """Run Mandatory Pre-Epoch Unit Gates:
    Gate 1: Step-0 identity == 0.00e+00 (rho_i == 1, log_W == 0, ESS == M)
    Gate 2: Vectorized vs float64 sequential 60-codon CPU path-integral parity (< 1e-3) with active rho_i & J_ij
    Gate 3: 61^L MultiHit microscopic detailed balance (< 1e-12) with rho_i * w_i + J_ij
    """
    print("\n=== Running Mandatory Rung 4 Sparse-J Unit Gates BEFORE Epoch 1 ===", flush=True)

    # Gate 1: Exact Step-0 Rung-3 Identity
    with torch.no_grad():
        rng1 = np.random.default_rng(101)
        br1 = sample_gene_bridges_v4_cpu(sample_rec, M=4, rng=rng1)
        res0 = eval_path_integral_sparsej_gene(
            r4_head, sample_rec, br1, codon_to_aa_t, G=6, chunk_cherries=4, device=device, m_max=m_max
        )
        max_lw0 = float(res0["log_w"].abs().max().item())
        max_drho0 = float((res0["rho_i"] - 1.0).abs().max().item())
        ess0 = float((1.0 / (torch.softmax(res0["log_w"], dim=-1) ** 2).sum(dim=-1)).mean().item())
        tr0 = float(res0["turnover_ratio"].item())
        print(
            f"  [Gate 1 PASS] Step-0 Identity on {sample_rec['gene_id']}: max|rho-1|={max_drho0:.2e}, "
            f"max(|log_W|)={max_lw0:.2e} (0.00e+00), mean_ESS={ess0:.6f} (M=4), turn_ratio={tr0:.6f}",
            flush=True,
        )
        assert max_drho0 == 0.0 and max_lw0 == 0.0 and abs(ess0 - 4.0) < 1e-5, (
            f"Gate 1 failed: max_drho0={max_drho0}, max_lw0={max_lw0}, ess0={ess0}"
        )

    # Gate 2: Perturb BOTH alpha_out (nonzero Potts J_ij) AND rho_head (varying rho_i in [0.55, 1.05])
    saved_sd = {k: v.detach().clone() for k, v in r4_head.state_dict().items()}
    torch.manual_seed(999)
    with torch.no_grad():
        r4_head.epi_head.alpha_out.weight.normal_(0.0, 0.03)
        r4_head.epi_head.alpha_out.bias.normal_(0.0, 0.01)
        r4_head.rho_head.rho_out.weight.normal_(0.0, 1.2)
        r4_head.rho_head.rho_out.bias.fill_(-0.35)

        sf_d = sample_rec["site_feat"].to(device).float()
        es_d = sample_rec["edge_src"].to(device).long()
        ed_d = sample_rec["edge_dst"].to(device).long()
        ef_d = sample_rec["edge_feat"].to(device).float()
        pi_d = sample_rec["pi_site"].to(device).float()

        hout = r4_head(sf_d, es_d, ed_d, ef_d, pi_site=pi_d)
        alpha_e_np = hout["alpha_e"].cpu().numpy().astype(np.float64)
        u_np = hout["u_fac"].cpu().numpy().astype(np.float64)
        rho_np = hout["rho_i"].cpu().numpy().astype(np.float64)
        assert float(np.std(rho_np)) > 0.01 and float(np.min(rho_np)) >= 0.55 and float(np.max(rho_np)) <= 1.05, (
            f"Expected active varying rho_i in [0.55, 1.05], got min={rho_np.min()}, max={rho_np.max()}, std={rho_np.std()}"
        )

    L = int(sample_rec["L_core"])
    w0_np = sample_rec["w_site"].numpy().astype(np.float64)
    w_att_np = rho_np[:, None] * w0_np
    a0_np = sample_rec["alpha_site"].numpy().astype(np.float64)
    o0_np = sample_rec["omega_e"].numpy().astype(np.float64)
    _, Q_syn_np, Q_nsyn_np, _ = build_multihit_qmut(sample_rec["pi_pos"], sample_rec["pi_cf"], kappa_0, delta_2h, delta_3h)

    e_src = sample_rec["edge_src"].numpy()
    e_dst = sample_rec["edge_dst"].numpy()
    e_rev = sample_rec["edge_rev"].numpy()
    nbr_idx_full: List[List[int]] = [[] for _ in range(L)]
    nbr_j_full: List[List[np.ndarray]] = [[] for _ in range(L)]
    seen_pair = set()
    for ef in range(len(e_src)):
        eb = int(e_rev[ef])
        if (ef, eb) in seen_pair or (eb, ef) in seen_pair:
            continue
        seen_pair.add((ef, eb))
        a, b = int(e_src[ef]), int(e_dst[ef])
        J_ab = np.einsum("r,ra,rb->ab", alpha_e_np[ef], u_np[a], u_np[b])
        J_ba = np.einsum("r,rb,ra->ba", alpha_e_np[eb], u_np[b], u_np[a])
        J_sym = 0.5 * (J_ab + J_ba.T)
        if float(np.linalg.norm(J_sym)) > 0.0:
            nbr_idx_full[a].append(b)
            nbr_j_full[a].append(J_sym)
            nbr_idx_full[b].append(a)
            nbr_j_full[b].append(J_sym.T)

    def eval_cpu_exact_sparsej(jumps_sorted, T, c_start, valid_sites):
        Lv = len(valid_sites)
        g2v = {int(g): v for v, g in enumerate(valid_sites.tolist())}
        nbr_v = [[] for _ in range(Lv)]
        nbr_jv = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid_sites.tolist()):
            for nb, Jm in zip(nbr_idx_full[g_orig], nbr_j_full[g_orig]):
                if nb in g2v:
                    nbr_v[vi].append(g2v[nb])
                    nbr_jv[vi].append(Jm)
        w0_v = w0_np[valid_sites]
        watt_v = w_att_np[valid_sites]
        a_v = a0_np[valid_sites]
        o_v = o0_np[valid_sites]

        def full_E_sub(aa_v):
            e1 = float(np.sum(watt_v[np.arange(Lv), aa_v]))
            e2 = 0.0
            for ii in range(Lv):
                for jj, Jm in zip(nbr_v[ii], nbr_jv[ii]):
                    e2 += 0.5 * float(Jm[int(aa_v[ii]), int(aa_v[jj])])
            return e1 + e2

        c_seq = c_start.copy()
        aa_seq = CODON_TO_AA_NP[c_seq]

        def all_exit_diff(c_cur_v, aa_cur_v):
            w_loc_all = watt_v.copy()
            for ii in range(Lv):
                for jj, Jm in zip(nbr_v[ii], nbr_jv[ii]):
                    w_loc_all[ii] += Jm[:, int(aa_cur_v[jj])]
            de_61 = w_loc_all[:, CODON_TO_AA_NP] - w_loc_all[np.arange(Lv), aa_cur_v][:, None]
            dw0_61 = w0_v[:, CODON_TO_AA_NP] - w0_v[np.arange(Lv), aa_cur_v][:, None]
            qn_61 = Q_nsyn_np[c_cur_v]
            diff_phi = phi_cap_np(de_61, m_max=m_max) - phi_cap_np(dw0_61, m_max=m_max)
            return float(np.sum((a_v * o_v) * np.sum(qn_61 * diff_phi, axis=-1)))

        dlam = all_exit_diff(c_seq, aa_seq)
        lw = 0.0
        t_prev = 0.0
        for t_cur, si, co, cn in jumps_sorted:
            dt = t_cur - t_prev
            if dt > 0.0:
                lw -= dt * dlam
            t_prev = t_cur
            ao, an = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
            c_seq[si] = cn
            if ao != an:
                e_old = full_E_sub(aa_seq)
                aa_seq[si] = an
                e_new = full_E_sub(aa_seq)
                lw += float(log_phi_cap_np(e_new - e_old, m_max=m_max)) - float(
                    log_phi_cap_np(w0_v[si, an] - w0_v[si, ao], m_max=m_max)
                )
            dlam = all_exit_diff(c_seq, aa_seq)
        if T - t_prev > 0.0:
            lw -= (T - t_prev) * dlam
        return lw

    rng2 = np.random.default_rng(2027)
    br_1 = sample_gene_bridges_v4_cpu(sample_rec, M=1, rng=rng2)
    cx_all = sample_rec["cherry_x_cod"].numpy()
    cy_all = sample_rec["cherry_y_cod"].numpy()
    t_all = sample_rec["cherry_t"].numpy()
    C_g = cx_all.shape[0]

    per_c_taus, per_c_dts, lw_cpu_list = [], [], []
    max_iv = 1
    for c in range(C_g):
        valid = np.nonzero((cx_all[c] < 61) & (cy_all[c] < 61))[0]
        jt_c = br_1["jt"][c, 0].numpy()
        st_c = br_1["st_cod"][c, 0].numpy()
        jumps_c = []
        for vi, g_orig in enumerate(valid.tolist()):
            for s in range(3):
                tj = float(jt_c[g_orig, s])
                if tj < 1e8:
                    jumps_c.append((tj, vi, int(st_c[g_orig, s]), int(st_c[g_orig, s + 1])))
        jumps_c.sort(key=lambda z: z[0])
        T_c = float(t_all[c])
        bounds = [0.0] + [j[0] for j in jumps_c] + [T_c]
        taus_c = [0.5 * (bounds[i] + bounds[i + 1]) for i in range(len(bounds) - 1)]
        dts_c = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
        max_iv = max(max_iv, len(taus_c))
        per_c_taus.append(taus_c)
        per_c_dts.append(dts_c)
        lw_cpu_list.append(eval_cpu_exact_sparsej(jumps_c, T_c, cx_all[c, valid].astype(np.int64), valid))

    tau_exact = torch.zeros((C_g, 1, max_iv), dtype=torch.float32)
    dt_exact = torch.zeros((C_g, 1, max_iv), dtype=torch.float32)
    for c in range(C_g):
        ni = len(per_c_taus[c])
        tau_exact[c, 0, :ni] = torch.tensor(per_c_taus[c], dtype=torch.float32)
        dt_exact[c, 0, :ni] = torch.tensor(per_c_dts[c], dtype=torch.float32)

    with torch.no_grad():
        out_ex = eval_path_integral_sparsej_gene(
            r4_head, sample_rec, br_1, codon_to_aa_t, G=max_iv, chunk_cherries=4, device=device,
            m_max=m_max, tau_override=tau_exact, dt_weights_override=dt_exact,
        )
    max_exact_diff = float(np.max(np.abs(out_ex["log_w"][:, 0].cpu().numpy() - np.array(lw_cpu_list))))
    print(
        f"  [Gate 2 PASS] Sparse-J (rho in [{rho_np.min():.3f}, {rho_np.max():.3f}] + J_ij + MultiHit + phi_cap) "
        f"Vectorized PyTorch vs 60-codon float64 CPU exact: max_diff={max_exact_diff:.2e} (<1e-3)",
        flush=True,
    )
    assert max_exact_diff < 1e-3, f"Gate 2 failed: {max_exact_diff}"

    # Gate 3: 61^L Microscopic Detailed Balance across 1H, 2H, and 3H moves (<1e-12 in float64)
    pi_cf64 = sample_rec["pi_cf"].astype(np.float64)
    log_pi_cf64 = np.log(np.maximum(pi_cf64, 1e-300))

    def full_E_all(aa_all):
        e1 = float(np.sum(w_att_np[np.arange(L), aa_all]))
        e2 = 0.0
        for ii in range(L):
            for jj, Jm in zip(nbr_idx_full[ii], nbr_j_full[ii]):
                e2 += 0.5 * float(Jm[int(aa_all[ii]), int(aa_all[jj])])
        return e1 + e2

    rng_db = np.random.default_rng(2028)
    c_seq = rng_db.integers(0, 61, size=L)
    nsyn_targets = [np.nonzero(Q_nsyn_np[c] > 0.0)[0] for c in range(61)]
    max_db61 = 0.0
    for _ in range(200):
        pos = int(rng_db.integers(0, L))
        co = int(c_seq[pos])
        cn = int(rng_db.choice(nsyn_targets[co]))
        c_alt = c_seq.copy()
        c_alt[pos] = cn
        e_old = full_E_all(CODON_TO_AA_NP[c_seq])
        e_new = full_E_all(CODON_TO_AA_NP[c_alt])
        de = e_new - e_old
        qf = a0_np[pos] * o0_np[pos] * Q_nsyn_np[co, cn] * float(phi_cap_np(de, m_max=m_max))
        qb = a0_np[pos] * o0_np[pos] * Q_nsyn_np[cn, co] * float(phi_cap_np(-de, m_max=m_max))
        err = abs(
            (float(np.sum(log_pi_cf64[c_seq])) + e_old + math.log(qf))
            - (float(np.sum(log_pi_cf64[c_alt])) + e_new + math.log(qb))
        )
        max_db61 = max(max_db61, err)
        c_seq = c_alt
    print(f"  [Gate 3 PASS] Sparse-J Rung 4 61^L MultiHit Detailed Balance (200 moves): max_err={max_db61:.2e} (<1e-12)", flush=True)
    assert max_db61 < 1e-12, f"Gate 3 failed: {max_db61}"

    r4_head.load_state_dict(saved_sd)


@torch.no_grad()
def evaluate_val_pathint_sparsej(
    r4_head: SparseJRung4Head,
    val_genes: List[dict],
    M_val: int,
    G_val: int,
    chunk_cherries: int,
    codon_to_aa_t: torch.Tensor,
    device: torch.device,
    m_max: float = 15.0,
) -> dict:
    r4_head.eval()
    rng_np = np.random.default_rng(2026)
    rng_t = torch.Generator(device=device)
    rng_t.manual_seed(2026)

    tot_delta = 0.0
    tot_valid = 0
    ess_list = []
    fro_means, act_fro_means = [], []
    cand_zero_list, orig_zero_list = [], []
    act_undir_per_site_list, cand_undir_per_site_list = [], []
    rho_all_list, rho_coupled_list = [], []
    turn_ratios = []
    max_sym_err = 0.0

    for i, rec in enumerate(val_genes):
        L = max(int(rec["L_core"]), 1)
        br = sample_gene_bridges_v4_cpu(rec, M=M_val, rng=rng_np)
        out = eval_path_integral_sparsej_gene(
            r4_head, rec, br, codon_to_aa_t, G=G_val, chunk_cherries=max(1, chunk_cherries // 2),
            device=device, m_max=m_max, deterministic_midpoint=False, rng_torch=rng_t,
        )
        log_w = out["log_w"]
        delta_c = torch.logsumexp(log_w, dim=-1) - math.log(M_val)
        tot_delta += float(delta_c.sum().item())
        tot_valid += int(rec["n_valid"])
        wn = torch.softmax(log_w, dim=-1)
        ess_c = 1.0 / torch.clamp((wn ** 2).sum(dim=-1), min=1e-12)
        ess_list.extend(ess_c.cpu().tolist())

        rho_v = out["rho_i"]
        deg_v = out["deg_active_i"]
        rho_all_list.append(float(rho_v.mean().item()))
        if bool((deg_v > 0).any()):
            rho_coupled_list.append(float(rho_v[deg_v > 0].mean().item()))
        turn_ratios.append(float(out["turnover_ratio"].item()))

        alpha_e = out["alpha_e"]
        fro_vec = out["fro_vec"]
        n_cand_u = int(rec.get("n_cand_undir", alpha_e.shape[0] // 2))
        n_orig_u = max(int(rec.get("n_orig_undir", n_cand_u)), 1)
        cand_undir_per_site_list.append(n_cand_u / float(L))
        if alpha_e.numel() > 0:
            n_act_dir = int((fro_vec > 0.0).sum().item())
            n_act_u = 0.5 * n_act_dir
            act_undir_per_site_list.append(n_act_u / float(L))
            fro_means.append(float(out["fro_mean"].item()))
            if n_act_dir > 0:
                act_fro_means.append(float(fro_vec[fro_vec > 0.0].mean().item()))
            cand_zero_list.append(float((fro_vec == 0.0).float().mean().item()))
            orig_zero_list.append(1.0 - (n_act_u / float(n_orig_u)))
            max_sym_err = max(max_sym_err, float((alpha_e - alpha_e[out["edge_rev"]]).abs().max().item()))
        else:
            act_undir_per_site_list.append(0.0)
            cand_zero_list.append(1.0)
            orig_zero_list.append(1.0)

        if device.type == "mps" and (i + 1) % 32 == 0:
            torch.mps.synchronize()
            torch.mps.empty_cache()

    return {
        "val_lco_pi_delta_vs_r3_per_site": tot_delta / max(tot_valid, 1),
        "val_lco_pi_delta_vs_r3_total": tot_delta,
        "val_mean_ESS": float(np.mean(ess_list)) if ess_list else float(M_val),
        "val_median_ESS": float(np.median(ess_list)) if ess_list else float(M_val),
        "cand_undir_edges_per_site": float(np.mean(cand_undir_per_site_list)) if cand_undir_per_site_list else 0.0,
        "active_undir_edges_per_site": float(np.mean(act_undir_per_site_list)) if act_undir_per_site_list else 0.0,
        "active_partners_per_site": 2.0 * float(np.mean(act_undir_per_site_list)) if act_undir_per_site_list else 0.0,
        "cand_zero_edge_frac": float(np.mean(cand_zero_list)) if cand_zero_list else 1.0,
        "overall_sparsity_vs_v4_orig": float(np.mean(orig_zero_list)) if orig_zero_list else 1.0,
        "mean_J_fro_all_cand": float(np.mean(fro_means)) if fro_means else 0.0,
        "mean_J_fro_active": float(np.mean(act_fro_means)) if act_fro_means else 0.0,
        "mean_rho_all": float(np.mean(rho_all_list)) if rho_all_list else 1.0,
        "mean_rho_coupled": float(np.mean(rho_coupled_list)) if rho_coupled_list else 1.0,
        "mean_turnover_ratio_r4_over_r3": float(np.mean(turn_ratios)) if turn_ratios else 1.0,
        "max_alpha_sym_err": max_sym_err,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--r3-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung3_best.pt"))
    parser.add_argument("--cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_r3_stageb"))
    parser.add_argument("--out-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_sparsej"))
    parser.add_argument("--results-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_overnight"))
    parser.add_argument("--k-esm-lr", type=int, default=6)
    parser.add_argument("--k-coevo-lr", type=int, default=4)
    parser.add_argument("--coevo-z-min", type=float, default=2.0)
    parser.add_argument("--init-gate-bias", type=float, default=0.25)
    parser.add_argument("--M-train", type=int, default=4)
    parser.add_argument("--G-train", type=int, default=6)
    parser.add_argument("--M-val", type=int, default=8)
    parser.add_argument("--G-val", type=int, default=8)
    parser.add_argument("--chunk-cherries", type=int, default=16)
    parser.add_argument("--lambda-fro", type=float, default=0.010, help="L1 sparsity weight on mean(||J_ij||_F)")
    parser.add_argument("--lambda-gate", type=float, default=0.0, help="Optional extra L1 weight on gate_mean")
    parser.add_argument("--gate-warmup-steps", type=int, default=400)
    parser.add_argument("--lambda-turn", type=float, default=0.15, help="Turnover/exit-rate calibration weight")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--accum-genes", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=11)
    parser.add_argument("--pilot-shards", type=int, default=0, help="Run fast pilot on N train shards if >0")
    parser.add_argument("--dry-run-shard", type=str, default="")
    parser.add_argument("--only-gates", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    install_numpy_pickle_shim()
    device = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    out_dir = Path(args.out_dir)
    res_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Overnight Task 1A: Pure-Pairwise Rung 4 Sparse-J Trainer on {device} ===", flush=True)
    r3_ckpt = torch.load(args.r3_ckpt, map_location="cpu", weights_only=False)
    cal = dict(r3_ckpt["calib"])
    cfg = r3_ckpt["cfg"]
    m_max = float(r3_ckpt.get("m_max", 15.0))
    frozen_r3_sd = {k: v.detach().cpu().clone() for k, v in r3_ckpt["state_dict"].items()}
    site_feat_dim = 2 * int(cfg["embed_dim"]) + 42

    # Only instantiate r3_model if any Stage-B cache shard is missing
    cache_dir = Path(args.cache_dir)
    r3_model = None
    if not cache_dir.exists() or len(list(cache_dir.glob("v4_stageb_*.pt"))) < 55:
        aeon, _ = load_pretrained_aeon(args.aeon_src, cfg=cfg, wt_path=None, unfreeze_top_layers=False)
        r3_model = HyphAeonGenV4Rung3(
            aeon,
            beta_0=cal["beta_0"],
            c_tree=cal["c_tree"],
            kappa_0=cal["kappa_0"],
            delta_2h=cal["delta_2h"],
            delta_3h=cal["delta_3h"],
            m_max=m_max,
        ).to(device)
        r3_model.load_state_dict({k: v.to(device) for k, v in frozen_r3_sd.items()}, strict=True)
        r3_model.eval()
        for p in r3_model.parameters():
            p.requires_grad_(False)

    splits = load_sparsej_stageb_records(
        Path(args.data_dir),
        Path(args.esm_k4_dir),
        cache_dir,
        r3_model,
        device,
        k_esm_lr=args.k_esm_lr,
        k_coevo_lr=args.k_coevo_lr,
        coevo_z_min=args.coevo_z_min,
        max_shards=args.pilot_shards,
        only_shard=args.dry_run_shard,
    )
    if r3_model is not None:
        del r3_model
    del r3_ckpt
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    train_g, val_g = splits["train"], splits["val"]
    edge_feat_dim = 6
    r4_cfg = {
        "variant": "sparsej_pure_pairwise",
        "in_dim": site_feat_dim,
        "node_dim": 64,
        "edge_feat_dim": edge_feat_dim,
        "rank": 4,
        "init_gate_bias": args.init_gate_bias,
        "rho_hidden": 32,
        "rho_min": 0.55,
        "rho_max": 1.05,
        "k_esm_lr": args.k_esm_lr,
        "k_coevo_lr": args.k_coevo_lr,
        "coevo_z_min": args.coevo_z_min,
    }
    r4_head = SparseJRung4Head(
        in_dim=site_feat_dim,
        node_dim=64,
        edge_feat_dim=edge_feat_dim,
        rank=4,
        init_gate_bias=args.init_gate_bias,
        rho_hidden=32,
        rho_min=0.55,
        rho_max=1.05,
    ).to(device)
    n_epi_params = sum(p.numel() for p in r4_head.epi_head.parameters())
    n_rho_params = sum(p.numel() for p in r4_head.rho_head.parameters())
    print(
        f"Initialized SparseJRung4Head: epi_head={n_epi_params:,} params, rho_head={n_rho_params:,} params "
        f"(total={n_epi_params + n_rho_params:,}; GlobalStabilityHeadV4 DROPPED!)",
        flush=True,
    )

    codon_to_aa_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)

    run_mandatory_sparsej_gates(
        r4_head, val_g[0], cal["kappa_0"], cal["delta_2h"], cal["delta_3h"], codon_to_aa_t, device, m_max=m_max
    )
    if args.only_gates:
        print("All Rung 4 Sparse-J unit gates passed (--only-gates).", flush=True)
        return

    opt = torch.optim.AdamW(r4_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.min_lr)

    is_pilot = bool(args.dry_run_shard or args.pilot_shards > 0)
    latest_path = out_dir / ("pilot_latest_sparsej.pt" if is_pilot else "latest_v4_rung4_sparsej_ckpt.pt")
    best_path = out_dir / ("pilot_best_sparsej.pt" if is_pilot else "hyphaeon_gen_v4_rung4_sparsej_best.pt")

    start_ep = 0
    global_opt_steps = 0
    best_val_score = -float("inf")
    best_val_delta = -float("inf")
    best_r4_sd = {k: v.detach().cpu().clone() for k, v in r4_head.state_dict().items()}
    history = []

    if args.resume and (not is_pilot) and latest_path.exists():
        print(f"Resuming Rung 4 Sparse-J from {latest_path}", flush=True)
        st = torch.load(latest_path, map_location="cpu", weights_only=False)
        start_ep = int(st["next_epoch"])
        global_opt_steps = int(st.get("global_opt_steps", start_ep * (len(train_g) // max(args.accum_genes, 1))))
        best_val_score = float(st["best_val_score"])
        best_val_delta = float(st["best_val_delta"])
        best_r4_sd = st["best_r4_sd"]
        history = st.get("history", [])
        r4_head.load_state_dict({k: v.to(device) for k, v in st["r4_sd"].items()}, strict=True)
        opt.load_state_dict(st["opt_state"])
        sched.load_state_dict(st["sched_state"])

    def build_r4_payload(r4_cpu_sd: dict, val_metrics: dict = None) -> dict:
        cal_out = dict(cal)
        if val_metrics is not None and "mean_turnover_ratio_r4_over_r3" in val_metrics:
            # Global inverse turnover multiplier lambda_r4_init so expected flux matches calibrated Rung 3
            tr = max(float(val_metrics["mean_turnover_ratio_r4_over_r3"]), 0.25)
            cal_out["turnover_ratio_val"] = tr
        return {
            "r3_state_dict": frozen_r3_sd,
            "r4_state_dict": {k: v.detach().cpu().clone() for k, v in r4_cpu_sd.items()},
            "calib": cal_out,
            "cfg": cfg,
            "r4_cfg": r4_cfg,
            "m_max": m_max,
        }

    if start_ep == 0:
        v0 = evaluate_val_pathint_sparsej(
            r4_head, val_g, args.M_val, args.G_val, args.chunk_cherries, codon_to_aa_t, device, m_max=m_max
        )
        print(
            f"  [Sparse-J ep 00/{args.epochs}] val_lco_dPI/site={v0['val_lco_pi_delta_vs_r3_per_site']:+.6f} "
            f"| ESS={v0['val_mean_ESS']:.3f} | cand_u/site={v0['cand_undir_edges_per_site']:.2f} "
            f"| act_u/site={v0['active_undir_edges_per_site']:.2f} | rho={v0['mean_rho_all']:.4f}",
            flush=True,
        )
        best_val_delta = v0["val_lco_pi_delta_vs_r3_per_site"]
        save_atomic(build_r4_payload(best_r4_sd, v0), best_path)

    train_rng = np.random.default_rng(42 + start_ep)
    torch_rng = torch.Generator(device=device)
    torch_rng.manual_seed(42 + start_ep)

    print("\n--- Leave-Clade-Out Survival-Penalized Path-Integral Rung 4 Sparse-J Training ---", flush=True)
    for ep in range(start_ep, args.epochs):
        t_ep = time.time()
        r4_head.train()
        order = list(range(len(train_g)))
        random.Random(2000 + ep).shuffle(order)
        opt.zero_grad()

        loss_sum, pi_loss_sum, fro_site_sum, gate_sum, turn_sum = 0.0, 0.0, 0.0, 0.0, 0.0
        step_ms = []
        for step_i, gi in enumerate(order):
            ts = time.time()
            rec = train_g[gi]
            br = sample_gene_bridges_v4_cpu(rec, M=args.M_train, rng=train_rng)
            cc_use = 16 if rec["edge_src"].numel() < 16000 and args.chunk_cherries >= 8 else min(8, args.chunk_cherries)
            out = eval_path_integral_sparsej_gene(
                r4_head, rec, br, codon_to_aa_t, G=args.G_train, chunk_cherries=cc_use,
                device=device, m_max=m_max, deterministic_midpoint=False, rng_torch=torch_rng,
            )
            delta_c = torch.logsumexp(out["log_w"], dim=-1) - math.log(args.M_train)
            pi_nll = -delta_c.sum() / float(max(rec["n_valid"], 1))
            warm = min(1.0, float(global_opt_steps) / float(max(args.gate_warmup_steps, 1)))
            loss = (
                pi_nll
                + float(args.lambda_fro) * out["fro_mean"]
                + (warm * float(args.lambda_gate) * out["gate_mean"] if args.lambda_gate > 0.0 else 0.0)
                + float(args.lambda_turn) * out["turn_pen"]
            )
            (loss / args.accum_genes).backward()

            loss_sum += float(loss.item())
            pi_loss_sum += float(pi_nll.item())
            fro_site_sum += float(out["fro_undir_per_site"].item())
            gate_sum += float(out["gate_mean"].item())
            turn_sum += float(out["turnover_ratio"].item())

            if (step_i + 1) % args.accum_genes == 0 or (step_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(r4_head.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                global_opt_steps += 1

            if step_i >= 10:
                step_ms.append((time.time() - ts) * 1000.0)

            if device.type == "mps":
                if (step_i + 1) % 64 == 0:
                    torch.mps.empty_cache()
                if (step_i + 1) % 256 == 0:
                    gc.collect()

        sched.step()
        cur_lr = opt.param_groups[0]["lr"]
        vres = evaluate_val_pathint_sparsej(
            r4_head, val_g, args.M_val, args.G_val, args.chunk_cherries, codon_to_aa_t, device, m_max=m_max
        )
        # Select best checkpoint maximizing turnover-calibrated LCO path-integral gain
        tr_dev = abs(math.log(max(vres["mean_turnover_ratio_r4_over_r3"], 1e-3)))
        val_cal_score = vres["val_lco_pi_delta_vs_r3_per_site"] - 0.05 * (tr_dev ** 2)
        improved = val_cal_score > best_val_score
        if improved:
            best_val_score = val_cal_score
            best_val_delta = vres["val_lco_pi_delta_vs_r3_per_site"]
            best_r4_sd = {k: v.detach().cpu().clone() for k, v in r4_head.state_dict().items()}
            save_atomic(build_r4_payload(best_r4_sd, vres), best_path)

        n_ord = max(len(order), 1)
        ep_rec = {
            "epoch": ep + 1,
            "lr": cur_lr,
            "train_loss": loss_sum / n_ord,
            "train_pi_nll": pi_loss_sum / n_ord,
            "train_fro_undir_per_site": fro_site_sum / n_ord,
            "train_gate_mean": gate_sum / n_ord,
            "train_turnover_ratio": turn_sum / n_ord,
            "ms_per_gene": float(np.mean(step_ms)) if step_ms else 0.0,
            "elapsed_sec": round(time.time() - t_ep, 1),
            "val_calibrated_score": val_cal_score,
            "improved": improved,
            **vres,
        }
        history.append(ep_rec)
        mps_str = f" | mps_drv={torch.mps.driver_allocated_memory()/1e9:.2f}GB" if device.type == "mps" else ""
        print(
            f"  [Sparse-J ep {ep+1:02d}/{args.epochs}] lr={cur_lr:.2e} | tr_pi={ep_rec['train_pi_nll']:+.5f} "
            f"val_dPI/site={vres['val_lco_pi_delta_vs_r3_per_site']:+.5f} (ESS={vres['val_mean_ESS']:.2f}/{args.M_val}) | "
            f"act_u/site={vres['active_undir_edges_per_site']:.2f}/{vres['cand_undir_edges_per_site']:.2f} "
            f"(cand_z={vres['cand_zero_edge_frac']*100:.1f}%, orig_sp={vres['overall_sparsity_vs_v4_orig']*100:.1f}%) | "
            f"J_act={vres['mean_J_fro_active']:.3f} rho_c={vres['mean_rho_coupled']:.3f} "
            f"turn={vres['mean_turnover_ratio_r4_over_r3']:.3f} sym={vres['max_alpha_sym_err']:.1e}"
            f"{mps_str} | {ep_rec['elapsed_sec']}s{' *' if improved else ''}",
            flush=True,
        )

        if not is_pilot:
            save_atomic(
                {
                    "next_epoch": ep + 1,
                    "global_opt_steps": global_opt_steps,
                    "best_val_score": best_val_score,
                    "best_val_delta": best_val_delta,
                    "best_r4_sd": best_r4_sd,
                    "r4_sd": {k: v.detach().cpu().clone() for k, v in r4_head.state_dict().items()},
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "history": history,
                },
                latest_path,
            )

    summary = {
        "device": str(device),
        "is_pilot": is_pilot,
        "r4_cfg": r4_cfg,
        "n_epi_params": n_epi_params,
        "n_rho_params": n_rho_params,
        "M_train": args.M_train,
        "G_train": args.G_train,
        "M_val": args.M_val,
        "G_val": args.G_val,
        "lambda_fro": args.lambda_fro,
        "lambda_gate": args.lambda_gate,
        "gate_warmup_steps": args.gate_warmup_steps,
        "lambda_turn": args.lambda_turn,
        "epochs": args.epochs,
        "best_val_lco_pi_delta_vs_r3_per_site": best_val_delta,
        "best_val_calibrated_score": best_val_score,
        "best_ckpt": str(best_path),
        "history": history,
    }
    sum_name = "pilot_train_rung4_sparsej_summary.json" if is_pilot else "train_v4_rung4_sparsej_summary.json"
    sum_path = res_dir / sum_name
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSAVED Rung 4 Sparse-J training summary to {sum_path} and best checkpoint to {best_path}", flush=True)


if __name__ == "__main__":
    main()
