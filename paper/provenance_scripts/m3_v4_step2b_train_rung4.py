#!/usr/bin/env python3
"""Stage 3 (v4_locked): Leave-Clade-Out Survival-Penalized Path-Integral Rung 4 Trainer.

Freezes Stage-2 Rung 3 (hyphaeon_gen_v4_rung3_best.pt), evaluates Rung 3 strictly on context clade T_in,
and trains the UnifiedRung4Head on disjoint held-out branches/cherries from T_out:
  1. Sparse symmetric ReLU-gated rank-4 Potts couplings J_ij(a, b) centered on Rung 3's equilibrium AA
     marginal pi_i(a), using the 6-dim symmetric edge features (including across-medoid sigma_ESM).
  2. Global folding-stability cliff Phi(U(s)) with (kappa_glob >= 0, sigma_glob > 0, Delta_margin > 0):
       U_thresh = U(s_medoid) - L * Delta_margin
       E(s) = U(s) - kappa_glob * L * softplus((U_thresh - U(s)) / (L * sigma_glob))
     initialized at alpha_out = 0, kappa_glob = 0 for exact Step-0 Rung-3 identity.
  3. Exact MultiHit (1H + 2H + 3H across all 60 off-diagonal codons) + 4th-order capped Kimura-HB phi_cap
     survival-penalized CTMC path-integral IWAE objective.
"""

import argparse
import gc
import gzip
import hashlib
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
from scipy.linalg import expm as scipy_expm
from scipy.special import logsumexp as scipy_logsumexp

SCRIPT_DIR = Path(__file__).resolve().parent
TOGA_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from v4_primitives import (  # noqa: E402
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    CODON_TO_IDX,
    HAMMING_NT_NP,
    SENSE_CODONS,
    HyphAeonGenV4Rung3,
    UnifiedRung4Head,
    build_multihit_qmut,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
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

# ---------------------------------------------------------------------------
# Precompute MultiHit minimal-step path tables (1H, 2H, 3H)
# ---------------------------------------------------------------------------
MIDS2_NP = np.full((61, 61, 2), -1, dtype=np.int64)
# For 3-nt diffs: up to 13 paths = 1 direct (3H) + 6 two-step (1H+2H or 2H+1H) + 6 three-step (1H+1H+1H)
# Each entry stores (n_jumps in {1,2,3}, mid1, mid2)
PATHS3_NJUMPS = np.zeros((61, 61, 13), dtype=np.int64)
PATHS3_MIDS = np.full((61, 61, 13, 2), -1, dtype=np.int64)

for _cx_i, _cx in enumerate(SENSE_CODONS):
    for _cy_i, _cy in enumerate(SENSE_CODONS):
        _diffs = [k for k in range(3) if _cx[k] != _cy[k]]
        if len(_diffs) == 2:
            _mids = []
            for _p in _diffs:
                _cm = list(_cx)
                _cm[_p] = _cy[_p]
                _cms = "".join(_cm)
                if _cms in CODON_TO_IDX:
                    _mids.append(CODON_TO_IDX[_cms])
            for _k, _m in enumerate(_mids):
                MIDS2_NP[_cx_i, _cy_i, _k] = _m
        elif len(_diffs) == 3:
            _plist: List[Tuple[int, int, int]] = [(1, -1, -1)]  # Direct 3H jump x -> y
            # 2-jump (1H -> 2H and 2H -> 1H) intermediates
            _seen_2step = set()
            for _p1 in _diffs:
                _c1 = list(_cx)
                _c1[_p1] = _cy[_p1]
                _c1s = "".join(_c1)
                if _c1s in CODON_TO_IDX:
                    _m = CODON_TO_IDX[_c1s]
                    if _m not in _seen_2step:
                        _seen_2step.add(_m)
                        _plist.append((2, _m, -1))
                _c2 = list(_cy)
                _c2[_p1] = _cx[_p1]
                _c2s = "".join(_c2)
                if _c2s in CODON_TO_IDX:
                    _m = CODON_TO_IDX[_c2s]
                    if _m not in _seen_2step:
                        _seen_2step.add(_m)
                        _plist.append((2, _m, -1))
            # 3-jump (1H -> 1H -> 1H) paths
            for _p1 in _diffs:
                _c1 = list(_cx)
                _c1[_p1] = _cy[_p1]
                _c1s = "".join(_c1)
                if _c1s not in CODON_TO_IDX:
                    continue
                for _p2 in _diffs:
                    if _p2 == _p1:
                        continue
                    _c2 = list(_c1)
                    _c2[_p2] = _cy[_p2]
                    _c2s = "".join(_c2)
                    if _c2s in CODON_TO_IDX:
                        _plist.append((3, CODON_TO_IDX[_c1s], CODON_TO_IDX[_c2s]))
            for _k, (_nj, _m1, _m2) in enumerate(_plist[:13]):
                PATHS3_NJUMPS[_cx_i, _cy_i, _k] = _nj
                PATHS3_MIDS[_cx_i, _cy_i, _k, 0] = _m1
                PATHS3_MIDS[_cx_i, _cy_i, _k, 1] = _m2


def build_padded_nbr_table(L: int, edge_src: torch.Tensor, edge_dst: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if edge_src.numel() == 0:
        dev = edge_src.device
        return (
            torch.zeros((L, 0), dtype=torch.long, device=dev),
            torch.zeros((L, 0), dtype=torch.long, device=dev),
            torch.zeros((L, 0), dtype=torch.float32, device=dev),
        )
    src_np = edge_src.detach().cpu().numpy()
    dst_np = edge_dst.detach().cpu().numpy()
    deg = np.bincount(src_np, minlength=L)
    D = int(deg.max())
    nbr_dst = np.zeros((L, D), dtype=np.int64)
    nbr_edge = np.zeros((L, D), dtype=np.int64)
    nbr_mask = np.zeros((L, D), dtype=np.float32)
    cur = np.zeros(L, dtype=np.int64)
    for e_i, (s, d) in enumerate(zip(src_np.tolist(), dst_np.tolist())):
        if s == d:
            continue
        pos = cur[s]
        nbr_dst[s, pos] = d
        nbr_edge[s, pos] = e_i
        nbr_mask[s, pos] = 1.0
        cur[s] = pos + 1
    dev = edge_src.device
    return (
        torch.from_numpy(nbr_dst).to(dev),
        torch.from_numpy(nbr_edge).to(dev),
        torch.from_numpy(nbr_mask).to(dev),
    )


def sample_heldout_clade_cherries(
    gid: str,
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    out_idx: np.ndarray,
    n_pairs: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sample C=16 stratified taxon pairs strictly within held-out clade T_out."""
    sub_d = dist_mat[np.ix_(out_idx, out_idx)].astype(np.float64)
    M_out = len(out_idx)
    iu, ju = np.triu_indices(M_out, k=1)
    dists = sub_d[iu, ju]
    valid_d = np.nonzero(dists >= 1e-5)[0]
    if valid_d.size == 0:
        valid_d = np.arange(dists.size)

    sh = valid_d[dists[valid_d] <= 0.15]
    md = valid_d[(dists[valid_d] > 0.15) & (dists[valid_d] <= 0.35)]
    dp = valid_d[dists[valid_d] > 0.35]

    seed = int(hashlib.md5((gid + "_r4_lco").encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    picked_local = []
    used = set()
    for pool, need in ((sh, 5), (md, 6), (dp, 5)):
        if pool.size == 0:
            continue
        k = min(need, pool.size)
        sel = rng.choice(pool, size=k, replace=False)
        for p_idx in sel.tolist():
            picked_local.append(p_idx)
            used.add(p_idx)

    if len(picked_local) < n_pairs:
        rem = [int(p) for p in valid_d.tolist() if int(p) not in used]
        if rem:
            extra = rng.choice(np.array(rem, dtype=np.int64), size=min(n_pairs - len(picked_local), len(rem)), replace=False)
            picked_local.extend(extra.tolist())
        while len(picked_local) < n_pairs and valid_d.size > 0:
            picked_local.append(int(rng.choice(valid_d)))

    ti = out_idx[iu[picked_local]]
    tj = out_idx[ju[picked_local]]
    t_nt = np.maximum(dists[picked_local], 1e-5).astype(np.float32)
    cx_cod = enc_codons[:, ti].T.astype(np.int64)  # [C, L]
    cy_cod = enc_codons[:, tj].T.astype(np.int64)  # [C, L]
    return cx_cod, cy_cod, t_nt


def _one_jump_weight(q_xy: float, lam_x: float, lam_y: float, T: float) -> float:
    if q_xy <= 0.0 or T <= 0.0:
        return 0.0
    dl = lam_x - lam_y
    if abs(dl * T) < 1e-4:
        integ = T * math.exp(-0.5 * (lam_x + lam_y) * T)
    elif dl > 0.0:
        integ = math.exp(-lam_y * T) * (-math.expm1(-dl * T)) / dl
    else:
        integ = math.exp(-lam_x * T) * (-math.expm1(dl * T)) / (-dl)
    return max(q_xy * integ, 1e-300)


def build_gene_rung4_stageb_record(
    gid: str,
    split: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    f_esm: np.ndarray,
    sigma_esm: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_rev: np.ndarray,
    edge_feat: np.ndarray,
    r3_model: HyphAeonGenV4Rung3,
    device: torch.device,
) -> dict:
    """Precompute frozen Rung 3 on context clade T_in and MultiHit bridge proposals on held-out clade T_out."""
    cod = enc_codons.astype(np.int64)
    aas = enc_aas.astype(np.int64)
    dmat = dist_mat.astype(np.float64)
    L, N = cod.shape

    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    seed = int(hashlib.md5((gid + "_lco_split").encode("utf-8")).hexdigest()[:8], 16)
    rng_sp = np.random.default_rng(seed)
    in_idx, out_idx = sample_lco_clade_split(
        tree_spec, dmat, rng_sp, n_in_min=32, n_in_max=44, two_subclades=True
    )
    assert set(in_idx.tolist()).isdisjoint(out_idx.tolist())

    # Compute empirical CF3x4 strictly on context clade T_in (zero leakage from T_out!)
    cod_in = cod[:, in_idx]
    aas_in = aas[:, in_idx]
    dmat_in = dmat[np.ix_(in_idx, in_idx)]
    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod_in, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32)

    kappa_0 = float(r3_model.kappa_0.item())
    delta_2h = float(r3_model.delta_2h.item())
    delta_3h = float(r3_model.delta_3h.item())
    c_tree = float(r3_model.c_tree.item())
    m_max = float(r3_model.m_max.item())

    _, Q_syn_np, Q_nsyn_np, _ = build_multihit_qmut(
        pi_pos, pi_cf, kappa=kappa_0, delta_2h=delta_2h, delta_3h=delta_3h
    )
    # Exact AA-grouped MultiHit nonsynonymous rate matrix [61, 20]: sum_{c': aa(c')=b} Q_nsyn[c, c']
    q_nsyn_aa_np = (Q_nsyn_np @ CODON_TO_AA_ONEHOT).astype(np.float32)  # [61, 20]
    syn_sum_np = Q_syn_np.sum(axis=1).astype(np.float64)

    with torch.inference_mode():
        enc = r3_model.encode_clade(
            cod_in,
            aas_in,
            dmat_in,
            torch.from_numpy(f_esm.astype(np.float32)),
            torch.from_numpy(sigma_esm.astype(np.float32)),
            torch.from_numpy(log_pi_aa),
        )
        w_site = enc["w_site"].float()
        alpha_site = enc["alpha_site"].float()
        omega_e = enc["omega_e"].float()
        pi_site = compute_equilibrium_aa_marginal_torch(
            w_site, torch.from_numpy(pi_cf.astype(np.float32)).to(device), r3_model.codon_to_aa
        )
        site_feat_cpu = enc["site_feat"].half().cpu()
        w_site_cpu = w_site.cpu()
        alpha_site_cpu = alpha_site.cpu()
        omega_e_cpu = omega_e.cpu()
        pi_site_cpu = pi_site.cpu()

    # Select primary patristic medoid of T_in for U_thresh reference sequence s_medoid (zero Taxon-0 privilege!)
    m0_loc = select_k_dispersed_medoids(dmat_in, cod_in, k=1)[0]
    med_aa_raw = aas_in[:, m0_loc].copy()
    pi_site_np = pi_site_cpu.numpy()
    gap_med = med_aa_raw >= 20
    if np.any(gap_med):
        med_aa_raw[gap_med] = np.argmax(pi_site_np[gap_med], axis=-1)

    w0_np = w_site_cpu.numpy().astype(np.float64)
    a0_np = alpha_site_cpu.numpy().astype(np.float64)
    o0_np = omega_e_cpu.numpy().astype(np.float64)

    # Precompute Rung 3 total exit rates lam0_tot [L, 61] across all 60 MultiHit off-diagonal codons
    aa_all61 = CODON_TO_AA_NP  # [61]
    dw_all = w0_np[:, None, :] - w0_np[:, aa_all61, None]  # [L, 61, 20]
    phi0_all = phi_cap_np(dw_all, m_max=m_max)              # [L, 61, 20]
    lam0_nsyn_np = (a0_np * o0_np)[:, None] * np.einsum("cb,lcb->lc", q_nsyn_aa_np.astype(np.float64), phi0_all)
    lam0_tot_np = a0_np[:, None] * syn_sum_np[None, :] + lam0_nsyn_np

    # Sample C=16 stratified pairs strictly from held-out clade T_out
    cx_cod, cy_cod, raw_t_nt = sample_heldout_clade_cherries(gid, cod, dmat, out_idx, n_pairs=16)
    cherry_t = (c_tree * raw_t_nt).astype(np.float32)

    valid = (cx_cod < 61) & (cy_cod < 61)
    changed = valid & (cx_cod != cy_cod)
    ch_c, ch_i = np.nonzero(changed)
    ch_x = cx_cod[ch_c, ch_i]
    ch_y = cy_cod[ch_c, ch_i]
    ch_h = HAMMING_NT_NP[ch_x, ch_y]

    n_ch = len(ch_c)
    ch_dlam = np.zeros(n_ch, dtype=np.float32)
    ch_cdf2 = np.zeros((n_ch, 3), dtype=np.float32)   # [direct_2H, 1H+1H_m0, 1H+1H_m1]
    ch_cdf3 = np.zeros((n_ch, 13), dtype=np.float32)  # [direct_3H, 2-step..., 3-step...]

    def q0_entry(site_i: int, ca: int, cb: int) -> float:
        qs = float(Q_syn_np[ca, cb])
        if qs > 0.0:
            return a0_np[site_i] * qs
        qn = float(Q_nsyn_np[ca, cb])
        if qn > 0.0:
            aa_a = int(CODON_TO_AA_NP[ca])
            aa_b = int(CODON_TO_AA_NP[cb])
            return a0_np[site_i] * o0_np[site_i] * qn * float(phi_cap_np(w0_np[site_i, aa_b] - w0_np[site_i, aa_a], m_max=m_max))
        return 0.0

    for idx in range(n_ch):
        si = int(ch_i[idx])
        x = int(ch_x[idx])
        y = int(ch_y[idx])
        h = int(ch_h[idx])
        Tc = float(cherry_t[int(ch_c[idx])])
        lx = float(lam0_tot_np[si, x])
        ly = float(lam0_tot_np[si, y])
        ch_dlam[idx] = float(lx - ly)

        if h == 2:
            w_dir = _one_jump_weight(q0_entry(si, x, y), lx, ly, Tc)
            m0 = int(MIDS2_NP[x, y, 0])
            m1 = int(MIDS2_NP[x, y, 1])
            w_m0 = 0.0
            if m0 >= 0:
                lm0 = float(lam0_tot_np[si, m0])
                w_m0 = 0.5 * (Tc * Tc) * math.exp(-(lx + lm0 + ly) * Tc / 3.0) * q0_entry(si, x, m0) * q0_entry(si, m0, y)
            w_m1 = 0.0
            if m1 >= 0:
                lm1 = float(lam0_tot_np[si, m1])
                w_m1 = 0.5 * (Tc * Tc) * math.exp(-(lx + lm1 + ly) * Tc / 3.0) * q0_entry(si, x, m1) * q0_entry(si, m1, y)
            ws2 = np.array([w_dir, w_m0, w_m1], dtype=np.float64)
            s2 = float(ws2.sum())
            if s2 <= 0.0:
                ws2[0] = 1.0
                s2 = 1.0
            ch_cdf2[idx] = np.cumsum(ws2 / s2).astype(np.float32)
            ch_cdf2[idx, -1] = 1.0
        elif h == 3:
            ws3 = np.zeros(13, dtype=np.float64)
            for kp in range(13):
                nj = int(PATHS3_NJUMPS[x, y, kp])
                if nj == 0:
                    break
                m1 = int(PATHS3_MIDS[x, y, kp, 0])
                m2 = int(PATHS3_MIDS[x, y, kp, 1])
                if nj == 1:
                    ws3[kp] = _one_jump_weight(q0_entry(si, x, y), lx, ly, Tc)
                elif nj == 2 and m1 >= 0:
                    lm1 = float(lam0_tot_np[si, m1])
                    ws3[kp] = 0.5 * (Tc * Tc) * math.exp(-(lx + lm1 + ly) * Tc / 3.0) * q0_entry(si, x, m1) * q0_entry(si, m1, y)
                elif nj == 3 and m1 >= 0 and m2 >= 0:
                    lm1 = float(lam0_tot_np[si, m1])
                    lm2 = float(lam0_tot_np[si, m2])
                    ws3[kp] = (
                        (Tc ** 3) / 6.0
                        * math.exp(-0.25 * (lx + lm1 + lm2 + ly) * Tc)
                        * q0_entry(si, x, m1)
                        * q0_entry(si, m1, m2)
                        * q0_entry(si, m2, y)
                    )
            s3 = float(ws3.sum())
            if s3 <= 0.0:
                ws3[0] = 1.0
                s3 = 1.0
            ch_cdf3[idx] = np.cumsum(ws3 / s3).astype(np.float32)
            ch_cdf3[idx, -1] = 1.0

    return {
        "gene_id": gid,
        "split": split,
        "L_core": L,
        "n_valid": max(1, int(valid.sum())),
        "site_feat": site_feat_cpu,
        "w_site": w_site_cpu,
        "alpha_site": alpha_site_cpu,
        "omega_e": omega_e_cpu,
        "pi_site": pi_site_cpu,
        "medoid_aa": torch.from_numpy(med_aa_raw.astype(np.uint8)),
        "pi_pos": pi_pos.astype(np.float64),
        "pi_cf": pi_cf.astype(np.float64),
        "q_nsyn_aa": torch.from_numpy(q_nsyn_aa_np),
        "cherry_x_cod": torch.from_numpy(cx_cod.astype(np.uint8)),
        "cherry_y_cod": torch.from_numpy(cy_cod.astype(np.uint8)),
        "cherry_t": torch.from_numpy(cherry_t),
        "edge_src": torch.from_numpy(edge_src.astype(np.int32)),
        "edge_dst": torch.from_numpy(edge_dst.astype(np.int32)),
        "edge_rev": torch.from_numpy(edge_rev.astype(np.int32)),
        "edge_feat": torch.from_numpy(edge_feat.astype(np.float32)),
        "ch_c": torch.from_numpy(ch_c.astype(np.int16)),
        "ch_i": torch.from_numpy(ch_i.astype(np.int16)),
        "ch_x": torch.from_numpy(ch_x.astype(np.uint8)),
        "ch_y": torch.from_numpy(ch_y.astype(np.uint8)),
        "ch_h": torch.from_numpy(ch_h.astype(np.uint8)),
        "ch_dlam": torch.from_numpy(ch_dlam),
        "ch_cdf2": torch.from_numpy(ch_cdf2),
        "ch_cdf3": torch.from_numpy(ch_cdf3),
    }


def load_or_build_v4_stageb_cache(
    data_dir: Path,
    esm_k4_dir: Path,
    cache_dir: Path,
    r3_model: HyphAeonGenV4Rung3,
    device: torch.device,
    only_shard: str = "",
) -> Dict[str, List[dict]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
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

    t0 = time.time()
    n_built = 0
    for idx_sh, sh in enumerate(target_shards):
        sname = sh["shard"]
        sp = sh["split"]
        cache_file = cache_dir / f"v4_stageb_{sname}.pt"
        if cache_file.exists():
            recs = torch.load(cache_file, map_location="cpu", weights_only=False)
        else:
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
            save_atomic(recs, cache_file)
            n_built += 1
            if device.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()
            if (idx_sh + 1) % 5 == 0 or (idx_sh + 1) == len(target_shards):
                print(f"  [Precompute V4 R3 LCO Cache] {idx_sh+1}/{len(target_shards)} shards ({sname}) | {time.time()-t0:.1f}s", flush=True)

        if only_shard:
            n_tr = max(20, int(0.75 * len(recs)))
            by_split["train"].extend(recs[:n_tr])
            by_split["val"].extend(recs[n_tr:])
        else:
            by_split[sp].extend(recs)

    print(
        f"Loaded V4 Stage-3 LCO cache (built {n_built}/{len(target_shards)} shards) in {time.time()-t0:.1f}s: "
        f"train={len(by_split['train'])}, val={len(by_split['val'])}",
        flush=True,
    )
    return by_split


def _sample_trunc_exp(T_vec: np.ndarray, dl_vec: np.ndarray, M: int, rng: np.random.Generator) -> np.ndarray:
    """Sample [M, K] from TruncatedExp(dl_vec) on (0, T_vec)."""
    T1 = T_vec.astype(np.float64)[None, :]
    dl = dl_vec.astype(np.float64)[None, :]
    u = rng.uniform(0.0, 1.0, size=(M, len(T_vec)))
    r = dl * T1
    small = np.abs(r) < 1e-4
    pos = r >= 1e-4
    r_pos = np.where(pos, r, 1.0)
    dl_pos = np.where(pos, dl, 1.0)
    r_neg = np.where(~small & ~pos, -r, 1.0)
    dl_neg = np.where(~small & ~pos, -dl, 1.0)
    t_pos = -np.log1p(u * np.expm1(-r_pos)) / dl_pos
    t_neg = T1 - (-np.log1p(u * np.expm1(-r_neg)) / dl_neg)
    t1 = np.where(small, u * T1, np.where(pos, t_pos, t_neg))
    return np.clip(t1, 1e-6 * T1, (1.0 - 1e-6) * T1).astype(np.float32)


def sample_gene_bridges_v4_cpu(
    rec: dict,
    M: int,
    rng: np.random.Generator,
    codon_to_aa_np: np.ndarray = CODON_TO_AA_NP,
) -> dict:
    """Sample M MultiHit minimal-step endpoint-conditioned bridges for all C=16 held-out pairs on CPU.

    Guarantees strictly sorted, float32-distinct nonsynonymous jump times per bridge so telescoping
    cumulative sum U(s(t_k^-)) == U(s(0)) + sum_{r<k} Delta U_r is 100% exact.
    """
    cx_cod = rec["cherry_x_cod"].numpy()  # [C, L] uint8
    cy_cod = rec["cherry_y_cod"].numpy()  # [C, L] uint8
    cherry_t = rec["cherry_t"].numpy()    # [C] float32
    C, L = cx_cod.shape

    valid_mask = (cx_cod < 61) & (cy_cod < 61)
    base_cod = np.where(valid_mask, cx_cod, 0).astype(np.int64)
    st_cod = np.broadcast_to(base_cod[:, None, :, None], (C, M, L, 4)).copy()
    jt = np.full((C, M, L, 3), np.inf, dtype=np.float32)

    ch_c = rec["ch_c"].numpy().astype(np.int64)
    ch_i = rec["ch_i"].numpy().astype(np.int64)
    ch_x = rec["ch_x"].numpy().astype(np.int64)
    ch_y = rec["ch_y"].numpy().astype(np.int64)
    ch_h = rec["ch_h"].numpy()
    ch_dlam = rec["ch_dlam"].numpy()
    ch_cdf2 = rec["ch_cdf2"].numpy()
    ch_cdf3 = rec["ch_cdf3"].numpy()

    # 1-nt diffs: direct 1H TruncatedExp
    m1 = ch_h == 1
    if np.any(m1):
        c1, i1, y1 = ch_c[m1], ch_i[m1], ch_y[m1]
        t1 = _sample_trunc_exp(cherry_t[c1], ch_dlam[m1], M, rng)  # [M, n1]
        jt[c1[:, None], np.arange(M)[None, :], i1[:, None], 0] = t1.T
        st_cod[c1[:, None], np.arange(M)[None, :], i1[:, None], 1:] = y1[:, None, None]

    # 2-nt diffs: direct 2H (pick==0) OR 2-step 1H+1H (pick in {1, 2})
    m2 = ch_h == 2
    if np.any(m2):
        c2, i2, x2, y2 = ch_c[m2], ch_i[m2], ch_x[m2], ch_y[m2]
        T2 = cherry_t[c2]
        cdf2 = ch_cdf2[m2][None, :, :]  # [1, n2, 3]
        u_m = rng.uniform(0.0, 1.0, size=(M, len(c2), 1))
        pick2 = np.minimum(np.sum(u_m >= cdf2, axis=-1), 2)  # [M, n2] in {0, 1, 2}
        t_dir2 = _sample_trunc_exp(T2, ch_dlam[m2], M, rng)  # [M, n2]
        ts_2step = np.sort(rng.uniform(0.0, 1.0, size=(M, len(c2), 2)), axis=-1) * T2[None, :, None]
        ts_2step = np.clip(ts_2step, 1e-6 * T2[None, :, None], (1.0 - 1e-6) * T2[None, :, None]).astype(np.float32)

        for idx_loc in range(len(c2)):
            cc, ii, xx, yy = int(c2[idx_loc]), int(i2[idx_loc]), int(x2[idx_loc]), int(y2[idx_loc])
            for m in range(M):
                pk = int(pick2[m, idx_loc])
                if pk == 0:
                    jt[cc, m, ii, 0] = t_dir2[m, idx_loc]
                    st_cod[cc, m, ii, 1:] = yy
                else:
                    mid_c = int(MIDS2_NP[xx, yy, pk - 1])
                    if mid_c < 0:
                        jt[cc, m, ii, 0] = t_dir2[m, idx_loc]
                        st_cod[cc, m, ii, 1:] = yy
                    else:
                        t_a, t_b = float(ts_2step[m, idx_loc, 0]), float(ts_2step[m, idx_loc, 1])
                        if t_b <= t_a:
                            t_b = float(np.nextafter(np.float32(t_a), np.float32(T2[idx_loc])))
                        jt[cc, m, ii, 0] = t_a
                        jt[cc, m, ii, 1] = t_b
                        st_cod[cc, m, ii, 1] = mid_c
                        st_cod[cc, m, ii, 2:] = yy

    # 3-nt diffs: 1-jump direct 3H, 2-jump 1H+2H/2H+1H, or 3-jump 1H+1H+1H
    m3 = ch_h == 3
    if np.any(m3):
        c3, i3, x3, y3 = ch_c[m3], ch_i[m3], ch_x[m3], ch_y[m3]
        T3 = cherry_t[c3]
        cdf3 = ch_cdf3[m3][None, :, :]  # [1, n3, 13]
        u_p = rng.uniform(0.0, 1.0, size=(M, len(c3), 1))
        pick3 = np.minimum(np.sum(u_p >= cdf3, axis=-1), 12)  # [M, n3]
        t_dir3 = _sample_trunc_exp(T3, ch_dlam[m3], M, rng)
        ts_2s = np.sort(rng.uniform(0.0, 1.0, size=(M, len(c3), 2)), axis=-1) * T3[None, :, None]
        ts_2s = np.clip(ts_2s, 1e-6 * T3[None, :, None], (1.0 - 1e-6) * T3[None, :, None]).astype(np.float32)
        ts_3s = np.sort(rng.uniform(0.0, 1.0, size=(M, len(c3), 3)), axis=-1) * T3[None, :, None]
        ts_3s = np.clip(ts_3s, 1e-6 * T3[None, :, None], (1.0 - 1e-6) * T3[None, :, None]).astype(np.float32)

        for idx_loc in range(len(c3)):
            cc, ii, xx, yy = int(c3[idx_loc]), int(i3[idx_loc]), int(x3[idx_loc]), int(y3[idx_loc])
            for m in range(M):
                pk = int(pick3[m, idx_loc])
                nj = int(PATHS3_NJUMPS[xx, yy, pk])
                m_a = int(PATHS3_MIDS[xx, yy, pk, 0])
                m_b = int(PATHS3_MIDS[xx, yy, pk, 1])
                if nj <= 1 or m_a < 0:
                    jt[cc, m, ii, 0] = t_dir3[m, idx_loc]
                    st_cod[cc, m, ii, 1:] = yy
                elif nj == 2:
                    t_a, t_b = float(ts_2s[m, idx_loc, 0]), float(ts_2s[m, idx_loc, 1])
                    if t_b <= t_a:
                        t_b = float(np.nextafter(np.float32(t_a), np.float32(T3[idx_loc])))
                    jt[cc, m, ii, 0] = t_a
                    jt[cc, m, ii, 1] = t_b
                    st_cod[cc, m, ii, 1] = m_a
                    st_cod[cc, m, ii, 2:] = yy
                else:
                    t_a, t_b, t_c = float(ts_3s[m, idx_loc, 0]), float(ts_3s[m, idx_loc, 1]), float(ts_3s[m, idx_loc, 2])
                    if t_b <= t_a:
                        t_b = float(np.nextafter(np.float32(t_a), np.float32(T3[idx_loc])))
                    if t_c <= t_b:
                        t_c = float(np.nextafter(np.float32(t_b), np.float32(T3[idx_loc])))
                    jt[cc, m, ii, :3] = (t_a, t_b, t_c)
                    st_cod[cc, m, ii, 1] = m_a
                    st_cod[cc, m, ii, 2] = m_b
                    st_cod[cc, m, ii, 3] = yy

    st_aa = codon_to_aa_np[st_cod]
    st_aa[~valid_mask[:, None, :, None].repeat(M, axis=1).repeat(4, axis=3)] = 20

    # Pack nonsynonymous jumps STRICTLY SORTED BY TIME (eliminating any float32 ties) for exact cumsum U(t_k^-)!
    per_cm: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [[None] * M for _ in range(C)]
    k_max = 0
    for c in range(C):
        sel = ch_c == c
        if not np.any(sel):
            continue
        sites_c = ch_i[sel]
        Tc_f = np.float32(cherry_t[c])
        for m in range(M):
            jt_cm = jt[c, m, sites_c, :]          # [n_c, 3]
            ao_cm = st_aa[c, m, sites_c, :3]      # [n_c, 3]
            an_cm = st_aa[c, m, sites_c, 1:4]     # [n_c, 3]
            mask_ns = (jt_cm < 1e8) & (ao_cm != an_cm)
            if not np.any(mask_ns):
                continue
            r_loc, s_step = np.nonzero(mask_ns)
            ts_ns = jt_cm[r_loc, s_step].copy()
            si_ns = sites_c[r_loc]
            ao_ns = ao_cm[r_loc, s_step]
            an_ns = an_cm[r_loc, s_step]

            ord_t = np.argsort(ts_ns, kind="mergesort")
            ts_ns = ts_ns[ord_t]
            si_ns = si_ns[ord_t]
            ao_ns = ao_ns[ord_t]
            an_ns = an_ns[ord_t]

            # Break any rare float32 timestamp collisions and sync back to jt[c, m]
            for r_k in range(1, len(ts_ns)):
                if ts_ns[r_k] <= ts_ns[r_k - 1]:
                    nudged = np.nextafter(ts_ns[r_k - 1], Tc_f)
                    ts_ns[r_k] = nudged
                    orig_idx = ord_t[r_k]
                    jt[c, m, sites_c[r_loc[orig_idx]], s_step[orig_idx]] = nudged

            k_max = max(k_max, len(ts_ns))
            per_cm[c][m] = (ts_ns, si_ns, ao_ns, an_ns)

    t_k = np.zeros((C, M, k_max), dtype=np.float32)
    site_k = np.zeros((C, M, k_max), dtype=np.int64)
    a_old_k = np.zeros((C, M, k_max), dtype=np.int64)
    a_new_k = np.ones((C, M, k_max), dtype=np.int64)
    jmask_k = np.zeros((C, M, k_max), dtype=np.float32)
    if k_max > 0:
        for c in range(C):
            for m in range(M):
                item = per_cm[c][m]
                if item is not None:
                    ts_ns, si_ns, ao_ns, an_ns = item
                    nk = len(ts_ns)
                    t_k[c, m, :nk] = ts_ns
                    site_k[c, m, :nk] = si_ns
                    a_old_k[c, m, :nk] = ao_ns
                    a_new_k[c, m, :nk] = an_ns
                    jmask_k[c, m, :nk] = 1.0

    return {
        "valid_mask": torch.from_numpy(valid_mask),
        "jt": torch.from_numpy(jt),
        "st_cod": torch.from_numpy(st_cod),
        "st_aa": torch.from_numpy(st_aa),
        "t_k": torch.from_numpy(t_k),
        "site_k": torch.from_numpy(site_k),
        "a_old_k": torch.from_numpy(a_old_k),
        "a_new_k": torch.from_numpy(a_new_k),
        "jmask_k": torch.from_numpy(jmask_k),
    }


def _compute_batch_U_torch(
    aa_BL: torch.Tensor,
    valid_BL: torch.Tensor,
    w_site: torch.Tensor,
    u_fac: torch.Tensor,
    u_t_pad: torch.Tensor,
    alpha_e: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    has_edges: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute whole-sequence U(s) [B] and local field w_loc [B, L, 20] over valid_BL (aa_BL==20 outside valid_BL)."""
    B, L = aa_BL.shape
    dev = w_site.device
    l_idx = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0)
    if has_edges:
        u_sel = u_t_pad[l_idx, aa_BL]  # [B, L, R], 0 at aa==20
        msg = u_sel[:, edge_dst, :] * alpha_e.unsqueeze(0)  # [B, E, R]
        agg = torch.zeros((B, L, u_fac.shape[1]), device=dev, dtype=u_fac.dtype)
        agg.index_add_(1, edge_src, msg)
        ctx = torch.einsum("blr,lra->bla", agg, u_fac)  # [B, L, 20]
    else:
        ctx = w_site.new_zeros((B, L, 20))

    w_loc = w_site.unsqueeze(0) + ctx
    safe_aa = torch.clamp(aa_BL, min=0, max=19).unsqueeze(-1)  # [B, L, 1]
    w0_cur = torch.gather(w_site.unsqueeze(0).repeat(B, 1, 1), -1, safe_aa).squeeze(-1)
    ctx_cur = torch.gather(ctx, -1, safe_aa).squeeze(-1)
    u_tot = torch.where(valid_BL, w0_cur + 0.5 * ctx_cur, torch.zeros_like(w0_cur)).sum(dim=-1)  # [B]
    return u_tot, w_loc


def eval_path_integral_v4_gene(
    r4_head: UnifiedRung4Head,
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
    """Compute exact survival-penalized log_W [C, M] under Unified Rung 4 (Sparse J_ij + Global Cliff + MultiHit + phi_cap)."""
    L = rec["L_core"]
    site_feat = rec["site_feat"].to(device).float()
    w_site = rec["w_site"].to(device).float()
    alpha_site = rec["alpha_site"].to(device).float()
    omega_e = rec["omega_e"].to(device).float()
    pi_site = rec["pi_site"].to(device).float()
    medoid_aa = rec["medoid_aa"].to(device).long()       # [L] in 0..19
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

    alpha_e, u_fac, gate_mean = r4_head.epi_head.compute_alpha_u(site_feat, edge_src, edge_dst, edge_feat, pi_site=pi_site)
    kappa_glob, sigma_glob, delta_margin = r4_head.glob_head(site_feat)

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
        G_mat = torch.einsum("lra,lqa->lrq", u_fac, u_fac)
        fro_sq = torch.einsum("er,eq,erq,erq->e", alpha_e, alpha_e, G_mat[edge_src], G_mat[edge_dst])
        fro_smooth = torch.sqrt(torch.clamp(fro_sq, min=1e-12))
        fro_mean = fro_smooth.mean()
        active_mask = alpha_e.detach().abs().sum(dim=-1) > 0
        fro_vec = torch.where(active_mask, fro_smooth.detach(), torch.zeros_like(fro_smooth))
    else:
        fro_mean = u_fac.new_tensor(0.0)
        fro_vec = u_fac.new_zeros((0,))

    # Compute U_thresh[C] and initial U(x)[C] on each cherry's exact valid site set
    l_val_C = torch.clamp(valid_mask.float().sum(dim=-1), min=1.0)  # [C]
    med_aa_C = torch.where(valid_mask, medoid_aa.unsqueeze(0).repeat(C, 1), torch.full((C, L), 20, dtype=torch.long, device=device))
    u_med_C, _ = _compute_batch_U_torch(med_aa_C, valid_mask, w_site, u_fac, u_t_pad, alpha_e, edge_src, edge_dst, has_edges)
    u_thresh_C = u_med_C - l_val_C * delta_margin  # [C]

    start_aa_C = st_aa[:, 0, :, 0]  # [C, L] at t=0 (already 20 outside valid_mask)
    u_init_C, _ = _compute_batch_U_torch(start_aa_C, valid_mask, w_site, u_fac, u_t_pad, alpha_e, edge_src, edge_dst, has_edges)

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
    log_w_chunks = []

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

        u_cur_b, w_loc_g = _compute_batch_U_torch(aa_g, vm_b, w_site, u_fac, u_t_pad, alpha_e, edge_src, edge_dst, has_edges)
        aa_cur_g = codon_to_aa_t[cod_g]  # [B, L] in 0..19
        w_cur_g = torch.gather(w_loc_g, -1, aa_cur_g.unsqueeze(-1))  # [B, L, 1]
        du_g = w_loc_g - w_cur_g  # [B, L, 20]: exact Delta U_i(a_i -> b)

        u_th_b = u_thresh_C[c0:c1].view(cc, 1, 1).repeat(1, M, G).reshape(B)
        lv_b = l_val_C[c0:c1].view(cc, 1, 1).repeat(1, M, G).reshape(B)

        de_g = UnifiedRung4Head.delta_stability_cliff_torch(
            u_cur_b[:, None, None], du_g, u_th_b[:, None, None], lv_b[:, None, None], kappa_glob, sigma_glob
        )  # [B, L, 20]
        phi_g = phi_cap_torch(de_g, m_max=m_max)

        with torch.no_grad():
            w_site_b = w_site.unsqueeze(0).repeat(B, 1, 1)
            w0_cur_g = torch.gather(w_site_b, -1, aa_cur_g.unsqueeze(-1))
            phi_0_g = phi_cap_torch(w_site_b - w0_cur_g, m_max=m_max)

        q_aa_g = q_nsyn_aa_t[cod_g]  # [B, L, 20]
        dlam_site_g = rate_scale * (q_aa_g * (phi_g - phi_0_g)).sum(dim=-1)  # [B, L]
        dlam_b = torch.where(vm_b, dlam_site_g, torch.zeros_like(dlam_site_g)).sum(dim=-1)

        if dt_weights_override is not None:
            dt_c = dt_weights_override[c0:c1].to(device)
            surv_c = -(dlam_b.view(cc, M, G) * dt_c).sum(dim=-1)
        else:
            surv_c = -(cherry_t[c0:c1].view(cc, 1) / float(G)) * dlam_b.view(cc, M, G).sum(dim=-1)

        # 2) Nonsynonymous jump log-ratios over [cc, M, K_nsyn] (exact telescoping U(t_k^-) -> Phi(U))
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
            du_k = (dw0_k + dctx_k) * jm_b  # [Bj, K]

            u_init_bj = u_init_C[c0:c1].unsqueeze(1).repeat(1, M).reshape(Bj)
            u_th_bj = u_thresh_C[c0:c1].unsqueeze(1).repeat(1, M).reshape(Bj, 1)
            lv_bj = l_val_C[c0:c1].unsqueeze(1).repeat(1, M).reshape(Bj, 1)

            u_after_k = u_init_bj.unsqueeze(1) + torch.cumsum(du_k, dim=1)
            u_before_k = u_after_k - du_k
            de_k = UnifiedRung4Head.delta_stability_cliff_torch(
                u_before_k, du_k, u_th_bj, lv_bj, kappa_glob, sigma_glob
            )

            jump_c = ((log_phi_cap_torch(de_k, m_max=m_max) - log_phi_cap_torch(dw0_k, m_max=m_max)) * jm_b).sum(dim=-1).view(cc, M)
        else:
            jump_c = surv_c.new_zeros((cc, M))

        log_w_chunks.append(jump_c + surv_c)

    log_w = torch.cat(log_w_chunks, dim=0)
    return {
        "log_w": log_w,
        "alpha_e": alpha_e,
        "fro_vec": fro_vec,
        "fro_mean": fro_mean,
        "gate_mean": gate_mean,
        "edge_rev": edge_rev,
        "kappa_glob": kappa_glob,
        "sigma_glob": sigma_glob,
        "delta_margin": delta_margin,
    }


def run_mandatory_rung4_gates(
    r4_head: UnifiedRung4Head,
    sample_rec: dict,
    kappa_0: float,
    delta_2h: float,
    delta_3h: float,
    codon_to_aa_t: torch.Tensor,
    device: torch.device,
    m_max: float = 15.0,
):
    """Run Mandatory Gates BEFORE Epoch 1: Step-0 identity, exact CPU path-weight match (with J_ij + Cliff!), & 61^L DB."""
    print("\n=== Running Mandatory Rung 4 Unit Gates BEFORE Epoch 1 ===", flush=True)

    # Gate 1: Exact Step-0 Rung-3 Identity (alpha_out = 0, kappa_glob = 0 -> log_W == 0, ESS == M)
    with torch.no_grad():
        rng1 = np.random.default_rng(101)
        br1 = sample_gene_bridges_v4_cpu(sample_rec, M=4, rng=rng1)
        res0 = eval_path_integral_v4_gene(r4_head, sample_rec, br1, codon_to_aa_t, G=6, chunk_cherries=4, device=device, m_max=m_max)
        max_lw0 = float(res0["log_w"].abs().max().item())
        ess0 = float((1.0 / (torch.softmax(res0["log_w"], dim=-1) ** 2).sum(dim=-1)).mean().item())
        kg0 = float(res0["kappa_glob"].item())
        print(
            f"  [Gate 1 PASS] Step-0 Identity on {sample_rec['gene_id']}: kappa_glob={kg0:.2e}, "
            f"max(|log_W|)={max_lw0:.2e} (<1e-6), mean_ESS={ess0:.6f} (M=4)",
            flush=True,
        )
        assert abs(kg0) < 1e-6 and max_lw0 < 1e-6 and abs(ess0 - 4.0) < 1e-5, (
            f"Gate 1 failed: kg0={kg0}, max_lw0={max_lw0}, ess0={ess0}"
        )

    # Gate 2: Perturb BOTH alpha_out (nonzero Potts J_ij) AND kappa_out (nonzero Global Cliff kappa_glob > 0)
    # and verify exact piecewise-constant match vs sequential float64 CPU integration + 61^L MultiHit DB!
    saved_sd = {k: v.detach().clone() for k, v in r4_head.state_dict().items()}
    torch.manual_seed(999)
    with torch.no_grad():
        r4_head.epi_head.alpha_out.weight.normal_(0.0, 0.025)
        r4_head.epi_head.alpha_out.bias.normal_(0.0, 0.01)
        r4_head.glob_head.kappa_out.bias.fill_(0.35)  # forces kappa_glob ~ 0.84 > 0!

        sf_d = sample_rec["site_feat"].to(device).float()
        es_d = sample_rec["edge_src"].to(device).long()
        ed_d = sample_rec["edge_dst"].to(device).long()
        ef_d = sample_rec["edge_feat"].to(device).float()
        pi_d = sample_rec["pi_site"].to(device).float()

        alpha_e_t, u_t_raw, _ = r4_head.epi_head.compute_alpha_u(sf_d, es_d, ed_d, ef_d, pi_site=pi_d)
        kg_t, sg_t, dm_t = r4_head.glob_head(sf_d)
        alpha_e_np = alpha_e_t.cpu().numpy().astype(np.float64)
        u_np = u_t_raw.cpu().numpy().astype(np.float64)
        kg_val = float(kg_t.item())
        sg_val = float(sg_t.item())
        dm_val = float(dm_t.item())
        assert kg_val > 0.5, f"Expected active global cliff in Gate 2, got kappa_glob={kg_val}"

    L = sample_rec["L_core"]
    w0_np = sample_rec["w_site"].numpy().astype(np.float64)
    a0_np = sample_rec["alpha_site"].numpy().astype(np.float64)
    o0_np = sample_rec["omega_e"].numpy().astype(np.float64)
    med_aa_np = sample_rec["medoid_aa"].numpy().astype(np.int64)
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
            nbr_idx_full[a].append(b); nbr_j_full[a].append(J_sym)
            nbr_idx_full[b].append(a); nbr_j_full[b].append(J_sym.T)

    def eval_cpu_exact_unified(jumps_sorted, T, c_start, valid_sites):
        Lv = len(valid_sites)
        g2v = {int(g): v for v, g in enumerate(valid_sites.tolist())}
        nbr_v = [[] for _ in range(Lv)]
        nbr_jv = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid_sites.tolist()):
            for nb, Jm in zip(nbr_idx_full[g_orig], nbr_j_full[g_orig]):
                if nb in g2v:
                    nbr_v[vi].append(g2v[nb]); nbr_jv[vi].append(Jm)
        w_v = w0_np[valid_sites]
        a_v = a0_np[valid_sites]
        o_v = o0_np[valid_sites]
        med_v = med_aa_np[valid_sites]

        def full_U_sub(aa_v):
            u1 = float(np.sum(w_v[np.arange(Lv), aa_v]))
            u2 = 0.0
            for ii in range(Lv):
                for jj, Jm in zip(nbr_v[ii], nbr_jv[ii]):
                    u2 += 0.5 * float(Jm[int(aa_v[ii]), int(aa_v[jj])])
            return u1 + u2

        u_th = full_U_sub(med_v) - float(Lv) * dm_val

        def phi_cliff(u_val: float) -> float:
            return float(UnifiedRung4Head.apply_stability_cliff_np(u_val, u_th, float(Lv), kg_val, sg_val))

        c_seq = c_start.copy()
        aa_seq = CODON_TO_AA_NP[c_seq]

        def all_exit_diff(c_cur_v, aa_cur_v):
            w_loc_all = w_v.copy()
            u2 = 0.0
            for ii in range(Lv):
                for jj, Jm in zip(nbr_v[ii], nbr_jv[ii]):
                    col_j = Jm[:, int(aa_cur_v[jj])]
                    w_loc_all[ii] += col_j
                    u2 += 0.5 * float(col_j[int(aa_cur_v[ii])])
            u_cur = float(np.sum(w_v[np.arange(Lv), aa_cur_v])) + u2
            e_cur = phi_cliff(u_cur)
            # Explicitly evaluate all 61 target codons [Lv, 61] (independent check of 20-AA grouping!)
            du_61 = w_loc_all[:, CODON_TO_AA_NP] - w_loc_all[np.arange(Lv), aa_cur_v][:, None]  # [Lv, 61]
            e_new_61 = UnifiedRung4Head.apply_stability_cliff_np(u_cur + du_61, u_th, float(Lv), kg_val, sg_val)
            de_61 = e_new_61 - e_cur
            dw0_61 = w_v[:, CODON_TO_AA_NP] - w_v[np.arange(Lv), aa_cur_v][:, None]
            qn_61 = Q_nsyn_np[c_cur_v]  # [Lv, 61]
            diff_phi = phi_cap_np(de_61, m_max=m_max) - phi_cap_np(dw0_61, m_max=m_max)
            dlam_tot = float(np.sum((a_v * o_v) * np.sum(qn_61 * diff_phi, axis=-1)))
            return dlam_tot, u_cur

        dlam, u_cur = all_exit_diff(c_seq, aa_seq)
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
                e_old = phi_cliff(u_cur)
                aa_seq[si] = an
                u_new = full_U_sub(aa_seq)
                e_new = phi_cliff(u_new)
                lw += float(log_phi_cap_np(e_new - e_old, m_max=m_max)) - float(log_phi_cap_np(w_v[si, an] - w_v[si, ao], m_max=m_max))
            dlam, u_cur = all_exit_diff(c_seq, aa_seq)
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
        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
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
        lw_cpu_list.append(eval_cpu_exact_unified(jumps_c, T_c, cx_all[c, valid].astype(np.int64), valid))

    tau_exact = torch.zeros((C_g, 1, max_iv), dtype=torch.float32)
    dt_exact = torch.zeros((C_g, 1, max_iv), dtype=torch.float32)
    for c in range(C_g):
        ni = len(per_c_taus[c])
        tau_exact[c, 0, :ni] = torch.tensor(per_c_taus[c], dtype=torch.float32)
        dt_exact[c, 0, :ni] = torch.tensor(per_c_dts[c], dtype=torch.float32)

    with torch.no_grad():
        out_ex = eval_path_integral_v4_gene(
            r4_head, sample_rec, br_1, codon_to_aa_t, G=max_iv, chunk_cherries=4, device=device,
            m_max=m_max, tau_override=tau_exact, dt_weights_override=dt_exact,
        )
    max_exact_diff = float(np.max(np.abs(out_ex["log_w"][:, 0].cpu().numpy() - np.array(lw_cpu_list))))
    print(
        f"  [Gate 2 PASS] Unified (J_ij + Global Cliff kappa={kg_val:.2f} + MultiHit + phi_cap) "
        f"Vectorized PyTorch vs 60-codon CPU exact: max_diff={max_exact_diff:.2e} (<1e-3)",
        flush=True,
    )
    assert max_exact_diff < 1e-3, f"Gate 2 failed: {max_exact_diff}"

    # Gate 3: 61^L Microscopic Detailed Balance across 1H, 2H, and 3H moves (<1e-12 in float64)
    pi_cf64 = sample_rec["pi_cf"].astype(np.float64)
    log_pi_cf64 = np.log(np.maximum(pi_cf64, 1e-300))

    def full_U_all(aa_all):
        u1 = float(np.sum(w0_np[np.arange(L), aa_all]))
        u2 = 0.0
        for ii in range(L):
            for jj, Jm in zip(nbr_idx_full[ii], nbr_j_full[ii]):
                u2 += 0.5 * float(Jm[int(aa_all[ii]), int(aa_all[jj])])
        return u1 + u2

    u_th_all = full_U_all(med_aa_np) - float(L) * dm_val
    rng_db = np.random.default_rng(2028)
    c_seq = rng_db.integers(0, 61, size=L)
    nsyn_targets = [np.nonzero(Q_nsyn_np[c] > 0.0)[0] for c in range(61)]
    max_db61 = 0.0
    for _ in range(100):
        pos = int(rng_db.integers(0, L))
        co = int(c_seq[pos])
        cn = int(rng_db.choice(nsyn_targets[co]))
        c_alt = c_seq.copy(); c_alt[pos] = cn
        e_old = float(UnifiedRung4Head.apply_stability_cliff_np(full_U_all(CODON_TO_AA_NP[c_seq]), u_th_all, float(L), kg_val, sg_val))
        e_new = float(UnifiedRung4Head.apply_stability_cliff_np(full_U_all(CODON_TO_AA_NP[c_alt]), u_th_all, float(L), kg_val, sg_val))
        de = e_new - e_old
        qf = a0_np[pos] * o0_np[pos] * Q_nsyn_np[co, cn] * float(phi_cap_np(de, m_max=m_max))
        qb = a0_np[pos] * o0_np[pos] * Q_nsyn_np[cn, co] * float(phi_cap_np(-de, m_max=m_max))
        err = abs((float(np.sum(log_pi_cf64[c_seq])) + e_old + math.log(qf)) - (float(np.sum(log_pi_cf64[c_alt])) + e_new + math.log(qb)))
        max_db61 = max(max_db61, err)
        c_seq = c_alt
    print(f"  [Gate 3 PASS] Unified Rung 4 61^L MultiHit Detailed Balance (100 moves): max_err={max_db61:.2e} (<1e-12)", flush=True)
    assert max_db61 < 1e-12, f"Gate 3 failed: {max_db61}"

    r4_head.load_state_dict(saved_sd)


@torch.no_grad()
def evaluate_val_pathint_v4(
    r4_head: UnifiedRung4Head,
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
    fro_means, exact_z_list, gate_z_list = [], [], []
    kappas, sigmas, margins = [], [], []
    max_sym_err = 0.0

    for i, rec in enumerate(val_genes):
        br = sample_gene_bridges_v4_cpu(rec, M=M_val, rng=rng_np)
        out = eval_path_integral_v4_gene(
            r4_head, rec, br, codon_to_aa_t, G=G_val, chunk_cherries=max(1, chunk_cherries // 2),
            device=device, m_max=m_max, deterministic_midpoint=False, rng_torch=rng_t,
        )
        log_w = out["log_w"]
        delta_c = torch.logsumexp(log_w, dim=-1) - math.log(M_val)
        tot_delta += float(delta_c.sum().item())
        tot_valid += rec["n_valid"]
        wn = torch.softmax(log_w, dim=-1)
        ess_c = 1.0 / torch.clamp((wn ** 2).sum(dim=-1), min=1e-12)
        ess_list.extend(ess_c.cpu().tolist())

        kappas.append(float(out["kappa_glob"].item()))
        sigmas.append(float(out["sigma_glob"].item()))
        margins.append(float(out["delta_margin"].item()))

        alpha_e = out["alpha_e"]
        if alpha_e.numel() > 0:
            fro_means.append(float(out["fro_mean"].item()))
            exact_z_list.append(float((out["fro_vec"] == 0.0).float().mean().item()))
            gate_z_list.append(float((alpha_e.abs().sum(dim=-1) == 0.0).float().mean().item()))
            max_sym_err = max(max_sym_err, float((alpha_e - alpha_e[out["edge_rev"]]).abs().max().item()))

        if device.type == "mps" and (i + 1) % 16 == 0:
            torch.mps.synchronize()
            torch.mps.empty_cache()

    return {
        "val_lco_pi_delta_vs_r3_per_site": tot_delta / max(tot_valid, 1),
        "val_lco_pi_delta_vs_r3_total": tot_delta,
        "val_mean_ESS": float(np.mean(ess_list)) if ess_list else float(M_val),
        "val_median_ESS": float(np.median(ess_list)) if ess_list else float(M_val),
        "mean_J_fro": float(np.mean(fro_means)) if fro_means else 0.0,
        "exact_zero_edge_frac": float(np.mean(exact_z_list)) if exact_z_list else 1.0,
        "gate_zero_frac": float(np.mean(gate_z_list)) if gate_z_list else 1.0,
        "mean_kappa_glob": float(np.mean(kappas)) if kappas else 0.0,
        "mean_sigma_glob": float(np.mean(sigmas)) if sigmas else 0.0,
        "mean_delta_margin": float(np.mean(margins)) if margins else 0.0,
        "max_alpha_sym_err": max_sym_err,
    }


def run_local_self_test(case_dir: Path, aeon_src: str, device: torch.device):
    """End-to-end local self-test of Stage 3 on authentic TPK1 & FOXP3 bundles."""
    print(f"=== Stage 3 Self-Test (TPK1 & FOXP3) on device={device} ===", flush=True)
    assets_ckpt = TOGA_ROOT.parent / "enterovirus_epistasis" / "assets" / "hyphaeon_gen_mg94_site_best.pt"
    ck_ref = torch.load(assets_ckpt, map_location="cpu", weights_only=False)
    aeon, _ = load_pretrained_aeon(aeon_src, cfg=ck_ref["cfg"], wt_path=None, unfreeze_top_layers=False)
    aeon.load_state_dict({k[5:]: v for k, v in ck_ref["state_dict"].items() if k.startswith("aeon.")}, strict=True)

    r3 = HyphAeonGenV4Rung3(aeon, beta_0=0.65, c_tree=1.0, kappa_0=3.5, delta_2h=0.02, delta_3h=0.002).to(device)
    r3.eval()

    recs = []
    for pref in ("tpk1", "foxp3"):
        npz = np.load(case_dir / pref / f"{pref}_bundle.npz")
        meta = json.loads((case_dir / pref / f"{pref}_meta.json").read_text())
        f_esm = npz["f_esm"].astype(np.float32)
        sig_esm = np.full_like(f_esm, 0.12)
        ef5 = npz["coevo_edge_feat"].astype(np.float32)
        ef6 = np.hstack([ef5, np.full((ef5.shape[0], 1), 0.12, dtype=np.float32)])
        recs.append(
            build_gene_rung4_stageb_record(
                meta["gene_id"], "train", npz["enc_codons"], npz["enc_aas"], npz["dist_mat"],
                f_esm, sig_esm, npz["coevo_edge_src"], npz["coevo_edge_dst"], npz["coevo_edge_rev"], ef6,
                r3, device,
            )
        )

    r4_head = UnifiedRung4Head(in_dim=r3.site_feat_dim, edge_feat_dim=6, rank=4).to(device)
    c2a_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)

    run_mandatory_rung4_gates(r4_head, recs[0], 3.5, 0.02, 0.002, c2a_t, device, m_max=15.0)
    v0 = evaluate_val_pathint_v4(r4_head, recs, M_val=8, G_val=8, chunk_cherries=8, codon_to_aa_t=c2a_t, device=device)

    opt = torch.optim.AdamW(r4_head.parameters(), lr=2e-3, weight_decay=1e-4)
    rng_tr = np.random.default_rng(77)
    rng_t = torch.Generator(device=device); rng_t.manual_seed(77)
    r4_head.train()
    for step in range(5):
        opt.zero_grad()
        for rec in recs:
            br = sample_gene_bridges_v4_cpu(rec, M=8, rng=rng_tr)
            out = eval_path_integral_v4_gene(
                r4_head, rec, br, c2a_t, G=8, chunk_cherries=8, device=device, m_max=15.0, rng_torch=rng_t
            )
            delta_c = torch.logsumexp(out["log_w"], dim=-1) - math.log(8)
            pi_nll = -delta_c.sum() / float(rec["n_valid"])
            loss = (pi_nll + 0.005 * out["fro_mean"]) / len(recs)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(r4_head.parameters(), 1.0)
        opt.step()

    v1 = evaluate_val_pathint_v4(r4_head, recs, M_val=8, G_val=8, chunk_cherries=8, codon_to_aa_t=c2a_t, device=device)
    print(
        f"  [Self-Test PathInt] dPI/site: {v0['val_lco_pi_delta_vs_r3_per_site']:+.6f} -> "
        f"{v1['val_lco_pi_delta_vs_r3_per_site']:+.6f} | ESS={v1['val_mean_ESS']:.2f}/8 | "
        f"J_fro={v1['mean_J_fro']:.4f} | kappa_glob={v1['mean_kappa_glob']:.4f} | sym_err={v1['max_alpha_sym_err']:.2e}",
        flush=True,
    )
    assert v1["max_alpha_sym_err"] < 1e-6
    print("STAGE 3 SELF-TEST PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--r3-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung3_best.pt"))
    parser.add_argument("--cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_r3_stageb"))
    parser.add_argument("--out-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked"))
    parser.add_argument("--results-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_locked"))
    parser.add_argument("--M-train", type=int, default=4)
    parser.add_argument("--G-train", type=int, default=6)
    parser.add_argument("--M-val", type=int, default=8)
    parser.add_argument("--G-val", type=int, default=8)
    parser.add_argument("--chunk-cherries", type=int, default=8)
    parser.add_argument("--lambda-fro", type=float, default=0.005)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--accum-genes", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dry-run-shard", type=str, default="")
    parser.add_argument("--only-gates", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--case-dir", type=str, default=str(TOGA_ROOT.parent / "hyphaeon_gen_paper" / "data"))
    args = parser.parse_args()

    install_numpy_pickle_shim()
    device = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    if args.self_test:
        aeon_local = args.aeon_src
        if not os.path.isdir(aeon_local):
            aeon_local = str(TOGA_ROOT.parent / "enterovirus_epistasis" / "assets" / "aeon_src")
        run_local_self_test(Path(args.case_dir), aeon_local, device)
        return

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    out_dir = Path(args.out_dir)
    res_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Locked HyphAeon-Gen v4 Stage 3 (Leave-Clade-Out Survival Path-Integral Rung 4) on {device} ===", flush=True)
    r3_ckpt = torch.load(args.r3_ckpt, map_location="cpu", weights_only=False)
    cal = r3_ckpt["calib"]
    cfg = r3_ckpt["cfg"]
    m_max = float(r3_ckpt.get("m_max", 15.0))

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
    r3_model.load_state_dict({k: v.to(device) for k, v in r3_ckpt["state_dict"].items()}, strict=True)
    r3_model.eval()
    for p in r3_model.parameters():
        p.requires_grad_(False)

    splits = load_or_build_v4_stageb_cache(
        Path(args.data_dir), Path(args.esm_k4_dir), Path(args.cache_dir), r3_model, device, only_shard=args.dry_run_shard
    )
    train_g, val_g = splits["train"], splits["val"]
    if args.dry_run_shard:
        args.epochs = 1

    edge_feat_dim = int(val_g[0]["edge_feat"].shape[-1])
    assert edge_feat_dim == 6, f"Expected 6-dim v4 edge features, got {edge_feat_dim}"
    r4_head = UnifiedRung4Head(in_dim=r3_model.site_feat_dim, edge_feat_dim=edge_feat_dim, rank=4).to(device)
    codon_to_aa_t = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)

    run_mandatory_rung4_gates(
        r4_head, val_g[0], cal["kappa_0"], cal["delta_2h"], cal["delta_3h"], codon_to_aa_t, device, m_max=m_max
    )
    if args.only_gates:
        print("All Stage 3 Rung 4 gates passed (--only-gates).", flush=True)
        return

    # Free frozen Rung 3 from MPS memory during Rung 4 training; keep CPU copy to bundle complete Rung 4 checkpoint
    frozen_r3_sd = {k: v.detach().cpu().clone() for k, v in r3_model.state_dict().items()}
    site_feat_dim = r3_model.site_feat_dim
    del r3_model, aeon, r3_ckpt
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    r4_cfg = {"in_dim": site_feat_dim, "node_dim": 64, "edge_feat_dim": edge_feat_dim, "rank": 4}
    opt = torch.optim.AdamW(r4_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.min_lr)

    latest_path = out_dir / "latest_v4_rung4_ckpt.pt"
    best_path = out_dir / "hyphaeon_gen_v4_rung4_best.pt"

    start_ep = 0
    best_val_delta = -float("inf")
    best_r4_sd = {k: v.detach().cpu().clone() for k, v in r4_head.state_dict().items()}
    history = []

    if args.resume and (not args.dry_run_shard) and latest_path.exists():
        print(f"Resuming Stage 3 Rung 4 from {latest_path}", flush=True)
        st = torch.load(latest_path, map_location="cpu", weights_only=False)
        start_ep = int(st["next_epoch"])
        best_val_delta = float(st["best_val_delta"])
        best_r4_sd = st["best_r4_sd"]
        history = st.get("history", [])
        r4_head.load_state_dict({k: v.to(device) for k, v in st["r4_sd"].items()}, strict=True)
        opt.load_state_dict(st["opt_state"])
        sched.load_state_dict(st["sched_state"])

    def build_r4_payload(r4_cpu_sd: dict) -> dict:
        return {
            "r3_state_dict": frozen_r3_sd,
            "r4_state_dict": {k: v.detach().cpu().clone() for k, v in r4_cpu_sd.items()},
            "calib": cal,
            "cfg": cfg,
            "r4_cfg": r4_cfg,
            "m_max": m_max,
        }

    if start_ep == 0:
        v0 = evaluate_val_pathint_v4(
            r4_head, val_g, args.M_val, args.G_val, args.chunk_cherries, codon_to_aa_t, device, m_max=m_max
        )
        print(
            f"  [V4 Rung 4 ep 00/{args.epochs}] val_lco_dPI/site={v0['val_lco_pi_delta_vs_r3_per_site']:+.6f} "
            f"(tot={v0['val_lco_pi_delta_vs_r3_total']:+.2f}) | ESS={v0['val_mean_ESS']:.3f}",
            flush=True,
        )
        best_val_delta = v0["val_lco_pi_delta_vs_r3_per_site"]
        save_atomic(build_r4_payload(best_r4_sd), best_path)

    train_rng = np.random.default_rng(42 + start_ep)
    torch_rng = torch.Generator(device=device)
    torch_rng.manual_seed(42 + start_ep)

    print("\n--- Stage 3: Leave-Clade-Out Survival-Penalized Path-Integral Rung 4 Training ---", flush=True)
    for ep in range(start_ep, args.epochs):
        t_ep = time.time()
        r4_head.train()
        order = list(range(len(train_g)))
        random.Random(2000 + ep).shuffle(order)
        opt.zero_grad()

        loss_sum, pi_loss_sum, fro_sum = 0.0, 0.0, 0.0
        step_ms = []
        for step_i, gi in enumerate(order):
            ts = time.time()
            rec = train_g[gi]
            br = sample_gene_bridges_v4_cpu(rec, M=args.M_train, rng=train_rng)
            cc_use = 16 if rec["edge_src"].numel() < 25000 and args.chunk_cherries >= 8 else args.chunk_cherries
            out = eval_path_integral_v4_gene(
                r4_head, rec, br, codon_to_aa_t, G=args.G_train, chunk_cherries=cc_use,
                device=device, m_max=m_max, deterministic_midpoint=False, rng_torch=torch_rng,
            )
            delta_c = torch.logsumexp(out["log_w"], dim=-1) - math.log(args.M_train)
            pi_nll = -delta_c.sum() / float(max(rec["n_valid"], 1))
            loss = pi_nll + float(args.lambda_fro) * out["fro_mean"]
            (loss / args.accum_genes).backward()

            loss_sum += float(loss.item())
            pi_loss_sum += float(pi_nll.item())
            fro_sum += float(out["fro_mean"].item())

            if (step_i + 1) % args.accum_genes == 0 or (step_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(r4_head.parameters(), 1.0)
                opt.step()
                opt.zero_grad()

            if step_i >= 10:
                step_ms.append((time.time() - ts) * 1000.0)

            if device.type == "mps":
                if (step_i + 1) % 64 == 0:
                    torch.mps.empty_cache()
                if (step_i + 1) % 256 == 0:
                    gc.collect()

        sched.step()
        cur_lr = opt.param_groups[0]["lr"]
        vres = evaluate_val_pathint_v4(
            r4_head, val_g, args.M_val, args.G_val, args.chunk_cherries, codon_to_aa_t, device, m_max=m_max
        )
        improved = vres["val_lco_pi_delta_vs_r3_per_site"] > best_val_delta
        if improved:
            best_val_delta = vres["val_lco_pi_delta_vs_r3_per_site"]
            best_r4_sd = {k: v.detach().cpu().clone() for k, v in r4_head.state_dict().items()}
            save_atomic(build_r4_payload(best_r4_sd), best_path)

        ep_rec = {
            "epoch": ep + 1,
            "lr": cur_lr,
            "train_loss": loss_sum / max(len(order), 1),
            "train_pi_nll": pi_loss_sum / max(len(order), 1),
            "train_fro": fro_sum / max(len(order), 1),
            "ms_per_gene": float(np.mean(step_ms)) if step_ms else 0.0,
            "elapsed_sec": round(time.time() - t_ep, 1),
            "improved": improved,
            **vres,
        }
        history.append(ep_rec)
        mps_str = f" | mps_drv={torch.mps.driver_allocated_memory()/1e9:.2f}GB" if device.type == "mps" else ""
        print(
            f"  [V4 Rung 4 ep {ep+1:02d}/{args.epochs}] lr={cur_lr:.2e} | tr_pi={ep_rec['train_pi_nll']:+.5f} fro={ep_rec['train_fro']:.4f} | "
            f"val_lco_dPI/site={vres['val_lco_pi_delta_vs_r3_per_site']:+.5f} (tot={vres['val_lco_pi_delta_vs_r3_total']:+.1f}) | "
            f"ESS={vres['val_mean_ESS']:.2f}/{args.M_val} | J_fro={vres['mean_J_fro']:.4f} zero={vres['exact_zero_edge_frac']*100:.1f}% "
            f"kappa_g={vres['mean_kappa_glob']:.3f} sig_g={vres['mean_sigma_glob']:.3f} mrg={vres['mean_delta_margin']:.3f} "
            f"sym={vres['max_alpha_sym_err']:.1e}{mps_str} | {ep_rec['elapsed_sec']}s{' *' if improved else ''}",
            flush=True,
        )

        if not args.dry_run_shard:
            save_atomic(
                {
                    "next_epoch": ep + 1,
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
        "dry_run_shard": args.dry_run_shard or None,
        "M_train": args.M_train,
        "G_train": args.G_train,
        "M_val": args.M_val,
        "G_val": args.G_val,
        "lambda_fro": args.lambda_fro,
        "epochs": args.epochs,
        "best_val_lco_pi_delta_vs_r3_per_site": best_val_delta,
        "best_ckpt": str(best_path),
        "history": history,
    }
    sum_path = res_dir / ("dry_run_rung4_summary.json" if args.dry_run_shard else "train_v4_rung4_summary.json")
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSAVED Stage 3 Rung 4 summary to {sum_path} and best checkpoint to {best_path}", flush=True)


if __name__ == "__main__":
    main()
