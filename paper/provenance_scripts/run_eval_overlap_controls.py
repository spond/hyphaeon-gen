#!/usr/bin/env python3
"""Parallel CPU Overlap & Calibration Verification on Apple-Silicon-workstation (32 cores, 96 GB RAM):
  1. 1,129-Gene Held-Out (<30%-ID) Test Corpus Leave-Clade-Out Eq. (S9)/(S11) Rung 4 Decomposition:
     Separates the Rung 4 LCO bridge gain across held-out cherry-codon transitions into
     analytical 1-body unary rho_i shift, 1-body medoid shift, pure dynamic epistasis DeltaL_dyn,
     and 1-body-invariant sister-cherry chimera work W_cherry.
  2. Leave-Carrier-Out Mammalian CPD Sensitivity Audit + eta_i*eta_j Depth-Gated CPD Audit across all
     480 pathogenic ClinVar CPDs (28 strictly unseen <30%-ID CPDs; 476 carrier-excluded all-split CPDs),
     recomputing BOTH node representations AND tree-whitened Aeon/MSA APC co-evolution edge features
     strictly on the carrier-free alignment.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import ttest_1samp, wilcoxon

torch.set_num_threads(1)

THIS_DIR = Path(__file__).resolve().parent
TOGA_DIR = Path(os.path.expanduser("~/hyphaeon_gen_toga"))
for _p in (
    THIS_DIR,
    TOGA_DIR / "v4_overnight",
    TOGA_DIR / "v4_overnight" / "m3",
    TOGA_DIR / "v4",
    TOGA_DIR / "scripts",
    TOGA_DIR / "aeon_src",
    TOGA_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from m3_eval_sparsej_all import (  # noqa: E402
    AA3_TO_1,
    AA_TO_IDX,
    P_MISSENSE_RE,
    infer_full_gene_sparsej_landscape,
    load_sparsej_models,
    summarize_delta_array,
)
from m3_train_rung4_sparsej import (  # noqa: E402
    eval_path_integral_sparsej_gene,
    prune_record_graph_inplace,
)
from m3_v4_step2b_train_rung4 import (  # noqa: E402
    build_gene_rung4_stageb_record,
    sample_gene_bridges_v4_cpu,
)
from sparsej_primitives import (  # noqa: E402
    CODON_TO_AA_NP,
    build_multihit_qmut,
    phi_cap_np,
)

_G = {}


def write_strict_json_atomic(payload: dict, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp = out_path.parent / f".tmp_{os.getpid()}_{out_path.name}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out_path)


def _init_worker(r3_ckpt_str: str, r4_ckpt_str: str, aeon_src_str: str):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    r3_model, r4_head, cal, r4_cfg, m_max = load_sparsej_models(r3_ckpt_str, r4_ckpt_str, aeon_src_str, device)
    r3_model.eval()
    r4_head.eval()
    _G["device"] = device
    _G["r3_model"] = r3_model
    _G["r4_head"] = r4_head
    _G["cal"] = cal
    _G["r4_cfg"] = r4_cfg
    _G["m_max"] = m_max
    _G["c2a_t"] = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)


def compute_invariant_mds_coordinates(dist_matrix: np.ndarray, enc_codons: np.ndarray, n_components: int = 4) -> np.ndarray:
    n = dist_matrix.shape[0]
    if n <= 1:
        return np.zeros((n, n_components), dtype=np.float32)
    D = dist_matrix.astype(np.float64)
    tot_d = D.sum(axis=1)
    keys = [
        (round(float(tot_d[i]), 8), hashlib.blake2b(np.ascontiguousarray(enc_codons[:, i], dtype=np.int16).tobytes(), digest_size=8).hexdigest(), i)
        for i in range(n)
    ]
    order = np.array([k[-1] for k in sorted(keys)], dtype=np.int64)
    inv_order = np.argsort(order)
    Dc = D[np.ix_(order, order)]
    H = np.eye(n, dtype=np.float64) - (1.0 / float(n))
    B = -0.5 * (H @ (Dc ** 2) @ H)
    B = 0.5 * (B + B.T)
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    k_take = min(n_components, eigvecs.shape[1])
    pos_eigvals = np.maximum(eigvals[:k_take], 0.0)
    coords_c = eigvecs[:, :k_take] * np.sqrt(pos_eigvals)[None, :]
    for j in range(k_take):
        col = coords_c[:, j]
        skew = float(np.sum(col ** 3))
        if abs(skew) > 1e-10:
            if skew < 0.0:
                coords_c[:, j] *= -1.0
        else:
            if col[int(np.argmax(np.abs(col)))] < 0.0:
                coords_c[:, j] *= -1.0
    if k_take < n_components:
        coords_c = np.hstack([coords_c, np.zeros((n, n_components - k_take), dtype=np.float64)])
    return coords_c[inv_order].astype(np.float32)


def _recompute_carrier_free_edge_feat(
    r3_model,
    cod_sub: np.ndarray,
    aas_sub: np.ndarray,
    dmat_sub: np.ndarray,
    core_pos: np.ndarray,
    e_s: np.ndarray,
    e_d: np.ndarray,
    e_f_orig: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    L, N = cod_sub.shape
    ef_out = e_f_orig.astype(np.float32).copy()
    if N < 3 or L < 2 or len(e_s) == 0:
        return ef_out

    h = np.eye(N, dtype=np.float64) - np.ones((N, N), dtype=np.float64) / max(N, 1)
    v = -0.5 * (h @ dmat_sub.astype(np.float64) @ h)
    v = 0.5 * (v + v.T)
    evals, evecs = np.linalg.eigh(v)
    evals = np.maximum(evals, 0.0)
    eps = 0.05 * max(float(np.mean(evals)), 1e-4)
    w_np = ((evecs * (1.0 / np.sqrt(evals + eps))[None, :]) @ evecs.T).astype(np.float32)

    x = np.zeros((L, N, 20), dtype=np.float32)
    valid_aa = aas_sub < 20
    li, ni = np.nonzero(valid_aa)
    x[li, ni, aas_sub[li, ni]] = 1.0
    cnt = np.maximum(valid_aa.sum(axis=1, keepdims=True), 1).astype(np.float32)
    x = (x - x.sum(axis=1, keepdims=True) / cnt[:, :, None]) * valid_aa[:, :, None]
    xw = np.einsum("tu,lua->lta", w_np, x)
    norms = np.linalg.norm(xw.reshape(L, -1), axis=1, keepdims=True)
    xw_n = np.zeros_like(xw)
    act = norms[:, 0] > 1e-3
    xw_n[act] = xw[act] / norms[act, None]
    m_ph = np.einsum("lta,lua->ltu", xw_n, xw_n).reshape(L, N * N)
    s_ph = np.sqrt(np.clip(m_ph @ m_ph.T, 0.0, None) + 1e-12)
    np.fill_diagonal(s_ph, 0.0)
    rm = s_ph.mean(axis=1, keepdims=True)
    s_ph_apc = s_ph - (rm @ rm.T) / max(float(s_ph.mean()), 1e-8)
    np.fill_diagonal(s_ph_apc, 0.0)

    mds_np = compute_invariant_mds_coordinates(dmat_sub.astype(np.float64), enc_codons=cod_sub.astype(np.int64), n_components=4)
    valid_cod = cod_sub < 61
    r3_model._hook_outputs.clear()
    ec = torch.from_numpy(cod_sub.astype(np.int64)).unsqueeze(-1).to(device)
    ea = torch.from_numpy(aas_sub.astype(np.int64)).unsqueeze(-1).to(device)
    dm = torch.from_numpy(dmat_sub.astype(np.float32)).to(device).unsqueeze(0).repeat(L, 1, 1)
    mc = torch.from_numpy(mds_np.astype(np.float32)).to(device).unsqueeze(0).repeat(L, 1, 1)
    pad = torch.from_numpy(~valid_cod).to(device)
    r3_model.aeon(ec, ea, dist_matrix=dm, mds_coords=mc, padding_mask=pad, return_hidden=True, max_memory_mb=16384)
    last_nodes = r3_model._hook_outputs[0] if len(r3_model._hook_outputs) == 1 else torch.cat(r3_model._hook_outputs, dim=0)
    r3_model._hook_outputs.clear()
    h_aa = last_nodes[:, 1:, 192:].float()
    vt = torch.from_numpy(valid_cod.astype(np.float32)).to(device).unsqueeze(-1)
    h_aa = (h_aa - (h_aa * vt).sum(dim=1, keepdim=True) / torch.clamp(vt.sum(dim=1, keepdim=True), min=1.0)) * vt
    hw = torch.einsum("tu,luc->ltc", torch.from_numpy(w_np).to(device), h_aa)
    hw_n = hw / torch.clamp(torch.linalg.norm(hw.reshape(L, -1), dim=1, keepdim=True).unsqueeze(-1), min=1e-6)
    ma = torch.einsum("ltc,luc->ltu", hw_n, hw_n).reshape(L, N * N)
    s_ae = torch.sqrt(torch.clamp(ma @ ma.T, min=0.0) + 1e-12).cpu().numpy()
    np.fill_diagonal(s_ae, 0.0)
    rma = s_ae.mean(axis=1, keepdims=True)
    s_ae_apc = s_ae - (rma @ rma.T) / max(float(s_ae.mean()), 1e-8)
    np.fill_diagonal(s_ae_apc, 0.0)

    pos_i64 = core_pos.astype(np.int64)
    sep_mat = np.abs(pos_i64[:, None] - pos_i64[None, :])
    iu = np.triu(np.ones((L, L), dtype=bool), k=1)
    mask = iu & (sep_mat >= 5)
    if not np.any(mask) or L < 10:
        idx_mat = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
        mask = (iu & (idx_mat >= 5)) if np.any(iu & (idx_mat >= 5)) else iu

    def _z(mat: np.ndarray) -> np.ndarray:
        vals = mat[mask]
        mu = float(np.mean(vals)) if vals.size > 0 else 0.0
        sd = max(float(np.std(vals)) if vals.size > 0 else 1.0, 1e-6)
        z = 0.5 * (((mat - mu) / sd) + ((mat - mu) / sd).T)
        np.fill_diagonal(z, 0.0)
        return z

    z_ae = _z(s_ae_apc)
    z_ph = _z(s_ph_apc)
    ef_out[:, 3] = np.clip(z_ae[e_s, e_d], -5.0, 10.0) / 5.0
    ef_out[:, 4] = np.clip(z_ph[e_s, e_d], -5.0, 10.0) / 5.0
    return ef_out


def exact_1body_cherry_ll_on_rec4(rec4: dict, w_1body: np.ndarray, Qs: np.ndarray, Qn: np.ndarray, m_max: float) -> float:
    L = int(rec4["L_core"])
    a0 = rec4["alpha_site"].numpy().astype(np.float64) if torch.is_tensor(rec4["alpha_site"]) else np.asarray(rec4["alpha_site"], dtype=np.float64)
    o0 = rec4["omega_e"].numpy().astype(np.float64) if torch.is_tensor(rec4["omega_e"]) else np.asarray(rec4["omega_e"], dtype=np.float64)
    pi_cf = rec4["pi_cf"].numpy().astype(np.float64) if torch.is_tensor(rec4["pi_cf"]) else np.asarray(rec4["pi_cf"], dtype=np.float64)

    wc = w_1body[:, CODON_TO_AA_NP]
    wc_s = np.clip(wc - np.max(wc, axis=-1, keepdims=True), -70.0, 0.0)
    pi_b = pi_cf[None, :] * np.exp(wc_s)
    pi_b /= pi_b.sum(axis=-1, keepdims=True)
    dc = wc_s[:, None, :] - wc_s[:, :, None]
    Q_b = a0[:, None, None] * (Qs[None, :, :] + o0[:, None, None] * Qn[None, :, :] * phi_cap_np(dc, m_max=m_max))
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = 0.0
    Q_b[:, idx61, idx61] = -Q_b.sum(axis=-1)
    sq = np.sqrt(np.maximum(pi_b, 1e-300))
    isq = 1.0 / sq
    S = 0.5 * ((sq[:, :, None] * Q_b * isq[:, None, :]) + (sq[:, :, None] * Q_b * isq[:, None, :]).transpose(0, 2, 1))
    ev, vc = np.linalg.eigh(S)
    ev = np.minimum(ev, 0.0)

    cx_mat = rec4["cherry_x_cod"].numpy() if torch.is_tensor(rec4["cherry_x_cod"]) else np.asarray(rec4["cherry_x_cod"])
    cy_mat = rec4["cherry_y_cod"].numpy() if torch.is_tensor(rec4["cherry_y_cod"]) else np.asarray(rec4["cherry_y_cod"])
    t_vec = rec4["cherry_t"].numpy() if torch.is_tensor(rec4["cherry_t"]) else np.asarray(rec4["cherry_t"])
    if cx_mat.shape[0] == L and cx_mat.shape[1] != L:
        cx_mat = cx_mat.T
        cy_mat = cy_mat.T

    ll_tot = 0.0
    for ci_idx in range(len(t_vec)):
        T = float(t_vec[ci_idx])
        cx = cx_mat[ci_idx]
        cy = cy_mat[ci_idx]
        valid = np.nonzero((cx >= 0) & (cx < 61) & (cy >= 0) & (cy < 61))[0]
        if valid.size == 0:
            continue
        cx_v = cx[valid].astype(np.int64)
        cy_v = cy[valid].astype(np.int64)
        exp_t = np.exp(T * ev[valid])
        ucx = vc[valid, cx_v, :]
        ucy = vc[valid, cy_v, :]
        p_ab = np.maximum(isq[valid, cx_v] * np.sum(ucx * exp_t * ucy, axis=-1) * sq[valid, cy_v], 1e-300)
        ll_tot += float(np.sum(np.log(p_ab)))
    return ll_tot


@torch.no_grad()
def _lco_shard_chunk_worker(job: dict) -> dict:
    device = _G["device"]
    r3_model = _G["r3_model"]
    r4_head = _G["r4_head"]
    cal = _G["cal"]
    r4_cfg = _G["r4_cfg"]
    m_max = _G["m_max"]
    c2a_t = _G["c2a_t"]

    data_dir = Path(job["data_dir"])
    esm_k4_dir = Path(job["esm_k4_dir"])
    sname = job["shard"]
    sq_npz = np.load(data_dir / "shards" / sname)
    ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
    M_test, G_test = 12, 10

    tot_pi_delta = 0.0
    tot_1body_rho = 0.0
    tot_1body_med = 0.0
    tot_pi_valid = 0
    n_pos_total, n_pos_dyn_med, n_pos_dyn_rho = 0, 0, 0
    w_cherry_lco: List[float] = []

    for g_idx_global, g in job["genes"]:
        p = f"g{g['local_idx']:03d}_"
        gid = g["gene_id"]
        cod = sq_npz[p + "enc_codons"]
        aas = sq_npz[p + "enc_aas"]
        dmat = sq_npz[p + "dist_mat"]
        e_s, e_d, e_r, e_f = ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"]

        rec4 = build_gene_rung4_stageb_record(
            gid, "test", cod, aas, dmat,
            ek_npz[p + "f_esm"], ek_npz[p + "sigma_esm"], e_s, e_d, e_r, e_f, r3_model, device,
        )
        prune_record_graph_inplace(
            rec4,
            k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
            k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
            coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
        )
        rng_np = np.random.default_rng(202700 + int(g_idx_global))
        rng_t = torch.Generator(device=device)
        rng_t.manual_seed(202700 + int(g_idx_global))
        br = sample_gene_bridges_v4_cpu(rec4, M=M_test, rng=rng_np)
        out4 = eval_path_integral_sparsej_gene(
            r4_head, rec4, br, c2a_t, G=G_test, chunk_cherries=8, device=device, m_max=m_max, rng_torch=rng_t
        )
        lw = out4["log_w"]
        dc = float((torch.logsumexp(lw, dim=-1) - math.log(M_test)).sum().item())

        w_r3_np = rec4["w_site"].numpy().astype(np.float64)
        try:
            hout = r4_head(
                rec4["site_feat"].float(),
                rec4["edge_src"].long(),
                rec4["edge_dst"].long(),
                rec4["edge_feat"].float(),
                pi_site=rec4["pi_site"].float(),
                w_site=rec4["w_site"].float(),
            )
        except TypeError:
            hout = r4_head(
                rec4["site_feat"].float(),
                rec4["edge_src"].long(),
                rec4["edge_dst"].long(),
                rec4["edge_feat"].float(),
                pi_site=rec4["pi_site"].float(),
            )
        rho_np = hout["rho_i"].cpu().numpy().astype(np.float64)
        w_rho_np = rho_np[:, None] * w_r3_np

        L_g = int(rec4["L_core"])
        u_fac = hout["u_fac"].cpu().numpy().astype(np.float64)
        alpha_e = hout["alpha_e"].cpu().numpy().astype(np.float64)
        es_np = rec4["edge_src"].numpy().astype(np.int64)
        ed_np = rec4["edge_dst"].numpy().astype(np.int64)
        er_np = rec4["edge_rev"].numpy().astype(np.int64)

        med_aa = rec4["medoid_aa"].numpy().astype(np.int64).copy()
        for ii in range(L_g):
            if med_aa[ii] >= 20:
                va = aas[ii, aas[ii] < 20]
                med_aa[ii] = int(np.bincount(va).argmax()) if va.size > 0 else int(np.argmax(w_r3_np[ii]))

        w_med_np = w_rho_np.copy()
        act_edges = []
        for e_idx in range(len(es_np)):
            si, dj = int(es_np[e_idx]), int(ed_np[e_idx])
            if si < dj:
                ae = 0.5 * (alpha_e[e_idx] + alpha_e[int(er_np[e_idx])])
                if np.any(ae != 0.0):
                    Jm = np.einsum("r,ra,rb->ab", ae, u_fac[si], u_fac[dj])
                    w_med_np[si] += Jm[:, int(med_aa[dj])]
                    w_med_np[dj] += Jm[int(med_aa[si]), :]
                    act_edges.append((si, dj, Jm))

        _, Qs_np, Qn_np, _ = build_multihit_qmut(
            rec4["pi_pos"], rec4["pi_cf"], kappa=float(cal["kappa_0"]),
            delta_2h=float(cal["delta_2h"]), delta_3h=float(cal["delta_3h"]),
        )
        ll0 = exact_1body_cherry_ll_on_rec4(rec4, w_r3_np, Qs_np, Qn_np, m_max=m_max)
        llr = exact_1body_cherry_ll_on_rec4(rec4, w_rho_np, Qs_np, Qn_np, m_max=m_max)
        llm = exact_1body_cherry_ll_on_rec4(rec4, w_med_np, Qs_np, Qn_np, m_max=m_max)

        d1_r = llr - ll0
        d1_m = llm - ll0
        tot_pi_delta += dc
        tot_1body_rho += d1_r
        tot_1body_med += d1_m
        tot_pi_valid += int(rec4["n_valid"])
        if dc > 0.0:
            n_pos_total += 1
        if (dc - d1_m) > 0.0:
            n_pos_dyn_med += 1
        if (dc - d1_r) > 0.0:
            n_pos_dyn_rho += 1

        cx_mat = rec4["cherry_x_cod"].numpy()
        cy_mat = rec4["cherry_y_cod"].numpy()
        if cx_mat.shape[0] == L_g and cx_mat.shape[1] != L_g:
            cx_mat, cy_mat = cx_mat.T, cy_mat.T
        for ci_idx in range(cx_mat.shape[0]):
            cx_row, cy_row = cx_mat[ci_idx], cy_mat[ci_idx]
            for si, dj, Jm in act_edges:
                cxi, cyi, cxj, cyj = int(cx_row[si]), int(cy_row[si]), int(cx_row[dj]), int(cy_row[dj])
                if 0 <= cxi < 61 and 0 <= cyi < 61 and 0 <= cxj < 61 and 0 <= cyj < 61:
                    axi, ayi = int(CODON_TO_AA_NP[cxi]), int(CODON_TO_AA_NP[cyi])
                    axj, ayj = int(CODON_TO_AA_NP[cxj]), int(CODON_TO_AA_NP[cyj])
                    if axi != ayi and axj != ayj:
                        w_cherry_lco.append(0.5 * float(Jm[axi, axj] + Jm[ayi, ayj] - Jm[axi, ayj] - Jm[ayi, axj]))

    sq_npz.close()
    ek_npz.close()
    return {
        "n_genes": len(job["genes"]),
        "tot_pi_delta": tot_pi_delta,
        "tot_1body_rho": tot_1body_rho,
        "tot_1body_med": tot_1body_med,
        "tot_pi_valid": tot_pi_valid,
        "n_pos_total": n_pos_total,
        "n_pos_dyn_med": n_pos_dyn_med,
        "n_pos_dyn_rho": n_pos_dyn_rho,
        "w_cherry_lco": w_cherry_lco,
    }


@torch.no_grad()
def _cpd_shard_worker(job: dict) -> dict:
    device = _G["device"]
    r3_model = _G["r3_model"]
    r4_head = _G["r4_head"]
    cal = _G["cal"]
    r4_cfg = _G["r4_cfg"]
    m_max = _G["m_max"]

    data_dir = Path(job["data_dir"])
    esm_k4_dir = Path(job["esm_k4_dir"])
    sname = job["shard"]
    sq_npz = np.load(data_dir / "shards" / sname)
    ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")

    full_all, full_unseen = [], []
    gated_all, gated_unseen = [], []
    lco_car_all, lco_car_unseen = [], []

    for rec, p_vars in job["items"]:
        p = f"g{rec['local_idx']:03d}_"
        cod = sq_npz[p + "enc_codons"].astype(np.int64)
        aas = sq_npz[p + "enc_aas"].astype(np.int64)
        dmat = sq_npz[p + "dist_mat"].astype(np.float64)
        x0_np = aas[:, 0]

        cpds = []
        for ci, ri, ai, vstr in p_vars:
            if int(x0_np[ci]) != ri:
                continue
            t_car = np.nonzero(aas[ci, 1:] == ai)[0] + 1
            if t_car.size > 0:
                cpds.append((ci, ri, ai, vstr, t_car))
        if not cpds:
            continue

        f_esm = ek_npz[p + "f_esm"]
        sig_esm = ek_npz[p + "sigma_esm"]
        e_s, e_d, e_r, e_f = ek_npz[p + "edge_src"], ek_npz[p + "edge_dst"], ek_npz[p + "edge_rev"], ek_npz[p + "edge_feat"]
        cpos_arr = sq_npz[p + "core_hg38_pos"].astype(np.int64)

        land_full = infer_full_gene_sparsej_landscape(
            cod, aas, dmat, f_esm, sig_esm, e_s, e_d, e_r, e_f,
            r3_model, r4_head, cal, r4_cfg, m_max, device,
        )
        eta_full = land_full["eta_i"].astype(np.float64)

        by_mask: Dict[Tuple[int, ...], List[Tuple[int, int, int, str, np.ndarray]]] = defaultdict(list)
        for c_tup in cpds:
            by_mask[tuple(int(x) for x in c_tup[4].tolist())].append(c_tup)

        for car_tuple, c_list in by_mask.items():
            car_set = set(car_tuple)
            keep_idx = np.array([t for t in range(cod.shape[1]) if t not in car_set], dtype=np.int64)
            if keep_idx.size >= 4:
                cod_k = cod[:, keep_idx]
                aas_k = aas[:, keep_idx]
                dmat_k = dmat[np.ix_(keep_idx, keep_idx)]
                ef_noc = _recompute_carrier_free_edge_feat(
                    r3_model, cod_k, aas_k, dmat_k, cpos_arr, e_s, e_d, e_f, device
                )
                land_noc = infer_full_gene_sparsej_landscape(
                    cod_k, aas_k, dmat_k, f_esm, sig_esm, e_s, e_d, e_r, ef_noc,
                    r3_model, r4_head, cal, r4_cfg, m_max, device,
                )
            else:
                land_noc = None

            for ci, ri, ai, _vstr, t_car in c_list:
                de_full = np.zeros(aas.shape[1], dtype=np.float64)
                de_gat = np.zeros(aas.shape[1], dtype=np.float64)
                for jj, Jm in land_full["nbrs"][ci]:
                    Jp = np.zeros((20, 21), dtype=np.float64)
                    Jp[:, :20] = Jm
                    dv = Jp[ai, :] - Jp[ri, :]
                    col_v = dv[aas[jj, :]]
                    de_full += col_v
                    de_gat += float(eta_full[ci] * eta_full[jj]) * col_v
                r_full = float(np.mean(de_full[t_car]) - de_full[0])
                r_gat = float(np.mean(de_gat[t_car]) - de_gat[0])
                full_all.append(r_full)
                gated_all.append(r_gat)
                if rec["split"] == "test":
                    full_unseen.append(r_full)
                    gated_unseen.append(r_gat)

                if land_noc is not None:
                    de_noc = np.zeros(aas.shape[1], dtype=np.float64)
                    for jj, Jm in land_noc["nbrs"][ci]:
                        Jp = np.zeros((20, 21), dtype=np.float64)
                        Jp[:, :20] = Jm
                        dv = Jp[ai, :] - Jp[ri, :]
                        de_noc += dv[aas[jj, :]]
                    r_noc = float(np.mean(de_noc[t_car]) - de_noc[0])
                    lco_car_all.append(r_noc)
                    if rec["split"] == "test":
                        lco_car_unseen.append(r_noc)

    sq_npz.close()
    ek_npz.close()
    return {
        "full_all": full_all, "full_unseen": full_unseen,
        "gated_all": gated_all, "gated_unseen": gated_unseen,
        "lco_car_all": lco_car_all, "lco_car_unseen": lco_car_unseen,
    }


def assemble_final_payload(raw_doc: dict, locked_total_lco: float) -> dict:
    n_genes_done = int(raw_doc["n_genes_done"])
    tot_pi_valid = int(raw_doc["tot_pi_valid"])
    tot_pi_delta = float(raw_doc["tot_pi_delta"])
    tot_1body_rho = float(raw_doc["tot_1body_rho"])
    tot_1body_med = float(raw_doc["tot_1body_med"])
    n_pos_total = int(raw_doc["n_pos_total"])
    n_pos_dyn_med = int(raw_doc["n_pos_dyn_med"])
    n_pos_dyn_rho = int(raw_doc["n_pos_dyn_rho"])

    lco_1129_decomp = {
        "n_test_genes": n_genes_done,
        "n_lco_cherry_codon_obs": tot_pi_valid,
        "locked_sequential_seed_total_delta_nats": float(locked_total_lco),
        "locked_pure_dynamic_epistasis_over_medoid_nats": float(locked_total_lco) - tot_1body_med,
        "parallel_seed_total_delta_nats": tot_pi_delta,
        "total_delta_per_obs": float(locked_total_lco) / max(tot_pi_valid, 1),
        "onebody_mf_rho_delta_nats": tot_1body_rho,
        "onebody_medoid_delta_nats": tot_1body_med,
        "pure_dynamic_epistasis_over_medoid_nats": float(locked_total_lco) - tot_1body_med,
        "pure_dynamic_epistasis_over_medoid_parallel_seed_nats": tot_pi_delta - tot_1body_med,
        "pure_dynamic_epistasis_over_medoid_per_obs": (float(locked_total_lco) - tot_1body_med) / max(tot_pi_valid, 1),
        "pure_dynamic_epistasis_over_mf_rho_nats": float(locked_total_lco) - tot_1body_rho,
        "n_genes_total_positive": n_pos_total,
        "n_genes_dynamic_over_medoid_positive": n_pos_dyn_med,
        "n_genes_dynamic_over_rho_positive": n_pos_dyn_rho,
        "W_cherry_heldout_lco": raw_doc["W_cherry_heldout_lco"],
    }
    return {
        "elapsed_sec": float(raw_doc["elapsed_sec"]),
        "lco_1129_eq_s9_decomposition": lco_1129_decomp,
        "cpd_carrier_holdout_and_depth_gate_audit": raw_doc["cpd_audit"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--r3-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked/hyphaeon_gen_v4_rung3_best.pt"))
    parser.add_argument("--r4-ckpt", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_rank6_50shard/hyphaeon_gen_v4_rung4_rank6_50shard_best.pt"))
    parser.add_argument("--clinvar", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/eval_data/variant_summary.txt.gz"))
    parser.add_argument("--eval-sparsej-json", type=str, default="")
    parser.add_argument("--raw-cache", type=str, default="")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--out-path", type=str, default="")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    if args.finalize_only:
        assert args.raw_cache and Path(args.raw_cache).is_file(), f"Missing --raw-cache {args.raw_cache}"
        assert args.eval_sparsej_json and Path(args.eval_sparsej_json).is_file(), f"Missing --eval-sparsej-json {args.eval_sparsej_json}"
        assert args.out_path, "Missing --out-path"
        raw_doc = json.loads(Path(args.raw_cache).read_text(encoding="utf-8"))
        ov_res = json.loads(Path(args.eval_sparsej_json).read_text(encoding="utf-8"))
        locked_total_lco = float(ov_res["part2_test_corpus_and_sim"]["rung4_leave_clade_out_path_integral"]["test_lco_pi_delta_vs_r3_total_nats"])
        out = assemble_final_payload(raw_doc, locked_total_lco)
        write_strict_json_atomic(out, Path(args.out_path))
        print(f"FINALIZED strict JSON {args.out_path} with locked_total_lco={locked_total_lco:+.4f}", flush=True)
        print(json.dumps(out, indent=2, allow_nan=False), flush=True)
        return

    t0 = time.time()
    data_dir = Path(args.data_dir)
    esm_k4_dir = Path(args.esm_k4_dir)
    clinvar_path = Path(args.clinvar)

    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    n_workers = min(int(args.workers), os.cpu_count() or 12)
    print(f"Launching {n_workers}-worker parallel CPU pool on Apple-Silicon-workstation (r4_ckpt={args.r4_ckpt})...", flush=True)

    test_shards = [sh for sh in manifest["shards"] if sh["split"] == "test"]
    lco_jobs = []
    g_counter = 0
    for sh in test_shards:
        g_list = []
        for g in sh["genes"]:
            g_list.append((g_counter, g))
            g_counter += 1
        for s_i in range(0, len(g_list), 15):
            lco_jobs.append({
                "data_dir": str(data_dir),
                "esm_k4_dir": str(esm_k4_dir),
                "shard": sh["shard"],
                "genes": g_list[s_i:s_i + 15],
            })

    by_symbol: Dict[str, List[dict]] = defaultdict(list)
    by_gid: Dict[str, dict] = {}
    for sh in manifest["shards"]:
        sname, sp = sh["shard"], sh["split"]
        sq_npz = np.load(data_dir / "shards" / sname)
        for g in sh["genes"]:
            gid = g["gene_id"]
            if "#" not in gid:
                continue
            enst, sym = gid.split("#", 1)
            cpos = sq_npz[f"g{g['local_idx']:03d}_core_hg38_pos"].astype(np.int64)
            pos_map = {int(pos_v): ci for ci, pos_v in enumerate(cpos)}
            rec = {
                "gene_id": gid, "enst_base": enst.split(".")[0], "symbol": sym,
                "split": sp, "shard": sname, "local_idx": g["local_idx"], "L_core": g["L_core"],
                "hg38_full_aa": g["hg38_full_aa"], "pos_to_core": pos_map,
            }
            by_symbol[sym].append(rec)
            by_gid[gid] = rec
        sq_npz.close()

    matched_by_gene: Dict[str, Dict[Tuple[int, int], Tuple[int, str, str]]] = defaultdict(dict)
    with gzip.open(clinvar_path, "rt", errors="replace") as f:
        hdr = f.readline().lstrip("#").rstrip("\n").split("\t")
        col = {k: i for i, k in enumerate(hdr)}
        i_type, i_name, i_sym, i_sig, i_asm, i_rev = (
            col["Type"], col["Name"], col["GeneSymbol"], col["ClinicalSignificance"], col["Assembly"], col["ReviewStatus"]
        )
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= i_rev or parts[i_asm] != "GRCh38" or parts[i_type] != "single nucleotide variant":
                continue
            sym = parts[i_sym]
            if sym not in by_symbol:
                continue
            rev = parts[i_rev]
            if "criteria provided," not in rev or "conflicting" in rev.lower():
                continue
            sig = parts[i_sig]
            if sig in ("Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"):
                lbl = 1
            elif sig in ("Benign", "Likely benign", "Benign/Likely benign"):
                lbl = 0
            else:
                continue
            m = P_MISSENSE_RE.search(parts[i_name])
            if m is None:
                continue
            r3_s, pos_s, a3_s = m.groups()
            r1, a1 = AA3_TO_1.get(r3_s), AA3_TO_1.get(a3_s)
            if r1 is None or a1 is None or r1 == a1:
                continue
            pos0 = int(pos_s) - 1
            if pos0 < 0:
                continue
            for rec in by_symbol[sym]:
                seq = rec["hg38_full_aa"]
                if pos0 < len(seq) and seq[pos0] == r1 and pos0 in rec["pos_to_core"]:
                    ci = rec["pos_to_core"][pos0]
                    ai = AA_TO_IDX[a1]
                    key = (ci, ai)
                    vstr = f"{r1}{pos0+1}{a1}"
                    prev = matched_by_gene[rec["gene_id"]].get(key)
                    if prev is None:
                        matched_by_gene[rec["gene_id"]][key] = (lbl, vstr, r1)
                    elif prev[0] != lbl:
                        matched_by_gene[rec["gene_id"]][key] = (-1, vstr, r1)
                    break

    path_by_shard: Dict[str, List[Tuple[dict, List[Tuple[int, int, int, str]]]]] = defaultdict(list)
    for gid, d in matched_by_gene.items():
        p_vars = [(ci, AA_TO_IDX[r1], ai, vstr) for (ci, ai), (lbl, vstr, r1) in sorted(d.items()) if lbl == 1]
        if p_vars:
            rec = by_gid[gid]
            path_by_shard[rec["shard"]].append((rec, p_vars))

    cpd_jobs = []
    for sname, items in sorted(path_by_shard.items()):
        for s_i in range(0, len(items), 12):
            cpd_jobs.append({
                "data_dir": str(data_dir),
                "esm_k4_dir": str(esm_k4_dir),
                "shard": sname,
                "items": items[s_i:s_i + 12],
            })

    print(f"Prepared {len(lco_jobs)} LCO chunks ({g_counter} test genes) and {len(cpd_jobs)} CPD chunks ({time.time()-t0:.1f}s)", flush=True)

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(args.r3_ckpt, args.r4_ckpt, args.aeon_src),
    ) as pool:
        print("=== Running PART 2: Leave-Carrier-Out & Depth-Gated CPD Audit ===", flush=True)
        full_all, full_unseen, gated_all, gated_unseen, lco_car_all, lco_car_unseen = [], [], [], [], [], []
        for idx_c, cres in enumerate(pool.imap_unordered(_cpd_shard_worker, cpd_jobs), 1):
            full_all.extend(cres["full_all"])
            full_unseen.extend(cres["full_unseen"])
            gated_all.extend(cres["gated_all"])
            gated_unseen.extend(cres["gated_unseen"])
            lco_car_all.extend(cres["lco_car_all"])
            lco_car_unseen.extend(cres["lco_car_unseen"])
            if idx_c % 25 == 0 or idx_c == len(cpd_jobs):
                print(f"  [CPD] {idx_c}/{len(cpd_jobs)} chunks | cpds_found={len(full_all)} ({time.time()-t0:.1f}s)", flush=True)

        cpd_audit = {
            "full_alignment_baseline": {
                "all_splits": summarize_delta_array(np.array(full_all, dtype=np.float64)),
                "unseen_lt30pct": summarize_delta_array(np.array(full_unseen, dtype=np.float64)),
            },
            "eta_ij_depth_gated": {
                "all_splits": summarize_delta_array(np.array(gated_all, dtype=np.float64)),
                "unseen_lt30pct": summarize_delta_array(np.array(gated_unseen, dtype=np.float64)),
            },
            "leave_carrier_taxa_out": {
                "all_splits": summarize_delta_array(np.array(lco_car_all, dtype=np.float64)),
                "unseen_lt30pct": summarize_delta_array(np.array(lco_car_unseen, dtype=np.float64)),
            },
        }
        print("CPD AUDIT COMPLETE:", json.dumps(cpd_audit, indent=2, allow_nan=False), flush=True)

        print("=== Running PART 1: 1,129-Gene Held-Out LCO Eq. (S9)/(S11) Decomposition ===", flush=True)
        tot_pi_delta, tot_1body_rho, tot_1body_med, tot_pi_valid = 0.0, 0.0, 0.0, 0
        n_genes_done, n_pos_total, n_pos_dyn_med, n_pos_dyn_rho = 0, 0, 0, 0
        w_cherry_lco: List[float] = []
        for lres in pool.imap_unordered(_lco_shard_chunk_worker, lco_jobs):
            n_genes_done += lres["n_genes"]
            tot_pi_delta += lres["tot_pi_delta"]
            tot_1body_rho += lres["tot_1body_rho"]
            tot_1body_med += lres["tot_1body_med"]
            tot_pi_valid += lres["tot_pi_valid"]
            n_pos_total += lres["n_pos_total"]
            n_pos_dyn_med += lres["n_pos_dyn_med"]
            n_pos_dyn_rho += lres["n_pos_dyn_rho"]
            w_cherry_lco.extend(lres["w_cherry_lco"])
            if n_genes_done % 150 < 15 or n_genes_done == g_counter:
                print(
                    f"  [LCO 1129] {n_genes_done}/{g_counter} | tot={tot_pi_delta:+.1f} | 1body_med={tot_1body_med:+.1f} | "
                    f"dyn={tot_pi_delta - tot_1body_med:+.1f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    w_lco_arr = np.array(w_cherry_lco, dtype=np.float64)
    w_lco_nz = w_lco_arr[np.abs(w_lco_arr) > 1e-12]
    raw_doc = {
        "elapsed_sec": round(time.time() - t0, 2),
        "r4_ckpt": args.r4_ckpt,
        "n_genes_done": n_genes_done,
        "tot_pi_valid": tot_pi_valid,
        "tot_pi_delta": tot_pi_delta,
        "tot_1body_rho": tot_1body_rho,
        "tot_1body_med": tot_1body_med,
        "n_pos_total": n_pos_total,
        "n_pos_dyn_med": n_pos_dyn_med,
        "n_pos_dyn_rho": n_pos_dyn_rho,
        "W_cherry_heldout_lco": {
            "n_events": int(w_lco_arr.size),
            "mean_nats": float(np.mean(w_lco_arr)),
            "median_nats": float(np.median(w_lco_arr)),
            "frac_positive": float(np.mean(w_lco_arr > 0.0)),
            "wilcoxon_p": float(wilcoxon(w_lco_nz).pvalue),
            "ttest_p": float(ttest_1samp(w_lco_arr, 0.0).pvalue),
        },
        "cpd_audit": cpd_audit,
    }
    if args.raw_cache:
        write_strict_json_atomic(raw_doc, Path(args.raw_cache))
        print(f"SAVED raw cache to {args.raw_cache} in {raw_doc['elapsed_sec']}s", flush=True)

    if args.out_path:
        if args.eval_sparsej_json and Path(args.eval_sparsej_json).is_file():
            ov_res = json.loads(Path(args.eval_sparsej_json).read_text(encoding="utf-8"))
            locked_total_lco = float(ov_res["part2_test_corpus_and_sim"]["rung4_leave_clade_out_path_integral"]["test_lco_pi_delta_vs_r3_total_nats"])
        else:
            locked_total_lco = tot_pi_delta
        out = assemble_final_payload(raw_doc, locked_total_lco)
        write_strict_json_atomic(out, Path(args.out_path))
        print("=== M3 PARALLEL V2 AUDIT COMPLETE ===", flush=True)
        print(json.dumps(out, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
