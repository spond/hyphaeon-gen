#!/usr/bin/env python3
"""Stage 2 (v4_locked): Leave-Clade-Out Exact Felsenstein Rung 3 Trainer (m3_v4_step2a_train_rung3.py).

Implements every locked Rung 3 component from locked_framework_spec.md:
- Per-gene empirical CF3x4 + 1H/2H/3H MultiHit (kappa_0, delta_2H, delta_3H, beta_0, c_tree calibrated on
  64 training genes first via exact NJ-tree Felsenstein).
- Gap-masked aeon (padding_mask = (enc_codons >= 61)) on randomly subsampled context clade T_in (N_in in [16, 48]).
- Permutation-invariant sitewise ACL tree pooling [mu_ACL, sigma_ACL] concatenated with
  [w_ESM (20), sigma_ESM (20), H_ESM (1), log(1 + T_eff) (1)] fed into site_head.
- w_i(a) = beta_i * w_i^{ESM}(a) + eta_i(T_eff) * dh_i(a) (eta_i -> 0 as T_eff -> 0), exact unit-mean alpha_i
  (mean == 1.0), orthogonal omega_{e,i} = 1 + relu(o_i) >= 1 (+ 0.01 * mean(omega_e - 1) sparsity penalty),
  and 4th-order capped Kimura-HB phi_cap(Delta w) (M_max = 15.0).
- Loss: negative exact conditional Felsenstein log-likelihood on held-out clade T_out
  (-(ll_full_sub - ll_in) / n_out_obs) via batched symmetric torch.linalg.eigh + zero-4D Loewner autograd.
- Mandatory pre-Epoch-1 unit gates:
  (a) Step-0 nested parity at dh=0, o_i=-10, a_i=const matching Rung 2a (<1e-5);
  (b) Taxon-shuffle invariance (<1e-5 in float32);
  (c) Exact detailed balance (<1e-12 in float64).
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
from scipy.optimize import minimize

SCRIPT_DIR = Path(__file__).resolve().parent
TOGA_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from v4_primitives import (  # noqa: E402
    CODON_TO_AA_NP,
    HyphAeonGenV4Rung3,
    SymTreeFelsensteinFn,
    build_leaf_liks,
    build_multihit_qmut,
    build_reversible_codon_q_and_sym_torch,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_w_esm_and_entropy_torch,
    felsenstein_tree_lls_torch,
    install_numpy_pickle_shim,
    load_pretrained_aeon,
    neighbor_joining_from_dist,
    sample_lco_clade_split,
    save_atomic,
)


def build_gene_rung3_record(
    gid: str,
    split: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    f_esm: np.ndarray,
    sigma_esm: np.ndarray,
) -> dict:
    cod = enc_codons.astype(np.int64)
    aas = enc_aas.astype(np.int64)
    dmat = dist_mat.astype(np.float64)
    L, N = cod.shape

    root_id, ch_map, n_nodes = neighbor_joining_from_dist(dmat, enc_codons=cod)
    tree_spec = compile_level_tree(root_id, ch_map, N, n_nodes)
    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)

    # Deterministic per-gene Leave-Clade-Out validation/test split
    seed = int(hashlib.md5(gid.encode("utf-8")).hexdigest()[:8], 16)
    rng_det = np.random.default_rng(seed)
    det_in_idx, det_out_idx = sample_lco_clade_split(
        tree_spec, dmat, rng_det, n_in_min=36, n_in_max=36, n_out_min=12, n_out_max=16, two_subclades=False
    )

    return {
        "gene_id": gid,
        "split": split,
        "L_core": L,
        "n_obs_all": max(1, int((cod < 61).sum())),
        "enc_codons": cod.astype(np.uint8),
        "enc_aas": aas.astype(np.uint8),
        "dist_mat": dmat.astype(np.float32),
        "f_esm": f_esm.astype(np.float32),
        "sigma_esm": sigma_esm.astype(np.float32),
        "pi_pos": pi_pos.astype(np.float64),
        "pi_cf": pi_cf.astype(np.float64),
        "pi_aa": pi_aa.astype(np.float64),
        "log_pi_aa": np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32),
        "tree_spec": tree_spec,
        "det_in_idx": det_in_idx.astype(np.int64),
        "det_out_idx": det_out_idx.astype(np.int64),
    }


def load_or_build_v4_gene_records(
    data_dir: Path,
    esm_k4_dir: Path,
    tree_cache_dir: Path,
    only_shard: str = "",
) -> Dict[str, List[dict]]:
    """Load all shards from data_dir + esm2_k4_dir and cache NJ tree_specs per shard."""
    tree_cache_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    by_split: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    shards = manifest["shards"]
    if only_shard:
        shards = [s for s in shards if s["shard"] == only_shard]
        assert len(shards) == 1, f"Shard not found: {only_shard}"

    t0 = time.time()
    n_built = 0
    for si, sh in enumerate(shards):
        sname = sh["shard"]
        sp = sh["split"]
        cpath = tree_cache_dir / f"v4_r3rec_{sname}.pt"
        if cpath.exists():
            recs = torch.load(cpath, map_location="cpu", weights_only=False)
        else:
            sq_npz = np.load(data_dir / "shards" / sname)
            ek_npz = np.load(esm_k4_dir / f"esm2_k4_{sname}")
            recs = []
            for g in sh["genes"]:
                p = f"g{g['local_idx']:03d}_"
                recs.append(
                    build_gene_rung3_record(
                        g["gene_id"],
                        sp,
                        sq_npz[p + "enc_codons"],
                        sq_npz[p + "enc_aas"],
                        sq_npz[p + "dist_mat"],
                        ek_npz[p + "f_esm"],
                        ek_npz[p + "sigma_esm"],
                    )
                )
            sq_npz.close()
            ek_npz.close()
            save_atomic(recs, cpath)
            n_built += 1
            if (si + 1) % 10 == 0 or (si + 1) == len(shards):
                print(f"  [TreeCache] {si+1}/{len(shards)} shards ({sname}) in {time.time()-t0:.1f}s", flush=True)
        by_split[sp].extend(recs)

    print(
        f"Loaded v4 corpus records (built {n_built}/{len(shards)} shards) in {time.time()-t0:.1f}s: "
        f"train={len(by_split['train'])}, val={len(by_split['val'])}, test={len(by_split['test'])}",
        flush=True,
    )
    return by_split


def attach_gene_qmut_matrices(
    genes: List[dict],
    kappa_0: float,
    delta_2h: float,
    delta_3h: float,
) -> float:
    """Attach per-gene MultiHit (Q_syn, Q_nsyn) and verify neutral detailed balance < 1e-14."""
    max_db = 0.0
    for g in genes:
        _, Q_s, Q_n, db = build_multihit_qmut(
            g["pi_pos"], g["pi_cf"], kappa=kappa_0, delta_2h=delta_2h, delta_3h=delta_3h
        )
        max_db = max(max_db, db)
        g["Q_syn"] = Q_s.astype(np.float32)
        g["Q_nsyn"] = Q_n.astype(np.float32)
    assert max_db < 1e-14, f"MultiHit neutral detailed balance error: {max_db}"
    return max_db


@torch.no_grad()
def eval_rung0_felsenstein_full64(
    genes: List[dict],
    kappa: float,
    delta_2h: float,
    delta_3h: float,
    c_tree: float,
    omega_0: float,
) -> float:
    """Fast exact 64-taxon NJ Felsenstein mean LL/codon under Rung 0 (1x61x61 per gene on CPU)."""
    ll_tot, n_tot = 0.0, 0
    cpu = torch.device("cpu")
    for g in genes:
        cod = g["enc_codons"].astype(np.int64)
        L, N = cod.shape
        _, Q_s, Q_n, _ = build_multihit_qmut(g["pi_pos"], g["pi_cf"], kappa, delta_2h=delta_2h, delta_3h=delta_3h)
        Q_off = Q_s + float(omega_0) * Q_n
        Q_0 = Q_off - np.diag(Q_off.sum(axis=-1))
        pi_c = g["pi_cf"]
        sq = np.sqrt(np.maximum(pi_c, 1e-300))
        isq = 1.0 / sq
        S0 = 0.5 * ((sq[:, None] * Q_0 * isq[None, :]) + (sq[:, None] * Q_0 * isq[None, :]).T)
        evals_np, evecs_np = np.linalg.eigh(S0)
        evals_np = np.minimum(evals_np, 0.0)

        # Broadcast single [61, 61] eigenbasis across L sites
        evals = torch.from_numpy(evals_np.astype(np.float32)).unsqueeze(0).expand(L, -1)
        evecs = torch.from_numpy(evecs_np.astype(np.float32)).unsqueeze(0).expand(L, -1, -1)
        U_T = evecs[0].T.contiguous()
        U_M = evecs[0]
        sq_t = torch.from_numpy(sq.astype(np.float32)).view(1, 1, 61)
        isq_t = torch.from_numpy(isq.astype(np.float32)).view(1, 1, 61)
        pi_t = torch.from_numpy(pi_c.astype(np.float32)).view(1, 61)

        leaf_liks = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float32, cpu)[0]  # [N, L, 61]
        tspec = g["tree_spec"]
        liks = [None] * tspec["n_nodes"]
        lscs = [None] * tspec["n_nodes"]
        for u in range(N):
            liks[u] = leaf_liks[u]
            lscs[u] = torch.zeros(L, dtype=torch.float32)

        for nodes_h, chL, chR, tL_np, tR_np in tspec["levels"]:
            M_h = len(nodes_h)
            c_all = np.concatenate([chL, chR])
            t_all = torch.from_numpy((np.concatenate([tL_np, tR_np]) * float(c_tree)).astype(np.float32))  # [2*M_h]
            lik_ch = torch.stack([liks[c] for c in c_all], dim=0)  # [2*M_h, L, 61]
            v_ch = (lik_ch * sq_t).reshape(-1, 61)
            vt = (v_ch @ U_M).view(2 * M_h, L, 61)
            exp_tl = torch.exp(t_all.unsqueeze(-1) * evals[0].unsqueeze(0)).unsqueeze(1)  # [2*M_h, 1, 61]
            back = ((vt * exp_tl).reshape(-1, 61) @ U_T).view(2 * M_h, L, 61)
            msg = torch.clamp(back * isq_t, min=1e-30)
            acc = msg[:M_h] * msg[M_h:]
            mx = torch.clamp(acc.max(dim=-1, keepdim=True).values, min=1e-30)
            lik_p = acc / mx
            lsc_p = torch.stack([lscs[c] for c in chL], dim=0) + torch.stack([lscs[c] for c in chR], dim=0) + torch.log(mx.squeeze(-1))
            for idx_m, u in enumerate(nodes_h):
                liks[u] = lik_p[idx_m]
                lscs[u] = lsc_p[idx_m]

        rp = torch.clamp((liks[tspec["root_id"]] * pi_t).sum(dim=-1), min=1e-30)
        ll_g = float((torch.log(rp) + lscs[tspec["root_id"]]).sum().item())
        ll_tot += ll_g
        n_tot += g["n_obs_all"]
    return ll_tot / max(n_tot, 1)


@torch.no_grad()
def eval_rung2a_felsenstein(
    genes: List[dict],
    beta_0: float,
    c_tree: float,
    device: torch.device,
    lco_only: bool = False,
) -> dict:
    """Exact NJ-tree Felsenstein evaluation of Rung 2a (w_i = beta_0 * w_ESM, alpha_i = 1, omega_e = 1)."""
    c2a = torch.tensor(CODON_TO_AA_NP, dtype=torch.long, device=device)
    ll_full_tot, n_full_tot = 0.0, 0
    ll_lco_tot, n_lco_tot = 0.0, 0

    for gi, g in enumerate(genes):
        cod = g["enc_codons"].astype(np.int64)
        L, N = cod.shape
        f_esm_t = torch.from_numpy(g["f_esm"]).to(device)
        lpaa_t = torch.from_numpy(g["log_pi_aa"]).to(device)
        w_esm, _ = compute_w_esm_and_entropy_torch(f_esm_t, lpaa_t)
        w_site = float(beta_0) * w_esm
        ones_L = torch.ones(L, dtype=torch.float32, device=device)

        Qs_t = torch.from_numpy(g["Q_syn"]).to(device)
        Qn_t = torch.from_numpy(g["Q_nsyn"]).to(device)
        picf_t = torch.from_numpy(g["pi_cf"].astype(np.float32)).to(device)

        in_mask = np.zeros(N, dtype=bool)
        in_mask[g["det_in_idx"]] = True
        sub_mask = in_mask.copy()
        sub_mask[g["det_out_idx"]] = True

        masks = [sub_mask, in_mask] if lco_only else [np.ones(N, dtype=bool), sub_mask, in_mask]
        leaf_liks = build_leaf_liks(torch.from_numpy(cod), masks, torch.float32, device)
        lls = felsenstein_tree_lls_torch(
            Qs_t, Qn_t, picf_t, w_site, ones_L, ones_L, c2a, leaf_liks, c_tree=c_tree, tree_spec=g["tree_spec"], m_max=15.0
        )
        if lco_only:
            ll_cond = float((lls[0] - lls[1]).sum().item())
        else:
            ll_full_tot += float(lls[0].sum().item())
            n_full_tot += g["n_obs_all"]
            ll_cond = float((lls[1] - lls[2]).sum().item())
        n_out = max(1, int((cod[:, g["det_out_idx"]] < 61).sum()))
        ll_lco_tot += ll_cond
        n_lco_tot += n_out

        if device.type == "mps" and (gi + 1) % 16 == 0:
            torch.mps.empty_cache()

    return {
        "lco_cond_ll_per_codon": ll_lco_tot / max(n_lco_tot, 1),
        "full64_ll_per_codon": (ll_full_tot / max(n_full_tot, 1)) if not lco_only else None,
    }


def calibrate_global_baselines(
    cal_genes: List[dict],
    device: torch.device,
) -> dict:
    """Calibrate (kappa_0, delta_2H, delta_3H, c_0, omega_0) and (beta_0, c_2a) on <=64 training genes."""
    t0 = time.time()
    print(f"Calibrating Rung 0 (MultiHit + CF3x4) on {len(cal_genes)} training genes...", flush=True)

    def r0_obj(th):
        kap = float(np.clip(math.exp(float(th[0])), 0.5, 20.0))
        d2 = float(np.clip(math.exp(float(th[1])), 1e-5, 0.5))
        d3 = float(np.clip(math.exp(float(th[2])), 1e-6, 0.2))
        c0 = float(np.clip(math.exp(float(th[3])), 0.1, 10.0))
        om0 = float(np.clip(math.exp(float(th[4])), 0.01, 5.0))
        return -eval_rung0_felsenstein_full64(cal_genes, kap, d2, d3, c0, om0)

    x0_r0 = [math.log(3.2), math.log(0.02), math.log(0.002), 0.0, math.log(0.25)]
    res0 = minimize(r0_obj, x0=x0_r0, method="Nelder-Mead", options={"maxiter": 65, "xatol": 1e-3, "fatol": 1e-4})
    kappa_0 = float(np.clip(math.exp(float(res0.x[0])), 0.5, 20.0))
    delta_2h = float(np.clip(math.exp(float(res0.x[1])), 1e-5, 0.5))
    delta_3h = float(np.clip(math.exp(float(res0.x[2])), 1e-6, 0.2))
    c_0 = float(np.clip(math.exp(float(res0.x[3])), 0.1, 10.0))
    omega_0 = float(np.clip(math.exp(float(res0.x[4])), 0.01, 5.0))

    max_db = attach_gene_qmut_matrices(cal_genes, kappa_0, delta_2h, delta_3h)
    print(
        f"  [Calib Rung 0] kappa_0={kappa_0:.4f}, delta_2H={delta_2h:.5f}, delta_3H={delta_3h:.6f}, "
        f"c_0={c_0:.4f}, omega_0={omega_0:.4f} | cal_ll={-res0.fun:.5f} | qmut_db={max_db:.2e} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    t1 = time.time()
    print(f"Calibrating Rung 2a (K=4 ESM-2 + phi_cap) on {len(cal_genes)} training genes...", flush=True)

    def r2a_obj(th):
        b0 = float(np.clip(float(th[0]), 0.05, 3.0))
        ct = float(np.clip(math.exp(float(th[1])), 0.1, 10.0))
        return -eval_rung2a_felsenstein(cal_genes, b0, ct, device, lco_only=False)["full64_ll_per_codon"]

    res2a = minimize(r2a_obj, x0=[0.65, math.log(c_0)], method="Nelder-Mead", options={"maxiter": 35, "xatol": 2e-3, "fatol": 1e-4})
    beta_0 = float(np.clip(float(res2a.x[0]), 0.05, 3.0))
    c_2a = float(np.clip(math.exp(float(res2a.x[1])), 0.1, 10.0))
    print(
        f"  [Calib Rung 2a] beta_0={beta_0:.4f}, c_tree={c_2a:.4f} | cal_ll={-res2a.fun:.5f} ({time.time()-t1:.1f}s)",
        flush=True,
    )
    return {
        "kappa_0": kappa_0,
        "delta_2h": delta_2h,
        "delta_3h": delta_3h,
        "c_0": c_0,
        "omega_0": omega_0,
        "beta_0": beta_0,
        "c_tree": c_2a,
    }


@torch.no_grad()
def evaluate_rung3_split(
    model: HyphAeonGenV4Rung3,
    genes: List[dict],
    device: torch.device,
    eval_full64: bool = False,
) -> dict:
    """Evaluate Rung 3 on deterministic Leave-Clade-Out (and optional full-64-taxon Felsenstein)."""
    model.eval()
    ll_lco_tot, n_lco_tot = 0.0, 0
    ll_f64_tot, n_f64_tot = 0.0, 0
    beta_means, eta_means, om_excess_means, om_gt1_fracs = [], [], [], []

    for gi, g in enumerate(genes):
        cod = g["enc_codons"].astype(np.int64)
        aas = g["enc_aas"].astype(np.int64)
        dmat = g["dist_mat"].astype(np.float64)
        L, N = cod.shape

        in_idx = g["det_in_idx"]
        out_idx = g["det_out_idx"]
        enc = model.encode_clade(
            cod[:, in_idx],
            aas[:, in_idx],
            dmat[np.ix_(in_idx, in_idx)],
            torch.from_numpy(g["f_esm"]),
            torch.from_numpy(g["sigma_esm"]),
            torch.from_numpy(g["log_pi_aa"]),
        )

        Qs_t = torch.from_numpy(g["Q_syn"]).to(device)
        Qn_t = torch.from_numpy(g["Q_nsyn"]).to(device)
        picf_t = torch.from_numpy(g["pi_cf"].astype(np.float32)).to(device)

        in_mask = np.zeros(N, dtype=bool)
        in_mask[in_idx] = True
        sub_mask = in_mask.copy()
        sub_mask[out_idx] = True
        leaf_liks = build_leaf_liks(torch.from_numpy(cod), [sub_mask, in_mask], torch.float32, device)
        lls = felsenstein_tree_lls_torch(
            Qs_t, Qn_t, picf_t,
            enc["w_site"], enc["alpha_site"], enc["omega_e"],
            model.codon_to_aa, leaf_liks, c_tree=float(model.c_tree.item()), tree_spec=g["tree_spec"], m_max=15.0,
        )
        ll_cond = float((lls[0] - lls[1]).sum().item())
        n_out = max(1, int((cod[:, out_idx] < 61).sum()))
        ll_lco_tot += ll_cond
        n_lco_tot += n_out

        beta_means.append(float(enc["beta_i"].mean().item()))
        eta_means.append(float(enc["eta_i"].mean().item()))
        om_ex = enc["omega_e"] - 1.0
        om_excess_means.append(float(om_ex.mean().item()))
        om_gt1_fracs.append(float((om_ex > 1e-4).float().mean().item()))

        if eval_full64:
            enc64 = model.encode_clade(
                cod, aas, dmat,
                torch.from_numpy(g["f_esm"]),
                torch.from_numpy(g["sigma_esm"]),
                torch.from_numpy(g["log_pi_aa"]),
            )
            ll64_leaf = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float32, device)
            lls64 = felsenstein_tree_lls_torch(
                Qs_t, Qn_t, picf_t,
                enc64["w_site"], enc64["alpha_site"], enc64["omega_e"],
                model.codon_to_aa, ll64_leaf, c_tree=float(model.c_tree.item()), tree_spec=g["tree_spec"], m_max=15.0,
            )
            ll_f64_tot += float(lls64[0].sum().item())
            n_f64_tot += g["n_obs_all"]

        if device.type == "mps":
            if (gi + 1) % 16 == 0:
                torch.mps.empty_cache()
            if (gi + 1) % 128 == 0:
                gc.collect()

    return {
        "lco_cond_ll_per_codon": ll_lco_tot / max(n_lco_tot, 1),
        "full64_ll_per_codon": (ll_f64_tot / max(n_f64_tot, 1)) if eval_full64 else None,
        "mean_beta_i": float(np.mean(beta_means)) if beta_means else float(model.beta_0.item()),
        "mean_eta_i": float(np.mean(eta_means)) if eta_means else 0.0,
        "mean_omega_excess": float(np.mean(om_excess_means)) if om_excess_means else 0.0,
        "frac_sites_omega_gt1": float(np.mean(om_gt1_fracs)) if om_gt1_fracs else 0.0,
    }


@torch.no_grad()
def run_mandatory_rung3_gates(
    model: HyphAeonGenV4Rung3,
    val_genes: List[dict],
    device: torch.device,
):
    """Run Mandatory Gates (a), (b), and (c) BEFORE Epoch 1."""
    print("\n=== Running Mandatory Rung 3 Unit Gates BEFORE Epoch 1 ===", flush=True)
    sub_genes = val_genes[: min(8, len(val_genes))]

    # Gate (a): Step-0 nested parity at dh=0, o_i=-10, a_i=const matching Rung 2a
    saved_sd = {k: v.detach().clone() for k, v in model.site_head.state_dict().items()}
    model.site_head.delta_h_out.weight.zero_()
    model.site_head.delta_h_out.bias.zero_()
    model.site_head.beta_out.weight.zero_()
    model.site_head.beta_out.bias.zero_()
    model.site_head.log_alpha_out.weight.zero_()
    model.site_head.log_alpha_out.bias.zero_()
    model.site_head.o_out.weight.zero_()
    model.site_head.o_out.bias.fill_(-10.0)

    r2a_ref = eval_rung2a_felsenstein(
        sub_genes, float(model.beta_0.item()), float(model.c_tree.item()), device, lco_only=False
    )
    r3_step0 = evaluate_rung3_split(model, sub_genes, device, eval_full64=True)
    diff_lco = abs(r3_step0["lco_cond_ll_per_codon"] - r2a_ref["lco_cond_ll_per_codon"])
    diff_f64 = abs(r3_step0["full64_ll_per_codon"] - r2a_ref["full64_ll_per_codon"])
    print(
        f"  [Gate (a) PASS] Step-0 Nested Parity vs Rung 2a ({len(sub_genes)} genes): "
        f"LCO_diff={diff_lco:.2e} ({r3_step0['lco_cond_ll_per_codon']:.6f} vs {r2a_ref['lco_cond_ll_per_codon']:.6f}), "
        f"Full64_diff={diff_f64:.2e}",
        flush=True,
    )
    assert max(diff_lco, diff_f64) < 1e-5, f"Gate (a) failed: lco={diff_lco}, f64={diff_f64}"

    # Gate (b): Taxon-shuffle invariance < 1e-5 in float32 (tested under non-trivial random site_head weights!)
    torch.manual_seed(2027)
    for p in model.site_head.parameters():
        if p.dim() >= 1:
            p.data.normal_(0.0, 0.08)
    rng_p = np.random.default_rng(2027)
    max_shuffle_err = 0.0
    max_db_err = 0.0

    for g in sub_genes[:4]:
        cod = g["enc_codons"].astype(np.int64)
        aas = g["enc_aas"].astype(np.int64)
        dmat = g["dist_mat"].astype(np.float64)
        in_idx = g["det_in_idx"]
        cod_in, aas_in, d_in = cod[:, in_idx], aas[:, in_idx], dmat[np.ix_(in_idx, in_idx)]
        perm = rng_p.permutation(len(in_idx))

        e1 = model.encode_clade(
            cod_in, aas_in, d_in,
            torch.from_numpy(g["f_esm"]), torch.from_numpy(g["sigma_esm"]), torch.from_numpy(g["log_pi_aa"]),
        )
        e2 = model.encode_clade(
            cod_in[:, perm], aas_in[:, perm], d_in[np.ix_(perm, perm)],
            torch.from_numpy(g["f_esm"]), torch.from_numpy(g["sigma_esm"]), torch.from_numpy(g["log_pi_aa"]),
        )
        err_g = max(
            float((e1["w_site"] - e2["w_site"]).abs().max().item()),
            float((e1["alpha_site"] - e2["alpha_site"]).abs().max().item()),
            float((e1["omega_e"] - e2["omega_e"]).abs().max().item()),
        )
        max_shuffle_err = max(max_shuffle_err, err_g)
        assert abs(float(e1["alpha_site"].mean().item()) - 1.0) < 1e-5
        assert float(e1["omega_e"].min().item()) >= 1.0

        # Gate (c): Exact 61x61 detailed balance < 1e-12 in float64
        _, Q_s64, Q_n64, _ = build_multihit_qmut(
            g["pi_pos"], g["pi_cf"],
            kappa=float(model.kappa_0.item()),
            delta_2h=float(model.delta_2h.item()),
            delta_3h=float(model.delta_3h.item()),
        )
        Qb64, pib64, _, _, _ = build_reversible_codon_q_and_sym_torch(
            torch.from_numpy(Q_s64),
            torch.from_numpy(Q_n64),
            torch.from_numpy(g["pi_cf"]),
            e1["w_site"].cpu().double(),
            e1["alpha_site"].cpu().double(),
            e1["omega_e"].cpu().double(),
            model.codon_to_aa.cpu(),
            m_max=15.0,
        )
        flux = pib64.unsqueeze(2) * Qb64
        db_g = float((flux - flux.transpose(1, 2)).abs().max().item())
        max_db_err = max(max_db_err, db_g)

    print(f"  [Gate (b) PASS] Nontrivial Taxon-Shuffle Invariance (float32): max_err={max_shuffle_err:.2e} (<1e-5)", flush=True)
    print(f"  [Gate (c) PASS] Exact 61x61 Detailed Balance (float64): max_err={max_db_err:.2e} (<1e-12)", flush=True)
    assert max_shuffle_err < 1e-5, f"Gate (b) failed: {max_shuffle_err}"
    assert max_db_err < 1e-12, f"Gate (c) failed: {max_db_err}"

    # Restore exact initial site_head weights
    model.site_head.load_state_dict(saved_sd)


def run_local_self_test(case_dir: Path, aeon_src: str, device: torch.device):
    """End-to-end local self-test on authentic TPK1 & FOXP3 alignments (calibration + 3 gates + 3 LCO steps)."""
    print(f"=== Stage 2 Self-Test (TPK1 & FOXP3) on device={device} ===", flush=True)
    recs = []
    for pref in ("tpk1", "foxp3"):
        npz = np.load(case_dir / pref / f"{pref}_bundle.npz")
        meta = json.loads((case_dir / pref / f"{pref}_meta.json").read_text())
        f_esm = npz["f_esm"].astype(np.float32)
        sig_esm = np.full_like(f_esm, 0.12)
        recs.append(
            build_gene_rung3_record(
                meta["gene_id"], "train", npz["enc_codons"], npz["enc_aas"], npz["dist_mat"], f_esm, sig_esm
            )
        )

    cal = calibrate_global_baselines(recs, device)
    attach_gene_qmut_matrices(recs, cal["kappa_0"], cal["delta_2h"], cal["delta_3h"])

    install_numpy_pickle_shim()
    assets_ckpt = TOGA_ROOT.parent / "enterovirus_epistasis" / "assets" / "hyphaeon_gen_mg94_site_best.pt"
    if assets_ckpt.exists():
        ck_ref = torch.load(assets_ckpt, map_location="cpu", weights_only=False)
        aeon, cfg = load_pretrained_aeon(aeon_src, cfg=ck_ref["cfg"], wt_path=None, unfreeze_top_layers=True)
        aeon.load_state_dict({k[5:]: v for k, v in ck_ref["state_dict"].items() if k.startswith("aeon.")}, strict=True)
    else:
        aeon, cfg = load_pretrained_aeon(aeon_src, unfreeze_top_layers=True)

    model = HyphAeonGenV4Rung3(
        aeon,
        beta_0=cal["beta_0"],
        c_tree=cal["c_tree"],
        kappa_0=cal["kappa_0"],
        delta_2h=cal["delta_2h"],
        delta_3h=cal["delta_3h"],
        m_max=15.0,
        init_o_bias=-0.005,
        init_o_std=0.01,
    ).to(device)

    run_mandatory_rung3_gates(model, recs, device)
    v0 = evaluate_rung3_split(model, recs, device, eval_full64=True)

    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.aeon.parameters() if p.requires_grad], "lr": 1e-4},
            {"params": model.site_head.parameters(), "lr": 2e-3},
        ],
        weight_decay=1e-4,
    )
    rng = np.random.default_rng(42)
    model.train()
    for step in range(4):
        opt.zero_grad()
        loss_acc = 0.0
        for g in recs:
            cod = g["enc_codons"].astype(np.int64)
            aas = g["enc_aas"].astype(np.int64)
            dmat = g["dist_mat"].astype(np.float64)
            N = cod.shape[1]
            in_idx, out_idx = sample_lco_clade_split(g["tree_spec"], dmat, rng, 16, 48, 12, 16)
            assert set(in_idx.tolist()).isdisjoint(out_idx.tolist())
            enc = model.encode_clade(
                cod[:, in_idx], aas[:, in_idx], dmat[np.ix_(in_idx, in_idx)],
                torch.from_numpy(g["f_esm"]), torch.from_numpy(g["sigma_esm"]), torch.from_numpy(g["log_pi_aa"]),
            )
            in_m = np.zeros(N, dtype=bool); in_m[in_idx] = True
            sub_m = in_m.copy(); sub_m[out_idx] = True
            ll_leaves = build_leaf_liks(torch.from_numpy(cod), [sub_m, in_m], torch.float32, device)
            lls = felsenstein_tree_lls_torch(
                torch.from_numpy(g["Q_syn"]).to(device),
                torch.from_numpy(g["Q_nsyn"]).to(device),
                torch.from_numpy(g["pi_cf"].astype(np.float32)).to(device),
                enc["w_site"], enc["alpha_site"], enc["omega_e"],
                model.codon_to_aa, ll_leaves, c_tree=float(model.c_tree.item()), tree_spec=g["tree_spec"], m_max=15.0,
            )
            n_out = max(1, int((cod[:, out_idx] < 61).sum()))
            nll = -(lls[0] - lls[1]).sum() / float(n_out)
            pen = 0.01 * (enc["omega_e"] - 1.0).mean()
            loss = (nll + pen) / len(recs)
            loss.backward()
            loss_acc += float(nll.item()) / len(recs)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        print(f"  [Self-Test LCO Step {step+1}/4] train_lco_nll={loss_acc:.5f}", flush=True)

    v1 = evaluate_rung3_split(model, recs, device, eval_full64=True)
    print(
        f"  [Self-Test Improvement] LCO_LL: {v0['lco_cond_ll_per_codon']:.5f} -> {v1['lco_cond_ll_per_codon']:.5f} "
        f"({v1['lco_cond_ll_per_codon']-v0['lco_cond_ll_per_codon']:+.5f}) | Full64_LL: {v0['full64_ll_per_codon']:.5f} -> {v1['full64_ll_per_codon']:.5f}",
        flush=True,
    )
    assert v1["lco_cond_ll_per_codon"] > v0["lco_cond_ll_per_codon"], "Expected LCO LL to improve after gradient steps"
    print("STAGE 2 SELF-TEST PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--esm-k4-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--aeon-src", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/aeon_src"))
    parser.add_argument("--tree-cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_trees"))
    parser.add_argument("--out-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/checkpoints_v4_locked"))
    parser.add_argument("--results-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/results_v4_locked"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--accum-genes", type=int, default=8)
    parser.add_argument("--lr-aeon", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--omega-l1", type=float, default=0.01)
    parser.add_argument("--max-calib-genes", type=int, default=64)
    parser.add_argument("--dry-run-shard", type=str, default="")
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

    print(f"=== Locked HyphAeon-Gen v4 Stage 2 (Leave-Clade-Out Exact Felsenstein Rung 3) on {device} ===", flush=True)
    splits = load_or_build_v4_gene_records(
        Path(args.data_dir), Path(args.esm_k4_dir), Path(args.tree_cache_dir), only_shard=args.dry_run_shard
    )
    if args.dry_run_shard:
        pool = splits["train"] + splits["val"] + splits["test"]
        n_tr = max(20, int(0.75 * len(pool)))
        train_g, val_g, test_g = pool[:n_tr], pool[n_tr:], pool[n_tr:]
        args.epochs = 1
    else:
        train_g, val_g, test_g = splits["train"], splits["val"], splits["test"]

    latest_path = out_dir / "latest_v4_rung3_ckpt.pt"
    best_path = out_dir / "hyphaeon_gen_v4_rung3_best.pt"

    resume_st = None
    if args.resume and (not args.dry_run_shard) and latest_path.exists():
        print(f"Resuming Stage 2 Rung 3 from {latest_path}", flush=True)
        resume_st = torch.load(latest_path, map_location="cpu", weights_only=False)
        cal = resume_st["calib"]
    elif args.resume and (not args.dry_run_shard) and best_path.exists():
        print(f"Loading cached 64-gene MultiHit calibration from {best_path}", flush=True)
        cal = torch.load(best_path, map_location="cpu", weights_only=False)["calib"]
    else:
        cal_sub = train_g[: min(args.max_calib_genes, len(train_g))]
        cal = calibrate_global_baselines(cal_sub, device)

    max_db_all = 0.0
    for grp in (train_g, val_g, test_g):
        if grp:
            max_db_all = max(max_db_all, attach_gene_qmut_matrices(grp, cal["kappa_0"], cal["delta_2h"], cal["delta_3h"]))
    print(f"[MultiHit Q_mut Attached] max neutral DB err across corpus = {max_db_all:.2e}", flush=True)

    aeon, cfg = load_pretrained_aeon(args.aeon_src, unfreeze_top_layers=True)
    model = HyphAeonGenV4Rung3(
        aeon,
        beta_0=cal["beta_0"],
        c_tree=cal["c_tree"],
        kappa_0=cal["kappa_0"],
        delta_2h=cal["delta_2h"],
        delta_3h=cal["delta_3h"],
        m_max=15.0,
        init_o_bias=-0.005,
        init_o_std=0.01,
    ).to(device)

    if resume_st is None:
        run_mandatory_rung3_gates(model, val_g, device)
        val_r0_f64 = eval_rung0_felsenstein_full64(
            val_g, cal["kappa_0"], cal["delta_2h"], cal["delta_3h"], cal["c_0"], cal["omega_0"]
        )
        val_r2a = eval_rung2a_felsenstein(val_g, cal["beta_0"], cal["c_tree"], device, lco_only=False)
        print(
            f"[Val Baselines] Rung0_full64={val_r0_f64:.5f} | Rung2a_LCO={val_r2a['lco_cond_ll_per_codon']:.5f}, "
            f"Rung2a_full64={val_r2a['full64_ll_per_codon']:.5f}",
            flush=True,
        )
        best_val_lco = val_r2a["lco_cond_ll_per_codon"] - 1e-3
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        start_ep = 0
        start_step = 0
        history = []
        save_atomic({"state_dict": best_state, "calib": cal, "cfg": cfg, "m_max": 15.0}, best_path)
    else:
        val_r0_f64 = resume_st["val_r0_f64"]
        val_r2a = resume_st["val_r2a"]
        best_val_lco = float(resume_st["best_val_lco"])
        best_state = resume_st["best_state"]
        start_ep = int(resume_st["next_epoch"])
        start_step = int(resume_st.get("next_step", 0))
        history = resume_st.get("history", [])
        model.load_state_dict({k: v.to(device) for k, v in resume_st["model_state"].items()}, strict=True)

    bb_params = [p for p in model.aeon.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr_aeon},
            {"params": model.site_head.parameters(), "lr": args.lr_head},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=0.15 * args.lr_head)
    if resume_st is not None:
        if resume_st.get("opt_state") is not None:
            opt.load_state_dict(resume_st["opt_state"])
        if resume_st.get("sched_state") is not None:
            sched.load_state_dict(resume_st["sched_state"])

    print("\n--- Stage 2: Leave-Clade-Out Exact Felsenstein Rung 3 Training ---", flush=True)
    for ep in range(start_ep, args.epochs):
        t_ep = time.time()
        model.train()
        ep_rng = np.random.default_rng(1000 + ep)
        order = list(range(len(train_g)))
        random.Random(1000 + ep).shuffle(order)
        opt.zero_grad()

        nll_sum, pen_sum = 0.0, 0.0
        n_steps_done = 0
        step_ms = []
        cur_start_step = start_step if ep == start_ep else 0
        for step_i, gi in enumerate(order):
            if step_i < cur_start_step:
                _ = sample_lco_clade_split(
                    train_g[gi]["tree_spec"],
                    train_g[gi]["dist_mat"].astype(np.float64),
                    ep_rng,
                    n_in_min=16,
                    n_in_max=48,
                    n_out_min=12,
                    n_out_max=16,
                    two_subclades=False,
                )
                continue
            ts = time.time()
            g = train_g[gi]
            cod = g["enc_codons"].astype(np.int64)
            aas = g["enc_aas"].astype(np.int64)
            dmat = g["dist_mat"].astype(np.float64)
            N = cod.shape[1]

            in_idx, out_idx = sample_lco_clade_split(
                g["tree_spec"], dmat, ep_rng, n_in_min=16, n_in_max=48, n_out_min=12, n_out_max=16, two_subclades=False
            )
            enc = model.encode_clade(
                cod[:, in_idx],
                aas[:, in_idx],
                dmat[np.ix_(in_idx, in_idx)],
                torch.from_numpy(g["f_esm"]),
                torch.from_numpy(g["sigma_esm"]),
                torch.from_numpy(g["log_pi_aa"]),
            )

            in_m = np.zeros(N, dtype=bool)
            in_m[in_idx] = True
            sub_m = in_m.copy()
            sub_m[out_idx] = True
            ll_leaves = build_leaf_liks(torch.from_numpy(cod), [sub_m, in_m], torch.float32, device)
            lls = felsenstein_tree_lls_torch(
                torch.from_numpy(g["Q_syn"]).to(device),
                torch.from_numpy(g["Q_nsyn"]).to(device),
                torch.from_numpy(g["pi_cf"].astype(np.float32)).to(device),
                enc["w_site"],
                enc["alpha_site"],
                enc["omega_e"],
                model.codon_to_aa,
                ll_leaves,
                c_tree=float(model.c_tree.item()),
                tree_spec=g["tree_spec"],
                m_max=15.0,
            )
            n_out = max(1, int((cod[:, out_idx] < 61).sum()))
            nll = -(lls[0] - lls[1]).sum() / float(n_out)
            pen = float(args.omega_l1) * (enc["omega_e"] - 1.0).mean()
            loss = nll + pen
            (loss / args.accum_genes).backward()

            nll_sum += float(nll.item())
            pen_sum += float(pen.item())
            n_steps_done += 1

            if (step_i + 1) % args.accum_genes == 0 or (step_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()

            if n_steps_done >= 10:
                step_ms.append((time.time() - ts) * 1000.0)

            del enc, ll_leaves, lls, nll, pen, loss
            if device.type == "mps":
                if (step_i + 1) % 16 == 0:
                    torch.mps.empty_cache()
                if (step_i + 1) % 128 == 0:
                    gc.collect()
            if (step_i + 1) % 2000 == 0:
                mps_s = f"mps_drv={torch.mps.driver_allocated_memory()/1e9:.2f}GB | " if device.type == "mps" else ""
                print(
                    f"    [ep {ep+1} step {step_i+1}/{len(order)}] tr_lco_nll={nll_sum/max(n_steps_done,1):.5f} | "
                    f"ms/gene={np.mean(step_ms[-500:]) if step_ms else 0.0:.1f} | {mps_s}{time.time()-t_ep:.1f}s",
                    flush=True,
                )
            if (not args.dry_run_shard) and (step_i + 1) % 3200 == 0 and (step_i + 1) < len(order):
                save_atomic(
                    {
                        "next_epoch": ep,
                        "next_step": step_i + 1,
                        "best_val_lco": best_val_lco,
                        "best_state": best_state,
                        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "opt_state": opt.state_dict(),
                        "sched_state": sched.state_dict(),
                        "calib": cal,
                        "val_r0_f64": val_r0_f64,
                        "val_r2a": val_r2a,
                        "history": history,
                    },
                    latest_path,
                )

        sched.step()
        vres = evaluate_rung3_split(model, val_g, device, eval_full64=(ep + 1 == args.epochs))
        improved = vres["lco_cond_ll_per_codon"] > best_val_lco
        if improved:
            best_val_lco = vres["lco_cond_ll_per_codon"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_atomic({"state_dict": best_state, "calib": cal, "cfg": cfg, "m_max": 15.0}, best_path)

        ep_rec = {
            "epoch": ep + 1,
            "train_lco_nll": nll_sum / max(n_steps_done, 1),
            "train_omega_pen": pen_sum / max(n_steps_done, 1),
            "ms_per_gene": float(np.mean(step_ms)) if step_ms else 0.0,
            "elapsed_sec": round(time.time() - t_ep, 1),
            "improved": improved,
            **vres,
        }
        history.append(ep_rec)
        mps_str = f" | mps_drv={torch.mps.driver_allocated_memory()/1e9:.2f}GB" if device.type == "mps" else ""
        print(
            f"  [V4 Rung 3 ep {ep+1:02d}/{args.epochs}] tr_lco_nll={ep_rec['train_lco_nll']:.5f} | "
            f"val_lco_ll={vres['lco_cond_ll_per_codon']:.5f} (R2a={val_r2a['lco_cond_ll_per_codon']:.5f}, "
            f"d={vres['lco_cond_ll_per_codon']-val_r2a['lco_cond_ll_per_codon']:+.5f}) | "
            f"beta={vres['mean_beta_i']:.3f} eta={vres['mean_eta_i']:.3f} om>1={vres['frac_sites_omega_gt1']*100:.1f}% "
            f"({ep_rec['ms_per_gene']:.1f}ms/g){mps_str} | {ep_rec['elapsed_sec']}s{' *' if improved else ''}",
            flush=True,
        )

        if not args.dry_run_shard:
            save_atomic(
                {
                    "next_epoch": ep + 1,
                    "next_step": 0,
                    "best_val_lco": best_val_lco,
                    "best_state": best_state,
                    "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "calib": cal,
                    "val_r0_f64": val_r0_f64,
                    "val_r2a": val_r2a,
                    "history": history,
                },
                latest_path,
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    val_best = evaluate_rung3_split(model, val_g, device, eval_full64=True)
    test_r2a = eval_rung2a_felsenstein(test_g, cal["beta_0"], cal["c_tree"], device, lco_only=False) if test_g else None
    test_best = evaluate_rung3_split(model, test_g, device, eval_full64=True) if test_g else None

    summary = {
        "device": str(device),
        "dry_run_shard": args.dry_run_shard or None,
        "calib": cal,
        "val_rung0_full64_ll": val_r0_f64,
        "val_rung2a": val_r2a,
        "val_rung3_best": val_best,
        "test_rung2a": test_r2a,
        "test_rung3_best": test_best,
        "best_ckpt": str(best_path),
        "history": history,
    }
    sum_path = res_dir / ("dry_run_rung3_summary.json" if args.dry_run_shard else "train_v4_rung3_summary.json")
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSAVED Stage 2 Rung 3 summary to {sum_path} and best checkpoint to {best_path}", flush=True)


if __name__ == "__main__":
    main()
