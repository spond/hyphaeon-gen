#!/usr/bin/env python3
"""Audit and export the emergent biophysical chemistry learned by Rung 4 (Sparse-J) interaction
parameters (u_{i,r}(a), m_{ij,r}, g_{ij}, rho_i, and 20x20 contact potentials J_{ij}(a,b)) across
all 100 unseen (<30%-ID) mammalian test proteins.

Writes strict JSON to paper/data/rung4_learned_chemistry.json for manuscript analysis and Figure 5.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = PAPER_DIR.parent if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir() else (PAPER_DIR.parent / "hyphaeon-gen")
ROOT = REPO_ROOT.parent

for _p in (SCRIPTS_DIR, REPO_ROOT / "src"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _paper_contracts import dump_strict_json, preflight_require_paths  # noqa: E402
from hyphaeon_gen.inference import load_hyphaeon_gen  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    AA_ORDER,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    neighbor_joining_from_dist,
)
from hyphaeon_gen.sparsej import tighten_candidate_graph  # noqa: E402


def _extract_sister_cherries(children_map: dict, n_leaves: int, dmat: np.ndarray):
    cherries = []
    for _u, chs in children_map.items():
        leaves = [int(v) for v, _bl in chs if int(v) < n_leaves]
        if len(leaves) == 2:
            ti, tj = leaves[0], leaves[1]
            if ti > tj:
                ti, tj = tj, ti
            cherries.append((ti, tj, float(max(dmat[ti, tj], 1e-5))))
    return sorted(cherries)

# Standard published biophysical amino-acid property scales across AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
BIOPHYSICAL_SCALES: Dict[str, np.ndarray] = {
    "charge_pH7": np.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    "isoelectric_pI": np.array([6.00, 5.07, 2.77, 3.22, 5.48, 5.97, 7.59, 6.02, 9.74, 5.98, 5.74, 5.41, 6.30, 5.65, 10.76, 5.68, 5.60, 5.96, 5.89, 5.66]),
    "hydrophobicity_KD": np.array([1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]),
    "polarity_Grantham": np.array([8.1, 5.5, 13.0, 12.3, 5.2, 9.0, 10.4, 5.2, 11.3, 4.9, 5.7, 11.6, 8.0, 10.5, 10.5, 9.2, 8.6, 5.9, 5.4, 6.2]),
    "volume_Zamyatnin": np.array([88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6]),
    "aromaticity": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
    "beta_sheet_ChouFasman": np.array([0.83, 1.19, 0.54, 0.37, 1.38, 0.75, 0.87, 1.60, 0.74, 1.30, 1.05, 0.89, 0.55, 1.10, 0.93, 0.75, 1.19, 1.70, 1.37, 1.47]),
    "alpha_helix_ChouFasman": np.array([1.42, 0.70, 1.01, 1.51, 1.13, 0.57, 1.00, 1.08, 1.16, 1.21, 1.45, 0.67, 0.57, 1.11, 0.98, 0.77, 0.83, 1.06, 1.08, 0.69]),
}

CHEM_GROUPS = [
    ("Positive (+)", "KR"),
    ("Negative (-)", "DE"),
    ("Polar", "NQSTH"),
    ("Small/Turn", "AGP"),
    ("Cys", "C"),
    ("Aliphatic", "ILVM"),
    ("Aromatic", "FWY"),
]


def _group_indices(chars: str) -> List[int]:
    return [AA_ORDER.index(c) for c in chars]


def _submatrix_mean(J: np.ndarray, g1: List[int], g2: List[int], off_diag_only: bool = False) -> float:
    vals = [float(J[a, b]) for a in g1 for b in g2 if (not off_diag_only or a != b)]
    return float(np.mean(vals)) if vals else 0.0


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    ext_root = Path(os.environ.get("HYPHAEON_PAPER_EXTERNAL_ROOT", str(ROOT)))
    ov_dir = ext_root / "hyphaeon_gen_toga" / "results_v4_overnight"
    m2_dir = ext_root / "hyphaeon_gen_toga" / "v4_overnight" / "m2"
    preflight_require_paths(
        [
            ("eval_100gene", ov_dir / "eval_100gene_phylo_baselines.json"),
            ("test100_bundle", m2_dir / "toga_test100_bundle.npz"),
        ],
        script_name="export_rung4_learned_chemistry.py",
        note="Pre-computed paper/data/rung4_learned_chemistry.json is checked into paper/data/.",
    )

    dev_str = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    loaded = load_hyphaeon_gen(device=dev_str)
    device = loaded["device"]
    r3_model, r4_head, r4_cfg = loaded["r3_model"], loaded["r4_head"], loaded["r4_cfg"]

    rank = int(r4_cfg.get("rank", 4))
    # 1. Direct inspection of u_proj [rank, 20, node_in_dim] & edge_mlp/gate_out weights
    u_w = r4_head.epi_head.u_proj.weight.detach().cpu().numpy().reshape(rank, 20, -1)
    u_b = r4_head.epi_head.u_proj.bias.detach().cpu().numpy().reshape(rank, 20)
    weight_block_norms = []
    for r in range(rank):
        entry = {
            "channel_1based": r + 1,
            "phylo_mean_mu_384": float(np.linalg.norm(u_w[r, :, :384])),
            "phylo_spread_s_384": float(np.linalg.norm(u_w[r, :, 384:768])),
            "esm2_prior_w0_20": float(np.linalg.norm(u_w[r, :, 768:788])),
            "esm2_clade_spread_sigma_20": float(np.linalg.norm(u_w[r, :, 788:808])),
            "entropy_and_depth_2": float(np.linalg.norm(u_w[r, :, 808:810])),
            "bias_20": float(np.linalg.norm(u_b[r])),
        }
        if u_w.shape[2] > 810:
            entry["rung3_eq_and_purity_42"] = float(np.linalg.norm(u_w[r, :, 810:]))
        weight_block_norms.append(entry)

    # Effective linear sensitivity of gate_out(edge_mlp) wrt the trailing 6 scalar pair features
    em_layers = [m for m in r4_head.epi_head.edge_mlp if hasattr(m, "weight")]
    em_eff = em_layers[0].weight.detach().cpu().numpy()
    for lyr in em_layers[1:]:
        em_eff = lyr.weight.detach().cpu().numpy() @ em_eff
    go_w = r4_head.epi_head.gate_out.weight.detach().cpu().numpy()[0]
    feat_names = ["esm2_contact_prob", "is_local_backbone", "log1p_seq_sep", "aeon_coevo_z", "phylo_apc_z", "esm2_clade_sigma"]
    col0 = em_eff.shape[1] - len(feat_names)
    gate_edge_feat_linear_proxy = {
        nm: float(np.dot(go_w, em_eff[:, col0 + fi])) for fi, nm in enumerate(feat_names)
    }

    b100 = json.loads((ov_dir / "eval_100gene_phylo_baselines.json").read_text())
    z100 = np.load(m2_dir / "toga_test100_bundle.npz", allow_pickle=True)

    J_lr_hiC_sum = np.zeros((20, 20), dtype=np.float64)
    J_lr_coevo_sum = np.zeros((20, 20), dtype=np.float64)
    J_lr_all_sum = np.zeros((20, 20), dtype=np.float64)
    J_loc_sum = np.zeros((20, 20), dtype=np.float64)
    n_lr_hiC, n_lr_coevo, n_lr_all, n_loc = 0, 0, 0, 0

    # Also track fitness-weighted realization across observed natural residue pairs (a_i, a_j)!
    obs_pair_J_sum = np.zeros((20, 20), dtype=np.float64)
    obs_pair_cnt = np.zeros((20, 20), dtype=np.float64)

    u_all = []
    alpha_lr, alpha_hiC, alpha_loc = [], [], []
    chan_fro_lr = np.zeros(rank, dtype=np.float64)
    chan_fro_hiC = np.zeros(rank, dtype=np.float64)
    chan_fro_loc = np.zeros(rank, dtype=np.float64)
    J_by_chan_hiC = np.zeros((rank, 20, 20), dtype=np.float64)
    J_by_chan_lr = np.zeros((rank, 20, 20), dtype=np.float64)
    J_by_chan_loc = np.zeros((rank, 20, 20), dtype=np.float64)
    ef_active_list, ef_zero_list = [], []
    rho_by_deg: List[Tuple[int, float, float]] = []

    # Per-edge biophysical bilinear regression across all active 3D contacts (C_esm >= 0.30):
    # Does J_e(a, b) reward charge complementarity (-q_a q_b), hydrophobic packing (+h_a h_b),
    # steric volume compensation (-v_a v_b), aromatic pairing, etc.?
    prop_vecs_centered = {}
    for pk, pv in BIOPHYSICAL_SCALES.items():
        v0 = pv - np.mean(pv)
        prop_vecs_centered[pk] = v0 / max(float(np.linalg.norm(v0)), 1e-12)

    edge_prop_loadings_hiC: Dict[str, List[float]] = {pk: [] for pk in BIOPHYSICAL_SCALES}
    edge_prop_loadings_loc: Dict[str, List[float]] = {pk: [] for pk in BIOPHYSICAL_SCALES}

    # Off-diagonal complementarity vs homotypic score per edge (e.g. salt bridge K/R-D/E minus like-charge clash)
    POS = _group_indices("KR")
    NEG = _group_indices("DE")
    HYD = _group_indices("ILVFM")
    ARO = _group_indices("FWY")
    SML = _group_indices("AGS")
    POL = _group_indices("NQST")

    edge_salt_minus_clash_hiC: List[float] = []
    edge_hydro_minus_polarclash_hiC: List[float] = []
    edge_steric_bulky_small_minus_bulky_bulky_hiC: List[float] = []

    w_cherry_by_chan = np.zeros(rank, dtype=np.float64)
    w_cherry_pos_by_chan = np.zeros(rank, dtype=np.float64)
    n_w_cherry_tot = 0
    w_cherry_regimes: Dict[str, List[float]] = {
        "charge_compensating_opposite_dq": [],
        "charge_parallel_same_dq": [],
        "volume_compensating_opposite_dv": [],
        "volume_parallel_same_dv": [],
        "hydrophobicity_coupled_same_dh": [],
        "hydrophobicity_opposing_dh": [],
        "3d_contacts_C_ge_030": [],
        "coevolving_long_range_z_ge_2": [],
        "local_backbone_sep_le_2": [],
    }

    for g in b100["per_gene"]:
        bidx = int(g["bundle_idx"])
        p = f"g{bidx:03d}_"
        cod = z100[p + "enc_codons"].astype(np.int64)
        aas = z100[p + "enc_aas"].astype(np.int64)
        dmat = z100[p + "dist_mat"].astype(np.float64)
        f_esm = z100[p + "f_esm"].astype(np.float32)
        sig_esm = z100[p + "sigma_esm"].astype(np.float32)
        e_s, e_d, e_r, e_f = z100[p + "edge_src"], z100[p + "edge_dst"], z100[p + "edge_rev"], z100[p + "edge_feat"]

        L = cod.shape[0]
        es_p, ed_p, er_p, ef_p, _, _ = tighten_candidate_graph(
            L, e_s, e_d, e_r, e_f,
            k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
            k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
            coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
        )
        _, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
        enc = r3_model.encode_clade(
            cod, aas, dmat,
            torch.from_numpy(f_esm).to(device),
            torch.from_numpy(sig_esm).to(device),
            torch.from_numpy(np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32)).to(device),
        )
        pi_site_t = compute_equilibrium_aa_marginal_torch(
            enc["w_site"], torch.from_numpy(pi_cf.astype(np.float32)).to(device), r3_model.codon_to_aa
        )
        hout = r4_head(
            enc["site_feat"],
            torch.from_numpy(es_p.astype(np.int64)).to(device),
            torch.from_numpy(ed_p.astype(np.int64)).to(device),
            torch.from_numpy(ef_p.astype(np.float32)).to(device),
            pi_site=pi_site_t,
            w_site=enc["w_site"],
        )
        u_fac = hout["u_fac"].cpu().numpy().astype(np.float64)
        ae = hout["alpha_e"].cpu().numpy().astype(np.float64)
        rho_np = hout["rho_i"].cpu().numpy().astype(np.float64)
        deg_np = hout["deg_active_i"].cpu().numpy().astype(np.int64)
        sum_fro_site = hout["sum_fro_i"].cpu().numpy().astype(np.float64)
        for ii in range(L):
            rho_by_deg.append((int(deg_np[ii]), float(sum_fro_site[ii]), float(rho_np[ii])))

        u_all.append(u_fac[deg_np > 0])
        wt_aa = aas[:, 0]
        _, ch_map_nj, _ = neighbor_joining_from_dist(dmat, enc_codons=cod)
        cherries_nj = _extract_sister_cherries(ch_map_nj, cod.shape[1], dmat)
        active_for_cherries = []

        for ei in range(len(es_p)):
            si, dj = int(es_p[ei]), int(ed_p[ei])
            if si >= dj:
                continue
            eb = int(er_p[ei])
            a_sym = 0.5 * (ae[ei] + ae[eb])
            ef_row = ef_p[ei]
            c_prob = float(ef_row[0])
            z_co = max(float(ef_row[3]), float(ef_row[4])) * 5.0
            sep = abs(si - dj)
            if np.all(a_sym == 0.0):
                ef_zero_list.append(ef_row)
                continue
            ef_active_list.append(ef_row)
            Jc = np.array([
                0.5 * a_sym[r] * (np.outer(u_fac[si, r], u_fac[dj, r]) + np.outer(u_fac[dj, r], u_fac[si, r]))
                for r in range(rank)
            ])
            Jc_dir = np.array([a_sym[r] * np.outer(u_fac[si, r], u_fac[dj, r]) for r in range(rank)])
            active_for_cherries.append((si, dj, Jc_dir, c_prob, z_co, sep))
            Jtot = Jc.sum(axis=0)

            if sep >= 5 and int(wt_aa[si]) < 20 and int(wt_aa[dj]) < 20:
                ai_w, aj_w = int(wt_aa[si]), int(wt_aa[dj])
                obs_pair_J_sum[ai_w, aj_w] += float(Jtot[ai_w, aj_w])
                obs_pair_J_sum[aj_w, ai_w] += float(Jtot[aj_w, ai_w])
                obs_pair_cnt[ai_w, aj_w] += 1.0
                obs_pair_cnt[aj_w, ai_w] += 1.0

            if sep <= 2:
                J_loc_sum += Jtot
                n_loc += 1
                alpha_loc.append(a_sym)
                J_by_chan_loc += Jc
                chan_fro_loc += np.linalg.norm(Jc, axis=(1, 2)) ** 2
                for pk, pv_n in prop_vecs_centered.items():
                    edge_prop_loadings_loc[pk].append(float(pv_n @ Jtot @ pv_n))
            elif sep >= 5:
                J_lr_all_sum += Jtot
                n_lr_all += 1
                alpha_lr.append(a_sym)
                J_by_chan_lr += Jc
                chan_fro_lr += np.linalg.norm(Jc, axis=(1, 2)) ** 2
                if z_co >= 2.0:
                    J_lr_coevo_sum += Jtot
                    n_lr_coevo += 1
                if c_prob >= 0.30:
                    J_lr_hiC_sum += Jtot
                    n_lr_hiC += 1
                    alpha_hiC.append(a_sym)
                    J_by_chan_hiC += Jc
                    chan_fro_hiC += np.linalg.norm(Jc, axis=(1, 2)) ** 2
                    for pk, pv_n in prop_vecs_centered.items():
                        edge_prop_loadings_hiC[pk].append(float(pv_n @ Jtot @ pv_n))
                    salt = _submatrix_mean(Jtot, POS, NEG)
                    clash = 0.5 * (_submatrix_mean(Jtot, POS, POS) + _submatrix_mean(Jtot, NEG, NEG))
                    edge_salt_minus_clash_hiC.append(salt - clash)
                    hyd_p = _submatrix_mean(Jtot, HYD, HYD)
                    hyd_c = _submatrix_mean(Jtot, HYD, POS + NEG)
                    edge_hydro_minus_polarclash_hiC.append(hyd_p - hyd_c)
                    bs_comp = _submatrix_mean(Jtot, ARO, SML)
                    bb_clash = _submatrix_mean(Jtot, ARO, ARO)
                    edge_steric_bulky_small_minus_bulky_bulky_hiC.append(bs_comp - bb_clash)

        q_sc = BIOPHYSICAL_SCALES["charge_pH7"]
        v_sc = BIOPHYSICAL_SCALES["volume_Zamyatnin"]
        h_sc = BIOPHYSICAL_SCALES["hydrophobicity_KD"]
        for ti, tj, _ in cherries_nj:
            ax_c, ay_c = aas[:, ti], aas[:, tj]
            for si, dj, Jc_dir, c_p, z_c, sp_len in active_for_cherries:
                axi, ayi, axj, ayj = int(ax_c[si]), int(ay_c[si]), int(ax_c[dj]), int(ay_c[dj])
                if axi < 20 and ayi < 20 and axj < 20 and ayj < 20 and axi != ayi and axj != ayj:
                    wc = 0.5 * (Jc_dir[:, axi, axj] + Jc_dir[:, ayi, ayj] - Jc_dir[:, axi, ayj] - Jc_dir[:, ayi, axj])
                    wtot = float(wc.sum())
                    w_cherry_by_chan += wc
                    w_cherry_pos_by_chan += (wc > 0.0).astype(np.float64)
                    n_w_cherry_tot += 1

                    dqi, dqj = float(q_sc[ayi] - q_sc[axi]), float(q_sc[ayj] - q_sc[axj])
                    dvi, dvj = float(v_sc[ayi] - v_sc[axi]), float(v_sc[ayj] - v_sc[axj])
                    dhi, dhj = float(h_sc[ayi] - h_sc[axi]), float(h_sc[ayj] - h_sc[axj])
                    if dqi * dqj < -0.05:
                        w_cherry_regimes["charge_compensating_opposite_dq"].append(wtot)
                    elif dqi * dqj > 0.05:
                        w_cherry_regimes["charge_parallel_same_dq"].append(wtot)
                    if dvi * dvj < -400.0:
                        w_cherry_regimes["volume_compensating_opposite_dv"].append(wtot)
                    elif dvi * dvj > 400.0:
                        w_cherry_regimes["volume_parallel_same_dv"].append(wtot)
                    if dhi * dhj > 1.0:
                        w_cherry_regimes["hydrophobicity_coupled_same_dh"].append(wtot)
                    elif dhi * dhj < -1.0:
                        w_cherry_regimes["hydrophobicity_opposing_dh"].append(wtot)
                    if sp_len <= 2:
                        w_cherry_regimes["local_backbone_sep_le_2"].append(wtot)
                    elif sp_len >= 5:
                        if c_p >= 0.30:
                            w_cherry_regimes["3d_contacts_C_ge_030"].append(wtot)
                        if z_c >= 2.0:
                            w_cherry_regimes["coevolving_long_range_z_ge_2"].append(wtot)

    z100.close()

    u_cat = np.concatenate(u_all, axis=0)
    alpha_lr_arr = np.array(alpha_lr, dtype=np.float64)
    alpha_hiC_arr = np.array(alpha_hiC, dtype=np.float64)
    alpha_loc_arr = np.array(alpha_loc, dtype=np.float64)

    J_hi = J_lr_hiC_sum / max(n_lr_hiC, 1)
    J_co = J_lr_coevo_sum / max(n_lr_coevo, 1)
    J_lr = J_lr_all_sum / max(n_lr_all, 1)
    J_lc = J_loc_sum / max(n_loc, 1)

    fro_lr_share = chan_fro_lr / max(float(chan_fro_lr.sum()), 1e-12)
    fro_hiC_share = chan_fro_hiC / max(float(chan_fro_hiC.sum()), 1e-12)
    fro_loc_share = chan_fro_loc / max(float(chan_fro_loc.sum()), 1e-12)

    channels_out = []
    for r in range(rank):
        U = u_cat[:, r, :]
        u_mean = U.mean(axis=0)
        M_r = (U.T @ U) / len(U)
        ev, evec = np.linalg.eigh(M_r)
        top_v = evec[:, -1]
        if float(np.dot(top_v, u_mean)) < 0.0:
            top_v = -top_v
        pc2_v = evec[:, -2]

        Jcr = J_by_chan_hiC[r] / max(n_lr_hiC, 1)
        jev, jevec = np.linalg.eigh(Jcr)
        idx_max = int(np.argmax(np.abs(jev)))
        jv = jevec[:, idx_max]
        if float(np.dot(jv, top_v)) < 0.0:
            jv = -jv

        channels_out.append({
            "channel_1based": r + 1,
            "energy_share_lr_all": float(fro_lr_share[r]),
            "energy_share_3d_contact_hiC": float(fro_hiC_share[r]),
            "energy_share_local_backbone": float(fro_loc_share[r]),
            "alpha_mean_3d_contact": float(alpha_hiC_arr[:, r].mean()),
            "alpha_frac_pos_3d_contact": float((alpha_hiC_arr[:, r] > 0).mean()),
            "alpha_mean_lr_all": float(alpha_lr_arr[:, r].mean()),
            "alpha_frac_pos_lr_all": float((alpha_lr_arr[:, r] > 0).mean()),
            "alpha_mean_local_backbone": float(alpha_loc_arr[:, r].mean()),
            "alpha_frac_pos_local_backbone": float((alpha_loc_arr[:, r] > 0).mean()),
            "site_basis_pc1_variance_frac": float(ev[-1] / max(float(ev.sum()), 1e-12)),
            "site_basis_pc2_variance_frac": float(ev[-2] / max(float(ev.sum()), 1e-12)),
            "mean_u_profile": [float(x) for x in u_mean.tolist()],
            "site_pc1_profile": [float(x) for x in top_v.tolist()],
            "site_pc2_profile": [float(x) for x in pc2_v.tolist()],
            "contact_dominant_eigval": float(jev[idx_max]),
            "contact_dominant_eigvec": [float(x) for x in jv.tolist()],
            "corr_site_pc1_with_biophysics": {
                pk: float(pearsonr(top_v, pv)[0]) for pk, pv in BIOPHYSICAL_SCALES.items()
            },
            "corr_contact_eigvec_with_biophysics": {
                pk: float(pearsonr(jv, pv)[0]) for pk, pv in BIOPHYSICAL_SCALES.items()
            },
        })

    # Spectral decomposition of mean 20x20 3D contact matrix J_hi
    ew_hi, ev_hi = np.linalg.eigh(J_hi)
    ord_hi = np.argsort(np.abs(ew_hi))[::-1]
    contact_eigenmodes = []
    for k_i in range(6):
        idx = int(ord_hi[k_i])
        vec = ev_hi[:, idx]
        contact_eigenmodes.append({
            "rank": k_i + 1,
            "eigenvalue": float(ew_hi[idx]),
            "mode_type": "homotypic_attraction" if ew_hi[idx] > 0 else "heterotypic_complementarity",
            "eigenvector": [float(x) for x in vec.tolist()],
            "biophysical_pearson_r": {pk: float(pearsonr(vec, pv)[0]) for pk, pv in BIOPHYSICAL_SCALES.items()},
        })

    # 7x7 Biophysical Group Block Matrix on 3D Contacts vs Local Backbone
    g_names = [nm for nm, _ in CHEM_GROUPS]
    g_idxs = [_group_indices(chs) for _, chs in CHEM_GROUPS]
    block_7x7_hiC = [[_submatrix_mean(J_hi, g1, g2) for g2 in g_idxs] for g1 in g_idxs]
    block_7x7_loc = [[_submatrix_mean(J_lc, g1, g2) for g2 in g_idxs] for g1 in g_idxs]

    def summarize_edge_rule(arr_list: List[float]) -> dict:
        arr = np.array(arr_list, dtype=np.float64)
        return {
            "n_contacts": int(arr.size),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "frac_positive": float(np.mean(arr > 0.0)),
        }

    pairs_hi = sorted(
        [(float(J_hi[a, b]), f"{AA_ORDER[a]}-{AA_ORDER[b]}") for a in range(20) for b in range(a, 20)],
        reverse=True,
    )

    # Attenuation rho_i summary by active degree bin
    rho_arr = np.array(rho_by_deg, dtype=np.float64)
    rho_summary = {
        "deg_0_uncoupled_mean_rho": float(np.mean(rho_arr[rho_arr[:, 0] == 0, 2])),
        "deg_1_to_3_mean_rho": float(np.mean(rho_arr[(rho_arr[:, 0] >= 1) & (rho_arr[:, 0] <= 3), 2])),
        "deg_4_to_7_mean_rho": float(np.mean(rho_arr[(rho_arr[:, 0] >= 4) & (rho_arr[:, 0] <= 7), 2])),
        "deg_ge_8_hub_mean_rho": float(np.mean(rho_arr[rho_arr[:, 0] >= 8, 2])),
        "pearson_r_rho_vs_sum_fro": float(pearsonr(rho_arr[rho_arr[:, 0] > 0, 1], rho_arr[rho_arr[:, 0] > 0, 2])[0]),
    }

    payload = {
        "schema": "hyphaeon_rung4_learned_chemistry_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "aa_order": AA_ORDER,
        "n_unseen_test_genes": len(b100["per_gene"]),
        "n_coupled_sites": int(u_cat.shape[0]),
        "edge_counts": {
            "active_long_range_sep_ge_5": n_lr_all,
            "active_3d_contacts_C_ge_030": n_lr_hiC,
            "active_coevolving_z_ge_2": n_lr_coevo,
            "active_local_backbone_sep_le_2": n_loc,
            "pruned_zero_edges": len(ef_zero_list),
            "pruned_fraction": float(len(ef_zero_list) / max(len(ef_zero_list) + len(ef_active_list), 1)),
        },
        "edge_gate_selection": {
            "feature_names": feat_names,
            "mean_active_edge_features": [float(x) for x in np.mean(ef_active_list, axis=0).tolist()],
            "mean_pruned_edge_features": [float(x) for x in np.mean(ef_zero_list, axis=0).tolist()],
            "gate_linear_sensitivity_proxy": gate_edge_feat_linear_proxy,
        },
        "u_proj_input_block_weight_norms": weight_block_norms,
        "rho_attenuation_by_coupling_load": rho_summary,
        "channels": channels_out,
        "mean_20x20_3d_contact_J": [[float(x) for x in row] for row in J_hi.tolist()],
        "mean_20x20_coevo_J": [[float(x) for x in row] for row in J_co.tolist()],
        "mean_20x20_long_range_J": [[float(x) for x in row] for row in J_lr.tolist()],
        "mean_20x20_local_backbone_J": [[float(x) for x in row] for row in J_lc.tolist()],
        "wt_observed_3d_pair_mean_J": float(np.sum(obs_pair_J_sum) / max(float(np.sum(obs_pair_cnt)), 1.0)),
        "chem_group_names": g_names,
        "chem_group_members": [chs for _, chs in CHEM_GROUPS],
        "block_7x7_3d_contact_J": block_7x7_hiC,
        "block_7x7_local_backbone_J": block_7x7_loc,
        "contact_eigenmodes": contact_eigenmodes,
        "per_contact_physical_rules": {
            "salt_bridge_minus_like_charge_clash": summarize_edge_rule(edge_salt_minus_clash_hiC),
            "hydrophobic_packing_minus_buried_charge_clash": summarize_edge_rule(edge_hydro_minus_polarclash_hiC),
            "bulky_small_steric_comp_minus_bulky_clash": summarize_edge_rule(edge_steric_bulky_small_minus_bulky_bulky_hiC),
            "per_edge_bilinear_property_quadratic_forms_3d_contacts": {
                pk: summarize_edge_rule(vals) for pk, vals in edge_prop_loadings_hiC.items()
            },
            "per_edge_bilinear_property_quadratic_forms_local_backbone": {
                pk: summarize_edge_rule(vals) for pk, vals in edge_prop_loadings_loc.items()
            },
        },
        "top_15_favorable_3d_pairs": [{"pair": p, "mean_J_nats": v} for v, p in pairs_hi[:15]],
        "top_15_clashing_3d_pairs": [{"pair": p, "mean_J_nats": v} for v, p in pairs_hi[-15:][::-1]],
        "w_cherry_cosubstitution_decomposition": {
            "n_events_total": n_w_cherry_tot,
            "total_mean_nats": float(w_cherry_by_chan.sum() / max(n_w_cherry_tot, 1)),
            "by_channel": [
                {
                    "channel_1based": r + 1,
                    "mean_nats": float(w_cherry_by_chan[r] / max(n_w_cherry_tot, 1)),
                    "share_of_total_w_cherry": float(w_cherry_by_chan[r] / max(float(w_cherry_by_chan.sum()), 1e-12)),
                    "frac_positive": float(w_cherry_pos_by_chan[r] / max(n_w_cherry_tot, 1)),
                }
                for r in range(rank)
            ],
            "by_biophysical_regime": {
                rk: summarize_edge_rule(rvals) for rk, rvals in w_cherry_regimes.items()
            },
        },
    }

    out_p = PAPER_DIR / "data" / "rung4_learned_chemistry.json"
    dump_strict_json(payload, out_p)

    print(f"=== SAVED {out_p} in {payload['elapsed_sec']}s ===", flush=True)
    print("W_cherry channel & biophysical regime breakdown:", json.dumps(payload["w_cherry_cosubstitution_decomposition"], indent=2))
    print("Edge counts:", json.dumps(payload["edge_counts"], indent=2))
    print("Edge gate active vs pruned features [C_esm, is_loc, log1p_sep, aeon_z/5, phylo_z/5, sigma_esm]:")
    print("  Active:", np.round(payload["edge_gate_selection"]["mean_active_edge_features"], 4))
    print("  Pruned:", np.round(payload["edge_gate_selection"]["mean_pruned_edge_features"], 4))
    print("WT observed pair mean J:", round(payload["wt_observed_3d_pair_mean_J"], 4))
    print("Rho attenuation:", json.dumps(rho_summary, indent=2))
    for ch in channels_out:
        r = ch["channel_1based"]
        c1 = sorted(ch["corr_site_pc1_with_biophysics"].items(), key=lambda x: -abs(x[1]))[:4]
        cj = sorted(ch["corr_contact_eigvec_with_biophysics"].items(), key=lambda x: -abs(x[1]))[:4]
        print(f"Channel r={r}: hiC_share={100*ch['energy_share_3d_contact_hiC']:.1f}%, loc_share={100*ch['energy_share_local_backbone']:.1f}% | "
              f"hiC alpha={ch['alpha_mean_3d_contact']:+.4f} ({100*ch['alpha_frac_pos_3d_contact']:.1f}%>0), loc alpha={ch['alpha_mean_local_backbone']:+.4f} ({100*ch['alpha_frac_pos_local_backbone']:.1f}%>0)")
        print(f"  Site PC1 ({100*ch['site_basis_pc1_variance_frac']:.1f}% var) corrs:", [(k, round(v, 3)) for k, v in c1])
        print(f"  Contact evec (eig={ch['contact_dominant_eigval']:+.4f}) corrs:", [(k, round(v, 3)) for k, v in cj])
    print("\n7x7 3D Contact Block Matrix (rows/cols =", g_names, "):")
    for nm, row in zip(g_names, block_7x7_hiC):
        print(f"  {nm:13s}: " + " ".join(f"{v:+.4f}" for v in row))
    print("\nPer-contact physical rules:", json.dumps(payload["per_contact_physical_rules"], indent=2))
    print("\nTop 10 favorable 3D pairs:", payload["top_15_favorable_3d_pairs"][:10])
    print("Top 10 clashing  3D pairs:", payload["top_15_clashing_3d_pairs"][:10])
    print("\nTop 5 eigenmodes of Mean 3D Contact J:")
    for em in contact_eigenmodes[:5]:
        top_c = sorted(em["biophysical_pearson_r"].items(), key=lambda x: -abs(x[1]))[:3]
        vec = np.array(em["eigenvector"])
        pos_p = "".join(f"{AA_ORDER[i]}({vec[i]:+.2f}) " for i in np.argsort(vec)[-3:][::-1])
        neg_p = "".join(f"{AA_ORDER[i]}({vec[i]:+.2f}) " for i in np.argsort(vec)[:3])
        print(f"  Mode {em['rank']}: eig={em['eigenvalue']:+.4f} ({em['mode_type']}) | {[(k, round(v,3)) for k,v in top_c]} | +:{pos_p} | -:{neg_p}")


if __name__ == "__main__":
    main()
