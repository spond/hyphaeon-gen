#!/usr/bin/env python3
"""Export authentic executed Rung 3 (HyphAeon-Site) and Rung 4 (HyphAeon Sparse-J)
results for TPK1 (L=243) and FOXP3 (L=431) into {tpk1,foxp3}_v4_rungs3_4.json,
matching the exact Newick tree, cherry_codon_decomposition, and schema of {tpk1,foxp3}_v4_rungs0_2.json.
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

PAPER_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PAPER_ROOT.parent if (PAPER_ROOT.parent / "src" / "hyphaeon_gen").is_dir() else (PAPER_ROOT.parent / "hyphaeon-gen")
DATA_ROOT = PAPER_ROOT / "data"
SCRIPTS_DIR = PAPER_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from _paper_contracts import (  # noqa: E402
    dump_strict_json,
    preflight_require_paths,
    resolve_r3_checkpoint_payload,
    sample_stratified_unique_tip_pairs,
)
from hyphaeon_gen.aeon_backbone import PhyloAxialTransformer  # noqa: E402
from hyphaeon_gen.primitives import CODON_TO_AA_NP, HyphAeonGenV4Rung3, install_numpy_pickle_shim, phi_cap_np  # noqa: E402
from hyphaeon_gen.sparsej import SparseJRung4Head  # noqa: E402
from run_tpk1_mg94_ladder import (  # noqa: E402
    CODON_TO_AA_IDX,
    cherry_codon_decomposition,
    compute_branch_probs_batch,
    felsenstein_site_lls,
    parse_newick,
    prepare_tree_arrays,
    sample_codon_cherries,
)

install_numpy_pickle_shim()


def build_site_ctmc_batch(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    m_max: float = 15.0,
):
    L = w_site.shape[0]
    Q_b = np.zeros((L, 61, 61), dtype=np.float64)
    pi_b = np.zeros((L, 61), dtype=np.float64)
    for i in range(L):
        wc = w_site[i, CODON_TO_AA_NP]
        wc_s = np.clip(wc - np.max(wc), -70.0, 0.0)
        pii = pi_cf * np.exp(wc_s)
        pii /= pii.sum()
        d = wc_s[None, :] - wc_s[:, None]
        phi = phi_cap_np(d, m_max=m_max)
        Qi = float(alpha_vec[i]) * (Q_syn + float(omega_vec[i]) * Q_nsyn * phi)
        np.fill_diagonal(Qi, 0.0)
        np.fill_diagonal(Qi, -Qi.sum(axis=1))
        Q_b[i] = Qi
        pi_b[i] = pii
    return Q_b, pi_b


def coupled_cherry_codon_decomposition(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    w_unary: np.ndarray,
    nbrs,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    c_tree: float,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    m_max: float = 15.0,
) -> dict:
    """Exact sister-background-conditioned 61x61 CTMC decomposition across sample_codon_cherries."""
    cherries, sel_meta = sample_stratified_unique_tip_pairs(enc_codons, dist_mat)
    if not cherries:
        return {
            "selection_rule": sel_meta["selection_rule"],
            "direction_protocol": "symmetric_avg_ti_tj_conditioned_on_source_context",
            "n_unique_taxon_pairs": 0,
            "n_site_pair_obs": 0,
            "n_pairs": 0,
            "joint_ll_per_codon": None,
            "stationary_ll_per_codon": None,
            "cond_ll_per_codon": None,
            "var_codon_cond_ll": None,
            "n_var_codon_pairs": 0,
            "var_aa_cond_ll": None,
            "n_var_aa_pairs": 0,
        }
    L = w_unary.shape[0]
    joint, stat, cond = [], [], []
    var_cod_cond, var_aa_cond = [], []

    for d_raw, ti, tj in cherries:
        t_br = float(c_tree) * float(d_raw)
        # Condition on ti's observed neighbor amino-acid context (and symmetrically average ti->tj and tj->ti)
        for src_t, dst_t in ((ti, tj), (tj, ti)):
            cx = enc_codons[:, src_t]
            cy = enc_codons[:, dst_t]
            ax_bg = enc_aas[:, src_t]
            valid = (cx < 61) & (cy < 61)
            idx = np.nonzero(valid)[0]
            if idx.size == 0:
                continue

            w_ctx = w_unary.copy()
            for ii in idx.tolist():
                for jj, Jm in nbrs[ii]:
                    aj = int(ax_bg[jj])
                    if aj < 20:
                        w_ctx[ii] += Jm[:, aj]

            Q_sub, pi_sub = build_site_ctmc_batch(
                Q_syn, Q_nsyn, pi_cf, w_ctx[idx], alpha_vec[idx], omega_vec[idx], m_max=m_max
            )
            P_sub = compute_branch_probs_batch(Q_sub, pi_sub, np.array([t_br], dtype=np.float64))[:, 0, :, :]
            ar = np.arange(idx.size)
            lpi = np.log(np.maximum(pi_sub[ar, cx[idx]], 1e-12))
            ltr = np.log(np.maximum(P_sub[ar, cx[idx], cy[idx]], 1e-12))

            joint.extend((lpi + ltr).tolist())
            stat.extend(lpi.tolist())
            cond.extend(ltr.tolist())
            dc = cx[idx] != cy[idx]
            if np.any(dc):
                var_cod_cond.extend(ltr[dc].tolist())
            da = CODON_TO_AA_IDX[cx[idx]] != CODON_TO_AA_IDX[cy[idx]]
            if np.any(da):
                var_aa_cond.extend(ltr[da].tolist())

    return {
        "selection_rule": sel_meta["selection_rule"],
        "direction_protocol": "symmetric_avg_ti_tj_conditioned_on_source_context",
        "n_unique_taxon_pairs": len(cherries),
        "n_site_pair_obs": len(joint) // 2,
        "n_pairs": len(joint) // 2,
        "joint_ll_per_codon": float(np.mean(joint)) if joint else None,
        "stationary_ll_per_codon": float(np.mean(stat)) if stat else None,
        "cond_ll_per_codon": float(np.mean(cond)) if cond else None,
        "var_codon_cond_ll": float(np.mean(var_cod_cond)) if var_cod_cond else None,
        "n_var_codon_pairs": len(var_cod_cond) // 2,
        "var_aa_cond_ll": float(np.mean(var_aa_cond)) if var_aa_cond else None,
        "n_var_aa_pairs": len(var_aa_cond) // 2,
    }


def main():
    ext_root = Path(os.environ.get("HYPHAEON_PAPER_EXTERNAL_ROOT", str(REPO_ROOT.parent)))
    toga_root = ext_root / "hyphaeon_gen_toga"
    ckpt_p = REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"
    eval_sparsej_json = toga_root / "results_v4_overnight" / "eval_sparsej_all.json"
    m3_mod_dir = toga_root / "v4_overnight" / "m3"
    preflight_require_paths(
        [
            ("v4_sparsej_checkpoint", ckpt_p),
            ("overnight_eval_sparsej_all_json", eval_sparsej_json),
            ("m3_eval_sparsej_module_dir", m3_mod_dir),
        ],
        script_name="export_v4_tpk1_foxp3_rungs3_4.py",
        note=(
            "Pre-exported {tpk1,foxp3}_v4_rungs3_4.json artifacts are already checked into paper/data/; "
            "re-exporting requires the external hyphaeon_gen_toga overnight evaluation directory."
        ),
    )
    sys.path.insert(0, str(m3_mod_dir))
    from m3_eval_sparsej_all import infer_full_gene_sparsej_landscape  # noqa: E402

    dev = torch.device("cpu")
    raw_ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    resolved_ck = resolve_r3_checkpoint_payload(raw_ck)
    if resolved_ck["r4_state_dict"] is None or resolved_ck["r4_cfg"] is None:
        raise KeyError(f"Checkpoint {ckpt_p} lacks 'r4_state_dict' / 'r4_cfg' required for Rung 4 export.")
    cal = resolved_ck["calib"]
    cfg = resolved_ck["cfg"]
    m_max = resolved_ck["m_max"]
    r4_cfg = resolved_ck["r4_cfg"]

    aeon = PhyloAxialTransformer(
        num_tokens=cfg["num_tokens"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        window_size=cfg["window_size"],
        max_species=cfg["max_species"],
        dropout=0.0,
        max_k=cfg["max_k"],
        num_thresholds=cfg["num_thresholds"],
    )
    r3_model = HyphAeonGenV4Rung3(
        aeon,
        beta_0=cal["beta_0"],
        c_tree=cal["c_tree"],
        kappa_0=cal["kappa_0"],
        delta_2h=cal["delta_2h"],
        delta_3h=cal["delta_3h"],
        m_max=m_max,
    ).to(dev)
    r3_model.load_state_dict(resolved_ck["state_dict"], strict=True)
    r3_model.eval()

    r4_head = SparseJRung4Head(
        in_dim=r4_cfg["in_dim"],
        node_dim=r4_cfg.get("node_dim", 64),
        edge_feat_dim=r4_cfg.get("edge_feat_dim", 6),
        rank=r4_cfg.get("rank", 4),
        init_gate_bias=r4_cfg.get("init_gate_bias", 0.25),
        rho_hidden=r4_cfg.get("rho_hidden", 32),
        rho_max=r4_cfg.get("rho_max", 1.05),
        rho_min=r4_cfg.get("rho_min", 0.55),
    ).to(dev)
    r4_head.load_state_dict(resolved_ck["r4_state_dict"], strict=True)
    r4_head.eval()

    sp_all = json.loads(eval_sparsej_json.read_text(encoding="utf-8"))["part1_tpk1_foxp3"]

    for prefix in ("tpk1", "foxp3"):
        b = np.load(DATA_ROOT / prefix / f"{prefix}_bundle.npz")
        ek = np.load(DATA_ROOT / prefix / f"{prefix}_v4_k4_edges.npz")
        meta = json.loads((DATA_ROOT / prefix / f"{prefix}_meta.json").read_text())
        sp_g = sp_all[prefix]

        enc_codons = b["enc_codons"].astype(np.int64)
        enc_aas = b["enc_aas"].astype(np.int64)
        dist_mat = b["dist_mat"].astype(np.float64)
        L = enc_codons.shape[0]
        n_obs = int(np.sum(enc_codons < 61))

        land = infer_full_gene_sparsej_landscape(
            enc_codons,
            enc_aas,
            dist_mat,
            ek["f_esm"],
            ek["sigma_esm"],
            ek["edge_src"],
            ek["edge_dst"],
            ek["edge_rev"],
            ek["edge_feat"],
            r3_model,
            r4_head,
            cal,
            r4_cfg,
            m_max,
            dev,
        )

        c_r3 = float(sp_g["tree_log_likelihood"]["c_tree_r3"])
        c_r4 = float(sp_g["tree_log_likelihood"]["c_tree_r4"])

        root, postorder = parse_newick(meta["enc_newick"])
        _, leaf_lik, children_map, branch_lengths = prepare_tree_arrays(postorder, meta["enc_taxa"], enc_codons)

        Q3_b, pi3_b = build_site_ctmc_batch(
            land["Q_syn"], land["Q_nsyn"], land["pi_cf"], land["w_r3"], land["alpha_r3"], land["omega_r3"], m_max=m_max
        )
        lls3 = felsenstein_site_lls(Q3_b, pi3_b, c_r3, postorder, leaf_lik, children_map, branch_lengths)
        tot_ll3 = float(lls3.sum())
        assert abs(tot_ll3 - float(sp_g["tree_log_likelihood"]["Rung3_newick_1param"])) < 0.05, (
            tot_ll3,
            sp_g["tree_log_likelihood"]["Rung3_newick_1param"],
        )
        ch3 = cherry_codon_decomposition(Q3_b, pi3_b, c_r3, enc_codons, dist_mat)

        hs4 = sp_g["rung4_hobolth_stone_path_integral"]
        delta_hs = float(hs4["r4_hobolth_stone_delta_total_nats"])
        tot_ll4 = tot_ll3 + delta_hs

        ch4 = coupled_cherry_codon_decomposition(
            land["Q_syn"],
            land["Q_nsyn"],
            land["pi_cf"],
            land["w_r4_unary"],
            land["nbrs"],
            land["alpha_r3"],
            land["omega_r3"],
            c_r4,
            enc_codons,
            enc_aas,
            dist_mat,
            m_max=m_max,
        )

        sim3_raw = sp_g["simulation_64taxa"]["Rung3_HyphAeon_V4_Site"]
        sim4_raw = sp_g["simulation_64taxa"]["Rung4_HyphAeon_SparseJ"]
        var3_raw = sp_g["pure_delta_E_variants"]["Rung3_HyphAeon_V4_PureDE"]
        var4_raw = sp_g["pure_delta_E_variants"]["Rung4_HyphAeon_SparseJ_PureDE"]

        reg_key = "tpk1" if prefix == "tpk1" else "foxp3_forkhead"
        dn_sum = sp_all["denovo_equilibrium_foldability"]["regions"][reg_key]["summary"]

        out_doc = {
            "framework_version": "v4_sparsej_locked",
            "gene_id": meta["gene_id"],
            "L_core": L,
            "denovo_summary": {
                "Rung3_HyphAeon_Site": dn_sum["Rung3_HyphAeon_V4_Site"],
                "Rung4_HyphAeon_Full": dn_sum["Rung4_HyphAeon_SparseJ"],
            },
            "rungs": {
                "Rung3_HyphAeon_Site": {
                    "n_params": 1,
                    "tree_total_ll": tot_ll3,
                    "tree_ll_per_codon": float(lls3.mean()),
                    "aic": 2.0 * 1 - 2.0 * tot_ll3,
                    "bic": 1.0 * math.log(n_obs) - 2.0 * tot_ll3,
                    "bic_sample_size": n_obs,
                    "bic_sample_size_basis": "non_gap_sense_codons",
                    "cherry_decomp": ch3,
                    "simulation_64taxa": {
                        "mean_site_jsd": float(sim3_raw["mean_site_jsd"]),
                        "median_site_jsd": float(sim3_raw["median_site_jsd"]),
                        "mean_grantham_from_sampled_root": float(sim3_raw["grantham_from_root"]),
                        "mean_pairwise_aa_div": float(sim3_raw["aa_div"]),
                    },
                    "variant_prediction": var3_raw,
                    "site_lls": [round(float(x), 5) for x in lls3.tolist()],
                },
                "Rung4_HyphAeon_Full": {
                    "n_params": 1,
                    "tree_likelihood_status": "unsupported",
                    "tree_likelihood_unsupported_reason": (
                        "Exact 61^L Felsenstein pruning across the coupled Sparse-J graph is intractable; "
                        "Rung 3 tree_total_ll + pairwise Hobolth-Stone tip-pair delta is recorded separately "
                        "as composite_diagnostic_nats and must not be ranked as a tree log-likelihood."
                    ),
                    "tree_total_ll": None,
                    "tree_ll_per_codon": None,
                    "aic": None,
                    "bic": None,
                    "hobolth_stone_delta_nats": delta_hs,
                    "composite_diagnostic_nats": tot_ll4,
                    "cherry_decomp": ch4,
                    "simulation_64taxa": {
                        "mean_site_jsd": float(sim4_raw["mean_site_jsd"]),
                        "median_site_jsd": float(sim4_raw["median_site_jsd"]),
                        "mean_grantham_from_sampled_root": float(sim4_raw["grantham_from_root"]),
                        "mean_pairwise_aa_div": float(sim4_raw["aa_div"]),
                    },
                    "biology": sp_g["rung4_parameters"],
                    "variant_prediction": var4_raw,
                },
            },
        }
        if prefix == "foxp3":
            r02 = json.loads((DATA_ROOT / "foxp3/foxp3_v4_rungs0_2.json").read_text())
            ll0 = np.array(r02["rungs"]["Rung0_MG94_MultiHit"]["site_lls"], dtype=float)
            g3 = lls3 - ll0
            out_doc["domain_gains_3_over_0"] = {
                "nterm_1_336_gain_per_site": float(np.mean(g3[:336])),
                "forkhead_337_421_gain_per_site": float(np.mean(g3[336:421])),
            }

        out_p = DATA_ROOT / prefix / f"{prefix}_v4_rungs3_4.json"
        dump_strict_json(out_doc, out_p)
        print(
            f"[{prefix.upper()}] R3 TreeLL={tot_ll3:.1f} varAA={ch3['var_aa_cond_ll']:.3f} JSD={sim3_raw['mean_site_jsd']:.4f} Gran={sim3_raw['grantham_from_root']:.3f} | "
            f"R4(+HS)={tot_ll4:.1f} (+{delta_hs:.1f}) varAA={ch4['var_aa_cond_ll']:.3f} JSD={sim4_raw['mean_site_jsd']:.4f} Gran={sim4_raw['grantham_from_root']:.3f}"
        )
        if prefix == "foxp3":
            print("  FOXP3 R3 domain gains over R0:", out_doc["domain_gains_3_over_0"])


if __name__ == "__main__":
    main()
