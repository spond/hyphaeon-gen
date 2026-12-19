#!/usr/bin/env python3
"""Render publication-grade figures for the 6-judge naturalness audit & EvoDiff head-to-head."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
RESULTS_DIR = EXP_DIR / "data" / "sequence_naturalness"
FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def binned_curve(xs: np.ndarray, ys: np.ndarray, edges: np.ndarray, min_n: int = 2):
    bx, by, bse = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (xs >= lo) & (xs < hi)
        if int(np.sum(m)) >= min_n:
            bx.append(float(np.mean(xs[m])))
            by.append(float(np.mean(ys[m])))
            bse.append(float(np.std(ys[m]) / max(np.sqrt(np.sum(m)), 1.0)))
    return np.asarray(bx), np.asarray(by), np.asarray(bse)


def render_fig1_hyphaeon_naturalness_audit(nat_sum: dict, sim_rows: List[dict]) -> Path:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), constrained_layout=True)

    hy_styles = [
        ("M0_Neutral", "Naive Neutral (w=1)", "#8c8c8c", "--", "o"),
        ("R0_MG94", "R0: MG94 + MultiHit", "#d95f02", "-.", "s"),
        ("R1_FEL", "R1: + Sitewise FEL", "#e6ab02", ":", "^"),
        ("R2a_ESM2", "R2a: Dispersed ESM-2", "#7570b3", "-", "D"),
        ("R3_HyphAeon_Site", "R3: HyphAeon Site", "#1b9e77", "-", "o"),
        ("R4_SparseJ", "R4: HyphAeon Sparse-J", "#08519c", "-", "*"),
    ]
    edges = np.array([0.0, 0.08, 0.18, 0.30, 0.44, 0.58, 0.74, 0.99])

    # Panels A, B, C: TPK1 ProGen2 LL, ProteinMPNN LL, ProtBert Emb L2 vs AA Divergence
    nm_tpk1 = nat_sum["natural_mammals_reference"]["TPK1"]
    panel_specs = [
        (axes[0, 0], "progen2_ll", "ProGen2-Medium Causal LL / res", "A. TPK1 Autoregressive PLM (ProGen2)"),
        (axes[0, 1], "proteinmpnn_ll", "ProteinMPNN log P(s | X_WT) / res", "B. TPK1 3D Inverse Folding (ProteinMPNN)"),
        (axes[0, 2], "protbert_emb_l2_to_nat", "ProtBert Embedding L2 to Mammals", "C. TPK1 Embedding Drift (ProtBert)"),
    ]
    for ax, metric, ylab, title in panel_specs:
        ax.axhspan(nm_tpk1[metric]["p10"], nm_tpk1[metric]["p90"], color="#2ca25f", alpha=0.14, label="Natural Mammals (p10-p90)")
        ax.scatter(
            [nm_tpk1["aa_div_from_wt"]["mean"] * 100.0],
            [nm_tpk1[metric]["mean"]],
            color="#006d2c",
            marker="P",
            s=65,
            zorder=6,
            label="Natural Mammals Mean",
        )
        for mk, lbl, col, ls, mrk in hy_styles:
            sub = [r for r in sim_rows if r["target_id"] == "TPK1" and r["model_key"] == mk and r["experiment_arm"] in ("branch_length_wt_root", "selection_relaxation_matched_divergence")]
            xs = np.array([float(r["aa_div_from_root"]) for r in sub])
            ys = np.array([float(r[metric]) for r in sub])
            bx, by, bse = binned_curve(xs, ys, edges, min_n=2)
            ax.plot(bx * 100.0, by, color=col, linestyle=ls, marker=mrk, markersize=4.5, lw=1.7, label=lbl)
        ax.set_xlabel("Amino-Acid Divergence from Human WT (%)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7.2, loc="lower left", frameon=True)

    # Panel D: ESM-2 Self-Prior Circularity Trap on FOXP3 Equilibrium (t = inf)
    ax_d = axes[0, 3]
    st_fox = {r["model_key"]: r for r in nat_sum["stationary_naturalness_table"] if r["target_id"] == "FOXP3_Forkhead"}
    keys_d = ["R0_MG94", "R2a_ESM2", "R2b_ExcessFEL", "R3_HyphAeon_Site", "R4_SparseJ"]
    lbls_d = ["R0\nMG94", "R2a\nESM-2", "R2b\nExcFEL", "R3\nSite", "R4\nSparseJ"]
    x_pos = np.arange(len(keys_d))
    w_bar = 0.36
    mpnn_vals = [st_fox[k]["proteinmpnn_ll_mean"] for k in keys_d]
    esm2_vals = [st_fox[k]["esm2_650m_pll_mean"] for k in keys_d]
    ax_d.bar(x_pos - w_bar / 2, mpnn_vals, width=w_bar, color="#2b8cbe", label="ProteinMPNN LL (3D Structure)")
    ax_d.bar(x_pos + w_bar / 2, esm2_vals, width=w_bar, color="#de2d26", alpha=0.85, label="ESM-2 650M PLL (Self-Prior)")
    ax_d.axhline(st_fox["Natural_Mammals"]["proteinmpnn_ll_mean"], color="#2b8cbe", ls="--", lw=1.1)
    ax_d.axhline(st_fox["Natural_Mammals"]["esm2_650m_pll_mean"], color="#de2d26", ls=":", lw=1.1)
    for i, k in enumerate(keys_d):
        div_pct = st_fox[k]["aa_div_mean"] * 100.0
        ax_d.text(i, min(mpnn_vals[i], esm2_vals[i]) - 0.22, f"{div_pct:.0f}% div", ha="center", fontsize=7.2)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(lbls_d)
    ax_d.set_ylim(-3.95, -1.45)
    ax_d.set_ylabel("Log-Likelihood / Residue (Higher = Better)")
    ax_d.set_title("D. FOXP3 ESM-2 Self-Prior Circularity (t=inf)", fontweight="bold")
    ax_d.legend(fontsize=7.2, loc="lower right")
    ax_d.grid(axis="y", alpha=0.25)

    # Row 2: Coding-DNA Naturalness Collapse (C3pG1 Methylation O/E & AA-Deconfounded RSCU JSD over Branch Length)
    for col_base, tid, t_short in [(0, "TPK1", "TPK1"), (2, "FOXP3_Forkhead", "FOXP3")]:
        nm_t = nat_sum["natural_mammals_reference"][tid]
        curves = nat_sum["branch_naturalness_curves"][tid]

        ax_cpg = axes[1, col_base]
        ax_rscu = axes[1, col_base + 1]
        ax_cpg.axhspan(nm_t["cpg_oe_c3g1_boundary"]["p10"], nm_t["cpg_oe_c3g1_boundary"]["p90"], color="#2ca25f", alpha=0.15, label="Natural Mammals (p10-p90)")
        ax_cpg.axhline(1.0, color="#333333", ls=":", lw=1.0, label="Unmethylated Random (O/E=1)")
        ax_rscu.axhspan(nm_t["rscu_jsd_vs_nat"]["p10"], nm_t["rscu_jsd_vs_nat"]["p90"], color="#2ca25f", alpha=0.15, label="Natural Mammals (p10-p90)")

        for mk, lbl, col, ls, mrk in hy_styles:
            pts_dict = curves[mk]
            xs_t, ys_cpg, ys_rscu = [], [], []
            for h_lbl, p in pts_dict.items():
                tx = 512.0 if h_lbl == "inf" else float(p["t_tree"])
                xs_t.append(tx)
                ys_cpg.append(p["cpg_oe_c3g1_boundary"]["mean"])
                ys_rscu.append(p["rscu_jsd_vs_nat"]["mean"])
            ax_cpg.plot(xs_t, ys_cpg, color=col, ls=ls, marker=mrk, markersize=4, lw=1.5, label=lbl)
            ax_rscu.plot(xs_t, ys_rscu, color=col, ls=ls, marker=mrk, markersize=4, lw=1.5, label=lbl)

        for ax_sub in (ax_cpg, ax_rscu):
            ax_sub.set_xscale("log")
            ax_sub.set_xticks([0.1, 1.0, 10.0, 100.0, 512.0])
            ax_sub.set_xticklabels(["0.1", "1", "10", "100", "inf"])
            ax_sub.set_xlabel("Branch Length t_tree (subst./codon)")
            ax_sub.grid(alpha=0.25)

        let_1 = "E" if col_base == 0 else "G"
        let_2 = "F" if col_base == 0 else "H"
        ax_cpg.set_ylabel("Codon-Boundary C3pG1 O/E Ratio")
        ax_cpg.set_title(f"{let_1}. {t_short} Mammalian CpG Erasure", fontweight="bold")
        ax_rscu.set_ylabel("AA-Deconfounded RSCU JSD (bits)")
        ax_rscu.set_title(f"{let_2}. {t_short} Synonymous Codon Drift", fontweight="bold")
        if col_base == 0:
            ax_cpg.legend(fontsize=6.8, loc="lower right")

    pdf_p = FIG_DIR / "fig4_hyphaeon_naturalness_audit.pdf"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(pdf_p.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return pdf_p


def render_fig2_evodiff_divergence_control(evo_sum: dict) -> Path:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0), constrained_layout=True)

    evo_arms = [
        ("EvoDiff_MSA_KLTilt", "EvoDiff-MSA: Fork Exact KL-Tilt", "#08519c", "-", "o"),
        ("EvoDiff_MSA_Temp", "EvoDiff-MSA: Stock Temp Sweep", "#de2d26", "--", "s"),
        ("EvoDiff_MSA_PM", "EvoDiff-MSA: Fork Partial Mask", "#6baed6", ":", "^"),
        ("EvoDiff_Seq_KLTilt", "EvoDiff-Seq OA: Fork 2-Pass KL-Tilt", "#756bb1", "-", "D"),
        ("EvoDiff_Seq_PM", "EvoDiff-Seq OA: Fork Partial Mask", "#9e9ac8", "-.", "v"),
        ("EvoDiff_Seq_Temp", "EvoDiff-Seq OA: Stock Temp Sweep", "#fb6a4a", ":", "x"),
        ("EvoDiff_D3PM_Trunc", "EvoDiff-Seq D3PM-BLOSUM: Truncated", "#31a354", "-", "P"),
    ]

    for r_i, (tid, t_lbl) in enumerate([("TPK1", "TPK1 (L=243)"), ("FOXP3_Forkhead", "FOXP3 Forkhead (L=85)")]):
        ax_ctrl, ax_tm, ax_mpnn = axes[r_i, 0], axes[r_i, 1], axes[r_i, 2]
        by_m = evo_sum["evodiff_by_setting"][tid]

        # Col 0: Normalized control dial [0..1] vs Realized AA divergence
        ax_ctrl.plot([0, 100], [0, 100], color="#444444", ls=":", lw=1.2, label="Exact Target Diagonal (y = x)")
        for mk, lbl, col, ls, mrk in evo_arms:
            pts = by_m.get(mk, [])
            if not pts:
                continue
            ys = [p["aa_div_mean"] * 100.0 for p in pts]
            if "KLTilt" in mk:
                xs = [float(p["control_label"].split("_")[1]) * 100.0 for p in pts]
            elif "_PM" in mk:
                xs = [float(p["control_label"].split("_")[1]) * 100.0 for p in pts]
            elif "_Trunc" in mk:
                xs = [float(p["control_label"].split("_")[1]) / 5.0 for p in pts]  # t*/500 in %
            else:
                # Map temperature [0.2 .. 2.2] -> [9% .. 100%] nominal dial for visualization
                taus = [float(p["control_label"].split("_")[1]) for p in pts]
                xs = [min(100.0, (t / 2.2) * 100.0) for t in taus]
            ax_ctrl.plot(xs, ys, color=col, ls=ls, marker=mrk, markersize=5, lw=1.7, label=lbl)

            divs = [p["aa_div_mean"] * 100.0 for p in pts]
            tms = [p["esmfold_tm_mean"] for p in pts]
            mpnns = [p["proteinmpnn_ll_mean"] for p in pts]
            order = np.argsort(divs)
            ax_tm.plot(np.array(divs)[order], np.array(tms)[order], color=col, ls=ls, marker=mrk, markersize=5, lw=1.7, label=lbl)
            ax_mpnn.plot(np.array(divs)[order], np.array(mpnns)[order], color=col, ls=ls, marker=mrk, markersize=5, lw=1.7, label=lbl)

        ax_ctrl.set_xlabel("Controller Dial (% Target Div / % Mask / % t* / Scaled Temp)")
        ax_ctrl.set_ylabel("Realized AA Divergence from WT (%)")
        ax_ctrl.set_title(f"{'A' if r_i==0 else 'D'}. {t_lbl}: Divergence Controllability", fontweight="bold")
        ax_ctrl.grid(alpha=0.25)

        ax_tm.axhline(0.70, color="#333333", ls=":", lw=1.0)
        ax_tm.axhline(0.50, color="#888888", ls="--", lw=0.9)
        ax_tm.set_xlabel("Realized AA Divergence from WT (%)")
        ax_tm.set_ylabel("ESMFold TM-score to Human WT")
        ax_tm.set_title(f"{'B' if r_i==0 else 'E'}. {t_lbl}: Foldability Across EvoDiff Arms", fontweight="bold")
        ax_tm.grid(alpha=0.25)

        ax_mpnn.set_xlabel("Realized AA Divergence from WT (%)")
        ax_mpnn.set_ylabel("ProteinMPNN log P(s | X_WT) / res")
        ax_mpnn.set_title(f"{'C' if r_i==0 else 'F'}. {t_lbl}: 3D Inverse-Folding Compatibility", fontweight="bold")
        ax_mpnn.grid(alpha=0.25)
        if r_i == 0:
            ax_ctrl.legend(fontsize=7.0, loc="upper left", frameon=True)

    pdf_p = FIG_DIR / "fig5_evodiff_divergence_control.pdf"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(pdf_p.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return pdf_p


def render_fig3_head_to_head(nat_sum: dict, unified_rows: List[dict]) -> Path:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig, axes = plt.subplots(2, 4, figsize=(16.8, 8.2), constrained_layout=True)

    comp_models = [
        ("R3_HyphAeon_Site", "HyphAeon R3: Site (MSA+ESM2)", "#2E7D73", "-", "o", 2.1),
        ("R4_SparseJ", "HyphAeon R4: Sparse-J", "#2B4C7E", "-.", "*", 1.9),
        ("R2a_ESM2", "HyphAeon R2a: ESM-2 Only", "#C2882A", "-", "D", 1.7),
        ("R0_MG94", "HyphAeon R0: MG94 Codon", "#6C5B7B", ":", "s", 1.5),
        ("EvoDiff_MSA_KLTilt", "EvoDiff-MSA (Fork: KL-Tilt)", "#475569", "-", "P", 2.2),
        ("EvoDiff_MSA_Temp", "EvoDiff-MSA (Stock: Temp)", "#B5493A", "--", "^", 1.6),
        ("EvoDiff_Seq_KLTilt", "EvoDiff-Seq OA (Fork: KL-Tilt)", "#8A5E18", "-", "v", 1.6),
        ("EvoDiff_D3PM_Trunc", "EvoDiff-D3PM BLOSUM (Trunc)", "#94A3B8", "--", "X", 1.5),
    ]
    edges = np.array([0.0, 0.10, 0.22, 0.35, 0.50, 0.62, 0.76, 0.99])

    metrics = [
        ("esmfold_tm", "ESMFold TM-score to WT", "Fold Retention (TM)"),
        ("proteinmpnn_ll", "ProteinMPNN log P(s | X_WT) / res", "3D Fit (ProteinMPNN)"),
        ("progen2_ll", "ProGen2-Medium Causal LL / res", "Causal PLM (ProGen2)"),
        ("hmmer_bits_per_res", "HMMER3 Homology (bits / res)", "Homology (Profile HMM)"),
    ]

    for r_i, (tid, t_short) in enumerate([("TPK1", "TPK1"), ("FOXP3_Forkhead", "FOXP3 Forkhead")]):
        nm_t = nat_sum["natural_mammals_reference"][tid]
        for c_i, (m_col, ylab, m_title) in enumerate(metrics):
            ax = axes[r_i, c_i]
            if m_col in nm_t:
                ax.axhspan(nm_t[m_col]["p10"], nm_t[m_col]["p90"], color="#2ca25f", alpha=0.12)
                ax.scatter([nm_t["aa_div_from_wt"]["mean"] * 100.0], [nm_t[m_col]["mean"]], color="#006d2c", marker="P", s=65, zorder=7, label="Natural Mammals")
            if m_col == "esmfold_tm":
                ax.axhline(0.70, color="#444444", ls=":", lw=1.0)

            for mk, lbl, col, ls, mrk, lw in comp_models:
                sub = [r for r in unified_rows if r["target_id"] == tid and r["model_key"] == mk]
                if not sub:
                    continue
                xs = np.array([float(r["aa_div_from_wt"]) for r in sub])
                ys = np.array([float(r[m_col]) for r in sub])
                bx, by, _ = binned_curve(xs, ys, edges, min_n=2)
                if bx.size > 0:
                    ax.plot(bx * 100.0, by, color=col, ls=ls, marker=mrk, markersize=5, lw=lw, label=lbl)

            let = chr(ord("A") + 4 * r_i + c_i)
            ax.set_xlabel("Amino-Acid Divergence from Human WT (%)")
            ax.set_ylabel(ylab)
            ax.set_title(f"{let}. {t_short}: {m_title}", fontweight="bold")
            ax.grid(alpha=0.25)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=6.8, loc="lower left", frameon=True)

    pdf_p = FIG_DIR / "fig6_hyphaeon_vs_evodiff_matched_divergence.pdf"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(pdf_p.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return pdf_p


def main() -> None:
    nat_sum = json.loads((RESULTS_DIR / "sequence_naturalness_summary.json").read_text(encoding="utf-8"))
    with (RESULTS_DIR / "naturalness_trajectory_metrics.csv").open("r", encoding="utf-8") as fh:
        sim_rows = list(csv.DictReader(fh))

    f1 = render_fig1_hyphaeon_naturalness_audit(nat_sum, sim_rows)
    print(f"[plot] Rendered {f1}", flush=True)

    evo_sum_p = RESULTS_DIR / "evodiff_vs_hyphaeon_summary.json"
    evo_csv_p = RESULTS_DIR / "evodiff_vs_hyphaeon_per_sequence.csv"
    if evo_sum_p.exists() and evo_csv_p.exists():
        evo_sum = json.loads(evo_sum_p.read_text(encoding="utf-8"))
        with evo_csv_p.open("r", encoding="utf-8") as fh:
            unified_rows = list(csv.DictReader(fh))
        f2 = render_fig2_evodiff_divergence_control(evo_sum)
        f3 = render_fig3_head_to_head(nat_sum, unified_rows)
        print(f"[plot] Rendered {f2} and {f3}", flush=True)


if __name__ == "__main__":
    main()
