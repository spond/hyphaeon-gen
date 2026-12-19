#!/usr/bin/env python3
"""Generate publication-grade figures for the Branch-Length & Divergence-Matched
Structural Deterioration Experiment (ESMFold v1 + orthogonal OmegaFold release1).
"""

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
RESULTS_DIR = EXP_DIR / "data" / "structural_deterioration"
FIG_DIR = EXP_DIR / "figures"

PALETTE = {
    "M0_Neutral": ("#94A3B8", ":", "v", "Naive Neutral (MG94, $\\omega{=}1$)"),
    "R0_MG94": ("#6C5B7B", "--", "o", "Rung 0: MG94 + MultiHit ($\\hat{\\omega}_0$)"),
    "R1_FEL": ("#B5493A", "-.", "s", "Rung 1: + Sitewise FEL ($2L{+}1$)"),
    "R2a_ESM2": ("#C2882A", "--", "^", "Rung 2a: + $K{=}4$ ESM-2"),
    "R2b_ExcessFEL": ("#8A5E18", ":", "d", "Rung 2b: + ExcessFEL"),
    "R3_HyphAeon_Site": ("#2E7D73", "-", "D", "Rung 3: HyphAeon-Gen Site"),
    "R4a_Unary_RhoW": ("#475569", "--", "P", "Rung 4a: Unary $\\rho_i w_i$ ($J{=}0$)"),
    "R4_SparseJ": ("#2B4C7E", "-", "*", "Rung 4: HyphAeon-Gen Sparse-J"),
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.5,
        }
    )


def plot_fig1_branch_and_divergence_curves(summary: dict, rows: List[dict]) -> None:
    """2x3 grid: TPK1 (top) and FOXP3 Forkhead (bottom) across t_tree, AA div(t), and TM vs AA div."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), dpi=300)
    plt.subplots_adjust(hspace=0.36, wspace=0.28, left=0.06, right=0.98, top=0.89, bottom=0.09)

    targets = [
        ("TPK1", "TPK1 Globular Enzyme ($L = 243$ codons)"),
        ("FOXP3_Forkhead", "FOXP3 Forkhead Winged-Helix ($L_{\\mathrm{fold}} = 85$ inside $L = 431$)"),
    ]

    for row_idx, (tid, title_prefix) in enumerate(targets):
        curves = summary["branch_length_deterioration"][tid]
        wt_meta = summary["wt_references"][tid]
        ax_tm, ax_div, ax_phase = axes[row_idx]

        # Shade extant mammalian patristic range on branch-length plots
        ax_tm.axvspan(0.05, wt_meta["tree_patristic_max"], color="#ECFDF5", alpha=0.85, zorder=0)
        ax_div.axvspan(0.05, wt_meta["tree_patristic_max"], color="#ECFDF5", alpha=0.85, zorder=0)
        if row_idx == 0:
            ax_tm.text(
                0.14,
                0.06,
                "64-mammal\ntree span",
                fontsize=6.8,
                color="#047857",
                fontweight="bold",
            )

        # Pseudo-x position for t = inf on log scale
        x_inf = 900.0

        for m_key in [
            "M0_Neutral",
            "R0_MG94",
            "R1_FEL",
            "R2a_ESM2",
            "R2b_ExcessFEL",
            "R3_HyphAeon_Site",
            "R4a_Unary_RhoW",
            "R4_SparseJ",
        ]:
            col, ls, mk, lbl = PALETTE[m_key]
            horiz = curves[m_key]["horizons"]
            fin_keys = sorted([k for k in horiz if k != "inf"], key=lambda k: float(k))

            xs = [float(k) for k in fin_keys] + [x_inf]
            tm_m = [horiz[k]["esmfold_tm"]["mean"] for k in fin_keys] + [horiz["inf"]["esmfold_tm"]["mean"]]
            tm_sd = [horiz[k]["esmfold_tm"]["std"] for k in fin_keys] + [horiz["inf"]["esmfold_tm"]["std"]]
            dv_m = [horiz[k]["aa_div"]["mean"] for k in fin_keys] + [horiz["inf"]["aa_div"]["mean"]]

            lw = 1.8 if m_key in ("R0_MG94", "R1_FEL", "R2a_ESM2", "R3_HyphAeon_Site", "R4_SparseJ") else 1.15
            ms = 5.5 if mk == "*" else 4.0
            alpha_line = 0.96 if lw > 1.3 else 0.78

            # Col 1: TM-score vs branch length t_tree
            ax_tm.plot(xs[:-1], tm_m[:-1], ls=ls, marker=mk, color=col, lw=lw, ms=ms, alpha=alpha_line, label=lbl)
            ax_tm.plot([xs[-2], xs[-1]], [tm_m[-2], tm_m[-1]], ls=":", color=col, lw=0.9, alpha=0.7)
            ax_tm.scatter([xs[-1]], [tm_m[-1]], marker=mk, s=ms * 6.5, color=col, zorder=5)
            if m_key in ("R0_MG94", "R1_FEL", "R3_HyphAeon_Site", "R4_SparseJ"):
                lo = np.clip(np.array(tm_m[:-1]) - np.array(tm_sd[:-1]), 0.0, 1.0)
                hi = np.clip(np.array(tm_m[:-1]) + np.array(tm_sd[:-1]), 0.0, 1.0)
                ax_tm.fill_between(xs[:-1], lo, hi, color=col, alpha=0.10, lw=0)

            # Col 2: Realized AA divergence vs branch length t_tree
            ax_div.plot(xs[:-1], dv_m[:-1], ls=ls, marker=mk, color=col, lw=lw, ms=ms, alpha=alpha_line)
            ax_div.plot([xs[-2], xs[-1]], [dv_m[-2], dv_m[-1]], ls=":", color=col, lw=0.9, alpha=0.7)
            ax_div.scatter([xs[-1]], [dv_m[-1]], marker=mk, s=ms * 6.5, color=col, zorder=5)

            # Col 3: Rate-deconfounded TM-score vs realized AA divergence from root
            # Plot replicate scatter lightly + horizon trajectory curve
            sub_pts = [
                r for r in rows
                if r["target_id"] == tid and r["experiment_arm"] == "branch_length_wt_root" and r["model_key"] == m_key
            ]
            ax_phase.scatter(
                [r["aa_div_from_root"] for r in sub_pts],
                [r["esmfold_tm"] for r in sub_pts],
                color=col,
                s=11,
                alpha=0.22,
                edgecolors="none",
            )
            order_d = np.argsort(dv_m)
            ax_phase.plot(
                np.array(dv_m)[order_d],
                np.array(tm_m)[order_d],
                ls=ls,
                marker=mk,
                color=col,
                lw=lw,
                ms=ms,
                alpha=alpha_line,
            )

        for ax_t in (ax_tm, ax_div):
            ax_t.set_xscale("log")
            ax_t.set_xlim(0.08, 1350.0)
            ax_t.set_xticks([0.1, 0.5, 2.0, 16.0, 256.0, x_inf])
            ax_t.set_xticklabels(["0.1", "0.5", "2", "16", "256", "$\\infty$"])
            ax_t.axvline(400.0, color="#CBD5E1", lw=0.8, ls="--")
            ax_t.set_xlabel("Phylogenetic branch length $t_{\\mathrm{tree}}$ (subst./site units)")
            ax_t.grid(True)

        ax_tm.axhline(0.70, color="#475569", ls="--", lw=0.85)
        ax_tm.axhline(0.50, color="#94A3B8", ls=":", lw=0.85)
        ax_tm.set_ylim(0.02, 1.04)
        ax_tm.set_ylabel("ESMFold TM-score vs. WT")
        ax_tm.set_title(f"{'A' if row_idx == 0 else 'D'}. {title_prefix}: Fold Decay vs. $t$")

        ax_div.set_ylim(0.0, 1.02)
        ax_div.set_ylabel("Realized AA divergence from root ($D_{\\mathrm{AA}}$)")
        ax_div.set_title(f"{'B' if row_idx == 0 else 'E'}. Sequence Divergence $D_{{\\mathrm{{AA}}}}(t)$")

        ax_phase.axhline(0.70, color="#475569", ls="--", lw=0.85)
        ax_phase.axhline(0.50, color="#94A3B8", ls=":", lw=0.85)
        ax_phase.set_xlim(0.0, 1.0)
        ax_phase.set_ylim(0.02, 1.04)
        ax_phase.set_xlabel("Realized AA divergence from root ($D_{\\mathrm{AA}} = 1 - \\mathrm{SeqID}$)")
        ax_phase.set_ylabel("ESMFold TM-score vs. WT")
        ax_phase.set_title(f"{'C' if row_idx == 0 else 'F'}. Rate-Deconfounded Fidelity vs. $D_{{\\mathrm{{AA}}}}$")
        ax_phase.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_branch_length_deterioration.pdf")
    fig.savefig(FIG_DIR / "fig1_branch_length_deterioration.png", dpi=300)
    plt.close(fig)


def plot_fig2_relaxation_and_mechanisms(summary: dict, rows: List[dict]) -> None:
    """1x3 mechanistic panel on TPK1: (A) Selection-relaxation cliff, (B) Core vs Surface div, (C) Contact F1."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.0, 4.0), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.06, right=0.98, top=0.83, bottom=0.16)

    # Panel A: TPK1 Selection-Relaxation Phase Transition vs R0/R1 forward drift
    rel = summary["selection_relaxation_phase_transition_tpk1"]
    curves_tpk = summary["branch_length_deterioration"]["TPK1"]

    for m_base in ["R0_MG94", "R1_FEL"]:
        col, ls, mk, lbl = PALETTE[m_base]
        horiz = curves_tpk[m_base]["horizons"]
        keys = sorted([k for k in horiz if k != "inf"], key=lambda k: float(k)) + ["inf"]
        xs = [0.0] + [horiz[k]["aa_div"]["mean"] for k in keys]
        ys = [1.0] + [horiz[k]["esmfold_tm"]["mean"] for k in keys]
        ax_a.plot(xs, ys, ls=ls, marker=mk, color=col, lw=1.4, ms=4.0, alpha=0.80, label=f"{lbl} (branch drift)")

    for m_key in ["R2a_ESM2", "R3_HyphAeon_Site", "R4a_Unary_RhoW", "R4_SparseJ"]:
        col, ls, mk, lbl = PALETTE[m_key]
        pts = rel[m_key]["points"]
        xs = [p["aa_div"]["mean"] for p in pts]
        ys = [p["esmfold_tm"]["mean"] for p in pts]
        sds = [p["esmfold_tm"]["std"] for p in pts]
        ax_a.plot(xs, ys, ls=ls, marker=mk, color=col, lw=1.8, ms=5.2 if mk == "*" else 4.3, label=f"{lbl} ($\\beta E$ sweep)")
        ax_a.fill_between(
            xs,
            np.clip(np.array(ys) - np.array(sds), 0.0, 1.0),
            np.clip(np.array(ys) + np.array(sds), 0.0, 1.0),
            color=col,
            alpha=0.10,
        )

    ax_a.axhline(0.70, color="#475569", ls="--", lw=0.85)
    ax_a.axhline(0.50, color="#94A3B8", ls=":", lw=0.85)
    ax_a.set_xlim(0.0, 0.98)
    ax_a.set_ylim(0.02, 1.04)
    ax_a.set_xlabel("Realized AA divergence from WT ($D_{\\mathrm{AA}}$)")
    ax_a.set_ylabel("Stationary / trajectory ESMFold TM-score")
    ax_a.set_title("A. Selection-Relaxation Cliff ($\\pi_\\beta \\propto \\pi_0 e^{\\beta E}$)")
    ax_a.grid(True)
    ax_a.legend(loc="lower left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Core vs Surface AA Divergence across branch trajectories on TPK1
    for m_key in ["R0_MG94", "R1_FEL", "R2a_ESM2", "R3_HyphAeon_Site", "R4_SparseJ"]:
        col, ls, mk, lbl = PALETTE[m_key]
        horiz = curves_tpk[m_key]["horizons"]
        keys = sorted([k for k in horiz if k != "inf"], key=lambda k: float(k)) + ["inf"]
        c_div = [0.0] + [horiz[k]["core_aa_div"]["mean"] for k in keys]
        s_div = [0.0] + [horiz[k]["surface_aa_div"]["mean"] for k in keys]
        ax_b.plot(s_div, c_div, ls=ls, marker=mk, color=col, lw=1.7, ms=4.8 if mk == "*" else 4.0, label=lbl)

    ax_b.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1.0, label="Unselective ($D_{\\mathrm{core}} = D_{\\mathrm{surf}}$)")
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.set_xlabel("Solvent-exposed / low-contact AA divergence")
    ax_b.set_ylabel("Buried 3D-core AA divergence")
    ax_b.set_title("B. Selective Core Shielding vs. Surface Drift (TPK1)")
    ax_b.grid(True)
    ax_b.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.9)

    # Panel C: Superposition-free Long-Range (<8 A, |i-j|>=6) Contact F1 across branch length
    x_inf = 900.0
    for m_key in ["M0_Neutral", "R0_MG94", "R1_FEL", "R2a_ESM2", "R3_HyphAeon_Site", "R4_SparseJ"]:
        col, ls, mk, lbl = PALETTE[m_key]
        horiz = curves_tpk[m_key]["horizons"]
        fin_keys = sorted([k for k in horiz if k != "inf"], key=lambda k: float(k))
        xs = [float(k) for k in fin_keys] + [x_inf]
        cf1 = [horiz[k]["esmfold_contact_f1"]["mean"] for k in fin_keys] + [horiz["inf"]["esmfold_contact_f1"]["mean"]]
        ax_c.plot(xs[:-1], cf1[:-1], ls=ls, marker=mk, color=col, lw=1.7, ms=4.8 if mk == "*" else 4.0, label=lbl)
        ax_c.plot([xs[-2], xs[-1]], [cf1[-2], cf1[-1]], ls=":", color=col, lw=0.9)
        ax_c.scatter([xs[-1]], [cf1[-1]], marker=mk, s=28, color=col, zorder=5)

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.08, 1350.0)
    ax_c.set_xticks([0.1, 0.5, 2.0, 16.0, 256.0, x_inf])
    ax_c.set_xticklabels(["0.1", "0.5", "2", "16", "256", "$\\infty$"])
    ax_c.axvline(400.0, color="#CBD5E1", lw=0.8, ls="--")
    ax_c.set_ylim(0.0, 1.04)
    ax_c.set_xlabel("Phylogenetic branch length $t_{\\mathrm{tree}}$")
    ax_c.set_ylabel("Superposition-free 3D contact $F_1$ ($<8\\,\\mathrm{\\AA}$)")
    ax_c.set_title("C. Alignment-Free Tertiary Contact Retention (TPK1)")
    ax_c.grid(True)

    fig.suptitle("Mechanistic Decomposition of Structural Deterioration on TPK1 ($L = 243$)", fontsize=11, fontweight="bold", y=0.97)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig2_selection_relaxation_and_core_shielding.pdf")
    fig.savefig(FIG_DIR / "fig2_selection_relaxation_and_core_shielding.png", dpi=300)
    plt.close(fig)


def plot_fig3_omegafold_and_mixing(summary: dict, conc_rows: List[dict]) -> None:
    """1x3 validation figure: (A) FOXP3 OmegaFold curves, (B) ESMFold vs OmegaFold concordance, (C) Rung-4 mixing."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.0, 4.0), dpi=300)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.83, bottom=0.16)

    # Panel A: Orthogonal Single-Sequence OmegaFold (zero ESM weights) on FOXP3 Forkhead & TPK1
    curves_fox = summary["branch_length_deterioration"]["FOXP3_Forkhead"]
    x_inf = 900.0
    for m_key in ["R0_MG94", "R1_FEL", "R2a_ESM2", "R3_HyphAeon_Site", "R4_SparseJ"]:
        col, ls, mk, lbl = PALETTE[m_key]
        horiz = curves_fox[m_key]["horizons"]
        fin_keys = [k for k in sorted([h for h in horiz if h != "inf"], key=float) if horiz[k]["omegafold_tm"] is not None]
        xs = [float(k) for k in fin_keys]
        ys = [horiz[k]["omegafold_tm"]["mean"] for k in fin_keys]
        ax_a.plot(xs, ys, ls=ls, marker=mk, color=col, lw=1.75, ms=4.8 if mk == "*" else 4.0, label=lbl)
        if horiz["inf"]["omegafold_tm"] is not None:
            y_inf = horiz["inf"]["omegafold_tm"]["mean"]
            ax_a.plot([xs[-1], x_inf], [ys[-1], y_inf], ls=":", color=col, lw=0.95)
            ax_a.scatter([x_inf], [y_inf], marker=mk, s=30, color=col, zorder=5)

    ax_a.axhline(0.70, color="#475569", ls="--", lw=0.85)
    ax_a.axhline(0.50, color="#94A3B8", ls=":", lw=0.85)
    ax_a.axvline(400.0, color="#CBD5E1", lw=0.8, ls="--")
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.18, 1350.0)
    ax_a.set_xticks([0.25, 1.0, 4.0, 256.0, x_inf])
    ax_a.set_xticklabels(["0.25", "1", "4", "256", "$\\infty$"])
    ax_a.set_ylim(0.02, 1.04)
    ax_a.set_xlabel("Phylogenetic branch length $t_{\\mathrm{tree}}$")
    ax_a.set_ylabel("Orthogonal OmegaFold TM-score vs. WT")
    ax_a.set_title("A. Non-ESM OmegaFold Decay (FOXP3 Forkhead)")
    ax_a.grid(True)
    ax_a.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Paired ESMFold vs OmegaFold Concordance across both proteins
    for r in conc_rows:
        m_key = r["model_key"]
        col, _, mk, _ = PALETTE[m_key]
        edge = "#0F172A" if r["target_id"] == "TPK1" else "none"
        ax_b.scatter(
            float(r["esmfold_tm"]),
            float(r["omegafold_tm"]),
            color=col,
            marker=mk,
            s=28,
            alpha=0.82,
            edgecolors=edge,
            linewidths=0.5,
        )
    ax_b.plot([0, 1], [0, 1], ls="--", color="#64748B", lw=0.9)
    ax_b.axvline(0.70, ls=":", color="#94A3B8", lw=0.75)
    ax_b.axhline(0.70, ls=":", color="#94A3B8", lw=0.75)
    conc_meta = summary.get("predictor_concordance_esmfold_vs_omegafold", {})
    if conc_meta:
        ax_b.text(
            0.04,
            0.86,
            f"$n = {conc_meta['n_paired_structures']}$ paired folds\n"
            f"Pearson $r = {conc_meta['pearson_r_tm']:.3f}$\n"
            f"Spearman $\\rho = {conc_meta['spearman_rho_tm']:.3f}$\n"
            f"$\\mathrm{{TM}}\\geq 0.70$ agree: ${100*conc_meta['agree_tm_ge_07_frac']:.1f}\\%$",
            fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        )
    ax_b.set_xlim(0.02, 1.03)
    ax_b.set_ylim(0.02, 1.03)
    ax_b.set_xlabel("ESMFold TM-score vs. ESMFold(WT)")
    ax_b.set_ylabel("OmegaFold TM-score vs. OmegaFold(WT)")
    ax_b.set_title("B. Cross-Predictor Concordance (Zero Shared Weights)")
    ax_b.grid(True)

    # Panel C: Coupled Rung-4 Stationary Mixing Verification (WT init vs Uniform Random init)
    mix = summary["stationary_mixing_verification"]
    cats = ["TPK1\n(WT init)", "TPK1\n(Random init)", "FOXP3 FH\n(WT init)", "FOXP3 FH\n(Random init)"]
    groups = [
        mix["TPK1"]["from_wt_350L"],
        mix["TPK1"]["from_uniform_random_350L"],
        mix["FOXP3_Forkhead"]["from_wt_350L"],
        mix["FOXP3_Forkhead"]["from_uniform_random_350L"],
    ]
    x_pos = np.arange(len(cats))
    w_bar = 0.34
    tm_vals = [g["esmfold_tm"]["mean"] for g in groups]
    tm_errs = [g["esmfold_tm"]["std"] for g in groups]
    id_vals = [1.0 - g["aa_div_from_wt"]["mean"] for g in groups]
    id_errs = [g["aa_div_from_wt"]["std"] for g in groups]

    ax_c.bar(x_pos - w_bar / 2, tm_vals, width=w_bar, yerr=tm_errs, capsize=3, color="#1E3A8A", alpha=0.90, label="ESMFold TM-score")
    ax_c.bar(x_pos + w_bar / 2, id_vals, width=w_bar, yerr=id_errs, capsize=3, color="#059669", alpha=0.85, label="AA SeqID to WT")
    ax_c.axhline(0.70, ls="--", color="#475569", lw=0.85)
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(cats, fontsize=7.2)
    ax_c.set_ylim(0.0, 1.08)
    ax_c.set_ylabel("Stationary equilibrium metric ($350L$ sweeps)")
    ax_c.set_title("C. Rung-4 Coupled MH Mixing: WT vs. Random Start")
    ax_c.grid(axis="y")
    ax_c.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white")

    fig.suptitle("Orthogonal Predictor Cross-Validation & Coupled Stationary Mixing Verification", fontsize=11, fontweight="bold", y=0.97)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig3_orthogonal_omegafold_and_mixing.pdf")
    fig.savefig(FIG_DIR / "fig3_orthogonal_omegafold_and_mixing.png", dpi=300)
    plt.close(fig)


def main() -> int:
    setup_style()
    summary = json.loads((RESULTS_DIR / "structural_deterioration_summary.json").read_text(encoding="utf-8"))
    with (RESULTS_DIR / "trajectory_metrics.csv").open("r", encoding="utf-8") as fh:
        rows = []
        for r in csv.DictReader(fh):
            r["aa_div_from_root"] = float(r["aa_div_from_root"])
            r["esmfold_tm"] = float(r["esmfold_tm"])
            rows.append(r)

    conc_rows: List[dict] = []
    conc_p = RESULTS_DIR / "predictor_concordance.csv"
    if conc_p.exists():
        with conc_p.open("r", encoding="utf-8") as fh:
            conc_rows = list(csv.DictReader(fh))

    plot_fig1_branch_and_divergence_curves(summary, rows)
    plot_fig2_relaxation_and_mechanisms(summary, rows)
    plot_fig3_omegafold_and_mixing(summary, conc_rows)
    print(f"[plot] Saved 3 multi-panel PDF+PNG figures to {FIG_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
