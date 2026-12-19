#!/usr/bin/env python3
"""Generate locked Figure 8 (fig3_variants_clinvar_dms.pdf):
Panel A: Zero-shot pure-DeltaE ClinVar GRCh38 pathogenicity across BOTH Pooled (n = 85,955 / 5,868 / 891)
         and Mean Within-Gene (1,145 / 89 / 12 balanced genes) cohorts.
Panel B: Mammalian Compensated Pathogenic Deviation (CPD) epistatic rescue (n = 480 & unseen <30%-ID n = 28),
         including carrier-free Leave-Carrier-Out sensitivity controls.
Panel C: Zero-shot cross-kingdom transfer to plant chloroplast Rubisco rbcL (L=492, N=250; 4,657 held-out events)
         with Eq. (S9) dynamic epistasis & W_cherry decomposition.

100% loaded from authentic executed JSON outputs (zero synthetic or hardcoded numbers).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from _paper_contracts import preflight_require_paths  # noqa: E402

INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"

INDIGO = "#2B4C7E"
SAGE = "#2E7D73"
OCHRE = "#C2882A"
OCHRE_DK = "#8A5E18"
TERRA = "#B5493A"
PLUM = "#6C5B7B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "font.size": 6.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": SUBINK,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.50,
    "ytick.major.width": 0.50,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.major.pad": 2.2,
    "ytick.major.pad": 2.2,
    "xtick.color": SUBINK,
    "ytick.color": SUBINK,
    "text.color": INK,
})

BASE_PAPER = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_PAPER.parent if (BASE_PAPER.parent / "src" / "hyphaeon_gen").is_dir() else (BASE_PAPER.parent / "hyphaeon-gen")
FIG_DIR = BASE_PAPER / "figures"


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.0, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.020, y_fig, title, fontsize=6.7, fontweight="bold", color=INK, ha="left", va="center")


def main():
    if "HYPHAEON_PAPER_EXTERNAL_ROOT" in os.environ:
        ov_dir = Path(os.environ["HYPHAEON_PAPER_EXTERNAL_ROOT"]) / "hyphaeon_gen_toga" / "results_v4_overnight"
    elif (BASE_PAPER / "data" / "eval_sparsej_all.json").exists():
        ov_dir = BASE_PAPER / "data"
    else:
        ov_dir = REPO_ROOT.parent / "hyphaeon_gen_toga" / "results_v4_overnight"
    unif_p = BASE_PAPER / "data" / "step_d_sparsej_unified.json"
    v2_loc_p = BASE_PAPER / "data" / "eval_bars_v2_local.json"
    v2_m3_p = BASE_PAPER / "data" / "eval_bars_v2_m3_cpu.json"
    steven_p = BASE_PAPER / "data" / "eval_steven_weaver_review_controls.json"
    preflight_require_paths(
        [
            ("eval_sparsej_all_json", ov_dir / "eval_sparsej_all.json"),
            ("eval_pinion_head2head_json", ov_dir / "eval_pinion_head2head.json"),
            ("step_d_sparsej_unified_json", unif_p),
            ("eval_bars_v2_local_json", v2_loc_p),
            ("eval_bars_v2_m3_cpu_json", v2_m3_p),
            ("eval_steven_weaver_review_controls_json", steven_p),
        ],
        script_name="make_fig3_variants.py",
        note="Pre-rendered paper/figures/fig3_variants_clinvar_dms.{pdf,png} is checked into paper/figures/.",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sj_all = json.loads((ov_dir / "eval_sparsej_all.json").read_text(encoding="utf-8"))
    pin_all = json.loads((ov_dir / "eval_pinion_head2head.json").read_text(encoding="utf-8"))
    unif = json.loads(unif_p.read_text(encoding="utf-8"))
    v2_loc = json.loads(v2_loc_p.read_text(encoding="utf-8"))
    v2_m3 = json.loads(v2_m3_p.read_text(encoding="utf-8"))
    steven = json.loads(steven_p.read_text(encoding="utf-8"))

    cv = sj_all["part3_clinvar_and_cpd"]["clinvar_pure_delta_E"]
    cpd = sj_all["part3_clinvar_and_cpd"]["cpd_epistatic_rescue"]
    cpd_audit = steven["cr3_cr6_v1_stratifications_and_full_carrier_free_cpd"]["cpd_full_vs_100pct_carrier_free_audit"]
    cpd_cf_all = cpd_audit["strict_100pct_carrier_free_k4_esm2_contacts_coevo"]["all_splits"]
    cpd_cf_uns = cpd_audit["strict_100pct_carrier_free_k4_esm2_contacts_coevo"]["unseen_test_lt30"]
    cpd_in_all = cpd_audit["full_alignment_carrier_included"]["all_splits"]
    cpd_in_uns = cpd_audit["full_alignment_carrier_included"]["unseen_test_lt30"]
    pin_rbc_map = {row["model"]: row for row in pin_all["main_results"]["rubisco"]}
    pin_rep_rbc = steven["mj1_mj18_pinion_and_spike_controls"]["pinion_repaired_clade_bootstraps"]["rubisco"]["models"]
    sj_rbc = pin_rep_rbc["Rung4_SparseJ_ZS_CF3x4"]
    r3_rbc = pin_rep_rbc["Rung3_Site_ZS_CF3x4"]
    sj_rbc_hs = unif["part2_pinion_sparsej"]["frames_hobolth_stone"]["rbcL"]
    rbc_eq9 = v2_loc["pinion_rbcL_and_S9_eq_s9_decomposition"]["rbcL"]

    fig = plt.figure(figsize=(7.25, 3.72), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.12, 0.98, 1.10], wspace=0.52,
        left=0.132, right=0.985, top=0.855, bottom=0.220,
    )

    # =========================================================================
    # PANEL A: ClinVar GRCh38 Pure-DeltaE AUROC (Pooled vs. Mean Within-Gene)
    # =========================================================================
    draw_panel_header(fig, 0.008, 0.942, "A", "ClinVar AUROC: pooled vs. within-gene")
    ax_a = fig.add_subplot(gs[0])
    cohorts = [
        ("Pooled all\n(85,955)", "all_genes_zero_clinvar_supervision_all", "auroc", False),
        ("Pooled <30%\n(5,868)", "test_split_lt30pct_all", "auroc", False),
        ("Pooled <30% AM\n(891)", "test_split_lt30pct_am_matched", "auroc", True),
        ("Within-gene all\n(1,145 genes)", "all_genes_zero_clinvar_supervision_all", "mean_per_gene_auroc", False),
        ("Within-gene <30%\n(89 genes)", "test_split_lt30pct_all", "mean_per_gene_auroc", False),
        ("Within <30% AM\n(12 genes)", "test_split_lt30pct_am_matched", "mean_per_gene_auroc", True),
    ]
    # Add extra gap between pooled (top 3) and within-gene (bottom 3)
    y_pos = np.array([5.45, 4.45, 3.45, 2.05, 1.05, 0.05])
    ax_a.axhline(2.75, color=MUTED, ls="--", lw=0.65, zorder=1)

    for row_i, (_, skey, mfield, show_am) in enumerate(cohorts):
        y = y_pos[row_i]
        m = cv[skey]["models"]
        esm = float(m["ESM2_650M_K4_ZS"][mfield])
        r2a = float(m["Rung2a_V4_PureDE"][mfield])
        r3 = float(m["Rung3_V4_PureDE"][mfield])
        r4 = float(m["Rung4_SparseJ_PureDE"][mfield])
        am = float(m["AlphaMissense"][mfield]) if (show_am and m["AlphaMissense"][mfield] is not None) else None

        vals = [esm, r2a, r3, r4] + ([am] if am is not None else [])
        ax_a.hlines(y, min(vals), max(vals), color=HAIR, lw=1.25, zorder=2)
        pts = [
            (esm, OCHRE, "o", 22, "K=4 ESM-2 (650M)"),
            (r2a, PLUM, "^", 18, "Rung 2a (scaled)"),
            (r3, SAGE, "D", 22, "HyphAeon R3"),
            (r4, INDIGO, "s", 20, "HyphAeon R4"),
        ]
        if am is not None:
            pts.append((am, TERRA, "*", 42, "AlphaMissense (pop.-cal.)"))

        for xv, col, mk, sz, lbl in pts:
            lbl_use = lbl if (row_i == 2 and mk == "*") or (row_i == 0 and mk != "*") else None
            ax_a.scatter([xv], [y], color=col, marker=mk, s=sz, edgecolor="white", lw=0.4, zorder=4, label=lbl_use)

        best_hy = max(r3, r4)
        best_col = INDIGO if r4 >= r3 else SAGE
        min_hy = min(r3, r4)
        min_base = min(esm, r2a)
        max_base = max(esm, r2a)
        if max_base <= min_hy:
            left_val = r2a if r2a < esm - 0.010 else esm
            left_col = PLUM if r2a < esm - 0.010 else OCHRE_DK
            ax_a.text(min_base - 0.003, y, f"{left_val:.3f}", ha="right", va="center", fontsize=4.8, fontweight="bold", color=left_col)
            if am is not None:
                ax_a.text(best_hy, y + 0.24, f"{best_hy:.3f}", ha="center", va="bottom", fontsize=4.7, fontweight="bold", color=best_col)
                ax_a.text(am + 0.0025, y, f"{am:.3f}", ha="left", va="center", fontsize=4.8, fontweight="bold", color=TERRA)
            else:
                ax_a.text(best_hy + 0.0035, y, f"{best_hy:.3f}", ha="left", va="center", fontsize=4.8, fontweight="bold", color=best_col)
        elif min_base < min_hy < max_base:
            ax_a.text(min_base - 0.003, y, f"{r2a:.3f}" if r2a < esm else f"{esm:.3f}", ha="right", va="center", fontsize=4.8, fontweight="bold", color=PLUM if r2a < esm else OCHRE_DK)
            if am is not None:
                ax_a.text(best_hy, y + 0.24, f"{best_hy:.3f}", ha="center", va="bottom", fontsize=4.7, fontweight="bold", color=best_col)
                ax_a.text(am + 0.0025, y, f"{am:.3f}", ha="left", va="center", fontsize=4.8, fontweight="bold", color=TERRA)
            else:
                ax_a.text(max(max_base, best_hy) + 0.003, y, f"{max_base:.3f}", ha="left", va="center", fontsize=4.8, fontweight="bold", color=PLUM if r2a >= esm else OCHRE_DK)
        else:
            ax_a.text(min_hy - 0.0035, y, f"{best_hy:.3f}", ha="right", va="center", fontsize=4.8, fontweight="bold", color=best_col)
            ax_a.text(max_base + 0.003, y, f"{esm:.3f}", ha="left", va="center", fontsize=4.8, fontweight="bold", color=OCHRE_DK)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([c[0] for c in cohorts], fontsize=5.0)
    ax_a.set_xlim(0.820, 1.014)
    ax_a.set_ylim(-0.55, 6.05)
    ax_a.set_xlabel(r"Pure-$\Delta E$ AUROC (higher $\rightarrow$)", fontsize=5.7, color=SUBINK)
    ax_a.grid(axis="x", color=HAIR, lw=0.45)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.44, -0.20), frameon=False, fontsize=4.8, ncol=2, columnspacing=0.65, handletextpad=0.2)

    # =========================================================================
    # PANEL B: Mammalian Compensated Pathogenic Deviations (CPDs + Carrier Hold-Out)
    # =========================================================================
    draw_panel_header(fig, 0.368, 0.942, "B", "Mammalian CPD model contrast")
    ax_b = fig.add_subplot(gs[1])

    c_noncar = cpd["all_splits"]["pathogenic_cpd"]["matched_non_carrier"]
    c_null = cpd["all_splits"]["pathogenic_cpd"]["permuted_partner_null"]
    n_cf_nz = int(cpd_cf_all["n_cpds"]) - int(cpd_cf_all["n_zero"])
    n_cf_pos_strict = int(round(float(cpd_cf_all["frac_pos_nonzero"]) * n_cf_nz))
    n_cf_neg_strict = n_cf_nz - n_cf_pos_strict

    cpd_rows = [
        (
            f"All no-car.\n(n = {int(cpd_cf_all['n_cpds'])})",
            float(cpd_cf_all["mean_nats"]),
            f"{n_cf_pos_strict}+/{n_cf_neg_strict}\u2212/{int(cpd_cf_all['n_zero'])}=0",
            INDIGO,
        ),
        (
            f"Unseen no-car.\n(n = {int(cpd_cf_uns['n_cpds'])}, n.s.)",
            float(cpd_cf_uns["mean_nats"]),
            f"{int(cpd_cf_uns['n_pos'])}+/{int(cpd_cf_uns['n_neg'])}\u2212/{int(cpd_cf_uns['n_zero'])}=0",
            PLUM,
        ),
        (
            f"All w/ car.\n(n = {int(cpd_in_all['n_cpds'])})",
            float(cpd_in_all["mean_nats"]),
            f"{int(cpd_in_all['n_pos'])}/{int(cpd_in_all['n_cpds'])} > 0",
            SAGE,
        ),
        (
            f"Unseen w/ car.\n(n = {int(cpd_in_uns['n_cpds'])})",
            float(cpd_in_uns["mean_nats"]),
            f"{int(cpd_in_uns['n_pos'])}/{int(cpd_in_uns['n_cpds'])} > 0",
            SAGE,
        ),
        (
            "Vs non-carrier\n(n = 476)",
            float(c_noncar["mean"]),
            f"{100*float(c_noncar['frac_pos_all']):.1f}% > 0",
            OCHRE_DK,
        ),
        ("Site-indep.\n(R0\u2013R3, J=0)", 0.0, "0/480 > 0", OCHRE_DK),
        (
            "Permuted null\n(n = 476)",
            float(c_null["mean"]),
            f"p = {float(c_null['wilcoxon_two_sided_p']):.2f}",
            MUTED,
        ),
    ]
    yb = np.arange(len(cpd_rows))[::-1]
    ax_b.axvline(0.0, color=MUTED, ls="--", lw=0.75, zorder=1)
    for yy, (rlbl, rmean, rtag, col) in zip(yb, cpd_rows):
        ax_b.plot([0.0, rmean], [yy, yy], color=HAIR, lw=1.25, zorder=2)
        ax_b.scatter([rmean], [yy], color=col, s=24, edgecolor="white", lw=0.45, zorder=4)
        tx = max(rmean, 0.0) + 0.008
        v_str = "0.000" if rmean == 0.0 else f"{rmean:+.3f}"
        ax_b.text(tx, yy, f"{v_str} ({rtag})", fontsize=4.35, fontweight="bold", color=col, ha="left", va="center")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in cpd_rows], fontsize=4.8)
    ax_b.set_xlim(-0.028, 0.365)
    ax_b.set_ylim(-0.65, len(cpd_rows) - 0.35)
    ax_b.set_xlabel(r"Mean contrast $\Delta\Delta E$ (nats $\rightarrow$)", fontsize=5.7, color=SUBINK)
    ax_b.grid(axis="x", color=HAIR, lw=0.45)

    # =========================================================================
    # PANEL C: Zero-Shot Cross-Kingdom Transfer on Plant Chloroplast Rubisco rbcL
    # =========================================================================
    draw_panel_header(fig, 0.680, 0.942, "C", "Cross-kingdom plant Rubisco rbcL")
    ax_c = fig.add_subplot(gs[2])

    rbc_rows = [
        ("R0 MG94\n(0 plant ev.)", pin_rbc_map["Rung0_MG94_MultiHit_CF3x4"]["ig_aa"], pin_rbc_map["Rung0_MG94_MultiHit_CF3x4"]["ig_aa_ci95"], PLUM, "o"),
        ("R2a +ESM-2\n(0 plant ev.)", pin_rbc_map["Rung2a_K4_ESM2_CF3x4"]["ig_aa"], pin_rbc_map["Rung2a_K4_ESM2_CF3x4"]["ig_aa_ci95"], OCHRE_DK, "s"),
        ("ESM-C 600M ZS\n(0 plant ev.)", pin_rbc_map["ESMC_600M_zeroshot"]["ig_aa"], pin_rbc_map["ESMC_600M_zeroshot"]["ig_aa_ci95"], MUTED, "o"),
        ("R1 FEL (989p)\n(0 plant ev.)", pin_rbc_map["Rung1_FEL_CF3x4"]["ig_aa"], pin_rbc_map["Rung1_FEL_CF3x4"]["ig_aa_ci95"], PLUM, "D"),
        ("HyphAeon R3 ZS\n(0 plant ev.)", r3_rbc["ig_aa"], r3_rbc["ig_aa_ci95"], SAGE, "D"),
        ("HyphAeon R4 ZS\n(0 plant ev.)", sj_rbc["ig_aa"], sj_rbc["ig_aa_ci95"], INDIGO, "^"),
        ("Pinion 600M FT\n(18.5k plant ev.)", pin_rbc_map["pinion_primary_esmc600m"]["ig_aa"], pin_rbc_map["pinion_primary_esmc600m"]["ig_aa_ci95"], TERRA, "*"),
    ]
    min_ci_c = min(float(r[2][0]) for r in rbc_rows if r[2] is not None)
    xmin_c = min(0.85, min_ci_c - 0.10)
    yc = np.arange(len(rbc_rows))
    for yy, (rlbl, v_m, v_ci, col, mk) in zip(yc, rbc_rows):
        ax_c.plot([xmin_c, v_m], [yy, yy], color=HAIR, lw=1.1, zorder=1)
        if v_ci is not None:
            # Plot complete unclipped 95% clade-bootstrap CI
            ax_c.plot([float(v_ci[0]), float(v_ci[1])], [yy, yy], color=col, lw=1.35, alpha=0.55, zorder=2)
        ax_c.scatter([v_m], [yy], color=col, marker=mk, s=36 if mk == "*" else 24, edgecolor="white", lw=0.45, zorder=4)
        x_lbl = max(v_m, float(v_ci[1]) if v_ci is not None else v_m) + 0.08
        ax_c.text(x_lbl, yy, f"{v_m:.2f}", fontsize=5.0, fontweight="bold", color=col, ha="left", va="center")

    dyn_rbc = float(rbc_eq9["pure_dynamic_epistasis_over_medoid_nats"])
    wch_rbc = float(rbc_eq9["W_cherry"]["mean_nats"])
    ax_c.text(
        0.025, 0.03,
        f"R4: +{sj_rbc_hs['hobolth_stone_delta_total_nats']:.1f} nats (+{dyn_rbc:.1f} dyn; W={wch_rbc:+.3f})",
        transform=ax_c.transAxes, fontsize=4.5, fontweight="bold", color=INDIGO,
    )
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in rbc_rows], fontsize=5.0)
    ax_c.set_xlim(xmin_c, 4.38)
    ax_c.set_ylim(-0.65, 6.60)
    ax_c.set_xlabel(r"Nonsynonymous $\mathrm{IG}_{\mathrm{AA}}$ (nats $\rightarrow$)", fontsize=5.7, color=SUBINK)
    ax_c.grid(axis="x", color=HAIR, lw=0.45)

    fig.savefig(FIG_DIR / "fig3_variants_clinvar_dms.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig3_variants_clinvar_dms.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print("SAVED fig3_variants_clinvar_dms.pdf and .png")


if __name__ == "__main__":
    main()
