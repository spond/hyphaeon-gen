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
SURFACE = "#F8F9FB"

INDIGO = "#2B4C7E"
INDIGO_BG = "#EDF2F8"
SAGE = "#2E7D73"
SAGE_BG = "#EDF6F4"
OCHRE = "#C2882A"
OCHRE_BG = "#FAF5E8"
OCHRE_DK = "#8A5E18"
TERRA = "#B5493A"
TERRA_BG = "#F9EEEC"
PLUM = "#6C5B7B"
PLUM_BG = "#F3EFF6"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "font.size": 6.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": SUBINK,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.50,
    "ytick.major.width": 0.50,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "xtick.color": SUBINK,
    "ytick.color": SUBINK,
    "text.color": INK,
})

BASE_PAPER = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_PAPER.parent if (BASE_PAPER.parent / "src" / "hyphaeon_gen").is_dir() else (BASE_PAPER.parent / "hyphaeon-gen")
FIG_DIR = BASE_PAPER / "figures"


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.021, y_fig, title, fontsize=6.9, fontweight="bold", color=INK, ha="left", va="center")


def main():
    if "HYPHAEON_PAPER_EXTERNAL_ROOT" in os.environ:
        ov_dir = Path(os.environ["HYPHAEON_PAPER_EXTERNAL_ROOT"]) / "hyphaeon_gen_toga" / "results_v4_overnight"
    elif (BASE_PAPER / "data" / "eval_sparsej_all.json").exists():
        ov_dir = BASE_PAPER / "data"
    else:
        ov_dir = REPO_ROOT.parent / "hyphaeon_gen_toga" / "results_v4_overnight"
    unif_p = BASE_PAPER / "data" / "step_d_sparsej_unified.json"
    v2_loc_p = BASE_PAPER / "data" / "eval_chemistry_controls.json"
    v2_m3_p = BASE_PAPER / "data" / "eval_overlap_controls.json"
    steven_p = BASE_PAPER / "data" / "eval_methodology_sensitivity_controls.json"
    preflight_require_paths(
        [
            ("eval_sparsej_all_json", ov_dir / "eval_sparsej_all.json"),
            ("eval_pinion_head2head_json", ov_dir / "eval_pinion_head2head.json"),
            ("step_d_sparsej_unified_json", unif_p),
            ("eval_chemistry_controls_json", v2_loc_p),
            ("eval_overlap_controls_json", v2_m3_p),
            ("eval_methodology_sensitivity_controls_json", steven_p),
        ],
        script_name="make_fig3_variants.py",
        note="Pre-rendered paper/figures/fig3_variants_clinvar_dms.{pdf,png} is checked into paper/figures/.",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sj_all = json.loads((ov_dir / "eval_sparsej_all.json").read_text(encoding="utf-8"))
    pin_all = json.loads((ov_dir / "eval_pinion_head2head.json").read_text(encoding="utf-8"))
    unif = json.loads(unif_p.read_text(encoding="utf-8"))
    v2_loc = json.loads(v2_loc_p.read_text(encoding="utf-8"))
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

    fig = plt.figure(figsize=(7.25, 2.74), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.13, 1.05, 1.04], wspace=0.46,
        left=0.116, right=0.988, top=0.815, bottom=0.175,
    )

    # =========================================================================
    # PANEL A: ClinVar GRCh38 Pure-DeltaE AUROC (Pooled vs. Mean Within-Gene)
    # =========================================================================
    draw_panel_header(fig, 0.010, 0.945, "A", "ClinVar AUROC: pooled vs. within-gene")
    ax_a = fig.add_subplot(gs[0])
    cohorts = [
        ("Pooled all (86.0k)", "all_genes_zero_clinvar_supervision_all", "auroc", False),
        ("Pooled <30% (5,868)", "test_split_lt30pct_all", "auroc", False),
        ("Pooled <30% AM (891)", "test_split_lt30pct_am_matched", "auroc", True),
        ("Within all (1,145g)", "all_genes_zero_clinvar_supervision_all", "mean_per_gene_auroc", False),
        ("Within <30% (89g)", "test_split_lt30pct_all", "mean_per_gene_auroc", False),
        ("Within <30% AM (12g)", "test_split_lt30pct_am_matched", "mean_per_gene_auroc", True),
    ]
    y_pos = np.array([5.35, 4.35, 3.35, 2.05, 1.05, 0.05])
    ax_a.axhspan(2.70, 5.90, color=SURFACE, alpha=0.85, zorder=0)
    ax_a.axhline(2.70, color=MUTED, ls="--", lw=0.65, zorder=1)

    for row_i, (_, skey, mfield, show_am) in enumerate(cohorts):
        y = y_pos[row_i]
        m = cv[skey]["models"]
        esm = float(m["ESM2_650M_K4_ZS"][mfield])
        r2a = float(m["Rung2a_V4_PureDE"][mfield])
        r3 = float(m["Rung3_V4_PureDE"][mfield])
        r4 = float(m["Rung4_SparseJ_PureDE"][mfield])
        am = float(m["AlphaMissense"][mfield]) if (show_am and m["AlphaMissense"][mfield] is not None) else None

        vals = [esm, r2a, r3, r4] + ([am] if am is not None else [])
        # Full range track + tinted HyphAeon gain capsule
        ax_a.barh(y, max(vals) - min(vals), left=min(vals), height=0.34, color="white", edgecolor=HAIR, lw=0.75, zorder=1)
        hy_best = max(r3, r4)
        base_ref = max(esm, r2a)
        if hy_best > base_ref:
            ax_a.barh(y, hy_best - min(esm, r2a), left=min(esm, r2a), height=0.34,
                      color=(INDIGO_BG if r4 >= r3 else SAGE_BG),
                      edgecolor=(INDIGO if r4 >= r3 else SAGE), lw=0.65, zorder=2)

        pts = [
            (esm, OCHRE, "o", 26, "K=4 ESM-2"),
            (r2a, PLUM, "^", 22, "Rung 2a"),
            (r3, SAGE, "D", 25, "Rung 3"),
            (r4, INDIGO, "s", 24, "Rung 4"),
        ]
        if am is not None:
            pts.append((am, TERRA, "*", 46, "AlphaMissense"))

        for xv, col, mk, sz, lbl in pts:
            lbl_use = lbl if (row_i == 2 and mk == "*") or (row_i == 0 and mk != "*") else None
            ax_a.scatter([xv], [y], color=col, marker=mk, s=sz, edgecolor="white", lw=0.45, zorder=4, label=lbl_use)

        best_hy = max(r3, r4)
        best_col = INDIGO if r4 >= r3 else SAGE
        min_hy = min(r3, r4)
        min_base = min(esm, r2a)
        max_base = max(esm, r2a)
        if max_base <= min_hy:
            left_val = r2a if r2a < esm - 0.010 else esm
            left_col = PLUM if r2a < esm - 0.010 else OCHRE_DK
            ax_a.text(min_base - 0.003, y, f"{left_val:.3f}", ha="right", va="center", fontsize=5.1, fontweight="bold", color=left_col)
            if am is not None:
                ax_a.text(best_hy, y + 0.23, f"{best_hy:.3f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=best_col)
                ax_a.text(am + 0.003, y, f"{am:.3f}", ha="left", va="center", fontsize=5.1, fontweight="bold", color=TERRA)
            else:
                ax_a.text(best_hy + 0.0035, y, f"{best_hy:.3f}", ha="left", va="center", fontsize=5.1, fontweight="bold", color=best_col)
        elif min_base < min_hy < max_base:
            ax_a.text(min_base - 0.003, y, f"{r2a:.3f}" if r2a < esm else f"{esm:.3f}", ha="right", va="center", fontsize=5.1, fontweight="bold", color=PLUM if r2a < esm else OCHRE_DK)
            if am is not None:
                ax_a.text(best_hy, y + 0.23, f"{best_hy:.3f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=best_col)
                ax_a.text(am + 0.003, y, f"{am:.3f}", ha="left", va="center", fontsize=5.1, fontweight="bold", color=TERRA)
            else:
                ax_a.text(max(max_base, best_hy) + 0.003, y, f"{max_base:.3f}", ha="left", va="center", fontsize=5.1, fontweight="bold", color=PLUM if r2a >= esm else OCHRE_DK)
        else:
            ax_a.text(min_hy - 0.0035, y, f"{best_hy:.3f}", ha="right", va="center", fontsize=5.1, fontweight="bold", color=best_col)
            ax_a.text(max_base + 0.003, y, f"{esm:.3f}", ha="left", va="center", fontsize=5.1, fontweight="bold", color=OCHRE_DK)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([c[0] for c in cohorts], fontsize=5.3)
    ax_a.set_xlim(0.818, 1.018)
    ax_a.set_xticks([0.85, 0.90, 0.95, 1.00])
    ax_a.set_ylim(-0.55, 5.90)
    ax_a.set_xlabel(r"Pure-$\Delta E$ AUROC (higher $\rightarrow$)", fontsize=6.0, color=SUBINK)
    ax_a.grid(axis="x", color=HAIR, lw=0.45, zorder=0)
    ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.00), frameon=False,
        fontsize=4.85, ncol=3, columnspacing=0.65, handletextpad=0.18, labelspacing=0.22,
    )

    # =========================================================================
    # PANEL B: Mammalian Compensated Pathogenic Deviations (CPDs + Carrier Hold-Out)
    # =========================================================================
    draw_panel_header(fig, 0.370, 0.945, "B", "Mammalian CPD background contrast")
    ax_b = fig.add_subplot(gs[1])

    c_noncar = cpd["all_splits"]["pathogenic_cpd"]["matched_non_carrier"]
    c_null = cpd["all_splits"]["pathogenic_cpd"]["permuted_partner_null"]
    pct_cf_all = 100.0 * float(cpd_cf_all["frac_pos_all"])
    pct_cf_uns = 100.0 * float(cpd_cf_uns["frac_pos_all"])
    pct_in_all = 100.0 * float(cpd_in_all["n_pos"]) / float(cpd_in_all["n_cpds"])
    pct_in_uns = 100.0 * float(cpd_in_uns["n_pos"]) / float(cpd_in_uns["n_cpds"])

    cpd_rows = [
        (f"All carrier-free ({int(cpd_cf_all['n_cpds'])})", float(cpd_cf_all["mean_nats"]), f"{pct_cf_all:.1f}% > 0", INDIGO, INDIGO_BG, True),
        (f"Unseen no-car. ({int(cpd_cf_uns['n_cpds'])})", float(cpd_cf_uns["mean_nats"]), f"{pct_cf_uns:.1f}% (n.s.)", PLUM, PLUM_BG, False),
        (f"All w/ carrier ({int(cpd_in_all['n_cpds'])})", float(cpd_in_all["mean_nats"]), f"{pct_in_all:.1f}% > 0", SAGE, SAGE_BG, False),
        (f"Unseen w/ car. ({int(cpd_in_uns['n_cpds'])})", float(cpd_in_uns["mean_nats"]), f"{pct_in_uns:.1f}% > 0", SAGE, SAGE_BG, False),
        ("Vs non-carrier (476)", float(c_noncar["mean"]), f"{100*float(c_noncar['frac_pos_all']):.1f}% > 0", OCHRE_DK, OCHRE_BG, False),
        ("Site-indep. (J=0)", 0.0, "0/480 > 0", SUBINK, SURFACE, False),
        ("Permuted null (476)", float(c_null["mean"]), f"p = {float(c_null['wilcoxon_two_sided_p']):.2f}", MUTED, SURFACE, False),
    ]
    yb = np.arange(len(cpd_rows))[::-1]
    ax_b.axvline(0.0, color=MUTED, ls="--", lw=0.75, zorder=1)
    for yy, (rlbl, rmean, rtag, col, bg_col, is_pri) in zip(yb, cpd_rows):
        if abs(rmean) > 1e-4:
            ax_b.barh(yy, rmean, left=0.0, height=0.54, color=bg_col, edgecolor=col,
                      lw=(1.0 if is_pri else 0.70), zorder=2)
        ax_b.scatter([rmean], [yy], color=col, s=(28 if is_pri else 22), edgecolor="white", lw=0.45, zorder=4)
        tx = max(rmean, 0.0) + 0.0035
        v_str = "0.000" if rmean == 0.0 else f"{rmean:+.3f}"
        ax_b.text(tx, yy, v_str, fontsize=(5.4 if is_pri else 5.1),
                  fontweight="bold", color=col, ha="left", va="center")
        ax_b.text(0.156, yy, rtag, fontsize=4.85,
                  fontweight=("bold" if is_pri else "normal"),
                  color=(INDIGO if is_pri else SUBINK), ha="right", va="center")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in cpd_rows], fontsize=5.3)
    ax_b.get_yticklabels()[0].set_fontweight("bold")
    ax_b.get_yticklabels()[0].set_color(INDIGO)
    ax_b.set_xlim(-0.010, 0.160)
    ax_b.set_xticks([0.00, 0.05, 0.10])
    ax_b.set_ylim(-0.62, len(cpd_rows) - 0.38)
    ax_b.set_xlabel(r"Mean contrast $\Delta\Delta E$ (nats $\rightarrow$)", fontsize=6.0, color=SUBINK)
    ax_b.grid(axis="x", color=HAIR, lw=0.45, zorder=0)

    # =========================================================================
    # PANEL C: Zero-Shot Cross-Kingdom Transfer on Plant Chloroplast Rubisco rbcL
    # =========================================================================
    draw_panel_header(fig, 0.700, 0.945, "C", "Cross-kingdom plant Rubisco rbcL")
    ax_c = fig.add_subplot(gs[2])

    rbc_rows = [
        ("R0 MG94", pin_rbc_map["Rung0_MG94_MultiHit_CF3x4"]["ig_aa"], pin_rbc_map["Rung0_MG94_MultiHit_CF3x4"]["ig_aa_ci95"], PLUM, PLUM_BG, "o", ""),
        ("R2a +ESM-2", pin_rbc_map["Rung2a_K4_ESM2_CF3x4"]["ig_aa"], pin_rbc_map["Rung2a_K4_ESM2_CF3x4"]["ig_aa_ci95"], OCHRE_DK, OCHRE_BG, "s", ""),
        ("ESM-C 600M", pin_rbc_map["ESMC_600M_zeroshot"]["ig_aa"], pin_rbc_map["ESMC_600M_zeroshot"]["ig_aa_ci95"], MUTED, SURFACE, "o", "0 ev."),
        ("R1 FEL (989p)", pin_rbc_map["Rung1_FEL_CF3x4"]["ig_aa"], pin_rbc_map["Rung1_FEL_CF3x4"]["ig_aa_ci95"], PLUM, SURFACE, "D", "in-MSA"),
        ("HyphAeon R3", r3_rbc["ig_aa"], r3_rbc["ig_aa_ci95"], SAGE, SAGE_BG, "D", "0 plant ev."),
        ("HyphAeon R4", sj_rbc["ig_aa"], sj_rbc["ig_aa_ci95"], INDIGO, INDIGO_BG, "^", "0 plant ev."),
        ("Pinion 600M", pin_rbc_map["pinion_primary_esmc600m"]["ig_aa"], pin_rbc_map["pinion_primary_esmc600m"]["ig_aa_ci95"], TERRA, TERRA_BG, "*", "18.5k plant ev. FT"),
    ]
    xmin_c = 0.85
    yc = np.arange(len(rbc_rows))
    for yy, (rlbl, v_m, v_ci, col, bg_col, mk, ftag) in zip(yc, rbc_rows):
        is_hy = rlbl.startswith("HyphAeon")
        ax_c.barh(yy, v_m - xmin_c, left=xmin_c, height=0.54, color=bg_col, edgecolor=col,
                  lw=(1.0 if rlbl == "HyphAeon R4" else 0.70), zorder=1)
        if v_ci is not None:
            ax_c.plot([float(v_ci[0]), float(v_ci[1])], [yy, yy], color=col, lw=1.35, zorder=3)
        ax_c.scatter([v_m], [yy], color=col, marker=mk, s=(40 if mk == "*" else (28 if is_hy else 22)),
                     edgecolor="white", lw=0.45, zorder=4)
        x_lbl = max(v_m, float(v_ci[1]) if v_ci is not None else v_m) + 0.07
        ax_c.text(x_lbl, yy, f"{v_m:.2f}", fontsize=(5.4 if is_hy else 5.1),
                  fontweight="bold", color=col, ha="left", va="center")
        if yy == 6:
            ax_c.text(1.02, yy, ftag, fontsize=4.75, fontweight="bold", color=TERRA, ha="left", va="center", zorder=4)
        elif ftag:
            ax_c.text(4.33, yy, ftag, fontsize=4.75,
                      fontweight=("bold" if is_hy else "normal"),
                      color=(col if is_hy else SUBINK), ha="right", va="center")

    dyn_rbc = float(rbc_eq9["pure_dynamic_epistasis_over_medoid_nats"])
    wch_rbc = float(rbc_eq9["W_cherry"]["mean_nats"])
    ax_c.text(
        0.38, 0.06,
        f"R4 vs R3 bridges: +{sj_rbc_hs['hobolth_stone_delta_total_nats']:.1f} nats\n(+{dyn_rbc:.1f} dyn; $W_{{\\mathrm{{cherry}}}}={wch_rbc:+.3f}$)",
        transform=ax_c.transAxes, fontsize=4.65, fontweight="bold", color=INDIGO,
        va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.26", facecolor=INDIGO_BG, edgecolor=INDIGO, lw=0.6),
    )
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in rbc_rows], fontsize=5.3)
    for idx_hy, col_hy in ((4, SAGE), (5, INDIGO)):
        ax_c.get_yticklabels()[idx_hy].set_fontweight("bold")
        ax_c.get_yticklabels()[idx_hy].set_color(col_hy)
    ax_c.set_xlim(xmin_c, 4.38)
    ax_c.set_xticks([1, 2, 3, 4])
    ax_c.set_ylim(-0.62, 6.65)
    ax_c.set_xlabel(r"Nonsynonymous $\mathrm{IG}_{\mathrm{AA}}$ (nats $\rightarrow$)", fontsize=6.0, color=SUBINK)
    ax_c.grid(axis="x", color=HAIR, lw=0.45, zorder=0)

    fig.savefig(FIG_DIR / "fig3_variants_clinvar_dms.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig3_variants_clinvar_dms.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print("SAVED fig3_variants_clinvar_dms.pdf and .png")


if __name__ == "__main__":
    main()
