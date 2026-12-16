#!/usr/bin/env python3
"""Generate Option-A Figure 4 (fig3_variants_clinvar_dms.pdf):
Science 7.25-in Tufte horizontal Cleveland dot-plot layout + Nature desaturated 5-hue palette.
Replaces vertical grouped bar charts with aligned Cleveland dot plots + Mammalian CPD epistatic rescue.
Auto-loads results_v4_locked/ when available.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"
SURFACE = "#F8F9FB"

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
    "font.size": 6.4,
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

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from _paper_contracts import build_provenance_banner, preflight_require_paths  # noqa: E402

BASE_PAPER = SCRIPTS_DIR.parent
REPO_ROOT = BASE_PAPER.parent
TOGA_ROOT = REPO_ROOT.parent / "hyphaeon_gen_toga"
V4_DIR = TOGA_ROOT / "results_v4_locked"
V3_DIR = TOGA_ROOT / "results_v3_mg94"
FIG_DIR = BASE_PAPER / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.024, y_fig, title, fontsize=7.2, fontweight="bold", color=INK, ha="left", va="center")


def main():
    t2_v4, t2_v3 = V4_DIR / "test2_clinvar.json", V3_DIR / "test2_clinvar.json"
    t3_v4, t3_v3 = V4_DIR / "test3_proteingym.json", V3_DIR / "test3_proteingym.json"
    t4_v4, t4_v3 = V4_DIR / "test4_rung4_second_order.json", V3_DIR / "test4_rung4_second_order.json"
    t2_sel = t2_v4 if t2_v4.exists() else t2_v3
    t3_sel = t3_v4 if t3_v4.exists() else t3_v3
    t4_sel = t4_v4 if t4_v4.exists() else t4_v3
    preflight_require_paths(
        [("test2_clinvar_json", t2_sel), ("test3_proteingym_json", t3_sel), ("test4_rung4_second_order_json", t4_sel)],
        script_name="make_fig3_variants.py",
        note=(
            "Pre-rendered paper/figures/fig3_variants_clinvar_dms.{pdf,png} is checked into the repository; "
            "regenerating corpus-scale variant panels requires external hyphaeon_gen_toga benchmark outputs."
        ),
    )
    t2 = json.loads(t2_sel.read_text(encoding="utf-8"))
    t3 = json.loads(t3_sel.read_text(encoding="utf-8"))
    t4 = json.loads(t4_sel.read_text(encoding="utf-8"))
    banner = build_provenance_banner(
        [
            ("test2_clinvar", "v4_locked" if t2_sel == t2_v4 else "v3_mg94"),
            ("test3_proteingym", "v4_locked" if t3_sel == t3_v4 else "v3_mg94"),
            ("test4_second_order", "v4_locked" if t4_sel == t4_v4 else "v3_mg94"),
        ]
    )

    fig = plt.figure(figsize=(7.25, 3.25), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.42, left=0.175, right=0.985, top=0.84, bottom=0.22)

    if banner:
        fig.text(0.985, 0.99, banner, fontsize=5.3, style="italic", color=MUTED, ha="right", va="top")

    # =========================================================================
    # PANEL A: ClinVar GRCh38 Horizontal Cleveland Dot Plot
    # =========================================================================
    draw_panel_header(fig, 0.015, 0.925, "A", "Zero-shot ClinVar pathogenicity (n = 85,955)")
    ax_a = fig.add_subplot(gs[0])
    cohorts = [
        ("Proteome-wide\n(n = 85,955)", "all_genes_zero_clinvar_supervision_all"),
        ("AM-matched\n(n = 14,442)", "all_genes_zero_clinvar_supervision_am_matched"),
        ("Unseen <30%-ID\n(n = 5,868)", "test_split_lt30pct_all"),
        ("Unseen <30% AM\n(n = 891)", "test_split_lt30pct_am_matched"),
    ]
    y_pos = np.arange(len(cohorts))[::-1]

    for row_i, (_, skey) in enumerate(cohorts):
        y = y_pos[row_i]
        m = t2[skey]["models"]
        esm = m["ESM2_650M_ZS"]["auroc"]
        r3 = m["Rung3_MG94_SiteOnly"]["auroc"]
        r4 = m["Rung4_MG94_Full_Potts"]["auroc"]
        am = m["AlphaMissense"]["auroc"]

        vals = [esm, r3, r4, am]
        ax_a.hlines(y, min(vals), max(vals), color=HAIR, lw=1.4, zorder=1)
        pts = [
            (esm, OCHRE, "o", 26, "ESM-2 (650M)"),
            (r3, SAGE, "D", 26, "HyphAeon R3 (Site)"),
            (r4, INDIGO, "s", 26, "HyphAeon R4 (Full)"),
            (am, TERRA, "*", 48, "AlphaMissense (sup.)"),
        ]
        for xv, col, mk, sz, lbl in pts:
            ax_a.scatter([xv], [y], color=col, marker=mk, s=sz, edgecolor="white", lw=0.45, zorder=4,
                         label=lbl if row_i == 0 else None)
        ax_a.text(min(esm, r3) - 0.0025, y, f"{esm:.3f}", ha="right", va="center", fontsize=5.4, fontweight="bold", color=OCHRE_DK)
        ax_a.text(am + 0.0025, y, f"{am:.3f}", ha="left", va="center", fontsize=5.4, fontweight="bold", color=TERRA)
        ax_a.text(r3, y + 0.20, f"{r3:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=SAGE)

    cpd_all = t4["part_a_cpd"]["all_splits"]["pathogenic_cpd"]["matched_non_carrier"]
    cpd_unseen = t4["part_a_cpd"]["test_split_lt30pct"]["pathogenic_cpd"]["matched_non_carrier"]
    ax_a.text(
        0.02, 0.03,
        f"480 mammalian CPDs: {100*cpd_all['frac_pos_nonzero']:.1f}% rescued (+{cpd_all['mean']:.2f} nats; unseen +{cpd_unseen['mean']:.2f})",
        transform=ax_a.transAxes, fontsize=5.1, fontweight="bold", color=INDIGO,
    )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([c[0] for c in cohorts], fontsize=5.8)
    ax_a.set_xlim(0.860, 0.982)
    ax_a.set_ylim(-0.75, 3.55)
    ax_a.set_xlabel(r"ClinVar GRCh38 AUROC (higher $\rightarrow$)", fontsize=6.2, color=SUBINK)
    ax_a.grid(axis="x", color=HAIR, lw=0.45)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), frameon=False, fontsize=5.4, ncol=2, columnspacing=1.0, handletextpad=0.25)

    # =========================================================================
    # PANEL B: Human ProteinGym v1.3 Horizontal Cleveland Dot Plot (Zero Bar Walls)
    # =========================================================================
    draw_panel_header(fig, 0.565, 0.925, "B", "Human ProteinGym DMS (66 assays)")
    ax_b = fig.add_subplot(gs[1])
    pg_rows = [
        ("Single-mut\n(All 66)", t3["overall"]["mean_d1_spearman"]["ESM2_650M"],
         t3["overall"]["mean_d1_spearman"]["Rung3_MG94_SiteOnly"],
         t3["overall"]["mean_d1_spearman"]["Rung4_MG94_Full"]),
        ("Single-mut\n(Unseen 6)", t3["unseen_val_test"]["mean_d1_spearman"]["ESM2_650M"],
         t3["unseen_val_test"]["mean_d1_spearman"]["Rung3_MG94_SiteOnly"],
         t3["unseen_val_test"]["mean_d1_spearman"]["Rung4_MG94_Full"]),
        ("Multi-mut\n(9 assays)", t3["overall"]["mean_dmulti_spearman"]["ESM2_650M"],
         t3["overall"]["mean_dmulti_spearman"]["Rung3_MG94_SiteOnly"],
         t3["overall"]["mean_dmulti_spearman"]["Rung4_MG94_Full_Potts"]),
        ("Pairwise \u0394\u0394E\n(2 assays)", 0.0, 0.0, t3["overall"]["mean_pairwise_epi_spearman"]),
    ]
    yb_pos = np.arange(len(pg_rows))[::-1]
    ax_b.axvline(0.0, color=MUTED, lw=0.65, ls=":")
    for r_i, (rlbl, v_esm, v_r3, v_r4) in enumerate(pg_rows):
        y = yb_pos[r_i]
        ax_b.hlines(y, min(v_esm, v_r3, v_r4), max(v_esm, v_r3, v_r4), color=HAIR, lw=1.4, zorder=1)
        ax_b.scatter([v_esm], [y], color=OCHRE, marker="o", s=26, edgecolor="white", lw=0.45, zorder=3,
                     label="ESM-2 (650M)" if r_i == 0 else None)
        ax_b.scatter([v_r3], [y], color=SAGE, marker="D", s=26, edgecolor="white", lw=0.45, zorder=4,
                     label="HyphAeon R3 (Site)" if r_i == 0 else None)
        ax_b.scatter([v_r4], [y], color=INDIGO, marker="s", s=26, edgecolor="white", lw=0.45, zorder=5,
                     label="HyphAeon R4 (Full)" if r_i == 0 else None)
        hi = max(v_esm, v_r3, v_r4)
        lo = min(v_esm, v_r3, v_r4)
        ax_b.text(hi + 0.010, y, f"{hi:.3f}", ha="left", va="center", fontsize=5.4, fontweight="bold",
                  color=OCHRE_DK if hi == v_esm else INDIGO)
        if hi - lo > 0.025:
            ax_b.text(lo - 0.008 if lo > 0.04 else lo + 0.008, y + (0.22 if lo <= 0.04 else 0.0),
                      f"{lo:.3f}", ha="right" if lo > 0.04 else "left", va="center", fontsize=5.3, fontweight="bold", color=SUBINK)

    ax_b.set_yticks(yb_pos)
    ax_b.set_yticklabels([r[0] for r in pg_rows], fontsize=5.8)
    ax_b.set_xlim(-0.03, 0.54)
    ax_b.set_ylim(-0.75, 3.55)
    ax_b.set_xlabel(r"Mean assay Spearman $\rho$ (higher $\rightarrow$)", fontsize=6.2, color=SUBINK)
    ax_b.grid(axis="x", color=HAIR, lw=0.45)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), frameon=False, fontsize=5.4, ncol=2, columnspacing=0.9, handletextpad=0.25)

    fig.savefig(FIG_DIR / "fig3_variants_clinvar_dms.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig3_variants_clinvar_dms.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print("SAVED fig3_variants_clinvar_dms.pdf and .png")


if __name__ == "__main__":
    main()
