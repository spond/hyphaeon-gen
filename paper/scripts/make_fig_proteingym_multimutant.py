#!/usr/bin/env python3
"""Generate Figure 9 (paper/figures/fig_proteingym_multimutant.{pdf,png}):
Zero-shot combinatorial multi-mutant fitness, depth crossover, and conserved-contact epistasis
across ProteinGym v1.3 (69 assays, 1,840,084 variants) and EpistasisBench (50 Tsuboyama_2023
folding domains, 50,812 double mutants), read strictly from bundled JSON artifacts in paper/data/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

# Locked Nature Desaturated 5-Hue Semantic Palette (paper/STYLE_SPEC.md)
INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"
SURFACE = "#F8F9FB"

INDIGO = "#2B4C7E"
INDIGO_BG = "#EDF2F8"
INDIGO_LT = "#BACBE2"

SAGE = "#2E7D73"
SAGE_BG = "#EDF6F4"
SAGE_LT = "#A9D5CE"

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
    "font.size": 6.2,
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

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.022, y_fig, title, fontsize=7.0, fontweight="bold", color=INK, ha="left", va="center")


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    pg_path = DATA / "proteingym69_epistasisbench50_rank6_50shard.json"
    t100_path = DATA / "test100_78cluster_rank6_50shard.json"
    ctrl_path = DATA / "eval_methodology_sensitivity_controls.json"
    lit_path = DATA / "proteingym_literature_comparators.json"
    bars_path = DATA / "eval_benchmark_controls.json"
    for req_p in (pg_path, t100_path, ctrl_path, lit_path, bars_path):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required bundled JSON artifact: {req_p}")

    doc = json.loads(pg_path.read_text(encoding="utf-8"))
    t100 = json.loads(t100_path.read_text(encoding="utf-8"))
    ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))["cr2_cr7_proteingym_and_epistasisbench_controls"]
    lit = json.loads(lit_path.read_text(encoding="utf-8"))
    bars_v3 = json.loads(bars_path.read_text(encoding="utf-8"))

    m_sum = doc["proteingym_69_summary_by_model"]
    c_sum = ctrl["proteingym_summary"]
    h47_boots = bars_v3["proteingym_matched_official_comparators"]["holdout_47_hyphaeon_gen_bootstraps"]
    eb = doc["epistasisbench_50_summary"]
    c_eb = ctrl["epistasisbench_summary"]
    b1b_pg = doc["single_pass_mps_latency"]["proteingym_66targets_bucket1b_conserved_contact_active_frac"]
    lat_ms = doc["single_pass_mps_latency"]["rank6_rung4_head_ms"]["median"]

    fig = plt.figure(figsize=(7.25, 2.92))
    gs = gridspec.GridSpec(
        1, 3,
        figure=fig,
        left=0.058, right=0.988, bottom=0.175, top=0.845,
        wspace=0.33,
        width_ratios=[1.02, 1.15, 1.03],
    )

    # =========================================================================
    # PANEL A: Mutation-Depth Crossover (k = 1, 2, 3, 4, 5+) with group counts
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    draw_panel_header(fig, 0.018, 0.942, "A", "Mutation-depth trajectory (1.84M variants)")

    depths_x = np.arange(5, dtype=float)
    depth_keys = ["pg_depth1_sp", "pg_depth2_sp", "pg_depth3_sp", "pg_depth4_sp", "pg_depth5p_sp"]
    n_grp_keys = ["n_groups_d1", "n_groups_d2", "n_groups_d3", "n_groups_d4", "n_groups_d5p"]
    n_grps = [int(c_sum["rank6_50shard_blind_acl_eb"]["all_69"][nk]) for nk in n_grp_keys]

    y_r2a = np.array([float(c_sum["rung2a_esm2"]["all_69"][k]) for k in depth_keys])
    y_r3 = np.array([float(c_sum["rung3_site"]["all_69"][k]) for k in depth_keys])
    y_r6_raw = np.array([float(c_sum["rank6_50shard_raw"]["all_69"][k]) for k in depth_keys])
    # Consistent damped Eq. S12 Rank-6 + Blind EB series matching Table 4 & bootstrap CIs
    y_r6_eb = np.array([float(c_sum["rank6_50shard_blind_acl_eb"]["all_69"][k]) for k in depth_keys])

    ax_a.axvspan(1.55, 4.35, color=INDIGO_BG, alpha=0.58, zorder=0)
    ax_a.fill_between(depths_x, y_r2a, y_r6_eb, where=(y_r6_eb >= y_r2a), color=INDIGO_LT, alpha=0.24, zorder=1)

    ax_a.plot(depths_x, y_r2a, ls="--", lw=1.25, color=OCHRE, marker="o", ms=3.7, mfc="white", mew=1.0,
              label="Rung 2a (K=4 ESM-2)", zorder=3)
    ax_a.plot(depths_x, y_r3, ls=":", lw=1.2, color=SAGE, marker="s", ms=3.2,
              label="Rung 3 (site, J=0)", zorder=3)
    ax_a.plot(depths_x, y_r6_raw, ls="-.", lw=1.25, color=PLUM, marker="^", ms=3.6,
              label="Rung 4 (Rank-6 raw)", zorder=4)
    ax_a.plot(depths_x, y_r6_eb, ls="-", lw=1.85, color=INDIGO, marker="o", ms=4.2,
              label="Rung 4 + Blind EB", zorder=5)

    # Literature reference markers from bundled proteingym_literature_comparators.json
    esm_d2 = float(lit["depth_reference_markers"]["ESM2_650M"]["depth2_sp"])
    esm_d5 = float(lit["depth_reference_markers"]["ESM2_650M"]["depth5p_sp"])
    tev_d2 = float(lit["depth_reference_markers"]["TranceptEVE_L"]["depth2_sp"])
    tev_d5 = float(lit["depth_reference_markers"]["TranceptEVE_L"]["depth5p_sp"])

    ax_a.scatter([1.0, 4.0], [esm_d2, esm_d5], marker="x", s=18, lw=1.0, color=OCHRE_DK, zorder=4)
    ax_a.scatter([1.0, 4.0], [tev_d2, tev_d5], marker="D", s=15, facecolor="white", edgecolor=SUBINK, lw=0.85, zorder=4)
    ax_a.text(3.92, esm_d5 + 0.010, f"ESM-2\n({esm_d5:.3f})", fontsize=5.4, color=OCHRE_DK, ha="right", va="bottom")
    ax_a.text(3.88, tev_d5 + 0.018, f"TranceptEVE\n({tev_d5:.3f})", fontsize=5.3, color=SUBINK, ha="right", va="bottom")

    gain_d5 = y_r6_eb[4] - y_r2a[4]
    ax_a.annotate(
        f"+{gain_d5:.3f}",
        xy=(4.0, y_r6_eb[4]), xytext=(4.0, 0.5 * (y_r6_eb[4] + y_r2a[4])),
        fontsize=5.8, fontweight="bold", color=INDIGO, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=INDIGO_LT, lw=0.55),
    )

    ax_a.set_xticks(depths_x)
    xlbls = [f"1\n({n_grps[0]})", f"2\n({n_grps[1]})", f"3\n({n_grps[2]})", f"4\n({n_grps[3]})", rf"$\geq\!5$" + f"\n({n_grps[4]})"]
    ax_a.set_xticklabels(xlbls, fontsize=5.6)
    ax_a.set_xlim(-0.25, 4.35)
    ax_a.set_ylim(0.02, 0.53)
    ax_a.set_xlabel("Mutation depth $k$ (active groups $n$)", fontsize=6.3)
    ax_a.set_ylabel(r"Mean Spearman $\rho_s$", fontsize=6.4)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=HAIR,
                framealpha=0.96, fontsize=4.95, handlelength=1.35, borderpad=0.24, labelspacing=0.16)

    # =========================================================================
    # PANEL B: Holdout-47 Multi-Mutant Leaderboard (0 Dev-22 Calibration Overlap)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    draw_panel_header(fig, 0.355, 0.942, "B", "Holdout-47 leaderboard (0 Dev-22 overlap)")

    r6_raw_up = float(c_sum["rank6_50shard_raw"]["holdout_47"]["pg_uniprot_avg_sp"])
    r6_raw_sb = float(c_sum["rank6_50shard_raw"]["holdout_47"]["pg_selection_balanced_sp"])
    r6_raw_ci = tuple(float(x) for x in h47_boots["holdout_47_upsel45_rank6_raw"]["ci95"])

    r3_eb_up = float(c_sum["rung3_blind_acl_eb"]["holdout_47"]["pg_uniprot_avg_sp"])
    r3_eb_sb = float(c_sum["rung3_blind_acl_eb"]["holdout_47"]["pg_selection_balanced_sp"])

    r6_eb_up = float(c_sum["rank6_50shard_blind_acl_eb"]["holdout_47"]["pg_uniprot_avg_sp"])
    r6_eb_sb = float(c_sum["rank6_50shard_blind_acl_eb"]["holdout_47"]["pg_selection_balanced_sp"])
    r6_eb_ci = tuple(float(x) for x in h47_boots["holdout_47_upsel45_rank6_blind_eb"]["ci95"])

    lit_by_id = {m["id"]: m for m in lit["leaderboard_models"]}
    rows_b = [
        ("Rung 4 (Rank-6 raw)", r6_raw_up, r6_raw_sb, PLUM, PLUM_BG, f"{lat_ms:.0f} ms (0 fit)", r6_raw_ci),
        (lit_by_id["EVmutation"]["label"], lit_by_id["EVmutation"]["holdout_47_uniprot_sp"], lit_by_id["EVmutation"]["holdout_47_selbal_sp"], MUTED, SURFACE, lit_by_id["EVmutation"]["fit_tag"], None),
        (lit_by_id["ESM2_650M"]["label"], lit_by_id["ESM2_650M"]["holdout_47_uniprot_sp"], lit_by_id["ESM2_650M"]["holdout_47_selbal_sp"], OCHRE, OCHRE_BG, lit_by_id["ESM2_650M"]["fit_tag"], None),
        (lit_by_id["EVE_ens"]["label"], lit_by_id["EVE_ens"]["holdout_47_uniprot_sp"], lit_by_id["EVE_ens"]["holdout_47_selbal_sp"], MUTED, SURFACE, lit_by_id["EVE_ens"]["fit_tag"], None),
        ("Rung 3 + Blind EB", r3_eb_up, r3_eb_sb, SAGE, SAGE_BG, "J=0 (0 fit)", None),
        ("Rank-6 + Blind EB", r6_eb_up, r6_eb_sb, INDIGO, INDIGO_BG, f"{lat_ms:.0f} ms (0 fit)", r6_eb_ci),
        (lit_by_id["TranceptEVE_L"]["label"], lit_by_id["TranceptEVE_L"]["holdout_47_uniprot_sp"], lit_by_id["TranceptEVE_L"]["holdout_47_selbal_sp"], SUBINK, SURFACE, lit_by_id["TranceptEVE_L"]["fit_tag"], None),
        (lit_by_id["GEMME"]["label"], lit_by_id["GEMME"]["holdout_47_uniprot_sp"], lit_by_id["GEMME"]["holdout_47_selbal_sp"], SUBINK, SURFACE, lit_by_id["GEMME"]["fit_tag"], None),
        (lit_by_id["PoET"]["label"], lit_by_id["PoET"]["holdout_47_uniprot_sp"], lit_by_id["PoET"]["holdout_47_selbal_sp"], TERRA, TERRA_BG, lit_by_id["PoET"]["fit_tag"], None),
    ]
    rows_b.sort(key=lambda r: r[1])

    yb = np.arange(len(rows_b), dtype=float)
    ax_b.axvline(float(lit_by_id["PoET"]["holdout_47_uniprot_sp"]), ls=":", lw=0.75, color=MUTED, zorder=1)

    for idx, (lbl, up_v, sb_v, col, bg, tag, ci) in enumerate(rows_b):
        is_feat = lbl.startswith("Rank-6") or lbl.startswith("Rung ")
        ax_b.barh(idx, up_v - 0.30, left=0.30, height=0.58, color=bg, edgecolor=col,
                  lw=(1.1 if lbl == "Rank-6 + Blind EB" else 0.7), zorder=2)
        ax_b.scatter([up_v], [idx], s=(22 if is_feat else 15), color=col, zorder=4)
        if ci is not None:
            ax_b.plot([ci[0], ci[1]], [idx, idx], lw=1.1, color=col, zorder=3)
        ax_b.scatter([sb_v], [idx], marker="D", s=13, facecolor="white", edgecolor=col, lw=0.90, zorder=4)
        txt_x = (ci[1] + 0.004) if ci is not None else (up_v + 0.004)
        ax_b.text(txt_x, idx, f"{up_v:.3f}",
                  fontsize=(5.6 if lbl == "Rank-6 + Blind EB" else 5.2),
                  fontweight=("bold" if lbl == "Rank-6 + Blind EB" else "normal"),
                  color=(INDIGO if lbl == "Rank-6 + Blind EB" else INK),
                  va="center", ha="left")
        ax_b.text(0.730, idx, tag, fontsize=4.85, color=(INDIGO if lbl == "Rank-6 + Blind EB" else SUBINK),
                  va="center", ha="right")

    ax_b.scatter([], [], s=17, color=INDIGO, label=r"UniProt $\rho_s$")
    ax_b.scatter([], [], marker="D", s=13, facecolor="white", edgecolor=INDIGO, lw=0.90, label=r"Sel-Bal $\rho_s$")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=5.45)
    for tick, r in zip(ax_b.get_yticklabels(), rows_b):
        if r[0] == "Rank-6 + Blind EB":
            tick.set_fontweight("bold")
            tick.set_color(INDIGO)
    ax_b.set_xlim(0.30, 0.736)
    ax_b.set_xticks([0.35, 0.45, 0.55])
    ax_b.set_xlabel(r"Holdout-47 Spearman $\rho_s$ (95% bootstrap CI)", fontsize=6.3)
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 1.00), ncol=2, frameon=False,
                fontsize=5.3, handletextpad=0.25, columnspacing=0.8)

    # =========================================================================
    # PANEL C: Conserved-Contact Retention & EpistasisBench (including TOGA-disjoint)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[0.60, 1.40], hspace=0.44)
    draw_panel_header(fig, 0.680, 0.942, "C", "Conserved contacts & EpistasisBench")

    # Top sub-panel: Conditional conserved 3D contact retention (Bucket 1b)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    b1b_toga_r4 = 100.0 * float(t100["rank4_50shard"]["graph_and_conservation_summary"]["bucket1b_conserved_contact_active_frac_gt0p05"])
    b1b_toga_r6 = 100.0 * float(t100["rank6_50shard"]["graph_and_conservation_summary"]["bucket1b_conserved_contact_active_frac_gt0p05"])
    b1b_pg_r4 = 100.0 * float(b1b_pg["rank4"])
    b1b_pg_r6 = 100.0 * float(b1b_pg["rank6"])

    yc1 = np.array([0.0, 1.0])
    h1 = 0.32
    ax_c1.barh(yc1 + h1 / 2, [b1b_toga_r4, b1b_pg_r4], height=h1, color=PLUM_BG, edgecolor=PLUM, lw=0.75, label="Rank-4 (co-ev.)")
    ax_c1.barh(yc1 - h1 / 2, [b1b_toga_r6, b1b_pg_r6], height=h1, color=INDIGO_BG, edgecolor=INDIGO, lw=0.95, label="Rank-6 (distill.)")
    ax_c1.text(b1b_toga_r6 + 2.0, -h1 / 2, f"{b1b_toga_r6:.1f}%", fontsize=5.5, fontweight="bold", color=INDIGO, va="center")
    ax_c1.text(b1b_pg_r6 + 2.0, 1.0 - h1 / 2, f"{b1b_pg_r6:.1f}%", fontsize=5.5, fontweight="bold", color=INDIGO, va="center")
    ax_c1.text(b1b_toga_r4 + 1.8, h1 / 2, f"{b1b_toga_r4:.1f}%", fontsize=5.2, color=PLUM, va="center")
    ax_c1.text(b1b_pg_r4 + 1.8, 1.0 + h1 / 2, f"{b1b_pg_r4:.1f}%", fontsize=5.2, color=PLUM, va="center")
    ax_c1.set_yticks(yc1)
    ax_c1.set_yticklabels(["TOGA-100", "PG-66"], fontsize=5.6)
    ax_c1.set_xlim(0, 108)
    ax_c1.set_xticks([0, 50, 100])
    ax_c1.set_xlabel("In-graph conserved contact retention (%)", fontsize=5.8, labelpad=1.5)
    ax_c1.legend(loc="lower right", bbox_to_anchor=(1.02, 1.01), ncol=2, frameon=False,
                 fontsize=5.0, handlelength=1.05, columnspacing=0.6)

    # Bottom sub-panel: EpistasisBench pairwise ddG_int Spearman + direct ESM-2 contact ref
    ax_c2 = fig.add_subplot(gs_c[1, 0])
    esm_contact_ref_sp = float(c_eb["all_50"]["mean_sp_rung4b_esm2_contact_ref"])
    ax_c2.axhline(0.0, ls="--", lw=0.65, color=MUTED, zorder=1)
    ax_c2.axhline(esm_contact_ref_sp, ls=":", lw=0.85, color=OCHRE_DK, zorder=1)
    ax_c2.text(-0.44, esm_contact_ref_sp + 0.092, f"ESM-2 contact ref. ({esm_contact_ref_sp:.2f})",
               fontsize=4.85, color=OCHRE_DK, ha="left", va="bottom")

    splits_eb = [
        ("All-50", float(eb["all_50"]["ddg_int_sp_rank4"]), float(eb["all_50"]["ddg_int_sp_rank6"]),
         eb["all_50"]["bootstrap_5000_ddg_sp_rank6_vs_rank4"]["ci95_b"],
         eb["all_50"]["bootstrap_5000_ddg_sp_rank6_vs_rank4"]["ci95_a"],
         float(eb["all_50"]["auroc_rank6"])),
        ("Holdout-32", float(eb["holdout_32"]["ddg_int_sp_rank4"]), float(eb["holdout_32"]["ddg_int_sp_rank6"]),
         eb["holdout_32"]["bootstrap_5000_ddg_sp_rank6_vs_rank4"]["ci95_b"],
         eb["holdout_32"]["bootstrap_5000_ddg_sp_rank6_vs_rank4"]["ci95_a"],
         float(eb["holdout_32"]["auroc_rank6"])),
        ("ConfirmB-13", float(eb["confirm_b_13"]["ddg_int_sp_rank4"]), float(eb["confirm_b_13"]["ddg_int_sp_rank6"]),
         eb["confirm_b_13"]["bootstrap_5000_ddg_sp_rank6_vs_rank4"]["ci95_b"],
         eb["confirm_b_13"]["bootstrap_5000_ddg_sp_rank6_vs_rank4"]["ci95_a"],
         float(eb["confirm_b_13"]["auroc_rank6"])),
    ]
    xc2 = np.arange(len(splits_eb), dtype=float)
    w2 = 0.29

    for i, (slbl, r4_sp, r6_sp, r4_ci, r6_ci, r6_auc) in enumerate(splits_eb):
        ax_c2.bar(i - w2 / 2, r4_sp, width=w2, color=PLUM_BG, edgecolor=PLUM, lw=0.8, zorder=2)
        if r4_ci is not None:
            ax_c2.plot([i - w2 / 2, i - w2 / 2], r4_ci, lw=0.95, color=PLUM, zorder=3)

        ax_c2.bar(i + w2 / 2, r6_sp, width=w2, color=INDIGO_BG, edgecolor=INDIGO, lw=0.95, zorder=2)
        if r6_ci is not None:
            ax_c2.plot([i + w2 / 2, i + w2 / 2], r6_ci, lw=1.05, color=INDIGO, zorder=3)
            top_y = float(r6_ci[1]) + 0.012
        else:
            top_y = r6_sp + 0.016

        ax_c2.text(i + w2 / 2 + 0.02, top_y, f"AUC\n{r6_auc:.2f}",
                   fontsize=4.95, fontweight="bold", color=INDIGO, ha="center", va="bottom")

    ax_c2.set_xticks(xc2)
    ax_c2.set_xticklabels([s[0] for s in splits_eb], fontsize=5.45)
    ax_c2.set_xlim(-0.48, 2.48)
    ax_c2.set_ylim(-0.22, 0.43)
    ax_c2.set_yticks([-0.15, 0.0, 0.15, 0.30])
    ax_c2.set_ylabel(r"$\Delta\Delta G_{\mathrm{int}}$ Spearman $\rho_s$", fontsize=6.2)

    pdf_out = FIGS / "fig_proteingym_multimutant.pdf"
    png_out = FIGS / "fig_proteingym_multimutant.png"
    fig.savefig(pdf_out, dpi=300)
    fig.savefig(png_out, dpi=300)
    plt.close(fig)
    print(f"Wrote {pdf_out} and {png_out}")


if __name__ == "__main__":
    main()
