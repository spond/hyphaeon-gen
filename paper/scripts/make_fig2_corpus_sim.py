#!/usr/bin/env python3
"""Generate Option-A Figure 3 (fig2_corpus_physics_sim.pdf):
Science 7.25-in Tufte small-multiples layout + Nature desaturated 5-hue semantic palette.
Replaces vertical bar-chart walls with horizontal Cleveland dot plots and second-order co-evolution enrichment.
Auto-loads results_v4_locked/ when available (falling back with an explicit preliminary watermark to results_v3_mg94/).
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from _paper_contracts import build_provenance_banner, preflight_require_paths  # noqa: E402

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

BASE_PAPER = Path(__file__).resolve().parent.parent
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
    t1_v4 = V4_DIR / "test1_physics_sim.json"
    t1_v3 = V3_DIR / "test1_physics_sim.json"
    t4_v4 = V4_DIR / "test4_rung4_second_order.json"
    t4_v3 = V3_DIR / "test4_rung4_second_order.json"
    t1_sel = t1_v4 if t1_v4.exists() else t1_v3
    t4_sel = t4_v4 if t4_v4.exists() else t4_v3
    preflight_require_paths(
        [("test1_physics_sim_json", t1_sel), ("test4_rung4_second_order_json", t4_sel)],
        script_name="make_fig2_corpus_sim.py",
        note=(
            "Pre-rendered paper/figures/fig2_corpus_physics_sim.{pdf,png} is checked into the repository; "
            "regenerating corpus-scale panels requires external hyphaeon_gen_toga benchmark outputs."
        ),
    )
    t1 = json.loads(t1_sel.read_text(encoding="utf-8"))
    t4 = json.loads(t4_sel.read_text(encoding="utf-8"))
    banner = build_provenance_banner(
        [
            ("test1_physics_sim", "v4_locked" if t1_sel == t1_v4 else "v3_mg94"),
            ("test4_second_order", "v4_locked" if t4_sel == t4_v4 else "v3_mg94"),
        ]
    )

    dec = t1["decomposition"]
    sim = t1["invariants_and_gillespie"]

    rungs_dec = [
        ("R0\nMG94", "Rung0_MG94", PLUM),
        ("R2a\n+ESM-2", "Rung2_MG94_ESM2", OCHRE),
        ("R3\nSite", "Rung3_HyphAeon_SiteOnly", SAGE),
        ("R4\nFull", "Rung4_HyphAeon_Full", INDIGO),
    ]

    fig = plt.figure(figsize=(7.25, 4.45), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.05, 0.95], hspace=0.54,
        left=0.09, right=0.985, top=0.915, bottom=0.105,
    )

    if banner:
        fig.text(0.985, 0.992, banner, fontsize=5.3, style="italic", color=MUTED, ha="right", va="top")

    # =========================================================================
    # TOP ROW: Panel A (1,129-gene LogL Decomposition) + Panel B (Divergence Strata)
    # =========================================================================
    draw_panel_header(fig, 0.015, 0.955, "A", "Held-out <30%-ID likelihood (1,129 unseen genes)")
    draw_panel_header(fig, 0.525, 0.955, "B", "Nonsynonymous fit across branch divergence strata")
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.30)

    ax_a = fig.add_subplot(gs_top[0])
    x = np.arange(len(rungs_dec))
    joint = [dec[k]["joint_ll"] for _, k, _ in rungs_dec]
    var_cod = [dec[k]["variable_codon_conditional_ll"] for _, k, _ in rungs_dec]
    var_aa = [dec[k]["variable_aa_conditional_ll"] for _, k, _ in rungs_dec]

    ax_a.plot(x, joint, "-o", color=INK, lw=1.35, ms=3.8, markeredgecolor="white", markeredgewidth=0.5, label="All codon sites (7.32M)")
    ax_a.plot(x, var_cod, "-s", color=SAGE, lw=1.35, ms=3.6, markeredgecolor="white", markeredgewidth=0.5, label="Variable codons (2.42M)")
    ax_a.plot(x, var_aa, "-^", color=INDIGO, lw=1.45, ms=4.2, markeredgecolor="white", markeredgewidth=0.5, label="Variable AA sites (0.89M)")
    ax_a.text(3.10, joint[-1], f"{joint[-1]:.2f}", fontsize=5.7, fontweight="bold", color=INK, va="center")
    ax_a.text(3.10, var_cod[-1], f"{var_cod[-1]:.2f}", fontsize=5.7, fontweight="bold", color=SAGE, va="center")
    ax_a.text(3.10, var_aa[-1] - 0.14, f"{var_aa[-1]:.2f}", fontsize=5.7, fontweight="bold", color=INDIGO, va="center")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([l for l, _, _ in rungs_dec], fontsize=5.9)
    ax_a.set_xlim(-0.25, 3.55)
    ax_a.set_ylim(-5.75, -1.65)
    ax_a.set_ylabel(r"Log-likelihood / site (nats, higher $\rightarrow$)", fontsize=6.2, color=SUBINK)
    ax_a.grid(axis="y", color=HAIR, lw=0.45)
    ax_a.legend(loc="lower right", frameon=False, fontsize=5.4, handletextpad=0.3)

    ax_b = fig.add_subplot(gs_top[1])
    strata = ["shallow", "medium", "deep"]
    xs = np.arange(len(strata))
    y_by_rung = {}
    for lbl, key, col in rungs_dec:
        vals = np.array([dec[key]["var_aa_cond_by_stratum"][s] for s in strata])
        y_by_rung[key] = vals
        mk = "^" if "Full" in key else ("D" if "Site" in key else ("s" if "ESM" in key else "o"))
        ax_b.plot(xs, vals, f"-{mk}", color=col, lw=1.35, ms=4.0, markeredgecolor="white", markeredgewidth=0.5,
                  label=lbl.replace("\n", " "))
    y3 = y_by_rung["Rung3_HyphAeon_SiteOnly"]
    y4 = y_by_rung["Rung4_HyphAeon_Full"]
    ax_b.fill_between(xs, y3, y4, color=INDIGO, alpha=0.14)
    for s_i in range(len(strata)):
        gain = y4[s_i] - y3[s_i]
        ax_b.text(xs[s_i], y4[s_i] + 0.12, f"+{gain:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=INDIGO)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(["Shallow\n(d \u2264 0.15)", "Medium\n(0.15\u20130.35)", "Deep\n(d > 0.35)"], fontsize=5.9)
    ax_b.set_xlim(-0.3, 2.3)
    ax_b.set_ylim(-5.65, -2.05)
    ax_b.set_ylabel(r"Var-AA cond. logL (nats, higher $\rightarrow$)", fontsize=6.2, color=SUBINK)
    ax_b.grid(axis="y", color=HAIR, lw=0.45)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.57), frameon=False, fontsize=5.3, ncol=2, columnspacing=0.8, handletextpad=0.3)

    # =========================================================================
    # BOTTOM ROW: Panel C (1x4 Horizontal Cleveland Dot Plots: 1st- & 2nd-Order Realism)
    # =========================================================================
    draw_panel_header(
        fig, 0.015, 0.458, "C",
        "64-species simulation realism (30 unseen genes): first-order marginals and second-order structural co-evolution",
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.26)
    sim_models = [
        ("R0 (MG94)", "Rung0_MG94", "Rung0_MG94", PLUM),
        ("R2a (+ESM-2)", "Rung2_MG94_ESM2", "Rung2_MG94_ESM2", OCHRE_DK),
        ("R3 (Site)", "Rung3_HyphAeon_SiteOnly", "Rung3_HyphAeon_SiteOnly", SAGE),
        ("R4 (Full)", "Rung4_HyphAeon_Full", "Rung4_HyphAeon_Full", INDIGO),
    ]
    y_rows = np.arange(len(sim_models))[::-1]
    true_ref = sim["true_64taxa"]
    mod_stats = sim["models"]
    coev_models = t4["part_b_sim_coevolution"]["models"]

    panels_c = [
        (r"Site JSD ($\leftarrow$ lower)", [mod_stats[k]["mean_site_jsd"] for _, k, _, _ in sim_models], None, (0.015, 0.125), "{:.3f}"),
        ("Pairwise AA div.", [mod_stats[k]["mean_pairwise_aa_div"] for _, k, _, _ in sim_models], true_ref["mean_pairwise_aa_div"], (0.072, 0.165), "{:.3f}"),
        ("Grantham from hg38", [mod_stats[k]["mean_grantham_from_hg38"] for _, k, _, _ in sim_models], true_ref["mean_grantham_from_hg38"], (1.03, 1.62), "{:.2f}"),
        (r"3D contact $C_{ij}$ corr. ($\rightarrow$)", [coev_models[ck]["Cij_pearson_act_esm_lr"] for _, _, ck, _ in sim_models], 0.0, (-0.01, 0.155), "{:.3f}"),
    ]

    for m_i, (xlab, vals, ref_v, xlim, fmt) in enumerate(panels_c):
        ax_c = fig.add_subplot(gs_bot[m_i])
        if ref_v is not None:
            ax_c.axvline(ref_v, color=TERRA if m_i < 3 else MUTED, ls="--", lw=0.85, zorder=1)
            ref_tag = f"nat {fmt.format(ref_v)}" if m_i < 3 else "null 0"
            ax_c.text(ref_v, 3.35, ref_tag, fontsize=5.1, fontweight="bold",
                      color=TERRA if m_i < 3 else SUBINK, ha="center" if m_i < 3 else "left", va="bottom")
        for r_i, ((rlbl, _, _, col), val) in enumerate(zip(sim_models, vals)):
            yy = y_rows[r_i]
            base_x = ref_v if ref_v is not None else xlim[0]
            ax_c.plot([base_x, val], [yy, yy], color=HAIR, lw=1.2, zorder=2)
            ax_c.scatter([val], [yy], color=col, s=28, edgecolor="white", lw=0.5, zorder=4)
            dx = (xlim[1] - xlim[0]) * 0.045
            if ref_v is not None and m_i in (1, 2) and val < ref_v:
                ha, tx_pos, ty_pos = "right", val - dx, yy
            elif val > xlim[0] + 0.72 * (xlim[1] - xlim[0]):
                ha, tx_pos, ty_pos = "right", val - dx, yy + 0.20
            else:
                ha, tx_pos, ty_pos = "left", val + dx, yy
            ax_c.text(tx_pos, ty_pos, fmt.format(val),
                      fontsize=5.5, fontweight="bold", color=col, ha=ha, va="center")
        ax_c.set_yticks(y_rows)
        ax_c.set_yticklabels([r[0] for r in sim_models] if m_i == 0 else [], fontsize=5.8)
        ax_c.set_xlim(*xlim)
        ax_c.set_ylim(-0.55, 3.65)
        ax_c.set_xlabel(xlab, fontsize=6.1, color=SUBINK)
        ax_c.grid(axis="x", color=HAIR, lw=0.45)

    fig.savefig(FIG_DIR / "fig2_corpus_physics_sim.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig2_corpus_physics_sim.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print("SAVED fig2_corpus_physics_sim.pdf and .png")


if __name__ == "__main__":
    main()
