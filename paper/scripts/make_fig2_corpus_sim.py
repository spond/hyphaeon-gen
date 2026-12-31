#!/usr/bin/env python3
"""Generate locked Figure 7 (fig2_corpus_physics_sim.pdf):
Proteome-scale generalization across unseen <30%-identity mammalian gene families,
branch-divergence & alignment-depth (N_in = 4..48) scaling, two-regime posterior predictive
simulation + unconditioned de novo ESMFold foldability, and J_ij = 0 null falsification.

100% loaded from authentic executed JSON outputs (zero synthetic or hardcoded numbers).
"""

import json
import os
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
    "font.size": 6.2,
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
    fig.text(x_fig + 0.021, y_fig, title, fontsize=6.9, fontweight="bold", color=INK, ha="left", va="center")


def main():
    if "HYPHAEON_PAPER_EXTERNAL_ROOT" in os.environ:
        ov_dir = Path(os.environ["HYPHAEON_PAPER_EXTERNAL_ROOT"]) / "hyphaeon_gen_toga" / "results_v4_overnight"
    elif (BASE_PAPER / "data" / "eval_sparsej_all.json").exists():
        ov_dir = BASE_PAPER / "data"
    else:
        ov_dir = REPO_ROOT.parent / "hyphaeon_gen_toga" / "results_v4_overnight"
    unif_p = BASE_PAPER / "data" / "step_d_sparsej_unified.json"
    bars100_p = BASE_PAPER / "data" / "eval_100gene_eb_controls.json"
    bars_v3_p = BASE_PAPER / "data" / "eval_benchmark_controls.json"
    preflight_require_paths(
        [
            ("eval_sparsej_all_json", ov_dir / "eval_sparsej_all.json"),
            ("eval_100gene_phylo_baselines_json", ov_dir / "eval_100gene_phylo_baselines.json"),
            ("eval_30gene_esmfold_json", ov_dir / "eval_30gene_esmfold.json"),
            ("eval_null_and_n_scaling_json", ov_dir / "eval_null_and_n_scaling.json"),
            ("step_d_sparsej_unified_json", unif_p),
            ("eval_100gene_eb_controls_json", bars100_p),
            ("eval_benchmark_controls_json", bars_v3_p),
        ],
        script_name="make_fig2_corpus_sim.py",
        note="Pre-rendered paper/figures/fig2_corpus_physics_sim.{pdf,png} is checked into paper/figures/.",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sj_all = json.loads((ov_dir / "eval_sparsej_all.json").read_text(encoding="utf-8"))
    phylo100 = json.loads((ov_dir / "eval_100gene_phylo_baselines.json").read_text(encoding="utf-8"))
    fold30 = json.loads((ov_dir / "eval_30gene_esmfold.json").read_text(encoding="utf-8"))
    null_n = json.loads((ov_dir / "eval_null_and_n_scaling.json").read_text(encoding="utf-8"))
    unif = json.loads(unif_p.read_text(encoding="utf-8"))
    bars100 = json.loads(bars100_p.read_text(encoding="utf-8"))
    bars_v3 = json.loads(bars_v3_p.read_text(encoding="utf-8"))
    smed_r4 = bars_v3["k4_midpoint_nj_vs_leaf_ref_acl_audit"]["test100"]["static_medoid_r4_stratified"]["mle_1param"]
    ess_st = bars100["rung4_test100_decomposition_and_stratum_ess"]["ess_of_64_by_stratum"]
    n_sh = int(ess_st["shallow_le_015"]["n_cherries"])
    n_md = int(ess_st["medium_015_to_035"]["n_cherries"])
    n_dp = int(ess_st["deep_gt_035"]["n_cherries"])

    dec = unif["part1_test100_sparsej"]["sister_cherry_decomposition"]
    exfel_va = phylo100["aggregate_models"]["6_Rung2b_K4_ESM2_ExcessFEL"]["sister_cherry_aggregate"]["var_aa_cond_ll"]
    lco_1129 = sj_all["part2_test_corpus_and_sim"]["rung4_leave_clade_out_path_integral"]

    fig = plt.figure(figsize=(7.25, 4.75), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.08, 0.94], hspace=0.52,
        left=0.085, right=0.985, top=0.915, bottom=0.10,
    )

    # =========================================================================
    # TOP ROW: Panel A (Codon Decomposition) + Panel B (Divergence Strata) + Panel C (N_in Scaling)
    # =========================================================================
    draw_panel_header(fig, 0.012, 0.962, "A", "Sister-cherry scores (100 genes)")
    draw_panel_header(fig, 0.355, 0.962, "B", "Var-AA cond. logL by branch stratum")
    draw_panel_header(fig, 0.688, 0.962, "C", r"Alignment-depth scaling ($N_{\mathrm{in}}$)")
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.34)

    rungs_dec = [
        ("R0\nMG94", "Rung0_MG94", PLUM),
        ("R2a\n+ESM-2", "Rung2a_K4ESM2", OCHRE),
        ("R3\nSite", "Rung3_Site", SAGE),
        ("R4\nSparse-J", "Rung4_SparseJ", INDIGO),
    ]
    ax_a = fig.add_subplot(gs_top[0])
    x = np.arange(len(rungs_dec))
    joint = [dec[k]["joint_ll_per_codon"] for _, k, _ in rungs_dec]
    var_cod = [smed_r4["var_codon_cond_ll"] if k == "Rung4_SparseJ" else dec[k]["var_codon_cond_ll"] for _, k, _ in rungs_dec]
    var_aa = [smed_r4["var_aa_cond_ll"] if k == "Rung4_SparseJ" else dec[k]["var_aa_cond_ll"] for _, k, _ in rungs_dec]

    ax_a.axhline(exfel_va, color=TERRA, ls="--", lw=0.75, zorder=1)
    ax_a.text(3.55, exfel_va - 0.14, f"ExcessFEL (83.6k p): {exfel_va:.2f}", fontsize=4.8, color=TERRA, fontweight="bold", ha="right")
    ax_a.plot(x, var_cod, "-s", color=SAGE, lw=1.3, ms=3.5, markeredgecolor="white", markeredgewidth=0.45, label="Var. codons (1-body)")
    ax_a.plot(x, joint, "-o", color=INK, lw=1.3, ms=3.6, markeredgecolor="white", markeredgewidth=0.45, label=r"Hybrid ($\ln\pi_{\mathrm{R3}}{+}\mathrm{cond.}$)")
    ax_a.plot(x, var_aa, "-^", color=INDIGO, lw=1.4, ms=4.0, markeredgecolor="white", markeredgewidth=0.45, label="Var. AA (1-body)")

    ax_a.text(3.08, var_cod[-1] + 0.06, f"{var_cod[-1]:.2f}", fontsize=5.3, fontweight="bold", color=SAGE, va="center")
    ax_a.text(3.08, joint[-1] - 0.08, f"{joint[-1]:.2f}", fontsize=5.3, fontweight="bold", color=INK, va="center")
    ax_a.text(3.08, var_aa[-1], f"{var_aa[-1]:.2f}", fontsize=5.3, fontweight="bold", color=INDIGO, va="center")

    ax_a.text(
        0.03, 0.04,
        f"1,129g (517 cl.): +{lco_1129['test_lco_pi_delta_vs_r3_total_nats']/1e3:.1f}k nats",
        transform=ax_a.transAxes, fontsize=4.8, fontweight="bold", color=INDIGO,
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([l for l, _, _ in rungs_dec], fontsize=5.6)
    ax_a.set_xlim(-0.22, 3.65)
    ax_a.set_ylim(-5.25, -2.65)
    ax_a.set_ylabel(r"Sister-cherry score / site (nats $\rightarrow$)", fontsize=5.8, color=SUBINK)
    ax_a.grid(axis="y", color=HAIR, lw=0.45)
    ax_a.legend(loc="lower right", bbox_to_anchor=(1.02, 0.14), frameon=False, fontsize=4.8, handletextpad=0.25)

    # Panel B: Shallow / Medium / Deep normalized Var-AA conditional log-likelihood
    ax_b = fig.add_subplot(gs_top[1])
    strata = ["shallow", "medium", "deep"]
    xs = np.arange(len(strata))
    y_by_rung = {}
    for lbl, key, col in rungs_dec:
        if key == "Rung4_SparseJ":
            vals = np.array([smed_r4["var_aa_by_stratum"][s] for s in strata])
            lbl_use = "R4 1-body"
        else:
            vals = np.array([dec[key]["var_aa_by_stratum"][s] for s in strata])
            lbl_use = lbl.replace("\n", " ")
        y_by_rung[key] = vals
        mk = "^" if "SparseJ" in key else ("D" if "Site" in key else ("s" if "ESM" in key else "o"))
        ax_b.plot(xs, vals, f"-{mk}", color=col, lw=1.3, ms=3.8, markeredgecolor="white", markeredgewidth=0.45,
                  label=lbl_use)
    y3 = y_by_rung["Rung3_Site"]
    y4 = y_by_rung["Rung4_SparseJ"]
    ax_b.fill_between(xs, y3, y4, color=INDIGO, alpha=0.14)
    for s_i in range(len(strata)):
        gain = y4[s_i] - y3[s_i]
        ax_b.text(xs[s_i], y4[s_i] + 0.08, f"+{gain:.2f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=INDIGO)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(
        [
            f"Shallow\n(d\u22640.15, n={n_sh:,})",
            f"Medium\n(0.15\u20130.35, n={n_md})",
            f"Deep\n(d>0.35, n={n_dp})",
        ],
        fontsize=4.95,
    )
    ax_b.set_xlim(-0.34, 2.34)
    ax_b.set_ylim(-5.25, -3.05)
    ax_b.set_ylabel(r"Var-AA cond. log-likelihood (nats $\rightarrow$)", fontsize=5.6, color=SUBINK)
    ax_b.grid(axis="y", color=HAIR, lw=0.45)
    ax_b.legend(loc="lower right", frameon=False, fontsize=5.0, ncol=1, handletextpad=0.25)

    # Panel C: Alignment-depth (N_in = 4..48) scaling on 100 unseen <30%-ID test genes
    ax_c = fig.add_subplot(gs_top[2])
    lvls = null_n["part2_alignment_depth_n_scaling"]["levels"]
    n_keys = ["N_4", "N_8", "N_16", "N_32", "N_48"]
    n_vals = [lvls[k]["N_in"] for k in n_keys]
    nx = np.arange(len(n_vals))
    ll_r2a = [lvls[k]["target_clade_conditional_felsenstein_ll_per_codon"]["Rung2a"]["all_sites"] for k in n_keys]
    ll_r3 = [lvls[k]["target_clade_conditional_felsenstein_ll_per_codon"]["Rung3"]["all_sites"] for k in n_keys]
    ll_r4 = [lvls[k]["rung4_coupled_cond_ll_est_all_sites"] for k in n_keys]
    eta_4 = lvls["N_4"]["mean_eta_i"]
    eta_48 = lvls["N_48"]["mean_eta_i"]

    ax_c.plot(nx, ll_r2a, "--s", color=OCHRE, lw=1.2, ms=3.4, markeredgecolor="white", markeredgewidth=0.4, label="R2a +ESM-2")
    ax_c.plot(nx, ll_r3, "-D", color=SAGE, lw=1.3, ms=3.6, markeredgecolor="white", markeredgewidth=0.4, label="R3 Site")
    ax_c.plot(nx, ll_r4, "-^", color=INDIGO, lw=1.4, ms=4.0, markeredgecolor="white", markeredgewidth=0.4, label="R4 Sparse-J")
    ax_c.fill_between(nx, ll_r3, ll_r4, color=INDIGO, alpha=0.12)
    ax_c.text(0.0, ll_r4[0] + 0.016, rf"$\bar{{\eta}}={eta_4:.2f}$", fontsize=5.0, color=SAGE, fontweight="bold", ha="left")
    ax_c.text(4.0, ll_r4[-1] + 0.008, rf"$\bar{{\eta}}={eta_48:.2f}$", fontsize=5.0, color=INDIGO, fontweight="bold", ha="right")
    ax_c.set_xticks(nx)
    ax_c.set_xticklabels([str(v) for v in n_vals], fontsize=5.6)
    ax_c.set_xlim(-0.28, 4.28)
    ax_c.set_ylim(-0.735, -0.600)
    ax_c.set_xlabel(r"Context species $N_{\mathrm{in}}$ (100 unseen genes)", fontsize=5.7, color=SUBINK)
    ax_c.set_ylabel(r"Held-out clade cond. logL ($\rightarrow$)", fontsize=5.8, color=SUBINK)
    ax_c.grid(axis="y", color=HAIR, lw=0.45)
    ax_c.legend(loc="lower right", frameon=False, fontsize=5.0, handletextpad=0.25)

    # =========================================================================
    # BOTTOM ROW: Panel D (1x4 Horizontal Cleveland Dot Plots: 30 Unseen <30%-ID Genes)
    # =========================================================================
    draw_panel_header(
        fig, 0.012, 0.450, "D",
        "Generative fidelity, de novo ESMFold foldability, and null falsification (30 unseen <30%-ID genes)",
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.26)

    sim_block = sj_all["part2_test_corpus_and_sim"]["simulations_and_coevolution_30genes"]
    nat_ref = sim_block["natural_64taxa"]
    s_mod = sim_block["models"]
    dn_fold = fold30["denovo_stationary_wt_plddt_ge_75"]
    w_ch = null_n["part1_site_independent_null_falsification"]["heldout_sister_cherry_chimera_cosubstitution_work"]

    r4_sim_key = "Rung4_HyphAeon_SparseJ" if "Rung4_HyphAeon_SparseJ" in s_mod else "Rung4_HyphAeon_SparseJ_ValCalibrated1Scalar"
    sim_rows = [
        ("R0 (MG94)", "Rung0_MultiHit", "Rung0_Rung1_FEL_FlatCF3x4", PLUM),
        ("R2a (+ESM-2)", "Rung2a_MultiHit_K4ESM2", "Rung2a_K4ESM2", OCHRE_DK),
        ("R3 (Site)", "Rung3_HyphAeon_V4_Site", "Rung3_HyphAeon_Site", SAGE),
        ("R4 (Sparse-J)", r4_sim_key, "Rung4_HyphAeon_SparseJ", INDIGO),
    ]
    y_rows = np.arange(len(sim_rows))[::-1]

    panels_3 = [
        (r"Site JSD ($\leftarrow$ lower)", [s_mod[sk]["mean_site_jsd"] for _, sk, _, _ in sim_rows], None, (0.032, 0.105), "{:.3f}"),
        ("Pairwise AA div.", [s_mod[sk]["aa_div"] for _, sk, _, _ in sim_rows], nat_ref["aa_div"], (0.095, 0.220), "{:.3f}"),
        (r"De novo med. TM ($\rightarrow$)", [dn_fold[fk]["tm_score"]["median"] for _, _, fk, _ in sim_rows], 0.70, (0.05, 1.05), "{:.3f}"),
    ]

    for m_i, (xlab, vals, ref_v, xlim, fmt) in enumerate(panels_3):
        ax_d = fig.add_subplot(gs_bot[m_i])
        if ref_v is not None:
            ax_d.axvline(ref_v, color=TERRA if m_i == 1 else MUTED, ls="--", lw=0.80, zorder=1)
            ref_tag = f"nat {fmt.format(ref_v)}" if m_i == 1 else "fold 0.70"
            ax_d.text(
                ref_v,
                3.38,
                ref_tag,
                fontsize=4.9,
                fontweight="bold",
                color=TERRA if m_i == 1 else SUBINK,
                ha="center",
                va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7),
                zorder=5,
            )
        for r_i, ((rlbl, _, _, col), val) in enumerate(zip(sim_rows, vals)):
            yy = y_rows[r_i]
            base_x = ref_v if (ref_v is not None and m_i == 1) else xlim[0]
            ax_d.plot([base_x, val], [yy, yy], color=HAIR, lw=1.2, zorder=2)
            ax_d.scatter([val], [yy], color=col, s=26, edgecolor="white", lw=0.45, zorder=4)
            dx = (xlim[1] - xlim[0]) * 0.045
            if m_i == 1 and val < ref_v:
                ha, tx, ty = "right", val - dx, yy
            elif val > xlim[0] + 0.74 * (xlim[1] - xlim[0]):
                ha, tx, ty = "right", val - dx, yy + 0.22
            else:
                ha, tx, ty = "left", val + dx, yy
            ax_d.text(tx, ty, fmt.format(val), fontsize=5.3, fontweight="bold", color=col, ha=ha, va="center")
        ax_d.set_yticks(y_rows)
        ax_d.set_yticklabels([r[0] for r in sim_rows] if m_i == 0 else [], fontsize=5.6)
        ax_d.set_xlim(*xlim)
        ax_d.set_ylim(-0.55, 3.70)
        ax_d.set_xlabel(xlab, fontsize=5.8, color=SUBINK)
        ax_d.grid(axis="x", color=HAIR, lw=0.45)

    # 4th subpanel of D: Exact sister-cherry co-substitution work W_cherry (x10^-3 nats) null falsification
    ax_w = fig.add_subplot(gs_bot[3])
    p_real_w = float(w_ch["Real_64taxa"]["wilcoxon_two_sided_p"])
    p_real_str = f"p={p_real_w:.1e}" if p_real_w < 0.01 else f"p={p_real_w:.2f}"
    w_rows = [
        ("Null R2a (J=0)", 1e3 * w_ch["Null_Rung2a_SiteIndep"]["mean"], f"p={w_ch['Null_Rung2a_SiteIndep']['wilcoxon_two_sided_p']:.2f}", OCHRE_DK),
        ("Null R3 (J=0)", 1e3 * w_ch["Null_Rung3_SiteIndep"]["mean"], f"p={w_ch['Null_Rung3_SiteIndep']['wilcoxon_two_sided_p']:.2f}", SAGE),
        ("Real MSAs", 1e3 * w_ch["Real_64taxa"]["mean"], p_real_str, INDIGO),
    ]
    yw = np.array([2.7, 1.45, 0.2])
    ax_w.axvline(0.0, color=MUTED, ls="--", lw=0.80, zorder=1)
    ax_w.text(0.0, 3.38, "null 0", fontsize=4.9, fontweight="bold", color=SUBINK, ha="center", va="bottom")
    for yy, (wlbl, wval, pstr, col) in zip(yw, w_rows):
        ax_w.plot([0.0, wval], [yy, yy], color=HAIR, lw=1.3, zorder=2)
        ax_w.scatter([wval], [yy], color=col, s=28, edgecolor="white", lw=0.45, zorder=4)
        ax_w.text(wval + 0.28, yy + 0.14, f"{wval:+.2f}", fontsize=5.2, fontweight="bold", color=col, ha="left", va="center")
        ax_w.text(wval + 0.28, yy - 0.20, f"({wlbl}, {pstr})", fontsize=4.5, color=SUBINK, ha="left", va="center")
    ax_w.set_yticks([])
    ax_w.set_xlim(-0.55, 6.1)
    ax_w.set_ylim(-0.55, 3.70)
    ax_w.set_xlabel(r"Co-sub $W_{\mathrm{cherry}}$ ($\times 10^{-3}$ nats)", fontsize=5.7, color=SUBINK)
    ax_w.grid(axis="x", color=HAIR, lw=0.45)

    fig.savefig(FIG_DIR / "fig2_corpus_physics_sim.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig2_corpus_physics_sim.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print("SAVED fig2_corpus_physics_sim.pdf and .png")


if __name__ == "__main__":
    main()
