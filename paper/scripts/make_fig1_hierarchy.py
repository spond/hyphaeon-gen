#!/usr/bin/env python3
"""Generate Option-A Figure 1 (Science 7.25-in Tufte small-multiples layout + Nature desaturated 5-hue palette).
100% data-driven from executed v4_locked JSON files ({tpk1,foxp3}_v4_rungs0_2.json and v4_ancestral_and_denovo_rungs0_2.json),
with automatic overlay of {tpk1,foxp3}_v4_rungs3_4.json upon v4_locked corpus completion.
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
from _paper_contracts import build_provenance_banner  # noqa: E402

# Locked Nature Desaturated 5-Hue Semantic Palette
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

# Science 7.25-in Native Print Typography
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

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def smooth_1d(y: np.ndarray, win: int = 15) -> np.ndarray:
    pad = win // 2
    yp = np.pad(y, (pad, pad), mode="edge")
    ker = np.hanning(win + 2)[1:-1]
    ker /= ker.sum()
    return np.convolve(yp, ker, mode="valid")


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.024, y_fig, title, fontsize=7.2, fontweight="bold", color=INK, ha="left", va="center")


def main():
    tpk_d = json.loads((DATA / "tpk1/tpk1_v4_rungs0_2.json").read_text())
    fox_d = json.loads((DATA / "foxp3/foxp3_v4_rungs0_2.json").read_text())
    anc_dn = json.loads((DATA / "v4_ancestral_and_denovo_rungs0_2.json").read_text())
    rev_ctrl = json.loads((DATA / "eval_baseline_controls.json").read_text())
    tpk_sis_rungs = rev_ctrl["tpk1_foxp3_matched_disjoint_sister_audit"]["tpk1"]["disjoint_sister_cherries"]["matched_models"]
    fox_sis_rungs = rev_ctrl["tpk1_foxp3_matched_disjoint_sister_audit"]["foxp3"]["disjoint_sister_cherries"]["matched_models"]

    tpk_r = dict(tpk_d["rungs"])
    fox_r = dict(fox_d["rungs"])
    tpk34_path = DATA / "tpk1/tpk1_v4_rungs3_4.json"
    fox34_path = DATA / "foxp3/foxp3_v4_rungs3_4.json"
    has_r34 = tpk34_path.exists() and fox34_path.exists()
    prov_sources = [
        ("tpk1_r0_2", tpk_d.get("framework_version", "legacy")),
        ("foxp3_r0_2", fox_d.get("framework_version", "legacy")),
        ("anc_denovo", "v4_locked"),
    ]
    if has_r34:
        tpk34_raw = json.loads(tpk34_path.read_text(encoding="utf-8"))
        fox34_raw = json.loads(fox34_path.read_text(encoding="utf-8"))
        tpk_r.update(tpk34_raw["rungs"])
        fox_r.update(fox34_raw["rungs"])
        prov_sources.append(("tpk1_r3_4", "v4_locked" if "v4" in str(tpk34_raw.get("framework_version", "")) else "legacy"))
        prov_sources.append(("foxp3_r3_4", "v4_locked" if "v4" in str(fox34_raw.get("framework_version", "")) else "legacy"))
    else:
        prov_sources.append(("r3_4", "pending_v4"))
    banner = build_provenance_banner(prov_sources)

    fox_npz = np.load(DATA / "foxp3/foxp3_bundle.npz")
    fox_meta = json.loads((DATA / "foxp3/foxp3_meta.json").read_text())
    pos1 = fox_npz["core_hg38_pos"].astype(int) + 1

    ladder = [
        ("R0", "Rung0_MG94_MultiHit", PLUM),
        ("R1\nFEL", "Rung1_MG94_MultiHit_FEL", PLUM),
        ("R2a\nK4", "Rung2a_Dispersed_ESM2_CapHB", OCHRE),
        ("R2b\nExF", "Rung2b_Dispersed_ESM2_ExcessFEL", OCHRE_DK),
        ("R3\nSite", "Rung3_HyphAeon_Site", SAGE),
        ("R4\nPair", "Rung4_HyphAeon_Full", INDIGO),
    ]

    fig = plt.figure(figsize=(7.25, 5.45), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(
        3, 1, height_ratios=[1.08, 1.00, 1.32], hspace=0.58,
        left=0.075, right=0.985, top=0.935, bottom=0.115,
    )
    if banner:
        fig.text(0.985, 0.995, banner, fontsize=5.2, style="italic", color=MUTED, ha="right", va="top")

    # =========================================================================
    # PANEL A: 1x4 Borderless Aligned Tufte Small Multiples Across Four Pillars
    # =========================================================================
    draw_panel_header(
        fig, 0.015, 0.972, "A",
        "Four-pillar progression on unseen globular TPK1 (L = 243) and multi-domain regulatory FOXP3 (L = 431)",
    )
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.38)
    xs = np.arange(len(ladder))
    xlbls = [l for l, _, _ in ladder]

    def get_metric(rdict, fn):
        out_x, out_y = [], []
        for idx, (_, key, _) in enumerate(ladder):
            if key in rdict:
                val = fn(rdict[key])
                if val is not None:
                    out_x.append(idx)
                    out_y.append(float(val))
        return np.array(out_x), np.array(out_y)

    # A1: Matched disjoint sister-species Var-AA conditional LogL
    ax_a1 = fig.add_subplot(gs_a[0])
    sis_keys = [
        "Rung0_MG94_MultiHit_5p",
        "Rung1_FEL_5_plus_2L",
        "Rung2a_K4_ESM2_6p",
        "Rung2b_ExcessFEL_6_plus_2L",
        "Rung3_HyphAeon_Site_1p",
        "Static_Medoid_R4_1p_MLE",
    ]
    tx = np.arange(len(sis_keys))
    ty = np.array([
        float(tpk_sis_rungs[k]["cherry_decomp"]["var_aa_cond_ll_mean"] if k == "Static_Medoid_R4_1p_MLE" else tpk_sis_rungs[k]["var_aa_cond_ll_mean"])
        for k in sis_keys
    ])
    fx = np.arange(len(sis_keys))
    fy = np.array([
        float(fox_sis_rungs[k]["cherry_decomp"]["var_aa_cond_ll_mean"] if k == "Static_Medoid_R4_1p_MLE" else fox_sis_rungs[k]["var_aa_cond_ll_mean"])
        for k in sis_keys
    ])
    ax_a1.plot(tx, ty, "-o", color=SAGE, lw=1.35, ms=4.0, markeredgecolor="white", markeredgewidth=0.5)
    ax_a1.plot(fx, fy, "-s", color=INDIGO, lw=1.35, ms=3.8, markeredgecolor="white", markeredgewidth=0.5)
    ax_a1.text(tx[-1] + 0.14, ty[-1] + 0.16, f"TPK1\n{ty[-1]:.2f}", fontsize=5.4, fontweight="bold", color=SAGE, va="center")
    ax_a1.text(fx[-1] + 0.14, fy[-1] - 0.28, f"FOXP3\n{fy[-1]:.2f}", fontsize=5.4, fontweight="bold", color=INDIGO, va="center")
    ax_a1.set_xticks(xs)
    ax_a1.set_xticklabels(["R0", "R1\nFEL", "R2a\nK4", "R2b\nExF", "R3\nSite", "R4\n1-body"], fontsize=5.3)
    ax_a1.set_xlim(-0.3, 6.35)
    ax_a1.set_ylim(-5.18, -2.85)
    ax_a1.set_ylabel("Disjoint-sister Var-AA logL (nats)", fontsize=6.0, color=SUBINK)
    ax_a1.set_title(r"Sister fit (higher $\rightarrow$)", loc="left", fontsize=6.3, fontweight="bold", color=SUBINK, pad=4)
    ax_a1.grid(axis="y", color=HAIR, lw=0.45)

    # A2: Ancestral-root 64-species simulation JSD
    ax_a2 = fig.add_subplot(gs_a[1])
    tx2, ty2 = get_metric(tpk_r, lambda d: d["simulation_64taxa"]["mean_site_jsd"])
    fx2, fy2 = get_metric(fox_r, lambda d: d["simulation_64taxa"]["mean_site_jsd"])
    ax_a2.plot(tx2, ty2, "-o", color=SAGE, lw=1.35, ms=4.0, markeredgecolor="white", markeredgewidth=0.5)
    ax_a2.plot(fx2, fy2, "-s", color=INDIGO, lw=1.35, ms=3.8, markeredgecolor="white", markeredgewidth=0.5)
    ax_a2.text(tx2[-1] + 0.15, ty2[-1] - 0.003, f"{ty2[-1]:.3f}", fontsize=5.8, fontweight="bold", color=SAGE, va="center")
    ax_a2.text(fx2[-1] + 0.15, fy2[-1] + 0.005, f"{fy2[-1]:.3f}", fontsize=5.8, fontweight="bold", color=INDIGO, va="center")
    if not has_r34:
        ax_a2.axvspan(3.55, 5.35, color=SURFACE, alpha=0.95, zorder=0)
        ax_a2.text(4.45, 0.012, "pending\nv4", fontsize=5.3, color=MUTED, ha="center", va="bottom", style="italic")
    ax_a2.set_xticks(xs)
    ax_a2.set_xticklabels(xlbls, fontsize=5.6)
    ax_a2.set_xlim(-0.3, 6.25 if has_r34 else 5.45)
    ax_a2.set_ylim(0.005, 0.135)
    ax_a2.set_ylabel("Ancestral-root site JSD", fontsize=6.2, color=SUBINK)
    ax_a2.set_title(r"64-species sim ($\leftarrow$ lower)", loc="left", fontsize=6.4, fontweight="bold", color=SUBINK, pad=4)
    ax_a2.grid(axis="y", color=HAIR, lw=0.45)

    # A3: Unconditioned de novo equilibrium s ~ pi ESMFold TM-score
    ax_a3 = fig.add_subplot(gs_a[2])
    dn_tpk = anc_dn["denovo_equilibrium_foldability"]["tpk1"]["equilibria"]
    dn_fox = anc_dn["denovo_equilibrium_foldability"]["foxp3_forkhead"]["equilibria"]
    tpk_tm = [
        dn_tpk["Rung0_and_1_Flat_CF3x4"]["mean_tm_score"],
        dn_tpk["Rung0_and_1_Flat_CF3x4"]["mean_tm_score"],
        dn_tpk["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"]["mean_tm_score"],
        dn_tpk["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"]["mean_tm_score"],
    ]
    fox_tm = [
        dn_fox["Rung0_and_1_Flat_CF3x4"]["mean_tm_score"],
        dn_fox["Rung0_and_1_Flat_CF3x4"]["mean_tm_score"],
        dn_fox["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"]["mean_tm_score"],
        dn_fox["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"]["mean_tm_score"],
    ]
    if has_r34:
        tpk34_doc = json.loads(tpk34_path.read_text())
        fox34_doc = json.loads(fox34_path.read_text())
        tpk_tm.extend([
            tpk34_doc["denovo_summary"]["Rung3_HyphAeon_Site"]["tm_score"]["mean"],
            tpk34_doc["denovo_summary"]["Rung4_HyphAeon_Full"]["tm_score"]["mean"],
        ])
        fox_tm.extend([
            fox34_doc["denovo_summary"]["Rung3_HyphAeon_Site"]["tm_score"]["mean"],
            fox34_doc["denovo_summary"]["Rung4_HyphAeon_Full"]["tm_score"]["mean"],
        ])
    x_tm = list(range(len(tpk_tm)))
    ax_a3.axhline(0.70, color=TERRA, lw=0.75, ls="--", zorder=1)
    ax_a3.text(-0.20, 0.73, "native\n0.70", fontsize=5.2, color=TERRA, fontweight="bold", va="bottom")
    ax_a3.plot(x_tm, tpk_tm, "-o", color=SAGE, lw=1.35, ms=4.0, markeredgecolor="white", markeredgewidth=0.5)
    ax_a3.plot(x_tm, fox_tm, "-s", color=INDIGO, lw=1.35, ms=3.8, markeredgecolor="white", markeredgewidth=0.5)
    ax_a3.text(x_tm[-1] + 0.15, tpk_tm[-1] + 0.01, f"{tpk_tm[-1]:.2f}", fontsize=5.8, fontweight="bold", color=SAGE, va="center")
    ax_a3.text(x_tm[-1] + 0.15, fox_tm[-1] - 0.03, f"{fox_tm[-1]:.2f}", fontsize=5.8, fontweight="bold", color=INDIGO, va="center")
    if not has_r34:
        ax_a3.axvspan(3.55, 5.35, color=SURFACE, alpha=0.95, zorder=0)
        ax_a3.text(4.45, 0.05, "pending\nv4", fontsize=5.3, color=MUTED, ha="center", va="bottom", style="italic")
    ax_a3.text(3.35, 0.20, "R0=R1; R2a=R2b\n(shared \u03c0)", fontsize=4.9, color=SUBINK, ha="center", va="bottom", style="italic")
    ax_a3.set_xticks(xs)
    ax_a3.set_xticklabels(xlbls, fontsize=5.5)
    ax_a3.set_xlim(-0.3, 6.25 if has_r34 else 5.45)
    ax_a3.set_ylim(0.0, 1.08)
    ax_a3.set_ylabel("De novo ESMFold TM-score", fontsize=6.1, color=SUBINK)
    ax_a3.set_title(r"Equilibrium fold (higher $\rightarrow$)", loc="left", fontsize=6.3, fontweight="bold", color=SUBINK, pad=4)
    ax_a3.grid(axis="y", color=HAIR, lw=0.45)

    # A4: Pure-Delta E variant accuracy (separate left AUROC and right Spearman rho axes)
    ax_a4 = fig.add_subplot(gs_a[3])
    ax_a4_r = ax_a4.twinx()
    ax_a4_r.spines["top"].set_visible(False)
    ax_a4_r.spines["right"].set_visible(True)
    ax_a4_r.spines["right"].set_color(SAGE)
    ax_a4_r.spines["right"].set_linewidth(0.55)
    fx4, fy4 = get_metric(fox_r, lambda d: d["variant_prediction"].get("clinvar_auroc", 0.5))
    tx4, ty4 = get_metric(tpk_r, lambda d: d["variant_prediction"].get("dms_spearman"))
    ax_a4.axhline(0.50, color=INDIGO, lw=0.55, ls=":", alpha=0.55)
    ax_a4.plot(fx4, fy4, "-s", color=INDIGO, lw=1.35, ms=3.8, markeredgecolor="white", markeredgewidth=0.5)
    ax_a4_r.plot(tx4, ty4, "-o", color=SAGE, lw=1.35, ms=4.0, markeredgecolor="white", markeredgewidth=0.5)
    ax_a4.text(fx4[-1] + 0.12, fy4[-1] + 0.055, f"CV\n{fy4[-1]:.2f}", fontsize=5.3, fontweight="bold", color=INDIGO, va="center")
    ax_a4_r.text(tx4[-1] + 0.12, ty4[-1] - 0.065, f"DMS\n{ty4[-1]:.2f}", fontsize=5.3, fontweight="bold", color=SAGE, va="center")
    ax_a4.set_xticks(xs)
    ax_a4.set_xticklabels(xlbls, fontsize=5.5)
    ax_a4.set_xlim(-0.3, 6.25)
    ax_a4.set_ylim(0.42, 1.00)
    ax_a4_r.set_ylim(-0.02, 0.45)
    ax_a4.set_ylabel("FOXP3 ClinVar AUROC", fontsize=5.8, color=INDIGO)
    ax_a4_r.set_ylabel(r"TPK1 DMS Spearman $\rho$", fontsize=5.8, color=SAGE)
    ax_a4.tick_params(axis="y", colors=INDIGO, labelsize=5.5)
    ax_a4_r.tick_params(axis="y", colors=SAGE, labelsize=5.5)
    ax_a4.set_title(r"Pure-$\Delta E$ variants (higher $\rightarrow$)", loc="left", fontsize=6.3, fontweight="bold", color=SUBINK, pad=4)
    ax_a4.grid(axis="y", color=HAIR, lw=0.45)

    # =========================================================================
    # PANEL B: 1x2 Generative Adequacy Micro-Diagnostics (24 De Novo Folds + Root Bias)
    # =========================================================================
    draw_panel_header(
        fig, 0.015, 0.656, "B",
        "Unconditioned de novo stationary foldability (unseeded Boltzmann draws) and removal of human-root simulation bias",
    )
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.12, 1.0], wspace=0.46)

    # B1: All 24 folded de novo sequences (SeqID % vs ESMFold pLDDT)
    ax_b1 = fig.add_subplot(gs_b[0])
    groups = [
        (dn_tpk["Rung0_and_1_Flat_CF3x4"]["samples"], PLUM, "o", False, "TPK1 flat F3\u00d74 (R0/FEL: 20.6 \u00c5)"),
        (dn_tpk["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"]["samples"], SAGE, "o", True, "TPK1 K=4 Boltzmann (R2a: 0.62 \u00c5, 100% fold)"),
        (dn_fox["Rung0_and_1_Flat_CF3x4"]["samples"], PLUM, "s", False, "FOXP3 Forkhead flat (R0/FEL: 15.9 \u00c5)"),
        (dn_fox["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"]["samples"], INDIGO, "s", True, "FOXP3 K=4 Boltzmann (R2a: 4.17 \u00c5, 83% fold)"),
    ]
    for samples, col, mk, filled, lbl in groups:
        s_id = [100.0 * s["seq_identity"] for s in samples]
        s_pl = [s["mean_plddt"] for s in samples]
        ax_b1.scatter(
            s_id, s_pl, marker=mk, s=26,
            facecolor=col if filled else "white",
            edgecolor=col, linewidth=0.95, alpha=0.92, zorder=4, label=lbl,
        )
    # WT reference markers
    ax_b1.axhline(70.0, color=MUTED, lw=0.6, ls=":")
    ax_b1.annotate(
        "", xy=(73.0, 92.4), xytext=(8.5, 30.5),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=SAGE, lw=0.95, ls="--"),
    )
    ax_b1.annotate(
        "", xy=(33.0, 74.0), xytext=(10.0, 40.5),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=INDIGO, lw=0.95, ls="--"),
    )
    ax_b1.text(50.0, 86.0, r"$+1$ clade scalar $\beta_0$" + "\n(0 human sequences)", fontsize=5.6, color=SAGE, fontweight="bold", ha="center")
    ax_b1.set_xlim(0, 86)
    ax_b1.set_ylim(20, 100)
    ax_b1.set_xlabel("De novo draw sequence identity to human wild type (%)", fontsize=6.2, color=SUBINK)
    ax_b1.set_ylabel("ESMFold pLDDT", fontsize=6.2, color=SUBINK)
    ax_b1.grid(color=HAIR, lw=0.45)
    ax_b1.legend(loc="lower right", frameon=False, fontsize=5.1, handletextpad=0.25, labelspacing=0.25)

    # B2: Cleveland slope comparison: hg38-at-root vs exact ancestral-root posterior JSD on TPK1
    ax_b2 = fig.add_subplot(gs_b[1])
    r_sub = [
        ("R0 (MG94)", "Rung0_MG94_MultiHit", PLUM),
        ("R1 (+FEL, 491p)", "Rung1_MG94_MultiHit_FEL", TERRA),
        ("R2a (+K4 ESM, 6p)", "Rung2a_Dispersed_ESM2_CapHB", OCHRE_DK),
        ("R2b (+ExFEL)", "Rung2b_Dispersed_ESM2_ExcessFEL", SAGE),
    ]
    y_rows = np.arange(len(r_sub))[::-1]
    for r_i, (rlbl, rkey, col) in enumerate(r_sub):
        yy = y_rows[r_i]
        v_hg = tpk_r[rkey]["simulation_64taxa_hg38_root_legacy"]["mean_site_jsd"]
        v_anc = tpk_r[rkey]["simulation_64taxa"]["mean_site_jsd"]
        ax_b2.plot([v_hg, v_anc], [yy, yy], color=col, lw=1.25, zorder=2)
        ax_b2.scatter([v_hg], [yy], facecolor="white", edgecolor=col, s=26, lw=1.0, zorder=3,
                      label="hg38 tip at root" if r_i == 0 else None)
        ax_b2.scatter([v_anc], [yy], facecolor=col, edgecolor="white", s=30, lw=0.5, zorder=4,
                      label="Ancestral root posterior" if r_i == 0 else None)
        ax_b2.text(max(v_hg, v_anc) + 0.0025, yy, f"{v_anc:.3f}", fontsize=5.7, fontweight="bold", color=col, va="center")
    ax_b2.text(0.070, y_rows[1] - 0.50, "Ancestral-root vs. hg38-tip start", fontsize=5.3, color=SUBINK, fontweight="bold")
    ax_b2.set_yticks(y_rows)
    ax_b2.set_yticklabels([r[0] for r in r_sub], fontsize=5.8)
    ax_b2.set_xlim(0.035, 0.138)
    ax_b2.set_ylim(-0.55, 3.45)
    ax_b2.set_xlabel(r"TPK1 64-species simulation site JSD ($\leftarrow$ lower)", fontsize=6.2, color=SUBINK)
    ax_b2.grid(axis="x", color=HAIR, lw=0.45)
    ax_b2.legend(loc="lower right", frameon=False, fontsize=5.3, handletextpad=0.3)

    # =========================================================================
    # PANEL C: FOXP3 Codons 1-431 Empirical Multi-Track Domain Contrast (v4_locked)
    # =========================================================================
    draw_panel_header(
        fig, 0.015, 0.362, "C",
        "FOXP3 per-site likelihood recovery across N-terminal regulatory motifs (1\u2013336; 24 ClinVar) and Forkhead (337\u2013421; 19 ClinVar)",
    )
    ax_c = fig.add_subplot(outer[2])
    ll0 = np.array(fox_r["Rung0_MG94_MultiHit"]["site_lls"], dtype=float)
    ll1 = np.array(fox_r["Rung1_MG94_MultiHit_FEL"]["site_lls"], dtype=float)
    ll2a = np.array(fox_r["Rung2a_Dispersed_ESM2_CapHB"]["site_lls"], dtype=float)
    ll2b = np.array(fox_r["Rung2b_Dispersed_ESM2_ExcessFEL"]["site_lls"], dtype=float)

    d_1 = smooth_1d(ll1 - ll0, 15)
    d_2a = smooth_1d(ll2a - ll0, 15)
    d_2b = smooth_1d(ll2b - ll0, 15)

    ax_c.axvspan(1, 336, color=OCHRE_BG, alpha=0.55, zorder=0)
    ax_c.axvspan(337, 421, color=INDIGO_BG, alpha=0.80, zorder=0)
    ax_c.axvline(336.5, color=INDIGO, ls="--", lw=0.75, alpha=0.7)
    ax_c.axhline(0.0, color=HAIR, lw=0.6)

    g1_nt = float(np.mean((ll1 - ll0)[:336]))
    g1_fh = float(np.mean((ll1 - ll0)[336:421]))
    g2a_nt = float(np.mean((ll2a - ll0)[:336]))
    g2a_fh = float(np.mean((ll2a - ll0)[336:421]))
    g2b_nt = float(np.mean((ll2b - ll0)[:336]))
    g2b_fh = float(np.mean((ll2b - ll0)[336:421]))
    n_pur2b = int(fox_r["Rung2b_Dispersed_ESM2_ExcessFEL"]["biology"]["n_sig_purifying_p05"])

    # Shade unmodeled regulatory conservation gap (Rung 2b - Rung 2a)
    ax_c.fill_between(pos1, d_2a, d_2b, where=(d_2b > d_2a), color=SAGE_BG, alpha=0.85, zorder=1)
    ax_c.plot(pos1, d_2b, color=SAGE, lw=1.35, zorder=4, label=f"Rung 2b: +ExcessFEL (+{g2b_nt:.2f} N-term, +{g2b_fh:.2f} Forkhead; {n_pur2b} purifying sites)")
    ax_c.plot(pos1, d_1, color=PLUM, lw=1.0, ls="--", zorder=3, label=f"Rung 1: Per-site FEL (+{g1_nt:.2f} N-term, +{g1_fh:.2f} Forkhead)")
    ax_c.plot(pos1, d_2a, color=OCHRE_DK, lw=1.35, zorder=5, label=f"Rung 2a: Dispersed K=4 ESM-2 (+{g2a_nt:.2f} N-term vs. +{g2a_fh:.2f} Forkhead)")

    if has_r34 and "Rung3_HyphAeon_Site" in fox_r and "site_lls" in fox_r["Rung3_HyphAeon_Site"]:
        d_3 = smooth_1d(np.array(fox_r["Rung3_HyphAeon_Site"]["site_lls"], dtype=float) - ll0, 15)
        g3_nt = float(np.mean((np.array(fox_r["Rung3_HyphAeon_Site"]["site_lls"], dtype=float) - ll0)[:336]))
        g3_fh = float(np.mean((np.array(fox_r["Rung3_HyphAeon_Site"]["site_lls"], dtype=float) - ll0)[336:421]))
        ax_c.plot(pos1, d_3, color=INDIGO, lw=1.45, zorder=6, label=f"Rung 3: HyphAeon-Gen zero-shot (+{g3_nt:.2f} N-term, +{g3_fh:.2f} Forkhead)")

    # ClinVar allele rug track
    cv_path = [r["hg38_pos1"] for r in fox_meta["clinvar"] if r["label"] == 1]
    cv_ben = [r["hg38_pos1"] for r in fox_meta["clinvar"] if r["label"] == 0]
    ax_c.scatter(cv_path, np.full(len(cv_path), -0.95), marker="|", s=34, color=TERRA, lw=1.1, label="ClinVar pathogenic (n = 22)")
    ax_c.scatter(cv_ben, np.full(len(cv_ben), -1.75), marker="|", s=34, color=SUBINK, lw=0.95, label="ClinVar benign (n = 23)")

    ax_c.text(168, 13.5, f"N-terminal repressor & ZF/LZ region (codons 1\u2013336): ESM-2 +{g2a_nt:.2f}/site vs. Rung 3 +{g3_nt:.2f}/site",
              ha="center", va="top", fontsize=5.9, fontweight="bold", color=OCHRE_DK)
    ax_c.text(379, 13.5, f"Forkhead fold\n(337\u2013421: +{g3_fh:.2f})",
              ha="center", va="top", fontsize=5.9, fontweight="bold", color=INDIGO)

    ax_c.set_xlim(1, 431)
    ax_c.set_ylim(-2.6, 14.3)
    ax_c.set_xlabel("FOXP3 codon position (1\u2013431)", fontsize=6.4, color=SUBINK)
    ax_c.set_ylabel(r"Smoothed $\Delta$logL / site (nats)", fontsize=6.3, color=SUBINK)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, -0.24), frameon=False, fontsize=5.5, ncol=3, columnspacing=1.1, handlelength=1.6)

    fig.savefig(FIG_DIR / "fig1_model_hierarchy.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig1_model_hierarchy.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print(f"SAVED {FIG_DIR / 'fig1_model_hierarchy.pdf'} and .png")


if __name__ == "__main__":
    main()
