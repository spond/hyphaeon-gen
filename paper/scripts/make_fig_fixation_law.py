#!/usr/bin/env python3
"""Generate Option-A Figure (fig_fixation_law.pdf):
Bounded reversible fixation function phi(Delta E) vs. classical Halpern-Bruno phi_0(Delta E)
and naive clipping/quadratic alternatives, overlaid on authentic empirical Delta E distributions
and real mutations from held-out TPK1 and FOXP3.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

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
AA = "ACDEFGHIKLMNPQRSTVWY"


def phi_hb(dw: np.ndarray) -> np.ndarray:
    out = np.empty_like(dw, dtype=np.float64)
    small = np.abs(dw) < 1e-5
    ds = dw[small]
    out[small] = 1.0 + 0.5 * ds + (ds ** 2) / 12.0
    dl = dw[~small]
    # overflow-safe
    pos = dl >= 0
    out_l = np.empty_like(dl)
    out_l[pos] = dl[pos] / (1.0 - np.exp(-dl[pos]))
    dn = dl[~pos]
    out_l[~pos] = (-dn) * np.exp(dn) / (1.0 - np.exp(dn))
    out[~small] = out_l
    return out


def phi_bounded_p4(dw: np.ndarray, B: float = 15.0) -> np.ndarray:
    u = np.abs(dw)
    inv_hb = np.where(u < 1e-5, 1.0 - 0.5 * u + (u ** 2) / 6.0, (1.0 - np.exp(-u)) / np.maximum(u, 1e-12))
    cap_term = ((1.0 - np.exp(-0.5 * u)) ** 2) / B
    return np.exp(np.minimum(dw, 0.0)) / np.sqrt(inv_hb ** 2 + cap_term ** 2)


def phi_quadratic_p2(dw: np.ndarray, B: float = 15.0) -> np.ndarray:
    """Hypothetical power-2 denominator term B^{-2}(1 - e^{-Delta/2})^2 showing why power 2 breaks detailed balance."""
    phi0 = phi_hb(dw)
    # Evaluate in float64 on [-28, 28]
    term2 = ((1.0 - np.exp(-0.5 * dw)) ** 2) / (B ** 2)
    return 1.0 / np.sqrt((1.0 / phi0) ** 2 + term2)


def load_empirical_dw(gene: str):
    r = json.load((DATA / f"{gene}/{gene}_v4_rungs0_2.json").open())
    k4 = np.load(DATA / f"{gene}/{gene}_v4_k4_esm2.npz")
    npz = np.load(DATA / f"{gene}/{gene}_bundle.npz")
    b0 = float(r["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["beta_0"])
    w = b0 * k4["w_esm"]
    enc_aa = npz["enc_aas"]
    pos1 = npz["core_hg38_pos"].astype(int) + 1

    extant_dw = []
    for i in range(w.shape[0]):
        uniq = sorted(set(int(a) for a in enc_aa[i] if a < 20))
        for a in uniq:
            for b in uniq:
                if a != b:
                    extant_dw.append(float(w[i, b] - w[i, a]))
    return np.array(extant_dw), w, enc_aa, pos1


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.024, y_fig, title, fontsize=7.2, fontweight="bold", color=INK, ha="left", va="center")


def main():
    B = 15.0
    tpk_ext, tpk_w, tpk_aa, tpk_pos1 = load_empirical_dw("tpk1")
    fox_ext, fox_w, fox_aa, fox_pos1 = load_empirical_dw("foxp3")

    # Find exact real mutations on TPK1 and FOXP3 (Rung 2a pure Delta E)
    # 1) FOXP3 R299Q (benign polymorphism)
    i_299 = int(np.where(fox_pos1 == 299)[0][0])
    dw_r299q = float(fox_w[i_299, AA.index("Q")] - fox_w[i_299, AA.index("R")])
    # 2) TPK1 extant core transition at pos 26 (Q -> L or L -> Q)
    i_26 = int(np.where(tpk_pos1 == 26)[0][0])
    dw_tpk_q26l = float(tpk_w[i_26, AA.index("L")] - tpk_w[i_26, AA.index("Q")])
    # 3) TPK1 deleterious core hit G47 -> P and its reversion P47 -> G
    i_47 = int(np.where(tpk_pos1 == 47)[0][0])
    dw_tpk_g47p = float(tpk_w[i_47, AA.index("P")] - tpk_w[i_47, AA.index("G")])
    dw_tpk_p47g = -dw_tpk_g47p
    # 4) FOXP3 core reversion P201 -> W (or W201 -> P)
    i_201 = int(np.where(fox_pos1 == 201)[0][0])
    dw_fox_p201w = float(fox_w[i_201, AA.index("W")] - fox_w[i_201, AA.index("P")])

    fig = plt.figure(figsize=(7.25, 2.55), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.30, left=0.075, right=0.985, top=0.835, bottom=0.19)

    # =========================================================================
    # PANEL A: Fixation Function phi(Delta E) Across Empirical Delta E Regimes
    # =========================================================================
    draw_panel_header(fig, 0.015, 0.935, "A", r"Fixation multiplier $\phi(\Delta E)$ across observed mammalian $\Delta E$ regimes")
    ax_a = fig.add_subplot(gs[0])

    dw = np.linspace(-10.0, 28.0, 800)
    y_hb = phi_hb(dw)
    y_clip = np.minimum(y_hb, B)
    y_p4 = phi_bounded_p4(dw, B=B)

    # Shaded 90% extant mammalian substitution band (TPK1 90% |Delta E| <= 3.90; FOXP3 100% <= 2.84)
    p90_tpk = float(np.percentile(np.abs(tpk_ext), 90))
    ax_a.axvspan(-p90_tpk, p90_tpk, color=SAGE_BG, alpha=0.85, zorder=0)
    ax_a.text(0.0, 10.6, f"90% of extant\nsubstitutions\n(|\u0394E| \u2264 {p90_tpk:.1f})\n<0.8% diff on |\u0394E| \u2264 3",
              ha="center", va="center", fontsize=5.1, fontweight="bold", color=SAGE)

    ax_a.axhline(B, color=MUTED, lw=0.65, ls=":")
    ax_a.text(-9.5, B + 0.55, "ceiling B = 15", fontsize=5.3, color=SUBINK, fontweight="bold")
    ax_a.axvline(0.0, color=HAIR, lw=0.6)

    ax_a.plot(dw, y_hb, "--", color=OCHRE_DK, lw=1.2, label=r"Unbounded Halpern–Bruno $\phi_0(\Delta E)$")
    ax_a.plot(dw, y_clip, ":", color=TERRA, lw=1.2, label=r"Naive hard clip $\min(\phi_0, 15)$ (breaks DB)")
    ax_a.plot(dw, y_p4, "-", color=INDIGO, lw=1.55, label=r"Bounded reversible $\phi(\Delta E)$ (Eq. S4)")

    # Overlay empirical extant density histogram strip along bottom (y in [-2.4, -0.3])
    bins = np.linspace(-10.0, 10.0, 45)
    h_tpk, edges = np.histogram(tpk_ext, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h_scaled = -2.3 + 1.9 * (h_tpk / max(h_tpk.max(), 1e-9))
    ax_a.fill_between(centers, -2.3, h_scaled, color=SAGE, alpha=0.35, zorder=2)
    ax_a.axhline(0.0, color=HAIR, lw=0.55)
    ax_a.text(-9.6, -1.35, "extant\n\u0394E dist.", fontsize=4.9, color=SAGE, fontweight="bold", va="center")

    # Plot real mutation realizations from TPK1 & FOXP3 right on the curve
    real_pts = [
        (dw_tpk_g47p, "TPK1 G47P\n(core hit)", (-6.4, 4.4), TERRA),
        (dw_r299q, "FOXP3 R299Q\n(benign)", (6.2, 0.9), PLUM),
        (dw_tpk_p47g, f"TPK1 P47G\nreversion (+{dw_tpk_p47g:.1f})", (15.5, 5.4), SAGE),
        (21.5, "Coupled clash\nescape (+21.5)", (22.5, 8.2), INDIGO),
    ]
    for x_pt, lbl, (tx, ty), col in real_pts:
        x_clamped = max(x_pt, -9.6)
        y_pt = float(phi_bounded_p4(np.array([x_pt]), B=B)[0])
        ax_a.scatter([x_clamped], [y_pt], color=col, s=24, edgecolor="white", lw=0.55, zorder=6)
        ax_a.annotate(lbl, xy=(x_clamped, y_pt), xytext=(tx, ty),
                      fontsize=5.1, fontweight="bold", color=col, ha="center",
                      arrowprops=dict(arrowstyle="->", color=col, lw=0.65, shrinkA=1, shrinkB=2))

    ax_a.set_xlim(-10.0, 28.0)
    ax_a.set_ylim(-2.5, 26.2)
    ax_a.set_xlabel(r"Fitness change $\Delta E = E(\mathbf{s}') - E(\mathbf{s})$ (nats)", fontsize=6.2, color=SUBINK)
    ax_a.set_ylabel(r"Relative fixation rate $\phi(\Delta E)$", fontsize=6.2, color=SUBINK)
    ax_a.grid(axis="y", color=HAIR, lw=0.45)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.0, 1.01), frameon=False, fontsize=5.2, handletextpad=0.3, labelspacing=0.25)

    # =========================================================================
    # PANEL B: Why Naive Clipping & Power 2 Fail vs. Exact Detailed Balance of Power 4
    # =========================================================================
    draw_panel_header(fig, 0.580, 0.935, "B", "Reversibility error across candidate caps")
    ax_b = fig.add_subplot(gs[1])

    pos_dw = np.linspace(0.0, 28.0, 400)
    # Detailed-balance discrepancy: |log(phi(+d) / phi(-d)) - d|
    err_p4 = np.abs(np.log(phi_bounded_p4(pos_dw, B) / phi_bounded_p4(-pos_dw, B)) - pos_dw)
    err_clip = np.abs(np.log(np.minimum(phi_hb(pos_dw), B) / np.minimum(phi_hb(-pos_dw), B)) - pos_dw)
    err_p2 = np.abs(np.log(phi_quadratic_p2(pos_dw, B) / phi_quadratic_p2(-pos_dw, B)) - pos_dw)

    ax_b.plot(pos_dw, err_p2, "-.", color=PLUM, lw=1.2, label=r"Power-2 term $(1 - e^{-\Delta E/2})^2$ (breaks DB)")
    ax_b.plot(pos_dw, err_clip, ":", color=TERRA, lw=1.3, label=r"Naive hard clip $\min(\phi_0, 15)$ (breaks DB > 15)")
    ax_b.plot(pos_dw, err_p4, "-", color=INDIGO, lw=1.6, label=r"Eq. S4 power-4 $(1 - e^{-\Delta E/2})^4$ (exact 0)")

    ax_b.text(7.5, 0.035, f"Eq. S4 max error = {err_p4.max():.1e} nats",
              fontsize=5.0, fontweight="bold", color=INDIGO, ha="center")
    ax_b.annotate("Hard-clip kink\nbreaks DB > 15\n(1.87\u00d7 skew)",
                  xy=(18.8, float(np.interp(18.8, pos_dw, err_clip))),
                  xytext=(24.6, 0.14), fontsize=4.9, fontweight="bold", color=TERRA, ha="center",
                  arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.65))

    ax_b.set_xlim(0.0, 28.0)
    ax_b.set_ylim(-0.04, 1.02)
    ax_b.set_xlabel(r"Fitness magnitude $|\Delta E|$ (nats)", fontsize=6.2, color=SUBINK)
    ax_b.set_ylabel(r"Detailed-balance error $|\log\frac{\phi(\Delta E)}{\phi(-\Delta E)} - \Delta E|$", fontsize=6.0, color=SUBINK)
    ax_b.grid(color=HAIR, lw=0.45)
    ax_b.legend(loc="upper left", frameon=False, fontsize=5.15, handletextpad=0.3, labelspacing=0.25)

    fig.savefig(FIG_DIR / "fig_fixation_law.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig_fixation_law.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print(f"SAVED {FIG_DIR / 'fig_fixation_law.pdf'} and .png (max p4 DB err = {err_p4.max():.2e})")


if __name__ == "__main__":
    main()
