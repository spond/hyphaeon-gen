#!/usr/bin/env python3
"""Generate Nature-aesthetic Figure 5 (fig_rung3_rung4_schematic.{pdf,png}):

Follows the graphic-first editorial specification (zero text-wall flowchart boxes; authentic data):
  - Panel A: Rung 3 (HyphAeon-Site) — 3 visual workflow cards (1. Leave-clade-out tree split & K=4 priors ->
             2. Axial codon pooling & Empirical-Bayes depth gate -> 3. Differentiable 61x61 Felsenstein loss)
             connected by stage arrows and a dashed gradient feedback arc.
  - Panel B: Rung 4 (HyphAeon-Pair / Sparse-J) — 3 visual workflow cards (1. Sparse 3-source contact graph E &
             ReLU pruning -> 2. Unified rank-6 pi_i-centered bilinear head & gated rho_i tempering -> 3. Hobolth-Stone
             Poisson uniformization bridges & continuous-time waiting survival integral).
  - Panel C: Authentic Empirical Anchor — Emergent biophysical chemistry learned by Unified Rank-6 Rung 4 across 100
             unseen (<30%-ID) mammalian test proteins (loaded strictly from paper/data/rung4_learned_chemistry.json):
             6-channel energy & co-substitution work specialization, learned amino-acid contrast eigenvectors (Mode 4
             aromatic/core, Mode 3 steric volume packing, Mode 5 polar/helix switch, Mode 2 charge/pI), and W_cherry.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
DATA_DIR = PAPER_DIR / "data"
FIG_DIR = PAPER_DIR / "figures"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _paper_contracts import preflight_require_paths  # noqa: E402

# ---------------------------------------------------------------------------
# Locked Nature Editorial Color System
# ---------------------------------------------------------------------------
INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"
INNER_BD = "#CBD5E1"
SURFACE = "#F8F9FB"

INDIGO = "#2B4C7E"
INDIGO_BG = "#EDF2F8"
INDIGO_LT = "#BACBE2"

SAGE = "#2E7D73"
SAGE_BG = "#EDF6F4"
SAGE_LT = "#A9D5CE"

OCHRE = "#C2882A"
OCHRE_BG = "#FAF5E8"
OCHRE_LT = "#E8D2A2"
OCHRE_DK = "#8A5E18"

TERRA = "#B5493A"
TERRA_BG = "#F9EEEC"
TERRA_LT = "#E3B4AD"

PLUM = "#6C5B7B"
PLUM_BG = "#F3EFF6"
PLUM_LT = "#C8BCD4"

CRIMSON = "#9E2A2B"
CRIMSON_BG = "#F8E7E7"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": SUBINK,
    "axes.linewidth": 0.70,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.color": SUBINK,
    "ytick.color": SUBINK,
    "text.color": INK,
})

DIV_CMAP = LinearSegmentedColormap.from_list(
    "nature_div", [TERRA, "#E9B9B2", "#FFFFFF", "#B7D8D2", SAGE], N=256
)
RATE_CMAP = LinearSegmentedColormap.from_list(
    "nature_rate", ["#FFFFFF", INDIGO_BG, INDIGO_LT, INDIGO], N=256
)


def add_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = SURFACE,
    ec: str = HAIR,
    lw: float = 0.90,
    ls: str = "-",
    pad: float = 0.008,
    rounding: float = 0.016,
    zorder: int = 1,
    hatch: str = "",
):
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        hatch=hatch,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_arrow(
    ax,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = INK,
    lw: float = 1.35,
    ls: str = "-",
    rad: float = 0.0,
    head_len: float = 5.2,
    head_w: float = 3.4,
    zorder: int = 6,
):
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={head_len},head_width={head_w}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_panel_a_rung3(ax, foxp3_profiles: Tuple[np.ndarray, np.ndarray], tau0_val: float = 0.9028) -> None:
    """Panel A: Graphic-first 3-card visual workflow for Rung 3 (HyphAeon-Site)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.004,
        0.965,
        "A   Rung 3 (HyphAeon-Site): leave-clade-out cross-species row attention (W=1) and Felsenstein calibration",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        va="center",
        ha="left",
    )

    # Top dashed backprop feedback arc (Card 3 top edge -> Card 2 top edge, gentle upward bow peaking at y~0.865, well below y=0.908 text)
    add_arrow(ax, (0.815, 0.852), (0.485, 0.852), color=TERRA, lw=1.20, ls="--", rad=0.042, zorder=7)
    ax.text(
        0.650,
        0.906,
        r"$\nabla \log P(\mathbf{Y}_{\mathrm{out}} \mid \mathbf{Y}_{\mathrm{in}}, \mathcal{T})$ backpropagates through $e^{t Q_i}$ ($1.16\mathrm{M}$ trained params)",
        fontsize=7.6,
        fontweight="bold",
        color=TERRA,
        ha="center",
        va="center",
    )

    # Three left-to-right module cards
    c1_x, c1_w = 0.004, 0.308
    c2_x, c2_w = 0.336, 0.328
    c3_x, c3_w = 0.688, 0.308
    cy, ch = 0.115, 0.735

    add_card(ax, c1_x, cy, c1_w, ch, fc=SURFACE, ec=HAIR)
    add_card(ax, c2_x, cy, c2_w, ch, fc=SURFACE, ec=HAIR)
    add_card(ax, c3_x, cy, c3_w, ch, fc=SURFACE, ec=HAIR)

    # Primary stage connectors
    add_arrow(ax, (c1_x + c1_w + 0.002, 0.515), (c2_x - 0.002, 0.515), color=INK, lw=1.40)
    add_arrow(ax, (c2_x + c2_w + 0.002, 0.515), (c3_x - 0.002, 0.515), color=INK, lw=1.40)

    # =========================================================================
    # CARD 1: 1. Leave-clade-out tree split & K=4 priors
    # =========================================================================
    ax.text(c1_x + 0.016, 0.800, "1. Clade split & dispersed K = 4 priors", fontsize=8.8, fontweight="bold", color=INK)

    # Inner white frame for split cladogram + codon tiles
    add_card(ax, c1_x + 0.014, 0.340, c1_w - 0.028, 0.430, fc="white", ec=INNER_BD, lw=0.80, pad=0.005, zorder=2)

    # Split cladogram
    tx = c1_x + 0.028
    ax.plot([tx, tx + 0.018], [0.560, 0.560], color=SUBINK, lw=1.1, zorder=3)
    ax.plot([tx + 0.018, tx + 0.018], [0.430, 0.665], color=SUBINK, lw=1.1, zorder=3)
    # Upper context clade Y_in (SAGE)
    ax.plot([tx + 0.018, tx + 0.038], [0.665, 0.665], color=SAGE, lw=1.25, zorder=3)
    ax.plot([tx + 0.038, tx + 0.038], [0.595, 0.725], color=SAGE, lw=1.1, zorder=3)
    in_ys = [0.725, 0.682, 0.638, 0.595]
    med_rows = {0, 2, 3}
    for r_idx, yy in enumerate(in_ys):
        ax.plot([tx + 0.038, tx + 0.064], [yy, yy], color=SAGE, lw=1.1, zorder=3)
        if r_idx in med_rows:
            ax.scatter([tx + 0.068], [yy], s=26, facecolor=OCHRE, edgecolor=INK, lw=0.6, zorder=5)
        else:
            ax.scatter([tx + 0.068], [yy], s=16, color=SAGE, zorder=4)

    # Lower held-out target clade Y_out (TERRA) with crimson cut line
    ax.plot([tx + 0.018, tx + 0.044], [0.430, 0.430], color=TERRA, lw=1.25, zorder=3)
    ax.plot([tx + 0.030, tx + 0.030], [0.388, 0.472], color=CRIMSON, lw=1.3, ls="--", zorder=6)
    ax.text(tx + 0.030, 0.484, "cut", fontsize=6.8, fontweight="bold", color=CRIMSON, ha="center")
    ax.plot([tx + 0.044, tx + 0.044], [0.392, 0.468], color=TERRA, lw=1.1, zorder=3)
    for yy in [0.468, 0.430, 0.392]:
        ax.plot([tx + 0.044, tx + 0.066], [yy, yy], color=TERRA, lw=1.1, zorder=3)
        ax.scatter([tx + 0.070], [yy], s=16, color=TERRA, zorder=4)

    # 4x4 Monospace codon tile matrix for Y_in
    codons = [
        ["ATG", "TTC", "---", "GGA"],
        ["ATG", "TTT", "CAG", "GGC"],
        ["ATG", "TTC", "CAA", "GGA"],
        ["GTG", "TTC", "---", "GGT"],
    ]
    gx0, tw, th = c1_x + 0.114, 0.040, 0.034
    for r_i, (yy, row) in enumerate(zip(in_ys, codons)):
        for c_i, tok in enumerate(row):
            xx = gx0 + c_i * (tw + 0.004)
            is_gap = tok == "---"
            is_cons = (c_i == 1) and not is_gap
            fc_t = "#EEF2F6" if is_gap else (SAGE_BG if is_cons else "#F8FAFC")
            ec_t = INNER_BD if is_gap else (SAGE_LT if is_cons else HAIR)
            tc_t = MUTED if is_gap else (SAGE if is_cons else INK)
            rect = Rectangle((xx, yy - th / 2), tw, th, facecolor=fc_t, edgecolor=ec_t, lw=0.65, zorder=3)
            ax.add_patch(rect)
            ax.text(
                xx + tw / 2,
                yy,
                tok,
                family="monospace",
                fontsize=6.8,
                fontweight="bold" if not is_gap else "normal",
                color=tc_t,
                ha="center",
                va="center",
                zorder=4,
            )
    ax.text(c1_x + 0.200, 0.545, r"Input clade $\mathbf{Y}_{\mathrm{in}}$ (depth $T_i$)", fontsize=7.4, fontweight="bold", color=SAGE, ha="center")

    # Hatched / tinted box showing Y_out withheld from encoder
    add_card(
        ax, c1_x + 0.110, 0.365, 0.176, 0.135,
        fc=CRIMSON_BG, ec=TERRA_LT, lw=0.80, ls="--", pad=0.004, zorder=3,
    )
    ax.text(c1_x + 0.198, 0.452, r"Held-out $\mathbf{Y}_{\mathrm{out}}$ masked", fontsize=7.3, fontweight="bold", color=CRIMSON, ha="center")
    ax.text(c1_x + 0.198, 0.400, "zero encoder access", fontsize=6.9, color=SUBINK, ha="center", style="italic")

    # Bottom pill: K=4 dispersed ESM-2 prior stripped of codon degeneracy
    add_card(ax, c1_x + 0.014, 0.145, c1_w - 0.028, 0.170, fc=OCHRE_BG, ec=OCHRE_LT, lw=0.80, pad=0.005, zorder=2)
    ax.scatter([c1_x + 0.032 + k * 0.015 for k in range(4)], [0.268] * 4, s=24, facecolor=OCHRE, edgecolor=INK, lw=0.55, zorder=4)
    ax.text(c1_x + 0.098, 0.268, "Dispersed K = 4 ESM-2 priors", fontsize=7.5, fontweight="bold", color=OCHRE_DK, va="center")
    ax.text(
        c1_x + c1_w / 2,
        0.192,
        r"$w_{0,i}(a) = \bar{\ell}_i(a) - \log \pi_0(a)$   ($\sigma_i, H_i$)",
        fontsize=7.6,
        fontweight="bold",
        color=INK,
        ha="center",
        va="center",
    )

    # Step-connector routing Y_out out the right edge of dashed box into the Card1-Card2 alley -> bottom lane -> Card 3
    x_alley = c1_x + c1_w + 0.012
    ax.plot(
        [c1_x + 0.286, x_alley, x_alley, c3_x + 0.220, c3_x + 0.220],
        [0.425, 0.425, 0.048, 0.048, 0.145],
        color=TERRA,
        lw=1.15,
        ls=":",
        zorder=4,
    )
    ax.scatter([c1_x + 0.286], [0.425], s=16, color=TERRA, zorder=5)
    add_arrow(ax, (c3_x + 0.220, 0.100), (c3_x + 0.220, 0.148), color=TERRA, lw=1.15, head_len=4.4, head_w=2.8)
    ax.text(
        0.585,
        0.066,
        r"held-out leaf codons $\mathbf{Y}_{\mathrm{out}}$ score Felsenstein likelihood only",
        fontsize=7.2,
        color=TERRA,
        style="italic",
        ha="center",
    )

    # =========================================================================
    # CARD 2: 2. 6-layer cross-species row attention (W=1) & Empirical-Bayes depth shrinkage
    # =========================================================================
    ax.text(c2_x + 0.016, 0.800, "2. Row attention (W=1) & depth-shrunk site field", fontsize=8.8, fontweight="bold", color=INK)

    # Left sub-frame: Single-column [L, N, 1] cross-species row attention -> tree-weighted (mu_i, s_i)
    add_card(ax, c2_x + 0.014, 0.450, 0.142, 0.320, fc="white", ec=INNER_BD, lw=0.80, pad=0.004, zorder=2)
    ax.text(c2_x + 0.085, 0.730, "6-layer row attn (W=1)", fontsize=7.2, fontweight="bold", color=INDIGO, ha="center")
    # 5x4 mini lattice highlighting single codon column across species rows (W=1, no across-position attention)
    lx0, ly0, dx, dy = c2_x + 0.030, 0.560, 0.021, 0.031
    for rr in range(4):
        for cc in range(5):
            hi_col = cc == 2
            fc_c = INDIGO if (rr == 1 and cc == 2) else (INDIGO_BG if hi_col else "#F1F5F9")
            ec_c = INDIGO if hi_col else HAIR
            ax.add_patch(Rectangle((lx0 + cc * dx, ly0 + rr * dy), 0.017, 0.023, facecolor=fc_c, edgecolor=ec_c, lw=0.55, zorder=3))
    add_arrow(ax, (lx0 + 2.4 * dx, ly0 - 0.004), (lx0 + 2.4 * dx, ly0 + 4 * dy + 0.004), color=SAGE, lw=1.05, head_len=3.6, head_w=2.4)
    ax.text(c2_x + 0.085, 0.520, r"$384\text{-D}$ + tree $v_{i,n}$", fontsize=6.9, fontweight="bold", color=SAGE, ha="center")
    ax.text(c2_x + 0.085, 0.478, r"$(\mu_i, s_i) {+} \text{ESM-2} \to 810\text{-D}$", fontsize=6.5, color=SUBINK, ha="center")

    # Right sub-frame: Plotted EB gate eta_i(T_i) = T/(T + tau0_val)
    add_card(ax, c2_x + 0.166, 0.450, 0.148, 0.320, fc="white", ec=INNER_BD, lw=0.80, pad=0.004, zorder=2)
    ax.text(c2_x + 0.240, 0.730, r"EB gate $\eta_i(T_i)$", fontsize=7.5, fontweight="bold", color=SAGE, ha="center")
    px0, py0, pw, ph = c2_x + 0.192, 0.510, 0.106, 0.175
    ax.plot([px0, px0 + pw], [py0, py0], color=SUBINK, lw=0.75, zorder=3)
    ax.plot([px0, px0], [py0, py0 + ph], color=SUBINK, lw=0.75, zorder=3)
    ax.plot([px0, px0 + pw], [py0 + ph, py0 + ph], color=MUTED, lw=0.65, ls=":", zorder=3)
    t_grid = np.linspace(0.0, 5.0, 80)
    eta_grid = t_grid / (t_grid + tau0_val)
    ax.plot(px0 + (t_grid / 5.0) * pw, py0 + eta_grid * ph, color=SAGE, lw=1.65, zorder=4)
    hx = px0 + (tau0_val / 5.0) * pw
    hy = py0 + 0.5 * ph
    ax.scatter([hx], [hy], s=18, color=OCHRE_DK, zorder=5)
    ax.plot([hx, hx], [py0, hy], color=OCHRE_DK, lw=0.65, ls="--", zorder=3)
    ax.text(px0 + pw * 0.56, py0 + ph * 0.36, rf"$\tau_0{{=}}{tau0_val:.2f}$", fontsize=6.7, color=OCHRE_DK, fontweight="bold")
    ax.text(px0 + pw / 2, 0.474, r"Branch depth $T_i$", fontsize=6.8, color=SUBINK, ha="center")
    ax.text(px0 - 0.006, py0 + ph, "1", fontsize=6.5, color=SUBINK, ha="right", va="center")
    ax.text(px0 - 0.006, py0, "0", fontsize=6.5, color=SUBINK, ha="right", va="center")

    # Bottom frame of Card 2: Authentic FOXP3 Phe331 bar decomposition w_i(a) = gamma_i w_{0,i} + eta_i Delta h_i
    add_card(ax, c2_x + 0.014, 0.145, c2_w - 0.028, 0.282, fc="white", ec=INDIGO_LT, lw=0.85, pad=0.004, zorder=2)
    ax.text(
        c2_x + c2_w / 2,
        0.388,
        r"$w_i(a) = \gamma_i w_{0,i}(a) + \eta_i(T_i)\Delta h_i(a)$   ($\bar{\alpha}_i{=}1,\;\omega_i \geq 1$)",
        fontsize=7.6,
        fontweight="bold",
        color=INK,
        ha="center",
    )
    w_r2, w_r3 = foxp3_profiles
    aa_order = "ACDEFGHIKLMNPQRSTVWY"
    show_aas = ["F", "Y", "L", "I", "V", "S", "D"]
    bx0, by_mid = c2_x + 0.048, 0.252
    ax.plot([bx0 - 0.010, c2_x + c2_w - 0.028], [by_mid, by_mid], color=HAIR, lw=0.8, zorder=3)
    step_x = 0.036
    scale_y = 0.014
    for idx_a, ch_a in enumerate(show_aas):
        ai = aa_order.index(ch_a)
        xx = bx0 + idx_a * step_x
        v2 = float(w_r2[ai]) * scale_y
        v3 = float(w_r3[ai]) * scale_y
        ax.add_patch(Rectangle((xx - 0.009, min(by_mid, by_mid + v2)), 0.008, abs(v2), facecolor=OCHRE, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((xx + 0.001, min(by_mid, by_mid + v3)), 0.008, abs(v3), facecolor=SAGE, edgecolor="none", zorder=4))
        ax.text(xx, 0.166, ch_a, fontsize=6.9, fontweight="bold" if ch_a in ("F", "V") else "normal",
                color=SAGE if ch_a == "F" else (CRIMSON if ch_a == "V" else SUBINK), ha="center")
    ax.text(c2_x + 0.256, 0.326, "FOXP3 F331", fontsize=6.8, fontweight="bold", color=SUBINK, ha="right")
    ax.scatter([c2_x + 0.205], [0.295], s=18, marker="s", color=OCHRE, zorder=4)
    ax.text(c2_x + 0.214, 0.295, "R2a", fontsize=6.6, color=OCHRE_DK, va="center")
    ax.scatter([c2_x + 0.252], [0.295], s=18, marker="s", color=SAGE, zorder=4)
    ax.text(c2_x + 0.261, 0.295, "R3", fontsize=6.6, color=SAGE, va="center")

    # =========================================================================
    # CARD 3: 3. Differentiable 61x61 Felsenstein pruning loss
    # =========================================================================
    ax.text(c3_x + 0.016, 0.800, r"3. Held-out $61{\times}61$ Felsenstein loss", fontsize=8.8, fontweight="bold", color=INK)

    # Left sub-frame: Symmetric reversible 61x61 rate matrix icon
    add_card(ax, c3_x + 0.014, 0.435, 0.132, 0.335, fc="white", ec=INNER_BD, lw=0.80, pad=0.004, zorder=2)
    ax.text(c3_x + 0.080, 0.728, r"Reversible $Q_i$", fontsize=7.5, fontweight="bold", color=INDIGO, ha="center")
    # Mini 10x10 block-structured symmetric rate matrix thumbnail
    rng_q = np.random.default_rng(7)
    q_thumb = np.zeros((10, 10))
    for a_b in range(10):
        for b_b in range(a_b + 1, 10):
            val = 0.85 if (a_b // 2 == b_b // 2) else (0.35 if abs(a_b - b_b) <= 2 else 0.08 * rng_q.random())
            q_thumb[a_b, b_b] = q_thumb[b_b, a_b] = val
    np.fill_diagonal(q_thumb, 1.0)
    mx0, my0, msz = c3_x + 0.036, 0.525, 0.088
    cs = msz / 10.0
    for r_m in range(10):
        for c_m in range(10):
            col_m = RATE_CMAP(float(q_thumb[r_m, c_m]))
            ax.add_patch(Rectangle((mx0 + c_m * cs, my0 + (9 - r_m) * cs), cs, cs, facecolor=col_m, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((mx0, my0), msz, msz, facecolor="none", edgecolor=SUBINK, lw=0.65, zorder=4))
    ax.text(c3_x + 0.080, 0.486, r"$P_i(t) = e^{t Q_i}$", fontsize=7.4, fontweight="bold", color=INDIGO, ha="center")
    ax.text(c3_x + 0.080, 0.452, "Loewner eig.", fontsize=6.7, color=SUBINK, ha="center")

    # Right sub-frame: Upward Felsenstein pruning tree over T_out
    add_card(ax, c3_x + 0.154, 0.435, 0.140, 0.335, fc="white", ec=TERRA_LT, lw=0.85, pad=0.004, zorder=2)
    ax.text(c3_x + 0.224, 0.728, r"Prune $\mathcal{T}\;(\mathbf{Y}_{\mathrm{out}}\mid\mathbf{Y}_{\mathrm{in}})$", fontsize=7.1, fontweight="bold", color=TERRA, ha="center")
    rx, ry = c3_x + 0.224, 0.676
    n1x, n1y = c3_x + 0.194, 0.592
    n2x, n2y = c3_x + 0.256, 0.592
    l_xs = [c3_x + 0.174, c3_x + 0.212, c3_x + 0.242, c3_x + 0.274]
    ly = 0.495
    for (xa, ya), (xb, yb) in [((l_xs[0], ly), (n1x, n1y)), ((l_xs[1], ly), (n1x, n1y)),
                               ((l_xs[2], ly), (n2x, n2y)), ((l_xs[3], ly), (n2x, n2y)),
                               ((n1x, n1y), (rx, ry)), ((n2x, n2y), (rx, ry))]:
        ax.plot([xa, xb], [ya, yb], color=TERRA, lw=1.15, zorder=3)
    for lx_i in l_xs:
        ax.scatter([lx_i], [ly], s=22, color=TERRA, zorder=5)
    for nx_i, ny_i in [(n1x, n1y), (n2x, n2y), (rx, ry)]:
        ax.scatter([nx_i], [ny_i], s=24, facecolor="white", edgecolor=TERRA, lw=1.1, zorder=5)
    ax.text(c3_x + 0.224, 0.455, r"leaves $\mathbf{Y}_{\mathrm{out}}$", fontsize=6.8, fontweight="bold", color=TERRA, ha="center")

    # Bottom equation & anti-overfitting visual summary
    add_card(ax, c3_x + 0.014, 0.145, c3_w - 0.028, 0.268, fc=TERRA_BG, ec=TERRA_LT, lw=0.85, pad=0.005, zorder=2)
    ax.text(
        c3_x + c3_w / 2,
        0.352,
        r"$\mathcal{L}_{\mathrm{R3}} = -\sum_{i=1}^{L} \log P(\mathbf{Y}_{\mathrm{out}, i} \mid \mathbf{Y}_{\mathrm{in}, i}, \mathcal{T}, Q_i)$",
        fontsize=7.3,
        fontweight="bold",
        color=INK,
        ha="center",
    )
    # Mini visual calibration curve: held-out mutation penalizes overconfident Delta h -> inf
    cx0, cy0, cw_l, ch_l = c3_x + 0.045, 0.185, 0.095, 0.115
    ax.plot([cx0, cx0 + cw_l], [cy0, cy0], color=SUBINK, lw=0.7)
    ax.plot([cx0, cx0], [cy0, cy0 + ch_l], color=SUBINK, lw=0.7)
    u_g = np.linspace(0, 1, 60)
    ax.plot(cx0 + u_g * cw_l, cy0 + ch_l * (1.0 - 0.82 * np.exp(-3.5 * u_g)), color=SAGE, lw=1.3)
    ax.plot(cx0 + u_g * cw_l, cy0 + ch_l * (0.20 + 0.78 * (u_g ** 2.1)), color=CRIMSON, lw=1.3, ls="--")
    ax.text(c3_x + 0.156, 0.268, "Fixed: plateaus", fontsize=6.9, fontweight="bold", color=SAGE, va="center")
    ax.text(c3_x + 0.156, 0.212, "Mutated: penalizes\noverconfident shift", fontsize=6.8, color=CRIMSON, va="center")


def draw_panel_b_rung4(ax, chem: dict, tpk1_j23_51: np.ndarray) -> None:
    """Panel B: Graphic-first 3-card visual workflow for Rung 4 (HyphAeon-Pair / Sparse-J)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.004,
        0.965,
        "B   Rung 4 (HyphAeon-Pair): sparse 3D contact graph, unified rank-6 couplings, and Poisson uniformization bridges",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        va="center",
        ha="left",
    )

    # Top dashed backprop feedback arc (Card 3 top edge -> Card 2 top edge, gentle upward bow peaking at y~0.865, well below y=0.908 text)
    add_arrow(ax, (0.815, 0.852), (0.485, 0.852), color=TERRA, lw=1.20, ls="--", rad=0.042, zorder=7)
    ax.text(
        0.650,
        0.906,
        r"$\nabla (\widetilde{\mathcal{L}}_{\mathrm{IWAE}} + \lambda_{\mathrm{dist}}\mathcal{L}_{\mathrm{distill}})$ calibrates rank-6 $J_{ij}$ & gated $\rho_i$ ($207\mathrm{k}$ params; Rung 3 frozen)",
        fontsize=7.4,
        fontweight="bold",
        color=TERRA,
        ha="center",
        va="center",
    )

    c1_x, c1_w = 0.004, 0.308
    c2_x, c2_w = 0.336, 0.328
    c3_x, c3_w = 0.688, 0.308
    cy, ch = 0.085, 0.765

    add_card(ax, c1_x, cy, c1_w, ch, fc=SURFACE, ec=HAIR)
    add_card(ax, c2_x, cy, c2_w, ch, fc=SURFACE, ec=HAIR)
    add_card(ax, c3_x, cy, c3_w, ch, fc=SURFACE, ec=HAIR)

    add_arrow(ax, (c1_x + c1_w + 0.002, 0.485), (c2_x - 0.002, 0.485), color=INK, lw=1.40)
    add_arrow(ax, (c2_x + c2_w + 0.002, 0.485), (c3_x - 0.002, 0.485), color=INK, lw=1.40)

    # =========================================================================
    # CARD 1: 1. Sparse 3-source candidate contact graph E & ReLU pruning
    # =========================================================================
    ax.text(c1_x + 0.016, 0.800, r"1. Sparse 3-source graph $\mathcal{E}$ & pruning", fontsize=8.8, fontweight="bold", color=INK)

    add_card(ax, c1_x + 0.014, 0.380, c1_w - 0.028, 0.390, fc="white", ec=INNER_BD, lw=0.80, pad=0.005, zorder=2)

    # Graphic polypeptide chain + 3 edge-source arcs + dashed pruned static contacts
    bx_l, bx_r, by_chain = c1_x + 0.032, c1_x + c1_w - 0.032, 0.455
    ax.plot([bx_l, bx_r], [by_chain, by_chain], color=SUBINK, lw=1.8, zorder=3)
    node_xs = np.linspace(bx_l + 0.010, bx_r - 0.010, 8)
    for nx_i in node_xs:
        ax.scatter([nx_i], [by_chain], s=26, facecolor="white", edgecolor=INK, lw=1.0, zorder=5)

    def draw_arc(x_a: float, x_b: float, h_arc: float, col_a: str, lw_a: float = 1.45, ls_a: str = "-") -> None:
        mid = 0.5 * (x_a + x_b)
        verts = [(x_a, by_chain), (mid, by_chain + h_arc), (x_b, by_chain)]
        patch = PathPatch(
            MplPath(verts, [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]),
            facecolor="none",
            edgecolor=col_a,
            lw=lw_a,
            ls=ls_a,
            zorder=4,
        )
        ax.add_patch(patch)

    # Local |i-j|<=2 arcs (INDIGO)
    draw_arc(node_xs[0], node_xs[1], 0.055, INDIGO, 1.35)
    draw_arc(node_xs[3], node_xs[4], 0.055, INDIGO, 1.35)
    # Top-6 ESM-2 3D contacts (OCHRE; one active, one static pruned dashed!)
    draw_arc(node_xs[1], node_xs[5], 0.165, OCHRE, 1.65)
    draw_arc(node_xs[0], node_xs[4], 0.135, MUTED, 1.05, "--")
    draw_arc(node_xs[3], node_xs[7], 0.145, MUTED, 1.05, "--")
    # Top-4 whitened APC co-evolving pairs (PLUM)
    draw_arc(node_xs[2], node_xs[6], 0.210, PLUM, 1.65)

    # Compact color-chip legend inside frame
    chips = [
        (c1_x + 0.028, 0.722, INDIGO, r"Backbone $|i{-}j|\leq 2$"),
        (c1_x + 0.162, 0.722, OCHRE_DK, "Top-6 ESM-2 3D"),
        (c1_x + 0.028, 0.674, PLUM, r"Top-4 whitened ($z\geq 2$)"),
        (c1_x + 0.162, 0.674, MUTED, r"Pruned ($g_{ij}=0$)"),
    ]
    for cx_i, cy_i, ccol, clbl in chips:
        ls_c = "--" if ccol == MUTED else "-"
        ax.plot([cx_i, cx_i + 0.018], [cy_i, cy_i], color=ccol, lw=1.6, ls=ls_c, zorder=4)
        ax.text(cx_i + 0.023, cy_i, clbl, fontsize=6.8, fontweight="bold" if ccol != MUTED else "normal", color=ccol, va="center")

    ax.text(c1_x + c1_w / 2, 0.408, r"$\sim 8.6$ undirected candidates / site ($2.7\%$ of pairs)", fontsize=7.0, color=SUBINK, ha="center")

    # Bottom Empirical Gate Bar (100 unseen test genes)
    pruned_frac = float(chem["edge_counts"]["pruned_fraction"])
    active_frac = 1.0 - pruned_frac
    c_act = float(chem["edge_gate_selection"]["mean_active_edge_features"][0])
    c_prn = float(chem["edge_gate_selection"]["mean_pruned_edge_features"][0])
    z_act = float(chem["edge_gate_selection"]["mean_active_edge_features"][4]) * 5.0
    z_prn = float(chem["edge_gate_selection"]["mean_pruned_edge_features"][4]) * 5.0

    add_card(ax, c1_x + 0.014, 0.115, c1_w - 0.028, 0.242, fc="white", ec=INNER_BD, lw=0.80, pad=0.005, zorder=2)
    ax.text(c1_x + c1_w / 2, 0.315, "Learned ReLU gate enriches 3D & co-varying pairs", fontsize=7.2, fontweight="bold", color=INK, ha="center")
    bar_x, bar_y, bar_w, bar_h = c1_x + 0.028, 0.232, c1_w - 0.056, 0.048
    w_act = bar_w * active_frac
    ax.add_patch(Rectangle((bar_x, bar_y), w_act, bar_h, facecolor=INDIGO, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((bar_x + w_act, bar_y), bar_w - w_act, bar_h, facecolor="#E2E8F0", edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((bar_x, bar_y), bar_w, bar_h, facecolor="none", edgecolor=SUBINK, lw=0.65, zorder=4))
    ax.text(bar_x + w_act / 2, bar_y + bar_h / 2, f"{100*active_frac:.1f}% active", fontsize=6.8, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    ax.text(bar_x + w_act + (bar_w - w_act) / 2, bar_y + bar_h / 2, f"{100*pruned_frac:.1f}% zeroed", fontsize=6.8, fontweight="bold", color=SUBINK, ha="center", va="center", zorder=5)
    ax.text(bar_x, 0.188, f"Active: $C_{{\\mathrm{{ESM}}}}={c_act:.2f}$, $z_{{\\mathrm{{APC}}}}={z_act:+.2f}$", fontsize=6.8, fontweight="bold", color=INDIGO)
    ax.text(bar_x, 0.144, f"Pruned: $C_{{\\mathrm{{ESM}}}}={c_prn:.2f}$, $z_{{\\mathrm{{APC}}}}={z_prn:+.2f}$", fontsize=6.7, color=SUBINK)

    # =========================================================================
    # CARD 2: 2. Unified Rank-6 pi_i-centered bilinear head & rho_i unary tempering
    # =========================================================================
    ax.text(c2_x + 0.016, 0.800, r"2. Unified rank-6 head & $\rho_i$ tempering", fontsize=8.8, fontweight="bold", color=INK)

    # Upper inner frame: Rank-6 outer product -> 20x20 J_ij(a, b)
    add_card(ax, c2_x + 0.014, 0.420, c2_w - 0.028, 0.350, fc="white", ec=INNER_BD, lw=0.80, pad=0.005, zorder=2)
    ax.text(
        c2_x + c2_w / 2,
        0.728,
        r"$J_{ij}(a,b) = g_{ij}\sum_{r=1}^{6} m_{ij,r}\,u_{i,r}(a)\,u_{j,r}(b)$   ($\sum_a \pi_i(a)u_{i,r}(a)=0$)",
        fontsize=7.3,
        fontweight="bold",
        color=INK,
        ha="center",
    )

    # Graphic 6-mode outer-product icon on left -> authentic TPK1 J_{169,230} heatmap on right
    ch_b = chem["channels"]
    wc_b = chem["w_cherry_cosubstitution_decomposition"]["by_channel"]
    mode_cols = [TERRA, OCHRE_DK, PLUM, INDIGO, CRIMSON, SAGE]
    mode_tags = [
        f"$r{{=}}1$ ({100*float(wc_b[0]['share_of_total_w_cherry']):+.0f}% $W$)",
        r"$r{=}2$ (charge)",
        f"$r{{=}}3$ ({100*float(ch_b[2]['energy_share_3d_contact_hiC']):.0f}% $J^2$)",
        f"$r{{=}}4$ ({100*float(ch_b[3]['energy_share_3d_contact_hiC']):.0f}% $J^2$)",
        f"$r{{=}}5$ ({100*float(wc_b[4]['share_of_total_w_cherry']):+.0f}% $W$)",
        f"$r{{=}}6$ ({100*float(ch_b[5]['energy_share_3d_contact_hiC']):.0f}% $J^2$)",
    ]
    for r_idx in range(6):
        yy = 0.676 - r_idx * 0.039
        mc = mode_cols[r_idx]
        ax.text(c2_x + 0.024, yy, mode_tags[r_idx], fontsize=6.2, fontweight="bold", color=mc, va="center")
        for k_c, val_c in enumerate([0.8, -0.5, 0.9, -0.9, 0.3, -0.4]):
            neg_mode = r_idx in (0, 4)
            fc_s = mc if ((val_c > 0 and not neg_mode) or (val_c < 0 and neg_mode)) else "#E2E8F0"
            ax.add_patch(Rectangle((c2_x + 0.114 + k_c * 0.010, yy - 0.010), 0.008, 0.020, facecolor=fc_s, edgecolor="none", alpha=0.86, zorder=3))

    add_arrow(ax, (c2_x + 0.180, 0.578), (c2_x + 0.204, 0.578), color=INDIGO, lw=1.15, head_len=4.2, head_w=2.8)

    # Authentic 4x4 submatrix of TPK1 J_{23,51} across natural residues
    hx0, hy0, hsz = c2_x + 0.212, 0.492, 0.094
    cs_j = hsz / 4.0
    vmax_j = max(float(np.max(np.abs(tpk1_j23_51))), 0.05)
    for r_j in range(4):
        for c_j in range(4):
            norm_v = 0.5 + 0.5 * np.clip(float(tpk1_j23_51[r_j, c_j]) / vmax_j, -1.0, 1.0)
            ax.add_patch(Rectangle((hx0 + c_j * cs_j, hy0 + (3 - r_j) * cs_j), cs_j, cs_j, facecolor=DIV_CMAP(norm_v), edgecolor="white", lw=0.4, zorder=3))
    ax.add_patch(Rectangle((hx0, hy0), hsz, hsz, facecolor="none", edgecolor=SUBINK, lw=0.7, zorder=4))
    ax.text(hx0 + hsz / 2, 0.612, r"$20{\times}20\;J_{ij}$", fontsize=7.0, fontweight="bold", color=INDIGO, ha="center")
    ax.text(hx0 + hsz / 2, 0.454, r"$\pi_i$-orthogonal", fontsize=6.7, color=SUBINK, ha="center")

    # Lower inner frame: Empirical rho_i attenuation by active coupling load -> E(s)
    rho_d = chem["rho_attenuation_by_coupling_load"]
    rho_bins = [
        ("0 (isolated)", float(rho_d["deg_0_uncoupled_mean_rho"]), MUTED),
        ("1-3 edges", float(rho_d["deg_1_to_3_mean_rho"]), OCHRE),
        ("4-7 edges", float(rho_d["deg_4_to_7_mean_rho"]), OCHRE_DK),
        (r"$\geq 8$ hubs", float(rho_d["deg_ge_8_hub_mean_rho"]), TERRA),
    ]
    add_card(ax, c2_x + 0.014, 0.105, c2_w - 0.028, 0.302, fc=OCHRE_BG, ec=OCHRE_LT, lw=0.85, pad=0.005, zorder=2)
    ax.text(
        c2_x + c2_w / 2,
        0.366,
        r"$E(\mathbf{s}) = \sum_i \rho_i w_i(a_i) + \sum_{(i,j)\in\mathcal{E}} J_{ij}(a_i, a_j)$",
        fontsize=7.5,
        fontweight="bold",
        color=INK,
        ha="center",
    )
    ax.text(c2_x + 0.024, 0.302, r"Equilibrium-gated $\bar{\rho}_i$ preserves isolated & invariant sites:", fontsize=6.7, color=OCHRE_DK, fontweight="bold")
    for b_i, (blbl, bval, bcol) in enumerate(rho_bins):
        yy = 0.260 - b_i * 0.036
        ax.text(c2_x + 0.028, yy, blbl, fontsize=6.7, color=INK, va="center")
        gx_s = c2_x + 0.120
        gw_max = 0.135
        # Scale [0.55, 1.05]
        w_fill = gw_max * ((bval - 0.55) / 0.50)
        ax.add_patch(Rectangle((gx_s, yy - 0.011), gw_max, 0.022, facecolor="white", edgecolor=INNER_BD, lw=0.5, zorder=3))
        ax.add_patch(Rectangle((gx_s, yy - 0.011), w_fill, 0.022, facecolor=bcol, edgecolor="none", alpha=0.85, zorder=4))
        ax.text(gx_s + gw_max + 0.008, yy, f"{bval:.2f}", fontsize=6.8, fontweight="bold", color=INK, va="center")

    # =========================================================================
    # CARD 3: 3. Hobolth-Stone Poisson uniformization bridges & waiting penalty
    # =========================================================================
    ax.text(c3_x + 0.016, 0.800, r"3. Uniformization bridges $\mathcal{H}^{(1..M)}$", fontsize=8.8, fontweight="bold", color=INK)

    # Upper inner frame: Multi-site jump timeline x(0) -> y(t)
    add_card(ax, c3_x + 0.014, 0.445, c3_w - 0.028, 0.325, fc="white", ec=INNER_BD, lw=0.80, pad=0.005, zorder=2)
    ax.text(c3_x + c3_w / 2, 0.726, r"Exact Rung 3 endpoint bridges ($0$ rejections)", fontsize=7.3, fontweight="bold", color=SAGE, ha="center")

    tl_l, tl_r = c3_x + 0.048, c3_x + c3_w - 0.038
    y_j, y_i = 0.648, 0.565
    t1_x = tl_l + 0.34 * (tl_r - tl_l)
    t2_x = tl_l + 0.68 * (tl_r - tl_l)

    # Partner j timeline (permissive jump first at tau_1)
    ax.plot([tl_l, t1_x], [y_j, y_j], color=SUBINK, lw=1.6, zorder=3)
    ax.plot([t1_x, tl_r], [y_j, y_j], color=SAGE, lw=2.2, zorder=3)
    ax.scatter([tl_l, tl_r], [y_j, y_j], s=26, color=[SUBINK, SAGE], zorder=5)
    ax.scatter([t1_x], [y_j], s=42, facecolor=SAGE, edgecolor="white", lw=0.8, zorder=6)
    ax.text(tl_l - 0.008, y_j, r"site $j$", fontsize=7.0, fontweight="bold", color=SAGE, ha="right", va="center")
    ax.text(t1_x, y_j + 0.032, r"$\tau_1$: permissive", fontsize=6.7, fontweight="bold", color=SAGE, ha="center")

    # Coupled arrow from tau_1 at site j unlocking tau_2 at site i
    add_arrow(ax, (t1_x + 0.004, y_j - 0.010), (t2_x - 0.006, y_i + 0.010), color=INDIGO, lw=1.15, ls="--", rad=0.15, head_len=4.2, head_w=2.6)

    # Focal site i timeline (dependent jump at tau_2)
    ax.plot([tl_l, t2_x], [y_i, y_i], color=SUBINK, lw=1.6, zorder=3)
    ax.plot([t2_x, tl_r], [y_i, y_i], color=INDIGO, lw=2.2, zorder=3)
    ax.scatter([tl_l, tl_r], [y_i, y_i], s=26, color=[SUBINK, INDIGO], zorder=5)
    ax.scatter([t2_x], [y_i], s=42, facecolor=INDIGO, edgecolor="white", lw=0.8, zorder=6)
    ax.text(tl_l - 0.008, y_i, r"site $i$", fontsize=7.0, fontweight="bold", color=INDIGO, ha="right", va="center")
    ax.text(t2_x, y_i - 0.038, r"$\tau_2$: unlocked ($+J_{ij}$)", fontsize=6.7, fontweight="bold", color=INDIGO, ha="center")

    ax.text(tl_l, 0.474, r"$\mathbf{x}(0)$", fontsize=7.2, fontweight="bold", color=SUBINK, ha="center")
    ax.text(tl_r, 0.474, r"$\mathbf{y}(t)$", fontsize=7.2, fontweight="bold", color=INK, ha="center")

    # Lower inner frame: Shaded continuous-time waiting survival integral + log W(H)
    add_card(ax, c3_x + 0.014, 0.115, c3_w - 0.028, 0.308, fc="white", ec=TERRA_LT, lw=0.85, pad=0.005, zorder=2)
    ax.text(
        c3_x + c3_w / 2,
        0.378,
        r"$\log W(\mathcal{H}) = \sum_k \log\frac{Q(\mathbf{s}_{k-1}\to\mathbf{s}_k)}{Q_0(\mathbf{s}_{k-1}\to\mathbf{s}_k)} - \int_0^t \Delta\Lambda(\mathbf{s}(u))\,du$",
        fontsize=7.1,
        fontweight="bold",
        color=INK,
        ha="center",
    )
    # Piecewise-constant waiting-rate step curve across [0, tau_1, tau_2, t]
    wx0, wy0, ww, wh = c3_x + 0.048, 0.195, tl_r - tl_l, 0.125
    ax.plot([wx0, wx0 + ww], [wy0 + 0.40 * wh, wy0 + 0.40 * wh], color=MUTED, lw=0.8, ls="--", zorder=3)
    xs_step = [wx0, t1_x, t1_x, t2_x, t2_x, wx0 + ww]
    ys_step = [wy0 + 0.55 * wh, wy0 + 0.55 * wh, wy0 + 0.92 * wh, wy0 + 0.92 * wh, wy0 + 0.32 * wh, wy0 + 0.32 * wh]
    ax.fill_between(xs_step, [wy0 + 0.40 * wh] * len(xs_step), ys_step, color=TERRA_BG, alpha=0.95, zorder=3)
    ax.plot(xs_step, ys_step, color=TERRA, lw=1.45, zorder=4)
    ax.plot([wx0, wx0 + ww], [wy0, wy0], color=SUBINK, lw=0.75, zorder=4)
    ax.text(wx0 - 0.006, wy0 + 0.40 * wh, "0", fontsize=6.6, color=MUTED, ha="right", va="center")
    ax.text(wx0 + 0.50 * ww, wy0 + 0.98 * wh, r"waiting penalty $\Delta\Lambda = \Lambda - \Lambda_0$", fontsize=6.7, fontweight="bold", color=TERRA, ha="center")
    ax.text(c3_x + c3_w / 2, 0.144, r"Local $\Delta E$ in $O(\mathrm{deg})$  |  $61^L$ DB error $< 4.6{\times}10^{-13}$", fontsize=6.9, fontweight="bold", color=INDIGO, ha="center")


def draw_panel_c_chemistry(fig, gs_c, chem: dict) -> None:
    """Panel C: Authentic empirical Rung 4 chemistry across 100 unseen <30%-ID mammalian proteins."""
    fig.text(
        0.015,
        0.318,
        "C   Emergent biophysical chemistry learned across unseen 3D contacts (100 held-out <30%-ID mammalian proteins)",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        va="center",
        ha="left",
    )

    sub = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_c, width_ratios=[0.98, 1.28, 1.04], wspace=0.33)

    # -------------------------------------------------------------------------
    # C1 (Left): 6-Channel division of labor (Static ||J||_F^2 share vs signed W_cherry share)
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(sub[0])
    chans = chem["channels"]
    w_ch = chem["w_cherry_cosubstitution_decomposition"]["by_channel"]
    n_3d_cnt = int(chem["edge_counts"]["active_3d_contacts_C_ge_030"])
    n_w_cnt = int(chem["w_cherry_cosubstitution_decomposition"]["n_events_total"])
    order_c = [3, 2, 4, 1, 5, 0]  # Mode 4 (62.6%), Mode 3 (31.4%), Mode 5 (5.5%), Mode 2 (0.4%), Mode 6 (0.1%), Mode 1 (0.1%)
    y_pos = np.arange(6)[::-1]
    j_shares = [100.0 * float(chans[idx]["energy_share_3d_contact_hiC"]) for idx in order_c]
    w_shares = [100.0 * float(w_ch[idx]["share_of_total_w_cherry"]) for idx in order_c]
    c_labels = [
        f"Mode 4 ({100*float(chans[3]['alpha_frac_pos_3d_contact']):.1f}% m>0)\n3D aromatic / core",
        f"Mode 3 ({100*float(chans[2]['alpha_frac_pos_3d_contact']):.1f}% m>0)\nsteric volume packing",
        f"Mode 5 ({100*float(chans[4]['alpha_frac_pos_3d_contact']):.1f}% m>0)\npolar / helix switch",
        f"Mode 2 ({100*(1.0-float(chans[1]['alpha_frac_pos_3d_contact'])):.1f}% m<0)\ncharge / pI axis",
        f"Mode 6 ({100*(1.0-float(chans[5]['alpha_frac_pos_3d_contact'])):.1f}% m<0)\nhydro / steric",
        f"Mode 1 ({100*float(chans[0]['alpha_frac_pos_3d_contact']):.1f}% m>0)\nminor fold tone",
    ]

    bh = 0.34
    ax1.axvline(0.0, color=SUBINK, lw=0.65, zorder=2)
    ax1.barh(
        y_pos + bh / 2,
        j_shares,
        height=bh,
        color=INDIGO,
        alpha=0.90,
        label=rf"Contact $\sum\|J^{{(r)}}\|_F^2$ ({n_3d_cnt:,})",
        zorder=3,
    )
    w_bar_cols = [SAGE if ws >= 0.0 else TERRA for ws in w_shares]
    ax1.barh(
        y_pos - bh / 2,
        w_shares,
        height=bh,
        color=w_bar_cols,
        alpha=0.90,
        label=rf"Signed $W_{{\mathrm{{cherry}}}}$ ({n_w_cnt:,})",
        zorder=3,
    )
    for yy, js, ws in zip(y_pos, j_shares, w_shares):
        ax1.text(js + 1.4, yy + bh / 2, f"{js:.1f}%", fontsize=6.1, fontweight="bold", color=INDIGO, va="center")
        if ws >= 0.2:
            ax1.text(ws + 1.4, yy - bh / 2, f"+{ws:.1f}%", fontsize=6.1, fontweight="bold", color=SAGE, va="center")
        elif ws <= -0.2:
            ax1.text(ws - 1.2, yy - bh / 2, f"{ws:.1f}%", fontsize=6.1, fontweight="bold", color=TERRA, va="center", ha="right")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(c_labels, fontsize=6.5, color=INK)
    ax1.set_xlim(-12, 108)
    ax1.set_xlabel("Signed share across rank-6 modes (%)", fontsize=8.0, color=SUBINK)
    ax1.set_title("Static norm share vs. signed co-substitution work", fontsize=8.6, fontweight="bold", color=INK, loc="left", pad=6)
    ax1.grid(axis="x", color=HAIR, lw=0.55, zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=HAIR, fontsize=6.2, borderpad=0.24)

    # -------------------------------------------------------------------------
    # C2 (Center): Centered amino-acid contrast axes for the two dominant W_cherry modes (Mode 4 vs Mode 5)
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(sub[1])
    aa_ord = chem["aa_order"]
    disp_aas = list("DEKRHNQSTAGPCILVMFWY")
    disp_idx = [aa_ord.index(a) for a in disp_aas]

    raw4 = np.array(chans[3]["contact_dominant_eigvec"], dtype=np.float64)
    raw5 = np.array(chans[4]["contact_dominant_eigvec"], dtype=np.float64)
    z4 = ((raw4 - np.mean(raw4)) / max(float(np.std(raw4)), 1e-12))[disp_idx]
    z5 = ((raw5 - np.mean(raw5)) / max(float(np.std(raw5)), 1e-12))[disp_idx]
    if float(z4[disp_aas.index("L")] + z4[disp_aas.index("I")]) < float(z4[disp_aas.index("C")]):
        z4 = -z4
    if float(z5[disp_aas.index("S")] + z5[disp_aas.index("H")]) < float(z5[disp_aas.index("Y")]):
        z5 = -z5

    r_arom4 = float(chans[3]["corr_site_pc1_with_biophysics"]["aromaticity"])
    r_arom5 = float(chans[4]["corr_site_pc1_with_biophysics"]["aromaticity"])
    r_pol5 = float(chans[4]["corr_site_pc1_with_biophysics"]["polarity_Grantham"])

    x_aa = np.arange(len(disp_aas))
    ax2.axhline(0.0, color=SUBINK, lw=0.65, zorder=2)

    ax2.axvspan(-0.5, 3.5, color=TERRA_BG, alpha=0.55, zorder=0)
    ax2.axvspan(12.5, 19.5, color=INDIGO_BG, alpha=0.55, zorder=0)

    w_b = 0.38
    ax2.bar(x_aa - w_b / 2, z4, width=w_b, color=INDIGO, alpha=0.90, label=rf"Mode 4 (62.6% norm, +52% W: arom $r{{=}}{r_arom4:+.2f}$)", zorder=3)
    ax2.bar(x_aa + w_b / 2, z5, width=w_b, color=TERRA, alpha=0.88, label=rf"Mode 5 (+46% W: pol $r{{=}}{r_pol5:+.2f}$, arom $r{{=}}{r_arom5:+.2f}$)", zorder=3)

    ax2.set_xticks(x_aa)
    ax2.set_xticklabels(disp_aas, fontsize=7.3, fontweight="bold")
    ax2.set_xlim(-0.7, 19.7)
    ax2.set_ylim(-3.55, 3.48)
    ax2.set_ylabel("Centered residue contrast (z)", fontsize=8.0, color=SUBINK)
    ax2.set_title("Learned residue axes: core packing vs. electrostatic opposition", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=6)
    ax2.grid(axis="y", color=HAIR, lw=0.55, zorder=0)
    ax2.text(1.5, 3.08, "Charged", fontsize=6.9, fontweight="bold", color=TERRA, ha="center")
    ax2.text(8.0, 3.08, "Polar / turn", fontsize=6.9, color=SUBINK, ha="center")
    ax2.text(16.0, 3.08, "Aliphatic / arom.", fontsize=6.9, fontweight="bold", color=INDIGO, ha="center")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=HAIR, fontsize=6.6, ncol=1, borderpad=0.26)

    # -------------------------------------------------------------------------
    # C3 (Right): Authentic sister-cherry co-substitution work W_cherry across biophysical swaps + parallel controls
    # -------------------------------------------------------------------------
    ax3 = fig.add_subplot(sub[2])
    wc_reg = chem["w_cherry_cosubstitution_decomposition"]["by_biophysical_regime"]
    rows_w = [
        ("3D contacts (" + r"$C_{\mathrm{ESM}}\geq 0.3$)", wc_reg["3d_contacts_C_ge_030"], INDIGO),
        ("Charge opp. (" + r"$\Delta q_i\Delta q_j < 0$)", wc_reg["charge_compensating_opposite_dq"], SAGE),
        ("Charge same (" + r"$\Delta q_i\Delta q_j > 0$)", wc_reg["charge_parallel_same_dq"], SUBINK),
        ("Volume opp. (" + r"$\Delta V_i\Delta V_j < 0$)", wc_reg["volume_compensating_opposite_dv"], SAGE),
        ("Volume same (" + r"$\Delta V_i\Delta V_j > 0$)", wc_reg["volume_parallel_same_dv"], SUBINK),
        ("Coupled hydro. (" + r"$\Delta h_i\Delta h_j > 0$)", wc_reg["hydrophobicity_coupled_same_dh"], INDIGO),
        ("Co-evolving LR (" + r"$z_{\mathrm{APC}}\geq 2$)", wc_reg["coevolving_long_range_z_ge_2"], PLUM),
    ]
    yw = np.arange(len(rows_w))[::-1]
    ax3.axvline(0.0, color=MUTED, lw=0.85, ls="--", zorder=2)

    means_m = [1000.0 * float(r[1]["mean"]) for r in rows_w]
    xmax_w = max(max(means_m) * 1.66, 30.0)

    for yy, (rlbl, rstat, rcol) in zip(yw, rows_w):
        val_mn = 1000.0 * float(rstat["mean"])
        fp = 100.0 * float(rstat["frac_positive"])
        ax3.plot([0.0, val_mn], [yy, yy], color=rcol, lw=1.85, zorder=3)
        ax3.scatter([val_mn], [yy], s=36, color=rcol, edgecolor="white", lw=0.6, zorder=4)
        ax3.text(
            val_mn + 0.026 * xmax_w,
            yy,
            f"{val_mn:+.1f} ({fp:.0f}%>0)",
            fontsize=6.7,
            fontweight="bold",
            color=rcol,
            va="center",
            ha="left",
        )

    ax3.set_yticks(yw)
    ax3.set_yticklabels([r[0] for r in rows_w], fontsize=6.7, color=INK)
    ax3.set_xlim(-3.0, xmax_w)
    ax3.set_xlabel(r"Sister-cherry work $W_{\mathrm{cherry}}$ ($\times 10^{-3}$ nats)", fontsize=8.0, color=SUBINK)
    ax3.set_title(r"1-body-invariant co-substitution work", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=6)
    ax3.grid(axis="x", color=HAIR, lw=0.55, zorder=0)


def load_foxp3_phe331_and_tpk1_j23_51() -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Load authentic FOXP3 Phe331 R2a/R3 profiles and TPK1 Lys169-Glu230 4x4 submatrix from bundled data."""
    import make_fig0_conceptual_framework as fig0

    w_r2, w_r3 = fig0.load_foxp3_phe331_profiles()

    # Load locked TPK1 bundle + checkpoint for exact J_{169,230} across (E, K, Q, R) x (D, E, K, Q)
    from hyphaeon_gen.inference import load_hyphaeon_gen
    from hyphaeon_gen.primitives import AA_ORDER, compute_empirical_cf3x4, compute_equilibrium_aa_marginal_torch
    from hyphaeon_gen.sparsej import tighten_candidate_graph
    import torch

    b = np.load(DATA_DIR / "tpk1" / "tpk1_bundle.npz")
    ek = np.load(DATA_DIR / "tpk1" / "tpk1_v4_k4_edges.npz")
    cod = b["enc_codons"].astype(np.int64)
    aas = b["enc_aas"].astype(np.int64)
    dmat = b["dist_mat"].astype(np.float64)
    loaded = load_hyphaeon_gen(device="cpu")
    r3_m, r4_h, r4_c = loaded["r3_model"], loaded["r4_head"], loaded["r4_cfg"]
    L = cod.shape[0]
    es_p, ed_p, er_p, ef_p, _, _ = tighten_candidate_graph(
        L,
        ek["edge_src"],
        ek["edge_dst"],
        ek["edge_rev"],
        ek["edge_feat"],
        k_esm_lr=int(r4_c.get("k_esm_lr", 6)),
        k_coevo_lr=int(r4_c.get("k_coevo_lr", 4)),
        coevo_z_min=float(r4_c.get("coevo_z_min", 2.0)),
    )
    _, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    with torch.no_grad():
        enc = r3_m.encode_clade(
            cod,
            aas,
            dmat,
            torch.from_numpy(ek["f_esm"].astype(np.float32)),
            torch.from_numpy(ek["sigma_esm"].astype(np.float32)),
            torch.from_numpy(np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32)),
        )
        pi_t = compute_equilibrium_aa_marginal_torch(
            enc["w_site"], torch.from_numpy(pi_cf.astype(np.float32)), r3_m.codon_to_aa
        )
        hout = r4_h(
            enc["site_feat"],
            torch.from_numpy(es_p.astype(np.int64)),
            torch.from_numpy(ed_p.astype(np.int64)),
            torch.from_numpy(ef_p.astype(np.float32)),
            pi_site=pi_t,
            w_site=enc["w_site"],
        )
    u_fac = hout["u_fac"].numpy().astype(np.float64)
    ae = hout["alpha_e"].numpy().astype(np.float64)
    tau0_val = float((torch.nn.functional.softplus(r3_m.site_head.raw_tau0) + 0.05).item())
    J169_230 = np.zeros((20, 20), dtype=np.float64)
    for ei in range(len(es_p)):
        if int(es_p[ei]) == 168 and int(ed_p[ei]) == 229:
            a_sym = 0.5 * (ae[ei] + ae[int(er_p[ei])])
            J169_230 = np.einsum("r,ra,rb->ab", a_sym, u_fac[168], u_fac[229])
            break
    r_idx = [AA_ORDER.index(c) for c in ["E", "K", "Q", "R"]]
    c_idx = [AA_ORDER.index(c) for c in ["D", "E", "K", "Q"]]
    sub_j = J169_230[np.ix_(r_idx, c_idx)]
    return (w_r2, w_r3), sub_j, tau0_val


def main() -> None:
    chem_p = DATA_DIR / "rung4_learned_chemistry.json"
    tpk1_b = DATA_DIR / "tpk1" / "tpk1_bundle.npz"
    foxp3_b = DATA_DIR / "foxp3" / "foxp3_bundle.npz"
    preflight_require_paths(
        [
            ("rung4_learned_chemistry_json", chem_p),
            ("tpk1_bundle_npz", tpk1_b),
            ("foxp3_bundle_npz", foxp3_b),
        ],
        script_name="make_fig_rung3_rung4_schematic.py",
        note="Pre-rendered paper/figures/fig_rung3_rung4_schematic.{pdf,png} is checked into paper/figures/.",
    )

    chem = json.loads(chem_p.read_text(encoding="utf-8"))
    foxp3_prof, tpk1_sub_j, tau0_val = load_foxp3_phe331_and_tpk1_j23_51()

    fig = plt.figure(figsize=(13.8, 10.6), dpi=300, facecolor="white")
    ax_a = fig.add_axes([0.012, 0.672, 0.976, 0.312])
    ax_b = fig.add_axes([0.012, 0.348, 0.976, 0.308])
    gs_c = gridspec.GridSpec(1, 1, left=0.088, right=0.986, top=0.278, bottom=0.055)[0]

    draw_panel_a_rung3(ax_a, foxp3_prof, tau0_val=tau0_val)
    draw_panel_b_rung4(ax_b, chem, tpk1_sub_j)
    draw_panel_c_chemistry(fig, gs_c, chem)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = FIG_DIR / "fig_rung3_rung4_schematic.pdf"
    out_png = FIG_DIR / "fig_rung3_rung4_schematic.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300, facecolor="white")
    fig.savefig(out_png, bbox_inches="tight", dpi=260, facecolor="white")
    plt.close(fig)
    print(f"SAVED {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
