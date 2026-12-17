#!/usr/bin/env python3
"""Generate clean architectural cartoon schematic for Rung 3 and Rung 4 models, heads, and losses.

Matches Figure 1 (fig0_conceptual_framework.pdf) Nature/Science visual aesthetic:
  - Panel A: Rung 3 (HyphAeon-Site) — Leave-clade-out tree split, 384-D HyphAeon axial encoder,
             tree-weighted pooling (810-D), prior-shrunk site head (gamma_i, eta_i(T_i), Delta h_i, alpha_i, omega_i),
             and physics-in-the-loop Felsenstein likelihood loss through exp(t Q_i) on the held-out clade.
  - Panel B: Rung 4 (HyphAeon-Pair / Sparse-J) — 3-source sparse candidate contact graph E (~9 pairs/site),
             rank-4 pi_i-centered ReLU-gated bilinear coupling head J_{ij} (~60% pruned to exact 0),
             site-field attenuation head rho_i, coupled 61^L energy E(s), and Hobolth-Stone bridge path-integral loss.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, PathPatch
from matplotlib.path import Path as MplPath

BASE = Path(__file__).resolve().parent.parent
OUT_PDF = BASE / "figures" / "fig_rung3_rung4_schematic.pdf"
OUT_PNG = BASE / "figures" / "fig_rung3_rung4_schematic.png"

INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#CBD5E1"
SURFACE = "#F8FAFC"

INDIGO = "#2B4C7E"
INDIGO_BG = "#EEF3FA"
INDIGO_BD = "#B6C8E4"

SAGE = "#2E7D73"
SAGE_BG = "#ECF6F4"
SAGE_BD = "#A7D7D0"

OCHRE = "#C2882A"
OCHRE_DK = "#8F6116"
OCHRE_BG = "#FCF6EA"
OCHRE_BD = "#E8CFA0"

TERRA = "#B5493A"
TERRA_BG = "#FAEEEC"
TERRA_BD = "#E5B5AE"

PLUM = "#6C5B7B"
PLUM_BG = "#F4F0F7"
PLUM_BD = "#CBBED6"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "text.color": INK,
})


def rbox(ax, x, y, w, h, fc="white", ec=HAIR, lw=0.8, pad=0.011, ls="-", zorder=2):
    patch = FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x0, y0, x1, y1, color=SUBINK, lw=1.05, ls="-", rad=0.0, ms=8.5, zorder=5):
    p = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        edgecolor=color,
        facecolor=color,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def draw_panel_a(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header cleanly at top (y = 0.972), leaving y = 0.855..0.935 as an open gradient return lane!
    ax.text(0.005, 0.972, "A", fontsize=9.5, fontweight="bold", color=INK, va="center")
    ax.text(
        0.028, 0.972,
        "Rung 3 (HyphAeon-Site): alignment-updated site fields trained by leave-clade-out Felsenstein likelihood",
        fontsize=7.0, fontweight="bold", color=INK, va="center",
    )

    # -------------------------------------------------------------------------
    # COL 1 (x = 0.005 .. 0.220): Split Tree + Input Clade Alignment + K=4 ESM-2
    # -------------------------------------------------------------------------
    rbox(ax, 0.005, 0.355, 0.215, 0.495, fc=SURFACE, ec=HAIR, lw=0.85)
    ax.text(0.112, 0.816, "1. Tree split & input clade", fontsize=6.05, fontweight="bold", color=INK, ha="center")

    # Mini bifurcating tree split across internal branch
    tx0 = 0.017
    ax.plot([tx0, tx0 + 0.017], [0.635, 0.635], color=SUBINK, lw=0.9, zorder=3)
    ax.plot([tx0 + 0.017, tx0 + 0.017], [0.510, 0.740], color=SUBINK, lw=0.9, zorder=3)
    # Top clade (Input N_in, SAGE)
    ax.plot([tx0 + 0.017, tx0 + 0.036], [0.740, 0.740], color=SAGE, lw=1.0, zorder=3)
    ax.plot([tx0 + 0.036, tx0 + 0.036], [0.690, 0.775], color=SAGE, lw=0.85, zorder=3)
    for yy in [0.775, 0.747, 0.718, 0.690]:
        ax.plot([tx0 + 0.036, tx0 + 0.056], [yy, yy], color=SAGE, lw=0.85, zorder=3)
        ax.scatter([tx0 + 0.059], [yy], s=8.5, color=SAGE, zorder=4)
    # Bottom clade (Held-out target, TERRA) with dashed cut
    ax.plot([tx0 + 0.017, tx0 + 0.040], [0.510, 0.510], color=TERRA, lw=1.0, zorder=3)
    ax.plot([tx0 + 0.028, tx0 + 0.028], [0.478, 0.542], color=TERRA, lw=1.0, ls="--", zorder=5)
    ax.text(tx0 + 0.028, 0.556, "cut", fontsize=4.8, color=TERRA, fontweight="bold", ha="center")
    ax.plot([tx0 + 0.040, tx0 + 0.040], [0.482, 0.538], color=TERRA, lw=0.85, zorder=3)
    for yy in [0.538, 0.510, 0.482]:
        ax.plot([tx0 + 0.040, tx0 + 0.058], [yy, yy], color=TERRA, lw=0.85, zorder=3)
        ax.scatter([tx0 + 0.061], [yy], s=8.5, color=TERRA, zorder=4)

    # Mini codon alignment block for input clade (4 rows x 4 cols)
    cod_lbls = [
        ["ATG", "TTC", "—", "GGA"],
        ["ATG", "TTT", "CAG", "GGC"],
        ["ATG", "TTC", "CAA", "GGA"],
        ["GTG", "TTC", "—", "GGT"],
    ]
    gx0, gy0, cw, ch = 0.090, 0.662, 0.0285, 0.030
    for r_i, row in enumerate(cod_lbls):
        yy = gy0 + (3 - r_i) * (ch + 0.0035)
        for c_i, tok in enumerate(row):
            xx = gx0 + c_i * (cw + 0.0025)
            is_gap = tok == "—"
            rect = Rectangle(
                (xx, yy), cw, ch,
                facecolor="#E2E8F0" if is_gap else SAGE_BG,
                edgecolor="#CBD5E1" if is_gap else SAGE_BD,
                linewidth=0.55, zorder=3,
            )
            ax.add_patch(rect)
            ax.text(
                xx + cw / 2, yy + ch / 2, tok,
                fontsize=4.3, fontweight="bold" if not is_gap else "normal",
                color=MUTED if is_gap else SAGE, ha="center", va="center", zorder=4,
            )
    ax.text(0.148, 0.630, r"Input clade $\mathbf{Y}_{\mathrm{in}}$ ($N_{\mathrm{in}}$ taxa)", fontsize=5.0, fontweight="bold", color=SAGE, ha="center")
    ax.text(0.148, 0.596, "(gaps masked; branch depth $T_i$)", fontsize=4.7, color=SUBINK, ha="center")

    # Held-out target badge at bottom-right of box 1 (routes out the right alley x=0.236, never crossing K=4 box!)
    rbox(ax, 0.086, 0.388, 0.124, 0.180, fc=TERRA_BG, ec=TERRA_BD, lw=0.75)
    ax.text(0.148, 0.520, r"Held-out clade $\mathbf{Y}_{\mathrm{out}}$", fontsize=5.1, fontweight="bold", color=TERRA, ha="center")
    ax.text(0.148, 0.474, "unseen by encoder;", fontsize=4.7, color=SUBINK, ha="center")
    ax.text(0.148, 0.430, "scores loss only", fontsize=4.7, color=TERRA, fontweight="bold", ha="center")

    # Bottom box Col 1: K=4 ESM-2 Prior
    rbox(ax, 0.005, 0.105, 0.215, 0.225, fc=OCHRE_BG, ec=OCHRE_BD, lw=0.85)
    ax.text(0.112, 0.288, "K = 4 spread-out ESM-2 prior", fontsize=5.7, fontweight="bold", color=OCHRE_DK, ha="center")
    ax.text(0.112, 0.226, r"prior profile $w_{0,i}(a) = \bar{\ell}_i(a) - \log\pi_0(a)$", fontsize=4.9, color=INK, ha="center")
    ax.text(0.112, 0.162, r"clade spread $\sigma_i$   |   entropy $H_i$", fontsize=4.9, color=SUBINK, ha="center")

    # -------------------------------------------------------------------------
    # COL 2 (x = 0.254 .. 0.472): Pretrained HyphAeon Axial Encoder & Tree Pooling
    # -------------------------------------------------------------------------
    rbox(ax, 0.254, 0.505, 0.218, 0.345, fc=INDIGO_BG, ec=INDIGO_BD, lw=0.9)
    ax.text(0.363, 0.812, "2. HyphAeon axial backbone", fontsize=5.95, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.363, 0.758, "row (sequence) $\\leftrightarrow$ column (species)", fontsize=4.9, color=SUBINK, ha="center")
    ax.text(0.363, 0.712, "attention with gap-token masking", fontsize=4.9, color=SUBINK, ha="center")
    rbox(ax, 0.272, 0.538, 0.182, 0.138, fc="white", ec=INDIGO_BD, lw=0.7)
    ax.text(0.363, 0.624, r"384-D codon vectors $h_{n,i}$", fontsize=5.3, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.363, 0.572, "per non-gap species $n$ & site $i$", fontsize=4.75, color=SUBINK, ha="center")

    # Tree-weighted pooling box
    rbox(ax, 0.254, 0.105, 0.218, 0.360, fc=SAGE_BG, ec=SAGE_BD, lw=0.9)
    ax.text(0.363, 0.424, "3. Shared-ancestry tree pooling", fontsize=5.9, fontweight="bold", color=SAGE, ha="center")
    ax.text(0.363, 0.368, r"weights $v_{i,n}$ pool any $N_{\mathrm{in}}$ (order-free):", fontsize=4.85, color=SUBINK, ha="center")
    ax.text(0.363, 0.312, r"site mean $\mu_i$ (384-D) + spread $s_i$ (384-D)", fontsize=4.9, fontweight="bold", color=INK, ha="center")
    rbox(ax, 0.270, 0.138, 0.186, 0.138, fc="white", ec=SAGE_BD, lw=0.7)
    ax.text(0.363, 0.224, "810-D site feature vector", fontsize=5.3, fontweight="bold", color=SAGE, ha="center")
    ax.text(0.363, 0.170, r"$[\mu_i,\,s_i,\,w_{0,i},\,\sigma_i,\,H_i,\,\log(1{+}T_i)]$", fontsize=4.75, color=INK, ha="center")

    # Arrows into Col 2
    arrow(ax, 0.220, 0.71, 0.256, 0.71, color=SAGE, lw=1.1)
    arrow(ax, 0.363, 0.506, 0.363, 0.463, color=INDIGO, lw=1.05)
    arrow(ax, 0.220, 0.21, 0.256, 0.21, color=OCHRE_DK, lw=1.05)

    # -------------------------------------------------------------------------
    # COL 3 (x = 0.500 .. 0.736): Prior-Shrunk Site Head (Latent Physical Outputs)
    # -------------------------------------------------------------------------
    rbox(ax, 0.500, 0.105, 0.236, 0.745, fc=SURFACE, ec=INDIGO_BD, lw=0.9)
    ax.text(0.618, 0.812, "4. Prior-shrunk site MLP head", fontsize=5.95, fontweight="bold", color=INK, ha="center")
    ax.text(0.618, 0.765, "(outputs latent physical parameters)", fontsize=4.85, color=SUBINK, ha="center")

    rbox(ax, 0.515, 0.608, 0.206, 0.128, fc=OCHRE_BG, ec=OCHRE_BD, lw=0.7)
    ax.text(0.618, 0.688, r"Local prior scale  $\gamma_i > 0$", fontsize=5.2, fontweight="bold", color=OCHRE_DK, ha="center")
    ax.text(0.618, 0.638, r"scales $\gamma_i\,w_{0,i}(a)$ per site", fontsize=4.8, color=SUBINK, ha="center")

    rbox(ax, 0.515, 0.415, 0.206, 0.175, fc=SAGE_BG, ec=SAGE_BD, lw=0.7)
    ax.text(0.618, 0.548, r"Alignment shift  $\eta_i(T_i)\,\Delta h_i(a)$", fontsize=5.2, fontweight="bold", color=SAGE, ha="center")
    ax.text(0.618, 0.498, r"gate $\eta_i = T_i/(T_i + \tau_i) \in [0, 1)$:", fontsize=4.8, color=INK, ha="center")
    ax.text(0.618, 0.448, r"$T_i \to 0$ falls back to ESM-2", fontsize=4.75, color=SUBINK, ha="center")

    rbox(ax, 0.515, 0.138, 0.206, 0.258, fc="white", ec=INDIGO, lw=0.9)
    ax.text(0.618, 0.352, "Updated site profile & speeds", fontsize=5.25, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.618, 0.294, r"$w_i(a) = \gamma_i w_{0,i}(a) + \eta_i \Delta h_i(a)$", fontsize=5.05, fontweight="bold", color=INK, ha="center")
    ax.text(0.618, 0.232, r"synonymous speed $\alpha_i$ ($\bar{\alpha}=1$)", fontsize=4.8, color=SUBINK, ha="center")
    ax.text(0.618, 0.176, r"excess turnover $\omega_i \geq 1$", fontsize=4.8, color=SUBINK, ha="center")

    arrow(ax, 0.472, 0.22, 0.502, 0.27, color=SAGE, lw=1.1)

    # -------------------------------------------------------------------------
    # COL 4 (x = 0.764 .. 0.995): Physics-in-the-Loop Felsenstein Loss
    # -------------------------------------------------------------------------
    rbox(ax, 0.764, 0.105, 0.231, 0.745, fc=TERRA_BG, ec=TERRA_BD, lw=0.95)
    ax.text(0.879, 0.812, "5. Phylogenetic likelihood loss", fontsize=5.95, fontweight="bold", color=TERRA, ha="center")
    ax.text(0.879, 0.765, "(no ground-truth $w_i$ labels exist)", fontsize=4.85, color=SUBINK, ha="center")

    rbox(ax, 0.780, 0.500, 0.199, 0.235, fc="white", ec=TERRA_BD, lw=0.75)
    ax.text(0.879, 0.688, r"Assemble $61{\times}61$ rate matrix $Q_i$", fontsize=5.05, fontweight="bold", color=INK, ha="center")
    ax.text(0.879, 0.636, r"via Eq. (1): $M_{\mathrm{DNA}} \cdot \omega_i \phi(\Delta w_i)$", fontsize=4.8, color=SUBINK, ha="center")
    ax.text(0.879, 0.572, r"Branch transitions $P_i(t) = e^{t Q_i}$", fontsize=5.0, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.879, 0.526, "(exact symmetric eigendecomp.)", fontsize=4.6, color=SUBINK, ha="center")

    rbox(ax, 0.780, 0.138, 0.199, 0.330, fc="white", ec=TERRA, lw=0.95)
    ax.text(0.879, 0.422, "Held-out Felsenstein pruning", fontsize=5.25, fontweight="bold", color=TERRA, ha="center")
    ax.text(0.879, 0.360, r"$\mathcal{L}_{\mathrm{R3}} = -\log P(\mathbf{Y}_{\mathrm{out}} \mid \mathcal{T}_{\mathrm{out}}, \{Q_i\})$", fontsize=5.0, fontweight="bold", color=INK, ha="center")
    ax.text(0.879, 0.285, "Held-out substitutions penalize", fontsize=4.75, color=SUBINK, ha="center")
    ax.text(0.879, 0.236, r"overconfident $\Delta h_i(a^*) \to \infty$;", fontsize=4.8, fontweight="bold", color=TERRA, ha="center")
    ax.text(0.879, 0.180, "fixed sites plateau at $\\sim$10 nats", fontsize=4.75, color=SUBINK, ha="center")

    arrow(ax, 0.736, 0.29, 0.766, 0.60, color=INDIGO, lw=1.1)
    arrow(ax, 0.879, 0.500, 0.879, 0.466, color=TERRA, lw=1.0)

    # Clean routing alley for Held-out Clade Y_out: out right edge of badge -> down x=0.237 alley -> bottom lane -> Col 4!
    ax.plot([0.210, 0.237, 0.237, 0.879, 0.879], [0.478, 0.478, 0.042, 0.042, 0.106], color=TERRA, lw=0.9, ls=":", zorder=4)
    arrow(ax, 0.879, 0.088, 0.879, 0.138, color=TERRA, lw=0.95, ms=7.5)
    ax.text(0.54, 0.056, r"held-out leaf codons $\mathbf{Y}_{\mathrm{out}}$ enter only inside Felsenstein likelihood", fontsize=4.8, color=TERRA, ha="center", style="italic")

    # Dedicated top backprop gradient arrow in open lane y = 0.855..0.930 (never touches headers or boxes!)
    ax.plot([0.879, 0.879, 0.618], [0.850, 0.885, 0.885], color=TERRA, lw=0.95, ls="--", zorder=5)
    arrow(ax, 0.650, 0.885, 0.615, 0.850, color=TERRA, lw=0.95, ls="--", rad=0.18, ms=7.5)
    ax.plot([0.618, 0.363], [0.885, 0.885], color=TERRA, lw=0.85, ls="--", zorder=5)
    arrow(ax, 0.388, 0.885, 0.363, 0.850, color=TERRA, lw=0.85, ls="--", rad=0.18, ms=7.0)
    ax.text(0.625, 0.908, r"$\nabla\log P(\mathbf{Y}_{\mathrm{out}})$ backpropagates through $e^{tQ_i}$ into site head & top HyphAeon layers", fontsize=4.8, fontweight="bold", color=TERRA, ha="center")


def draw_panel_b(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header cleanly at y = 0.972, leaving y = 0.855..0.935 open for backprop arrow!
    ax.text(0.005, 0.972, "B", fontsize=9.5, fontweight="bold", color=INK, va="center")
    ax.text(
        0.028, 0.972,
        "Rung 4 (HyphAeon-Pair): sparse 3D contact heads, site attenuation, and Hobolth–Stone bridge path-integral loss",
        fontsize=7.0, fontweight="bold", color=INK, va="center",
    )

    # -------------------------------------------------------------------------
    # COL 1 (x = 0.005 .. 0.230): Frozen Rung 3 + 3-Source Sparse Graph E
    # -------------------------------------------------------------------------
    rbox(ax, 0.005, 0.625, 0.225, 0.225, fc=SAGE_BG, ec=SAGE_BD, lw=0.85)
    ax.text(0.117, 0.805, "Frozen Rung 3 site encoder", fontsize=5.75, fontweight="bold", color=SAGE, ha="center")
    ax.text(0.117, 0.745, r"810-D site vectors + equilibria $\pi_i(a)$", fontsize=4.85, color=INK, ha="center")
    ax.text(0.117, 0.685, r"fields $w_i(a)$ & speeds $(\alpha_i,\omega_i)$ fixed", fontsize=4.75, color=SUBINK, ha="center")

    rbox(ax, 0.005, 0.075, 0.225, 0.515, fc=SURFACE, ec=HAIR, lw=0.85)
    ax.text(0.117, 0.548, r"Sparse candidate graph $\mathcal{E}$", fontsize=5.9, fontweight="bold", color=INK, ha="center")
    ax.text(0.117, 0.498, "(~9 candidate pairs / site)", fontsize=4.85, color=SUBINK, ha="center")

    pills = [
        (0.392, "Local backbone: $|i - j| \\leq 2$", INDIGO_BG, INDIGO_BD, INDIGO),
        (0.298, "Top 6 ESM-2 3D contacts / site", OCHRE_BG, OCHRE_BD, OCHRE_DK),
        (0.204, "Top 4 tree-whitened pairs ($z \\geq 2$)", PLUM_BG, PLUM_BD, PLUM),
    ]
    for py, txt, pfc, pec, ptc in pills:
        rbox(ax, 0.018, py, 0.199, 0.080, fc=pfc, ec=pec, lw=0.65)
        ax.text(0.117, py + 0.040, txt, fontsize=4.75, fontweight="bold", color=ptc, ha="center", va="center")

    # Mini arc diagram at bottom of Col 1
    ax.plot([0.030, 0.204], [0.115, 0.115], color=SUBINK, lw=1.0, zorder=3)
    for a_x, b_x, col_a in [(0.042, 0.115, INDIGO), (0.075, 0.165, OCHRE), (0.115, 0.190, PLUM)]:
        mid = 0.5 * (a_x + b_x)
        verts = [(a_x, 0.115), (mid, 0.180), (b_x, 0.115)]
        patch = PathPatch(MplPath(verts, [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]),
                          facecolor="none", edgecolor=col_a, lw=0.95, zorder=4)
        ax.add_patch(patch)

    # -------------------------------------------------------------------------
    # COL 2 (x = 0.258 .. 0.520): Two Rung 4 Heads (Sparse Rank-4 J_ij + Site Attenuation rho_i)
    # -------------------------------------------------------------------------
    rbox(ax, 0.258, 0.355, 0.262, 0.495, fc=INDIGO_BG, ec=INDIGO_BD, lw=0.9)
    ax.text(0.389, 0.812, "Sparse rank-4 coupling head", fontsize=5.95, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.389, 0.760, r"$\pi_i$-centered basis: $\sum_a \pi_i(a)u_{i,r}(a)=0$", fontsize=4.85, color=INK, ha="center")
    ax.text(0.389, 0.712, "(orthogonal to single-site conservation)", fontsize=4.7, color=SUBINK, ha="center")

    rbox(ax, 0.274, 0.530, 0.230, 0.158, fc="white", ec=INDIGO_BD, lw=0.7)
    ax.text(0.389, 0.642, r"Symmetric edge MLP on $(i, j) \in \mathcal{E}$:", fontsize=4.85, fontweight="bold", color=INK, ha="center")
    ax.text(0.389, 0.592, r"$[\frac{1}{2}(z_i{+}z_j),\; |z_i{-}z_j|,\; 6\;\mathrm{pair\;cues}]$", fontsize=4.75, color=SUBINK, ha="center")
    ax.text(0.389, 0.548, r"$\rightarrow$ modes $m_{ij,r}$  &  ReLU gate $g_{ij} \geq 0$", fontsize=4.8, fontweight="bold", color=INDIGO, ha="center")

    rbox(ax, 0.274, 0.380, 0.230, 0.135, fc="white", ec=INDIGO, lw=0.85)
    ax.text(0.389, 0.470, r"$J_{ij}(a,b) = g_{ij}\sum_{r=1}^{4} m_{ij,r}\,u_{i,r}(a)u_{j,r}(b)$", fontsize=4.9, fontweight="bold", color=INK, ha="center")
    ax.text(0.389, 0.412, "gate prunes ~60% of pairs to exact 0", fontsize=4.75, fontweight="bold", color=TERRA, ha="center")

    # Lower head: Site-Field Attenuation Head rho_i
    rbox(ax, 0.258, 0.075, 0.262, 0.250, fc=OCHRE_BG, ec=OCHRE_BD, lw=0.9)
    ax.text(0.389, 0.282, r"Site-field attenuation head  $\rho_i$", fontsize=5.8, fontweight="bold", color=OCHRE_DK, ha="center")
    ax.text(0.389, 0.222, r"reads active coupling load $\sum_j \|J_{ij}\|_F$", fontsize=4.85, color=INK, ha="center")
    ax.text(0.389, 0.168, r"$\rho_i \in [0.55, 1.05]$  ($\rho_i \equiv 1$ if uncoupled)", fontsize=4.85, fontweight="bold", color=OCHRE_DK, ha="center")
    ax.text(0.389, 0.114, "avoids double-counting ESM-2 contacts", fontsize=4.7, color=SUBINK, ha="center")

    # Arrows Col 1 -> Col 2 & within Col 2
    arrow(ax, 0.230, 0.74, 0.260, 0.74, color=SAGE, lw=1.05)
    arrow(ax, 0.230, 0.44, 0.260, 0.59, color=SUBINK, lw=1.05)
    arrow(ax, 0.230, 0.66, 0.260, 0.22, color=SAGE, lw=0.95, rad=0.12)
    arrow(ax, 0.389, 0.356, 0.389, 0.323, color=INDIGO, lw=0.95)

    # -------------------------------------------------------------------------
    # COL 3 (x = 0.548 .. 0.738): Coupled 61^L Codon Potential (Eq. 2)
    # -------------------------------------------------------------------------
    rbox(ax, 0.548, 0.145, 0.190, 0.655, fc=SURFACE, ec=INDIGO, lw=0.95)
    ax.text(0.643, 0.755, r"Coupled $61^L$ potential", fontsize=5.85, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.643, 0.702, "(Eq. 2; pure pairwise)", fontsize=4.85, color=SUBINK, ha="center")

    rbox(ax, 0.562, 0.442, 0.162, 0.230, fc="white", ec=INDIGO_BD, lw=0.75)
    ax.text(0.643, 0.608, r"$E(\mathbf{s}) = \sum_i \rho_i w_i(a_i)$", fontsize=5.1, fontweight="bold", color=INK, ha="center")
    ax.text(0.643, 0.540, r"$+\,\sum_{(i,j)\in\mathcal{E}} J_{ij}(a_i, a_j)$", fontsize=5.1, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.643, 0.475, r"($\sim$7 active partners/site)", fontsize=4.65, color=SUBINK, ha="center")

    ax.text(0.643, 0.375, r"Local $\Delta E$ in $O(\mathrm{degree})$:", fontsize=4.9, fontweight="bold", color=SAGE, ha="center")
    ax.text(0.643, 0.322, r"plugs into Eq. (1) $Q(\mathbf{s}\to\mathbf{s}')$", fontsize=4.8, color=INK, ha="center")
    ax.text(0.643, 0.258, r"Exact $61^L$ detailed balance", fontsize=4.85, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.643, 0.205, r"($<4.6{\times}10^{-13}$ error)", fontsize=4.7, color=SUBINK, ha="center")

    arrow(ax, 0.520, 0.45, 0.550, 0.53, color=INDIGO, lw=1.1)
    arrow(ax, 0.520, 0.20, 0.550, 0.47, color=OCHRE_DK, lw=1.05)

    # -------------------------------------------------------------------------
    # COL 4 (x = 0.766 .. 0.995): Hobolth-Stone Bridge Path-Integral Loss (Eq. 3)
    # -------------------------------------------------------------------------
    rbox(ax, 0.766, 0.075, 0.229, 0.775, fc=TERRA_BG, ec=TERRA_BD, lw=0.95)
    ax.text(0.880, 0.812, "Bridge path-integral loss (Eq. 3)", fontsize=5.85, fontweight="bold", color=TERRA, ha="center")
    ax.text(0.880, 0.762, r"(avoids $61^L{\times}61^L$ matrix exponential)", fontsize=4.75, color=SUBINK, ha="center")

    rbox(ax, 0.782, 0.495, 0.197, 0.240, fc="white", ec=SAGE_BD, lw=0.75)
    ax.text(0.880, 0.692, r"Rung 3 Poisson bridges $\mathcal{H}^{(1..M)}$", fontsize=4.95, fontweight="bold", color=SAGE, ha="center")
    y_lines = [0.635, 0.592, 0.550]
    jumps = [[0.845], [0.895], [0.825, 0.925]]
    for yl, jxs in zip(y_lines, jumps):
        ax.plot([0.802, 0.956], [yl, yl], color=SAGE_BD, lw=0.95, zorder=3)
        ax.scatter([0.802, 0.956], [yl, yl], s=9.5, color=[SAGE, TERRA], zorder=4)
        for jx in jxs:
            ax.scatter([jx], [yl], s=11.5, marker="|", color=INDIGO, lw=1.1, zorder=5)
    ax.text(0.802, 0.512, r"$\mathbf{x}(0)$", fontsize=4.7, fontweight="bold", color=SAGE, ha="center")
    ax.text(0.880, 0.512, "ordered jumps", fontsize=4.6, color=INDIGO, ha="center")
    ax.text(0.956, 0.512, r"$\mathbf{y}(t)$", fontsize=4.7, fontweight="bold", color=TERRA, ha="center")

    rbox(ax, 0.782, 0.105, 0.197, 0.362, fc="white", ec=TERRA, lw=0.95)
    ax.text(0.880, 0.425, r"Importance weight $\log W(\mathcal{H})$:", fontsize=5.05, fontweight="bold", color=TERRA, ha="center")
    ax.text(0.880, 0.362, r"$+\sum_k \log\frac{Q(\mathbf{s}_{k-1}\to\mathbf{s}_k)}{Q_0(\mathbf{s}_{k-1}\to\mathbf{s}_k)}$", fontsize=4.95, fontweight="bold", color=INDIGO, ha="center")
    ax.text(0.880, 0.298, "(rewards permissive mutation order)", fontsize=4.6, color=SUBINK, ha="center")
    ax.text(0.880, 0.234, r"$-\int_0^t [\Lambda(\mathbf{s}(u)) - \Lambda_0(\mathbf{s}(u))]\,du$", fontsize=4.85, fontweight="bold", color=TERRA, ha="center")
    ax.text(0.880, 0.174, "(penalizes distorted holding times", fontsize=4.6, color=SUBINK, ha="center")
    ax.text(0.880, 0.132, "across intermediate states)", fontsize=4.65, fontweight="bold", color=TERRA, ha="center")

    arrow(ax, 0.738, 0.46, 0.768, 0.37, color=INDIGO, lw=1.1)
    arrow(ax, 0.880, 0.495, 0.880, 0.465, color=SAGE, lw=0.95)

    # Dedicated top backprop gradient arrow in open lane y = 0.855..0.930!
    ax.plot([0.880, 0.880, 0.389], [0.850, 0.885, 0.885], color=TERRA, lw=0.95, ls="--", zorder=5)
    arrow(ax, 0.420, 0.885, 0.389, 0.850, color=TERRA, lw=0.95, ls="--", rad=0.18, ms=7.5)
    ax.text(0.640, 0.914, r"$\nabla\log[(1/M)\sum W(\mathcal{H}^{(b)})]$ updates sparse coupling & site-attenuation heads", fontsize=4.8, fontweight="bold", color=TERRA, ha="center")


def main():
    fig = plt.figure(figsize=(7.25, 5.15), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.0], hspace=0.10, left=0.01, right=0.99, top=0.985, bottom=0.015)

    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)

    fig.lines.append(plt.Line2D([0.015, 0.985], [0.496, 0.496], transform=fig.transFigure, color=HAIR, lw=0.75))

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=320)
    plt.close(fig)
    print(f"SAVED {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
