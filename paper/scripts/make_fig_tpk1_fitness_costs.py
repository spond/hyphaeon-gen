#!/usr/bin/env python3
"""Generate Figure 2 (figures/fig_tpk1_fitness_costs.{pdf,png}):
Concrete tutorial illustration of amino-acid fitness profiles w_i(a), mutation fitness costs Delta E,
and Halpern-Bruno population fixation rates phi(Delta E) at three authentic contrasting sites of TPK1.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

# Nature Desaturated 5-Hue Semantic Palette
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
    "font.size": 6.3,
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

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
FIG_DIR = BASE / "figures"

AA_CANON = "ACDEFGHIKLMNPQRSTVWY"
# Biophysical grouping order for intuitive reading across all 3 tracks
AA_BIO = "IVLMFYWAGPCSTNQHKRDE"
BIO_IDX = [AA_CANON.index(a) for a in AA_BIO]

BIO_COLOR = {}
for a in "IVLMFYWA":
    BIO_COLOR[a] = OCHRE      # Hydrophobic
for a in "GPC":
    BIO_COLOR[a] = PLUM       # Special steric / turn / disulfide
for a in "STNQH":
    BIO_COLOR[a] = SAGE       # Polar uncharged
for a in "KRDE":
    BIO_COLOR[a] = INDIGO     # Charged


def phi_hb(dw: np.ndarray) -> np.ndarray:
    out = np.empty_like(dw, dtype=np.float64)
    small = np.abs(dw) < 1e-5
    ds = dw[small]
    out[small] = 1.0 + 0.5 * ds + (ds ** 2) / 12.0
    dl = dw[~small]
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


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.023, y_fig, title, fontsize=7.1, fontweight="bold", color=INK, ha="left", va="center")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    r02 = json.loads((DATA / "tpk1/tpk1_v4_rungs0_2.json").read_text(encoding="utf-8"))
    k4 = np.load(DATA / "tpk1/tpk1_v4_k4_esm2.npz")
    npz = np.load(DATA / "tpk1/tpk1_bundle.npz")

    beta_0 = float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["beta_0"])
    w_all = beta_0 * k4["w_esm"].astype(np.float64)  # [243, 20]
    enc_aa = npz["enc_aas"]
    pos1 = npz["core_hg38_pos"].astype(int) + 1

    # Empirical extant pairwise Delta E across all 64 mammals on TPK1
    extant_dw = []
    for i in range(w_all.shape[0]):
        uniq = sorted(set(int(a) for a in enc_aa[i] if a < 20))
        for a in uniq:
            for b in uniq:
                if a != b:
                    extant_dw.append(float(w_all[i, b] - w_all[i, a]))
    extant_dw = np.array(extant_dw, dtype=np.float64)
    p90_tpk = float(np.percentile(np.abs(extant_dw), 90))

    def get_site(p1: int):
        idx = int(np.where(pos1 == p1)[0][0])
        obs = enc_aa[idx][enc_aa[idx] < 20]
        cnt = np.bincount(obs, minlength=20)
        p = cnt / cnt.sum()
        nz = p[p > 0]
        neff = float(np.exp(-np.sum(nz * np.log(nz))))
        return idx, w_all[idx], cnt, neff

    i47, w47, c47, neff47 = get_site(47)     # Locked buried turn Gly47
    i155, w155, c155, neff155 = get_site(155)  # Selective hydrophobic pocket Ile155
    i37, w37, c37, neff37 = get_site(37)     # Permissive polar surface loop Asn37

    fig = plt.figure(figsize=(7.25, 3.35), dpi=300, facecolor="white")
    gs_outer = gridspec.GridSpec(
        1, 2, width_ratios=[1.16, 1.0], wspace=0.25, left=0.068, right=0.985, top=0.865, bottom=0.145
    )

    # =========================================================================
    # PANEL A: 3 Stacked Amino-Acid Fitness Profiles on TPK1
    # =========================================================================
    draw_panel_header(
        fig, 0.014, 0.945, "A", r"Amino-acid log-fitness profiles $w_i(a)$ across three TPK1 structural regimes"
    )
    gs_left = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_outer[0], hspace=0.38)

    sites_spec = [
        (
            w47,
            c47,
            f"Codon 47 (Gly47): locked buried turn  |  64/64 mammals = G  ($N_{{\\mathrm{{eff}}}} = {neff47:.2f}$)",
            (-5.4, 10.6),
        ),
        (
            w155,
            c155,
            f"Codon 155 (Ile155): hydrophobic core pocket  |  56 I, 5 M, 3 V  ($N_{{\\mathrm{{eff}}}} = {neff155:.2f}$)",
            (-3.4, 7.2),
        ),
        (
            w37,
            c37,
            f"Codon 37 (Asn37): solvent-exposed surface loop  |  8 AAs observed  ($N_{{\\mathrm{{eff}}}} = {neff37:.2f}$)",
            (-3.2, 5.6),
        ),
    ]

    x_ar = np.arange(20)
    for row_i, (w_vec, cnt_vec, sub_title, ylim) in enumerate(sites_spec):
        ax = fig.add_subplot(gs_left[row_i])
        vals = w_vec[BIO_IDX]
        cnts = cnt_vec[BIO_IDX]
        cols = [BIO_COLOR[a] for a in AA_BIO]
        alphas = [0.95 if cnts[k] > 0 else 0.28 for k in range(20)]

        ax.axhline(0.0, color=HAIR, lw=0.65, zorder=1)
        for k in range(20):
            ax.bar(
                x_ar[k],
                vals[k],
                width=0.72,
                color=cols[k],
                alpha=alphas[k],
                edgecolor=INK if cnts[k] > 0 else "none",
                linewidth=0.65 if cnts[k] > 0 else 0.0,
                zorder=3,
            )
            if cnts[k] > 0:
                y_dot = vals[k] + (0.65 if vals[k] >= 0 else -0.85)
                ax.scatter([x_ar[k]], [y_dot], s=9, color=INK, zorder=4)

        ax.set_title(sub_title, loc="left", fontsize=5.8, fontweight="bold", color=INK, pad=2.5)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.7, 19.7)
        ax.set_ylabel(r"$w_i(a)$", fontsize=5.8, labelpad=2)
        ax.set_xticks(x_ar)
        if row_i == 2:
            ax.set_xticklabels(list(AA_BIO), fontsize=5.7, fontweight="bold")
            # Subtle class bracket labels under x-axis
            for x0, x1, lbl, col in [
                (0, 7, "Hydrophobic", OCHRE_DK),
                (8, 10, "G/P/C", PLUM),
                (11, 15, "Polar", SAGE),
                (16, 19, "Charged", INDIGO),
            ]:
                xm = 0.5 * (x0 + x1)
                ax.text(
                    xm,
                    ylim[0] - 0.42 * (ylim[1] - ylim[0]),
                    lbl,
                    ha="center",
                    va="top",
                    fontsize=5.2,
                    color=col,
                    fontweight="bold",
                    clip_on=False,
                )
        else:
            ax.set_xticklabels([])

        if row_i == 0:
            ax.scatter([], [], s=9, color=INK, label="Observed in 64 mammals (outlined bar + dot)")
            ax.legend(loc="upper right", frameon=False, fontsize=5.1, handletextpad=0.3)

    # =========================================================================
    # PANEL B: Halpern-Bruno Fixation Function Anchored on Real TPK1 Mutations
    # =========================================================================
    draw_panel_header(
        fig, 0.560, 0.945, "B", r"Halpern–Bruno fixation rate $\phi(\Delta E)$ on TPK1 mutations"
    )
    ax_b = fig.add_subplot(gs_outer[1])

    dw_grid = np.linspace(-13.5, 18.0, 700)
    y_hb = phi_hb(dw_grid)
    y_cap = phi_bounded_p4(dw_grid, B=15.0)

    ax_b.axvspan(-p90_tpk, p90_tpk, color=SAGE_BG, alpha=0.90, zorder=0)
    ax_b.text(
        0.0,
        13.1,
        f"90% of extant mammal\ndifferences (|\u0394E| \u2264 {p90_tpk:.1f})\nnear-neutral regime",
        ha="center",
        va="center",
        fontsize=5.2,
        fontweight="bold",
        color=SAGE,
    )

    ax_b.axhline(15.0, color=MUTED, lw=0.6, ls=":")
    ax_b.text(17.6, 15.35, "ceiling B = 15\u00d7 neutral", fontsize=5.0, color=SUBINK, ha="right")
    ax_b.axhline(1.0, color=HAIR, lw=0.6, ls="--")
    ax_b.axvline(0.0, color=HAIR, lw=0.6)

    ax_b.plot(dw_grid, y_hb, "--", color=OCHRE_DK, lw=1.05, alpha=0.8, label=r"Classical Kimura $\phi_0(\Delta E)$")
    ax_b.plot(dw_grid, y_cap, "-", color=INDIGO, lw=1.65, label=r"Bounded reversible $\phi(\Delta E)$ (Eq. S4)")

    # Empirical extant Delta E density along bottom strip
    bins = np.linspace(-10.0, 10.0, 42)
    h_tpk, edges = np.histogram(extant_dw, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h_scaled = -2.1 + 1.8 * (h_tpk / max(h_tpk.max(), 1e-9))
    ax_b.fill_between(centers, -2.1, h_scaled, color=SAGE, alpha=0.35, zorder=2)
    ax_b.axhline(0.0, color=HAIR, lw=0.55)
    ax_b.text(-13.0, -1.2, "64-mammal\nextant \u0394E", fontsize=4.8, color=SAGE, fontweight="bold", va="center")

    # Exact Delta E and phi(Delta E) values computed dynamically from the 3 sites in Panel A
    de_g47p = float(w47[AA_CANON.index("P")] - w47[AA_CANON.index("G")])
    de_p47g = -de_g47p
    de_i155r = float(w155[AA_CANON.index("R")] - w155[AA_CANON.index("I")])
    de_i155v = float(w155[AA_CANON.index("V")] - w155[AA_CANON.index("I")])
    de_n37s = float(w37[AA_CANON.index("S")] - w37[AA_CANON.index("N")])

    phi_g47p = float(phi_bounded_p4(np.array([de_g47p]))[0])
    phi_i155r = float(phi_bounded_p4(np.array([de_i155r]))[0])
    phi_i155v = float(phi_bounded_p4(np.array([de_i155v]))[0])
    phi_n37s = float(phi_bounded_p4(np.array([de_n37s]))[0])
    phi_p47g = float(phi_bounded_p4(np.array([de_p47g]))[0])
    exp10 = int(np.floor(np.log10(phi_g47p)))
    mant = phi_g47p / (10.0 ** exp10)

    ax_b.scatter([de_n37s], [phi_n37s], s=22, color=SAGE, edgecolor="white", linewidth=0.6, zorder=6)
    pts = [
        (de_g47p, f"G47P ({de_g47p:.1f})\n$\\phi = {mant:.1f}\\times 10^{{{exp10}}}$", (-10.4, 4.3), TERRA),
        (de_i155r, f"I155R ({de_i155r:.1f})\n$\\phi = {phi_i155r:.3f}$", (-7.3, 8.1), OCHRE_DK),
        (de_i155v, f"I155V ({de_i155v:+.2f}, $\\phi = {phi_i155v:.2f}$)\nN37S ({de_n37s:+.2f}, $\\phi = {phi_n37s:.2f}$)", (8.8, 1.8), SAGE),
        (de_p47g, f"P47G reversion ({de_p47g:+.1f})\n$\\phi = {phi_p47g:.1f}\\times$ neutral", (13.2, 5.7), PLUM),
    ]
    for x_pt, lbl, xy_txt, col in pts:
        y_pt = float(phi_bounded_p4(np.array([x_pt]), B=15.0)[0])
        ax_b.scatter([x_pt], [y_pt], s=22, color=col, edgecolor="white", linewidth=0.6, zorder=6)
        ax_b.annotate(
            lbl,
            xy=(x_pt, y_pt),
            xytext=xy_txt,
            fontsize=5.1,
            fontweight="bold",
            color=col,
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.65, shrinkA=1, shrinkB=2.5),
            zorder=7,
        )

    ax_b.set_xlim(-13.5, 18.0)
    ax_b.set_ylim(-2.3, 17.2)
    ax_b.set_xlabel(r"Mutation fitness shift $\Delta E = E(\mathbf{s}') - E(\mathbf{s})$ (nats)", fontsize=6.1)
    ax_b.set_ylabel(r"Relative fixation rate $\phi(\Delta E)$ (neutral = 1)", fontsize=6.1)
    ax_b.legend(loc="upper left", frameon=False, fontsize=5.2, handlelength=1.8)

    out_pdf = FIG_DIR / "fig_tpk1_fitness_costs.pdf"
    out_png = FIG_DIR / "fig_tpk1_fitness_costs.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
