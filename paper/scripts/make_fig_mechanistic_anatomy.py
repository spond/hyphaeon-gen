#!/usr/bin/env python3
"""Generate Option-A Figure 2 (Mechanistic Anatomy & Path-Integral Survival Calibration):
  A: FOXP3 pure centered log-fitness profiles w_i(a) under ESM-2 prior vs. HyphAeon-Gen at 3 ClinVar sites
  B: TPK1 active Rung 4 sparse contact graph vs. 3D C-alpha contacts (<12 A) & Thr56 epistatic hub
  C: 3D contact coupling J_{26,129} (7.5 A) & exact uniformization bridge path-integral vs. clamped pseudolikelihood
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
REPO_ROOT = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
ASSETS = REPO_ROOT / "checkpoints"
sys.path.insert(0, str(SCRIPTS_DIR))

from _paper_contracts import build_provenance_banner, preflight_require_paths  # noqa: E402
from run_tpk1_mg94_ladder import AA_ORDER
from run_mg94_rungs3_4 import load_mg94_model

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


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.024, y_fig, title, fontsize=7.2, fontweight="bold", color=INK, ha="left", va="center")


def load_wt_tpk1_ca(pdb_path: Path) -> np.ndarray:
    ca = []
    for ln in pdb_path.read_text().splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            ca.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    coords = np.array(ca, dtype=np.float64)
    return np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)


def run_gene_models(gene: str, gen3, gen4, device):
    d = PAPER_DIR / "data" / gene
    npz = np.load(d / f"{gene}_bundle.npz")
    L = npz["enc_codons"].shape[0]
    gt = {
        "L_core": L,
        "enc_codons": torch.from_numpy(npz["enc_codons"].astype(np.int64)).unsqueeze(-1).to(device),
        "enc_aas": torch.from_numpy(npz["enc_aas"].astype(np.int64)).unsqueeze(-1).to(device),
        "dist_mat": torch.from_numpy(npz["dist_mat"].astype(np.float32)).to(device),
        "mds_coords": torch.from_numpy(npz["mds_coords"].astype(np.float32)).to(device),
        "f_esm": torch.from_numpy(npz["f_esm"].astype(np.float32)).to(device),
        "edge_src": torch.from_numpy(npz["coevo_edge_src"].astype(np.int64)).to(device),
        "edge_dst": torch.from_numpy(npz["coevo_edge_dst"].astype(np.int64)).to(device),
        "edge_rev": torch.from_numpy(npz["coevo_edge_rev"].astype(np.int64)).to(device),
        "edge_feat": torch.from_numpy(npz["coevo_edge_feat"].astype(np.float32)).to(device),
    }
    with torch.inference_mode():
        _, dh3, _, _ = gen3.encode_sites(gt)
        # Pure centered protein log-fitness w_i(a) (no log pi_0 codon multiplicity bias!)
        w2 = (gen3.beta_0 * (gt["f_esm"] - gen3.log_pi_aa_cf.unsqueeze(0))).cpu().numpy()
        w3 = w2 + dh3.cpu().numpy()
        w2 = w2 - w2.mean(axis=1, keepdims=True)
        w3 = w3 - w3.mean(axis=1, keepdims=True)

        f4, dh4, _, _ = gen4.encode_sites(gt)
        w4_t = gen4.beta_0 * (gt["f_esm"] - gen4.log_pi_aa_cf.unsqueeze(0)) + dh4
        pi4_t = torch.softmax(gen4.log_pi_aa_cf.unsqueeze(0) + w4_t, dim=-1)
        ae4, u4, _ = gen4.epi_head.compute_alpha_u(f4, gt["edge_src"], gt["edge_dst"], gt["edge_feat"], pi_site=pi4_t)

    return {
        "npz": npz,
        "pos1": npz["core_hg38_pos"].astype(int) + 1,
        "enc_aa": npz["enc_aas"],
        "w2": w2,
        "w3": w3,
        "ae4": ae4.cpu().numpy(),
        "u4": u4.cpu().numpy(),
    }


def main():
    ckpt_site_p = ASSETS / "hyphaeon_gen_mg94_site_best.pt"
    ckpt_full_p = ASSETS / "hyphaeon_gen_mg94_best.pt"
    tpk_pdb_p = PAPER_DIR / "data/esmfold_cache/f0559a57916fe347.pdb"
    pi_chk_p = PAPER_DIR / "data/exact_path_integral_check.json"
    preflight_require_paths(
        [
            ("legacy_mg94_site_checkpoint", ckpt_site_p),
            ("legacy_mg94_full_checkpoint", ckpt_full_p),
            ("tpk1_wt_esmfold_pdb", tpk_pdb_p),
            ("exact_path_integral_check_json", pi_chk_p),
        ],
        script_name="make_fig_mechanistic_anatomy.py",
        note=(
            "Pre-rendered paper/figures/fig_mechanistic_anatomy.{pdf,png} is checked into the repository; "
            "regenerating this archival v3_mg94 figure requires legacy MG94 checkpoints and cached ESMFold PDBs."
        ),
    )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    gen3, _, _, _, _, _, _ = load_mg94_model(ckpt_site_p, device)
    gen4, _, _, _, _, _, _ = load_mg94_model(ckpt_full_p, device)

    fox = run_gene_models("foxp3", gen3, gen4, device)
    tpk = run_gene_models("tpk1", gen3, gen4, device)
    dist3d = load_wt_tpk1_ca(tpk_pdb_p)
    pi_chk = json.loads(pi_chk_p.read_text(encoding="utf-8"))

    # Derive banner strictly from the actual inputs loaded above (all v3_mg94 archival checkpoints/checks, R11)!
    banner = build_provenance_banner(
        [
            ("site_ckpt", "v3_mg94"),
            ("full_ckpt", "v3_mg94"),
            ("path_integral_json", "v3_mg94"),
        ]
    )

    fig = plt.figure(figsize=(7.25, 5.05), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.0, 1.12], hspace=0.58,
        left=0.075, right=0.985, top=0.920, bottom=0.095,
    )

    if banner:
        fig.text(0.985, 0.992, banner, fontsize=5.3, style="italic", color=MUTED, ha="right", va="top")

    # =========================================================================
    # PANEL A: 1x3 Pure Centered Log-Fitness Shifts on FOXP3 ClinVar Sites
    # =========================================================================
    draw_panel_header(
        fig, 0.015, 0.962, "A",
        r"Pure protein log-fitness profiles $w_i(a)$: single-sequence ESM-2 prior vs. alignment-conditioned Rung 3",
    )
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.28)
    showcase = [
        (331, "F", "V", "Pathogenic", "FOXP3 F331V (disordered pathogenic)", TERRA),
        (367, "F", "L", "Pathogenic", "FOXP3 F367L (Forkhead pathogenic)", TERRA),
        (299, "R", "Q", "Benign", "FOXP3 R299Q (disordered benign)", PLUM),
    ]

    for idx_s, (p1, wt_ch, mut_ch, clin_lbl, sub_title, mut_col) in enumerate(showcase):
        ax = fig.add_subplot(gs_a[idx_s])
        site_i = int(np.where(fox["pos1"] == p1)[0][0])
        w2_s = fox["w2"][site_i]
        w3_s = fox["w3"][site_i]
        obs_set = set(int(x) for x in fox["enc_aa"][site_i] if x < 20)
        wt_i = AA_ORDER.index(wt_ch)
        mut_i = AA_ORDER.index(mut_ch)

        chosen = {wt_i, mut_i} | obs_set
        for cand in np.argsort(-w2_s):
            if len(chosen) >= 8:
                break
            chosen.add(int(cand))
        for cand in np.argsort(-w3_s):
            if len(chosen) >= 8:
                break
            chosen.add(int(cand))
        aa_rows = sorted(chosen, key=lambda a: w3_s[a])
        y = np.arange(len(aa_rows))

        for r_y, a_i in enumerate(aa_rows):
            v2, v3 = float(w2_s[a_i]), float(w3_s[a_i])
            if a_i == wt_i:
                ax.axhspan(r_y - 0.36, r_y + 0.36, color=SAGE_BG, alpha=0.9, zorder=0)
            elif a_i == mut_i:
                ax.axhspan(r_y - 0.36, r_y + 0.36, color=TERRA_BG if clin_lbl == "Pathogenic" else PLUM_BG, alpha=0.9, zorder=0)
            if abs(v3 - v2) > 0.35:
                ax.annotate(
                    "", xy=(v3, r_y), xytext=(v2, r_y),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.28", color=SUBINK, lw=0.85, shrinkA=2, shrinkB=2),
                    zorder=2,
                )
            ax.scatter([v2], [r_y], color=OCHRE, marker="o", s=24, edgecolor="white", lw=0.5, zorder=4,
                       label="ESM-2 prior" if (idx_s == 0 and r_y == 0) else None)
            ax.scatter([v3], [r_y], color=SAGE, marker="D", s=24, edgecolor="white", lw=0.5, zorder=5,
                       label="Rung 3 (+clade)" if (idx_s == 0 and r_y == 0) else None)

        ax.axvline(0.0, color=HAIR, lw=0.65, ls="--")
        ylbls = []
        for a_i in aa_rows:
            aa_c = AA_ORDER[a_i]
            tag = " WT" if a_i == wt_i else (" Path" if (a_i == mut_i and clin_lbl == "Pathogenic") else (" Ben" if a_i == mut_i else ""))
            star = "*" if a_i in obs_set else ""
            ylbls.append(f"{aa_c}{star}{tag}")
        ax.set_yticks(y)
        ax.set_yticklabels(ylbls, fontsize=5.8)
        for tick, a_i in zip(ax.get_yticklabels(), aa_rows):
            if a_i == wt_i:
                tick.set_color(SAGE); tick.set_fontweight("bold")
            elif a_i == mut_i:
                tick.set_color(mut_col); tick.set_fontweight("bold")

        dw2 = float(w2_s[mut_i] - w2_s[wt_i])
        dw3 = float(w3_s[mut_i] - w3_s[wt_i])
        ax.text(0.98, 0.04, rf"$\Delta w$: {dw2:+.1f} $\rightarrow$ {dw3:+.1f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6, fontweight="bold", color=INK)
        ax.set_xlim(-12.5, 21.0)
        ax.set_ylim(-0.85, len(aa_rows) - 0.3)
        ax.set_xlabel(r"Centered $w_i(a)$ (nats)", fontsize=6.1, color=SUBINK)
        ax.set_title(sub_title, loc="left", fontsize=6.4, fontweight="bold", color=SUBINK, pad=4)
        ax.grid(axis="x", color=HAIR, lw=0.45)
        if idx_s == 0:
            ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.16), frameon=False, fontsize=5.4, handletextpad=0.2)

    # =========================================================================
    # BOTTOM ROW: B (TPK1 3D Contact Graph), C1 (J_{26,129}), C2 (Path Integral vs PL)
    # =========================================================================
    draw_panel_header(
        fig, 0.015, 0.486, "B",
        "TPK1 sparse 3D contacts (<12 \u00c5)",
    )
    draw_panel_header(
        fig, 0.365, 0.486, "C",
        r"Stationary-centered contact $J_{26,129}$ (7.5 Å) and path-integral vs. pseudolikelihood calibration",
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.05, 0.86, 1.12], wspace=0.36)

    # B: TPK1 Contact Map
    ax_b = fig.add_subplot(gs_bot[0])
    L_tpk = len(tpk["pos1"])
    es, ed = tpk["npz"]["coevo_edge_src"], tpk["npz"]["coevo_edge_dst"]
    ii_3d, jj_3d = np.where(
        (dist3d < 12.0)
        & (np.arange(L_tpk)[:, None] < np.arange(L_tpk)[None, :])
        & (np.abs(np.arange(L_tpk)[:, None] - np.arange(L_tpk)[None, :]) > 4)
    )
    ax_b.scatter(jj_3d + 1, ii_3d + 1, s=2.2, color="#CBD5E1", alpha=0.7, marker="s", lw=0, zorder=1, label=r"3D C$\alpha$ < 12 Å")

    act_x, act_y, act_f = [], [], []
    t56_partners = []
    J26_129 = None
    for k in range(len(es) // 2):
        ef = 2 * k
        a, b = int(es[ef]), int(ed[ef])
        J = np.einsum("r,ra,rb->ab", tpk["ae4"][ef], tpk["u4"][a], tpk["u4"][b])
        fn = float(np.linalg.norm(J))
        if fn <= 0:
            continue
        pa, pb = int(tpk["pos1"][a]), int(tpk["pos1"][b])
        act_x.append(max(pa, pb)); act_y.append(min(pa, pb)); act_f.append(fn)
        if pa == 56 or pb == 56:
            oth = pb if pa == 56 else pa
            t56_partners.append((fn, oth, float(dist3d[pa - 1, pb - 1])))
        if {pa, pb} == {26, 129}:
            J26_129 = J.copy() if pa == 26 else J.T.copy()

    ax_b.scatter(act_x, act_y, s=5.0, color=INDIGO, alpha=0.75, lw=0, zorder=3, label=f"Active R4 ({len(act_f)})")
    ax_b.plot([1, L_tpk], [1, L_tpk], color=HAIR, lw=0.7, zorder=2)
    for _, oth, dang in sorted(t56_partners, reverse=True)[:5]:
        lx, ly = min(56, oth), max(56, oth)
        col_pt = SAGE if dang < 12.0 else TERRA
        ax_b.scatter([lx], [ly], color=col_pt, s=22, edgecolor="white", lw=0.5, zorder=5)
        ax_b.plot([56, lx], [56, ly], color=col_pt, lw=0.65, ls=":", zorder=4)
    d26_129 = float(dist3d[25, 128])
    ax_b.scatter([26], [129], color=OCHRE, marker="*", s=65, edgecolor=INK, lw=0.5, zorder=6)
    ax_b.text(33, 134, f"26\u2013129 ({d26_129:.1f} \u00c5)", fontsize=5.4, fontweight="bold", color=OCHRE_DK)
    ax_b.text(8, 236, "Lower: Thr56 hub", fontsize=5.4, fontweight="bold", color=SAGE)
    ax_b.set_xlim(1, L_tpk)
    ax_b.set_ylim(L_tpk, 1)
    ax_b.set_xlabel("TPK1 codon", fontsize=6.2, color=SUBINK)
    ax_b.set_ylabel("TPK1 codon", fontsize=6.2, color=SUBINK)
    ax_b.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), frameon=False, fontsize=5.2, ncol=2, columnspacing=0.8, handletextpad=0.2)

    # C1: J_{26,129} Heatmap
    ax_c1 = fig.add_subplot(gs_bot[1])
    idx26 = int(np.where(tpk["pos1"] == 26)[0][0])
    idx129 = int(np.where(tpk["pos1"] == 129)[0][0])
    obs26 = sorted(set(int(x) for x in tpk["enc_aa"][idx26] if x < 20))
    obs129 = sorted(set(int(x) for x in tpk["enc_aa"][idx129] if x < 20))
    J_sub = J26_129[np.ix_(obs26, obs129)]
    cmap_div = LinearSegmentedColormap.from_list("div_tpk", [TERRA, "#FFFFFF", INDIGO])
    vlim = max(abs(float(J_sub.min())), abs(float(J_sub.max())), 0.8)
    ax_c1.imshow(J_sub, cmap=cmap_div, vmin=-vlim, vmax=vlim, aspect="auto")
    for r_i in range(len(obs26)):
        for c_i in range(len(obs129)):
            val = float(J_sub[r_i, c_i])
            tcol = "white" if abs(val) > 0.52 * vlim else INK
            ax_c1.text(c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=5.6, fontweight="bold", color=tcol)
    wt26_aa = AA_ORDER[int(tpk["enc_aa"][idx26, 0])]
    wt129_aa = AA_ORDER[int(tpk["enc_aa"][idx129, 0])]
    ax_c1.set_xticks(np.arange(len(obs129)))
    ax_c1.set_xticklabels([f"{AA_ORDER[a]}" + ("*" if AA_ORDER[a] == wt129_aa else "") for a in obs129], fontsize=5.8)
    ax_c1.set_yticks(np.arange(len(obs26)))
    ax_c1.set_yticklabels([f"{AA_ORDER[a]}26" + ("*" if AA_ORDER[a] == wt26_aa else "") for a in obs26], fontsize=5.8)
    ax_c1.set_xlabel("Site 129 residue (* = WT)", fontsize=6.1, color=SUBINK)
    ax_c1.set_title(r"$J_{26,129}(a,b)$ (nats)", loc="left", fontsize=6.4, fontweight="bold", color=SUBINK, pad=4)

    # C2: Exact Uniformization Bridge Path Integral vs. Clamped Pseudolikelihood (FOXP3 + 3721x3721 check)
    ax_c2 = fig.add_subplot(gs_bot[2])
    g_dict = pi_chk["foxp3"]["all_cherries"]["gammas"]
    gammas = np.array([float(g) for g in sorted(g_dict.keys())])
    pi_gain = np.array([g_dict[f"{g:.2f}"]["delta_pi_vs_j0"] for g in gammas])
    pl_gain = np.array([g_dict[f"{g:.2f}"]["delta_pl_vs_j0"] for g in gammas])

    ax_c2.axhline(0.0, color=HAIR, lw=0.65)
    ax_c2.plot(gammas, pl_gain, "--s", color=TERRA, lw=1.25, ms=3.8, markerfacecolor="white", markeredgewidth=0.9,
               label="Clamped pseudolikelihood (no survival)")
    ax_c2.plot(gammas, pi_gain, "-o", color=INDIGO, lw=1.45, ms=4.2, markeredgecolor="white", markeredgewidth=0.5,
               label="Exact uniformization path integral")
    ax_c2.fill_between(gammas, pi_gain, pl_gain, where=(pl_gain > pi_gain), color=TERRA_BG, alpha=0.85, zorder=0)

    ax_c2.annotate("Peak +233 nats\n(\u03b3 = 0.50)", xy=(0.50, 226.0), xytext=(0.48, 118.0),
                   fontsize=5.4, fontweight="bold", color=INDIGO, ha="center",
                   arrowprops=dict(arrowstyle="->", color=INDIGO, lw=0.75))
    ax_c2.text(0.98, 218.0, "Survival\npenalty\n\u2212175 nats", fontsize=5.3, fontweight="bold", color=TERRA, ha="right", va="center")

    chk2 = pi_chk["two_site_3721_verification"]
    ax_c2.text(
        0.98, 0.03,
        f"3,721\u00d73,721 check: err {chk2['abs_error']:.4f} (ESS {int(chk2['ess'])}/4,000)",
        transform=ax_c2.transAxes, fontsize=5.0, color=SUBINK, ha="right",
    )
    ax_c2.set_xlim(-0.04, 1.06)
    ax_c2.set_ylim(-38, 355)
    ax_c2.set_xlabel(r"Coupling temperature multiplier $\gamma$ on $J_{ij}$", fontsize=6.1, color=SUBINK)
    ax_c2.set_ylabel(r"Branch $\Delta$logL vs. $J=0$ (nats)", fontsize=6.1, color=SUBINK)
    ax_c2.set_title("Waiting-time survival calibration", loc="left", fontsize=6.4, fontweight="bold", color=SUBINK, pad=4)
    ax_c2.grid(axis="y", color=HAIR, lw=0.45)
    ax_c2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), frameon=False, fontsize=5.2, handletextpad=0.3)

    fig.savefig(FIG_DIR / "fig_mechanistic_anatomy.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig_mechanistic_anatomy.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print(f"SAVED {FIG_DIR / 'fig_mechanistic_anatomy.pdf'} and .png")


if __name__ == "__main__":
    main()
