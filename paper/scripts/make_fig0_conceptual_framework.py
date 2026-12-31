#!/usr/bin/env python3
"""Generate Option-A Conceptual Overview Figure 1 (fig0_conceptual_framework.pdf/.png):
3-column Science-width (7.25 in) visual schematic built strictly from authentic TPK1 & FOXP3 data
(zero prose flowchart boxes, zero synthetic placeholders):
- Panel A: Inputs & Physical Split (real TPK1 phylogeny highlighting K=4 dispersed non-human medoids
  + bounded reversible fixation curve phi(Delta E) separating neutral DNA clock M from protein fitness E(s)).
- Panel B: The Five-Rung Fitness Hierarchy E(s) (aligned small-multiple progression at FOXP3 Phe331
  from flat Rungs 0-1 -> Rung 2a K=4 ESM-2 prior -> Rung 3 Leave-Clade-Out alignment update ->
  Rung 4 sparse TPK1 Thr56 3D contact arcs + cooperative stability cliff).
- Panel C: Four Unified Evaluation Yardsticks from One Generator (authentic TPK1 sister-pair variable-AA
  trajectory, authentic Kabsch-aligned ESMFold C-alpha backbone traces of 0.63 A de novo folded vs. 20.7 A
  unfolded coil, TPK1 3D contact coupling enrichment, and FOXP3 ClinVar pure-Delta E separation).
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent if (ROOT.parent / "src" / "hyphaeon_gen").is_dir() else (ROOT.parent / "hyphaeon-gen")
DATA = ROOT / "data"
FIGS = ROOT / "figures"
SCRIPTS = ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(REPO_ROOT / "src"))

from _paper_contracts import preflight_require_paths, resolve_r3_checkpoint_payload  # noqa: E402
from hyphaeon_gen.aeon_backbone import PhyloAxialTransformer  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    HyphAeonGenV4Rung3,
    compute_empirical_cf3x4,
    install_numpy_pickle_shim,
    phi_cap_np,
)
from run_foldability_benchmark import parse_pdb_ca, seq_sha16  # noqa: E402
from run_tpk1_mg94_ladder import AA_ORDER, parse_newick  # noqa: E402

install_numpy_pickle_shim()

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
TERRA = "#B5493A"
TERRA_BG = "#F9EEEC"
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
    "xtick.major.size": 2.1,
    "ytick.major.size": 2.1,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
})


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Align mobile coordinates P [L, 3] onto target Q [L, 3] via Kabsch SVD."""
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    C = Pc.T @ Qc
    V, _, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    R = V @ D @ Wt
    return Pc @ R


def layout_newick_tree(root):
    """Return list of segments ((x0, y0), (x1, y1)), tip dict name -> (x, y), max_y."""
    sub_sz = {}

    def count_leaves(nd):
        if not nd.children:
            sub_sz[nd.nid] = 1
            return 1
        s = sum(count_leaves(c) for c in nd.children)
        sub_sz[nd.nid] = s
        return s

    count_leaves(root)
    x_pos, y_pos, tips = {}, {}, {}
    segs = []
    leaf_i = [0]

    def dfs(nd, cx):
        x_pos[nd.nid] = cx
        if not nd.children:
            y = float(leaf_i[0])
            leaf_i[0] += 1
            y_pos[nd.nid] = y
            tips[nd.name] = (cx, y)
            return y
        chs = sorted(nd.children, key=lambda c: sub_sz[c.nid])
        ys = [dfs(c, cx + float(c.length)) for c in chs]
        y_here = 0.5 * (ys[0] + ys[-1])
        y_pos[nd.nid] = y_here
        segs.append(((cx, ys[0]), (cx, ys[-1])))
        for c, yc in zip(chs, ys):
            segs.append(((cx, yc), (x_pos[c.nid], yc)))
        return y_here

    dfs(root, 0.0)
    return segs, tips, float(leaf_i[0] - 1)


def load_foxp3_phe331_profiles():
    """Compute authentic FOXP3 Phe331 centered log-fitness profiles across Rungs 0/1, 2a, and locked v4 Rung 3."""
    b = np.load(DATA / "foxp3" / "foxp3_bundle.npz")
    k4 = np.load(DATA / "foxp3" / "foxp3_v4_k4_esm2.npz")
    r02 = json.loads((DATA / "foxp3" / "foxp3_v4_rungs0_2.json").read_text())
    beta_2a = float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["beta_0"])

    cod = b["enc_codons"].astype(np.int64)
    aas = b["enc_aas"].astype(np.int64)
    dst = b["dist_mat"].astype(np.float64)
    _, _, piaa = compute_empirical_cf3x4(cod)
    log_piaa = np.log(np.maximum(piaa, 1e-12))

    ckpt_p = REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"
    raw_ck3 = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    ck3 = resolve_r3_checkpoint_payload(raw_ck3)
    cfg3, cal3 = ck3["cfg"], ck3["calib"]
    aeon3 = PhyloAxialTransformer(
        num_tokens=cfg3["num_tokens"], embed_dim=cfg3["embed_dim"], num_heads=cfg3["num_heads"],
        num_layers=cfg3["num_layers"], window_size=cfg3["window_size"], max_species=cfg3["max_species"],
        dropout=0.0, max_k=cfg3["max_k"], num_thresholds=cfg3["num_thresholds"],
    )
    r3 = HyphAeonGenV4Rung3(
        aeon3, beta_0=cal3["beta_0"], c_tree=cal3["c_tree"],
        kappa_0=cal3["kappa_0"], delta_2h=cal3["delta_2h"], delta_3h=cal3["delta_3h"], m_max=ck3["m_max"],
    )
    r3.load_state_dict(ck3["state_dict"], strict=True)
    r3.eval()
    with torch.inference_mode():
        out3 = r3.encode_clade(
            cod, aas, dst,
            torch.from_numpy(k4["bar_f_esm"].astype(np.float32)),
            torch.from_numpy(k4["sigma_esm"].astype(np.float32)),
            torch.from_numpy(log_piaa.astype(np.float32)),
        )
    idx_331 = 330  # 1-based Phe331 (pathogenic F331V in disordered region right before Forkhead!)
    w_r2 = beta_2a * k4["w_esm"][idx_331].astype(np.float64)
    w_r2 -= w_r2.mean()
    w_r3 = out3["w_site"][idx_331].cpu().numpy().astype(np.float64)
    w_r3 -= w_r3.mean()
    return w_r2, w_r3


def main():
    wt_seq_tpk1 = "".join(
        AA_ORDER[int(c)] for c in np.load(DATA / "tpk1" / "tpk1_bundle.npz")["enc_aas"][:, 0] if int(c) < 20
    )
    dn_targets_preview = json.loads((DATA / "v4_denovo_fold_targets.json").read_text(encoding="utf-8"))["denovo_records"]["tpk1"]
    sha_flat_pre = dn_targets_preview["Rung0_and_1_Flat_CF3x4"][0]["sha16"]
    sha_k4_pre = dn_targets_preview["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"][0]["sha16"]
    null_n_p = DATA / "eval_null_and_n_scaling.json"
    if "HYPHAEON_PAPER_EXTERNAL_ROOT" in os.environ:
        ext_root = Path(os.environ["HYPHAEON_PAPER_EXTERNAL_ROOT"])
        esm_cache_dir = ext_root / "hyphaeon_gen_paper" / "data" / "esmfold_cache"
    else:
        ext_root = REPO_ROOT.parent
        esm_cache_dir = (
            DATA / "esmfold_cache"
            if (DATA / "esmfold_cache").is_dir()
            else (ext_root / "hyphaeon_gen_paper" / "data" / "esmfold_cache")
        )
    preflight_require_paths(
        [
            ("v4_sparsej_checkpoint", REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"),
            ("tpk1_wt_esmfold_pdb", esm_cache_dir / f"{seq_sha16(wt_seq_tpk1)}.pdb"),
            ("tpk1_denovo_flat_pdb", esm_cache_dir / f"{sha_flat_pre}.pdb"),
            ("tpk1_denovo_k4_pdb", esm_cache_dir / f"{sha_k4_pre}.pdb"),
            ("eval_null_and_n_scaling_json", null_n_p),
        ],
        script_name="make_fig0_conceptual_framework.py",
        note=(
            "Pre-rendered paper/figures/fig0_conceptual_framework.{pdf,png} is checked into the repository; "
            "regenerating Panel C2 requires cached ESMFold PDB structures in paper/data/esmfold_cache/."
        ),
    )
    fig = plt.figure(figsize=(7.25, 3.42))
    outer = gridspec.GridSpec(1, 3, width_ratios=[0.94, 1.15, 1.18], wspace=0.28, left=0.045, right=0.99, top=0.87, bottom=0.10)

    # Panel headers
    fig.text(0.014, 0.948, "A", fontsize=8.5, fontweight="bold", color=INK)
    fig.text(0.034, 0.948, "DNA proposes; fitness disposes", fontsize=6.6, fontweight="bold", color=INK)

    fig.text(0.316, 0.948, "B", fontsize=8.5, fontweight="bold", color=INK)
    fig.text(0.336, 0.948, "Five-rung fitness hierarchy  $E(\\mathbf{s})$", fontsize=6.6, fontweight="bold", color=INK)

    fig.text(0.658, 0.948, "C", fontsize=8.5, fontweight="bold", color=INK)
    fig.text(0.678, 0.948, "Four yardsticks from one generator", fontsize=6.6, fontweight="bold", color=INK)

    # =========================================================================
    # PANEL A: Authentic TPK1 Tree + K=4 Dispersed Medoids (top) & Bounded Fixation Law (bottom)
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.16, 1.0], hspace=0.38)
    ax_tree = fig.add_subplot(gs_a[0])
    ax_phi = fig.add_subplot(gs_a[1])

    tpk1_meta = json.loads((DATA / "tpk1" / "tpk1_meta.json").read_text())
    tpk1_r02 = json.loads((DATA / "tpk1" / "tpk1_v4_rungs0_2.json").read_text())
    medoid_names = set(tpk1_r02["k4_medoids"]["taxa"])
    root_tpk1, _ = parse_newick(tpk1_meta["enc_newick"])
    segs, tips, max_y = layout_newick_tree(root_tpk1)
    max_x = max(x for x, _ in tips.values())

    for (x0, y0), (x1, y1) in segs:
        ax_tree.plot([x0 / max_x, x1 / max_x], [y0, y1], color="#BCC6D2", lw=0.55, zorder=1)
    for tname, (tx, ty) in tips.items():
        if tname in medoid_names:
            ax_tree.scatter([tx / max_x], [ty], color=OCHRE, edgecolor=INK, linewidth=0.45, s=20, zorder=4)
        elif tname == "hg38":
            ax_tree.scatter([tx / max_x], [ty], color=MUTED, s=8, zorder=3)

    ax_tree.text(0.0, max_y + 15.5, "Alignment + tree (any $N$)", fontsize=5.9, fontweight="bold", color=INK)
    ax_tree.text(0.0, max_y + 6.5, "$K{=}4$ spread-out species  (0 human privilege)", fontsize=5.5, fontweight="bold", color=OCHRE)
    ax_tree.set_xlim(-0.02, 1.06)
    ax_tree.set_ylim(-2, max_y + 22)
    ax_tree.axis("off")

    # Mini bounded fixation law
    de = np.linspace(-7.0, 20.0, 300)
    phi_v = phi_cap_np(de, m_max=15.0)
    phi_unb = np.where(np.abs(de) < 1e-5, 1.0, de / (-np.expm1(-de)))
    ax_phi.axvspan(-3.5, 3.5, color=SAGE_BG, alpha=0.95, zorder=0)
    ax_phi.plot(de, np.minimum(phi_unb, 21.0), color=OCHRE, ls="--", lw=0.85, label="Unbounded $\\phi_0$")
    ax_phi.plot(de, phi_v, color=INDIGO, lw=1.35, label="Bounded $\\phi(\\Delta E)$")
    ax_phi.axhline(15.0, color=MUTED, ls=":", lw=0.6)
    ax_phi.scatter([0.0], [1.0], color=SAGE, s=13, zorder=4)
    ax_phi.text(1.3, 0.7, "neutral $\\phi(0){=}1$", fontsize=5.3, color=SAGE, fontweight="bold")
    ax_phi.text(19.7, 13.1, "$B{=}15$", fontsize=5.2, color=SUBINK, ha="right")
    ax_phi.set_xlim(-7, 20)
    ax_phi.set_ylim(0, 19.5)
    ax_phi.set_xlabel("Fitness shift  $\\Delta E$  (nats)", fontsize=5.8, labelpad=1.5)
    ax_phi.set_ylabel("Fixation  $\\phi(\\Delta E)$", fontsize=5.8, labelpad=1.5)
    ax_phi.set_title("Rate  $Q = \\alpha_i M_{\\mathrm{DNA}} \\cdot \\omega_i \\phi(\\Delta E)$", fontsize=5.9, fontweight="bold", loc="left", pad=2.5, color=INK)

    # =========================================================================
    # PANEL B: Nested 5-Rung Fitness Hierarchy E(s) (FOXP3 Phe331 + TPK1 Contact Arcs)
    # =========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[1], height_ratios=[0.74, 0.88, 1.02, 1.18], hspace=0.68)
    w_r2, w_r3 = load_foxp3_phe331_profiles()
    show_aas = ["F", "Y", "L", "I", "V", "A", "S", "D"]
    aa_idx = [AA_ORDER.index(a) for a in show_aas]
    x_aa = np.arange(len(show_aas))

    # Track 1: Rungs 0-1 (Flat E=0)
    ax_b0 = fig.add_subplot(gs_b[0])
    ax_b0.axhline(0.0, color=MUTED, lw=1.1)
    ax_b0.scatter(x_aa, np.zeros_like(x_aa, dtype=float), color=MUTED, s=11, zorder=3)
    ax_b0.set_xlim(-0.5, len(show_aas) - 0.5)
    ax_b0.set_ylim(-3.5, 6.5)
    ax_b0.set_xticks([])
    ax_b0.set_yticks([0])
    ax_b0.set_title("Rungs 0–1 (MG94 / FEL):  $E(\\mathbf{s}) \\equiv 0$  (rates only)", fontsize=5.7, fontweight="bold", loc="left", pad=2.0, color=SUBINK)

    # Track 2: Rung 2 (+K4 ESM-2)
    ax_b2 = fig.add_subplot(gs_b[1])
    vals_r2 = w_r2[aa_idx]
    ax_b2.axhline(0.0, color=HAIR, lw=0.6)
    ax_b2.vlines(x_aa, 0.0, vals_r2, color=OCHRE, lw=1.25)
    ax_b2.scatter(x_aa, vals_r2, color=OCHRE, s=13, zorder=3)
    ax_b2.set_xlim(-0.5, len(show_aas) - 0.5)
    ax_b2.set_ylim(-3.0, 5.8)
    ax_b2.set_xticks([])
    ax_b2.set_yticks([0, 4])
    ax_b2.set_title("Rung 2 (+K4 ESM-2):  $\\beta_0 w_{0,i}(a)$  (3D fold prior)", fontsize=5.7, fontweight="bold", loc="left", pad=2.0, color=OCHRE)

    # Track 3: Rung 3 (HyphAeon-Site, Leave-Clade-Out)
    ax_b3 = fig.add_subplot(gs_b[2])
    vals_r3 = w_r3[aa_idx]
    ax_b3.axhline(0.0, color=HAIR, lw=0.6)
    cols_r3 = [SAGE if a == "F" else (TERRA if a == "V" else SAGE) for a in show_aas]
    ax_b3.vlines(x_aa, 0.0, vals_r3, color=cols_r3, lw=1.35)
    ax_b3.scatter(x_aa, vals_r3, color=cols_r3, s=14, zorder=3)
    ax_b3.text(0.28, vals_r3[0] + 0.6, "WT Phe331", fontsize=5.1, fontweight="bold", color=SAGE, ha="left")
    ax_b3.text(4.0, vals_r3[4] - 3.6, "F331V", fontsize=5.1, fontweight="bold", color=TERRA, ha="center")
    ax_b3.set_xlim(-0.5, len(show_aas) - 0.5)
    ax_b3.set_ylim(-6.2, 9.8)
    ax_b3.set_xticks(x_aa)
    ax_b3.set_xticklabels(show_aas, fontsize=5.5, fontweight="bold")
    ax_b3.set_yticks([0, 8])
    ax_b3.set_title("Rung 3 (HyphAeon-Site):  $\\gamma_i w_{0,i} + \\eta_i \\Delta h_i$  (clade update)", fontsize=5.7, fontweight="bold", loc="left", pad=2.0, color=SAGE)

    # Track 4: Rung 4 (Sparse 3D Contacts J_ij + Folding Cliff across TPK1 1..243)
    ax_b4 = fig.add_subplot(gs_b[3])
    ax_b4.plot([1, 243], [0, 0], color=SUBINK, lw=1.15, zorder=2)
    # Authentic TPK1 3D C-alpha contacts (<9.6 A from WT ESMFold structure)
    wt_seq_tpk1 = "".join(
        AA_ORDER[int(c)] for c in np.load(DATA / "tpk1" / "tpk1_bundle.npz")["enc_aas"][:, 0] if int(c) < 20
    )
    wt_pdb = esm_cache_dir / f"{seq_sha16(wt_seq_tpk1)}.pdb"
    ca_wt = parse_pdb_ca(wt_pdb.read_text())[0]
    hub_pairs = [(26, 129), (33, 56), (47, 75), (124, 155), (160, 240), (183, 239)]
    for a_p, b_p in hub_pairs:
        mid = 0.5 * (a_p + b_p)
        h_arc = 0.34 + 0.58 * ((b_p - a_p) / 140.0)
        verts = [(a_p, 0.0), (mid, h_arc), (b_p, 0.0)]
        codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
        col_arc = TERRA if (a_p, b_p) == (26, 129) else INDIGO
        lw_arc = 1.30 if (a_p, b_p) == (26, 129) else 0.85
        patch = PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=col_arc, lw=lw_arc, alpha=0.88)
        ax_b4.add_patch(patch)
    ax_b4.scatter([26, 56, 129], [0, 0, 0], color=[TERRA, INDIGO, TERRA], s=14, zorder=4)
    ax_b4.text(56, -0.34, "Thr56 hub", fontsize=5.1, ha="center", color=INDIGO, fontweight="bold")
    d26_129 = float(np.linalg.norm(ca_wt[25] - ca_wt[128]))
    ax_b4.text(78, 0.84, f"Gln26–Ala129 ({d26_129:.1f} Å)", fontsize=5.1, ha="center", color=TERRA, fontweight="bold")
    ax_b4.set_xlim(0, 248)
    ax_b4.set_ylim(-0.46, 1.06)
    ax_b4.axis("off")
    ax_b4.set_title("Rung 4 (HyphAeon-Pair):  $+\\,J_{ij}$ sparse 3D contacts (path bridges)", fontsize=5.5, fontweight="bold", loc="left", pad=2.0, color=INDIGO)

    # =========================================================================
    # PANEL C: Four Unified Evaluation Yardsticks (2x2 authentic empirical miniatures)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[2], wspace=0.38, hspace=0.54)

    # C1: Sister-species variable-AA logL (TPK1 Rungs 0..2b)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    r_lbls = ["R0", "R1", "R2a", "R2b"]
    v_tpk1 = [
        tpk1_r02["rungs"]["Rung0_MG94_MultiHit"]["cherry_decomp"]["var_aa_cond_ll"],
        tpk1_r02["rungs"]["Rung1_MG94_MultiHit_FEL"]["cherry_decomp"]["var_aa_cond_ll"],
        tpk1_r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["cherry_decomp"]["var_aa_cond_ll"],
        tpk1_r02["rungs"]["Rung2b_Dispersed_ESM2_ExcessFEL"]["cherry_decomp"]["var_aa_cond_ll"],
    ]
    ax_c1.plot(range(4), v_tpk1, color=INDIGO, marker="o", markersize=3.2, lw=1.2)
    ax_c1.set_xticks(range(4))
    ax_c1.set_xticklabels(r_lbls, fontsize=5.5)
    ax_c1.set_ylim(-4.8, -2.8)
    ax_c1.set_ylabel("Var-AA LL", fontsize=5.6, labelpad=1.5)
    ax_c1.set_title("1. Tree & var-AA fit", fontsize=5.7, fontweight="bold", loc="left", pad=2.5)

    # C2: Authentic Kabsch-aligned ESMFold C-alpha trace (TPK1 de novo draw [0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    dn_targets = json.loads((DATA / "v4_denovo_fold_targets.json").read_text())["denovo_records"]["tpk1"]
    sha_flat = dn_targets["Rung0_and_1_Flat_CF3x4"][0]["sha16"]
    sha_k4 = dn_targets["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"][0]["sha16"]
    ca_flat = parse_pdb_ca((esm_cache_dir / f"{sha_flat}.pdb").read_text())[0]
    ca_k4 = parse_pdb_ca((esm_cache_dir / f"{sha_k4}.pdb").read_text())[0]

    wt_c = ca_wt - ca_wt.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(wt_c, full_matrices=False)
    proj2 = vt[:2].T  # [3, 2] principal plane of native TPK1!
    ak_k4 = kabsch_align(ca_k4, ca_wt)
    ak_fl = kabsch_align(ca_flat, ca_wt)
    rmsd_k4 = float(np.sqrt(np.mean(np.sum((ak_k4 - wt_c) ** 2, axis=1))))
    rmsd_fl = float(np.sqrt(np.mean(np.sum((ak_fl - wt_c) ** 2, axis=1))))
    xy_wt = wt_c @ proj2
    xy_k4 = ak_k4 @ proj2
    xy_fl = (ak_fl @ proj2) * 0.42  # scaled to fit inset frame

    ax_c2.plot(xy_fl[:, 0] + 27, xy_fl[:, 1] + 5.0, color=TERRA, lw=0.65, alpha=0.80)
    ax_c2.plot(xy_wt[:, 0] - 12, xy_wt[:, 1] + 5.0, color=MUTED, lw=1.1, alpha=0.85)
    ax_c2.plot(xy_k4[:, 0] - 12, xy_k4[:, 1] + 5.0, color=SAGE, lw=0.85, alpha=0.92)
    ax_c2.text(-12, -26.5, f"R2a: {rmsd_k4:.2f} Å\n(100% fold)", fontsize=5.0, ha="center", color=SAGE, fontweight="bold")
    ax_c2.text(27, -26.5, f"FEL: {rmsd_fl:.1f} Å\n(0% fold)", fontsize=5.0, ha="center", color=TERRA, fontweight="bold")
    ax_c2.set_xlim(-33, 47)
    ax_c2.set_ylim(-32, 27)
    ax_c2.axis("off")
    ax_c2.set_title("2. De novo foldability", fontsize=5.7, fontweight="bold", loc="left", pad=2.5)

    # C3: 2nd-Order Co-Evolution across 3D contacts (sister-cherry W_cherry vs site-independent nulls)
    ax_c3 = fig.add_subplot(gs_c[1, 0])
    w_ch = json.loads(null_n_p.read_text(encoding="utf-8"))["part1_site_independent_null_falsification"]["heldout_sister_cherry_chimera_cosubstitution_work"]
    cov_vals = [
        1e3 * float(w_ch["Null_Rung2a_SiteIndep"]["mean"]),
        1e3 * float(w_ch["Null_Rung3_SiteIndep"]["mean"]),
        1e3 * float(w_ch["Real_64taxa"]["mean"]),
    ]
    bars_x = [0, 1, 2]
    ax_c3.barh(bars_x, cov_vals, color=[OCHRE, SAGE, INDIGO], height=0.54)
    ax_c3.axvline(0.0, color=SUBINK, ls=":", lw=0.65)
    ax_c3.set_yticks(bars_x)
    ax_c3.set_yticklabels(["Null R2a", "Null R3", "R4 (real)"], fontsize=5.2)
    ax_c3.set_xlim(-0.4, 9.2)
    ax_c3.set_xticks([0, 4, 8])
    ax_c3.set_xlabel(r"Co-sub. $W_{\mathrm{cherry}}$ ($\times 10^{-3}$)", fontsize=5.4, labelpad=1.5)
    ax_c3.set_title("3. 2nd-order epistasis", fontsize=5.7, fontweight="bold", loc="left", pad=2.5)

    # C4: Authentic FOXP3 ClinVar Pure-Delta E separation (n = 45: 23 benign vs 22 pathogenic)
    ax_c4 = fig.add_subplot(gs_c[1, 1])
    fox_meta = json.loads((DATA / "foxp3" / "foxp3_meta.json").read_text())
    fox_k4 = np.load(DATA / "foxp3" / "foxp3_v4_k4_esm2.npz")
    fox_r02 = json.loads((DATA / "foxp3" / "foxp3_v4_rungs0_2.json").read_text())
    b_fox = float(fox_r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["beta_0"])
    w_fox = b_fox * fox_k4["w_esm"]
    ben_de, pat_de = [], []
    for cv in fox_meta["clinvar"]:
        p0 = int(cv["core_idx"])
        wt_i = AA_ORDER.index(cv["ref_aa"])
        mt_i = AA_ORDER.index(cv["alt_aa"])
        de_v = float(w_fox[p0, mt_i] - w_fox[p0, wt_i])
        if int(cv["label"]) == 1:
            pat_de.append(de_v)
        else:
            ben_de.append(de_v)
    auc_diff = np.subtract.outer(np.asarray(ben_de, dtype=np.float64), np.asarray(pat_de, dtype=np.float64))
    auc_c4 = float(np.mean(auc_diff > 0.0) + 0.5 * np.mean(auc_diff == 0.0))
    rng_j = np.random.default_rng(7)
    ax_c4.scatter(ben_de, rng_j.normal(1.0, 0.08, len(ben_de)), color=SAGE, s=10, alpha=0.82)
    ax_c4.scatter(pat_de, rng_j.normal(0.0, 0.08, len(pat_de)), color=TERRA, s=10, alpha=0.82)
    ax_c4.axvline(float(np.median(ben_de)), color=SAGE, ls="--", lw=0.7)
    ax_c4.axvline(float(np.median(pat_de)), color=TERRA, ls="--", lw=0.7)
    ax_c4.set_yticks([0.0, 1.0])
    ax_c4.set_yticklabels(["Path.", "Ben."], fontsize=5.5)
    ax_c4.set_ylim(-0.45, 1.45)
    ax_c4.set_xlabel(f"Pure  $\\Delta E$  (AUC {auc_c4:.2f})", fontsize=5.5, labelpad=1.5)
    ax_c4.set_title("4. Clinical & rescue  $\\Delta E$", fontsize=5.7, fontweight="bold", loc="left", pad=2.5)

    out_pdf = FIGS / "fig0_conceptual_framework.pdf"
    out_png = FIGS / "fig0_conceptual_framework.png"
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
