#!/usr/bin/env python3
"""Generate Figure 3 (figures/fig_tpk1_evaluation_tests.{pdf,png}):
Concrete 4-panel visual tutorial of what our four evaluation metrics actually measure,
demonstrated end-to-end on authentic executed TPK1 (L = 243, N = 64 mammals) data:
  A. Test 1 — Sister-species variable amino-acid replacement fit (Cherry Var-AA log P)
  B. Test 2 — Forward 64-species tree simulation from the ancestral root (Site JSD & Grantham)
  C. Test 3 — Unconditioned de novo stationary 3D foldability (Kabsch-aligned ESMFold C-alpha PDBs)
  D. Test 4 — Zero-shot mutation impact (Pure Delta E vs. 3,181 experimental TPK1 DMS variants)
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
FIG_DIR = BASE / "figures"
REPO_ROOT = BASE.parent if (BASE.parent / "src" / "hyphaeon_gen").is_dir() else (BASE.parent / "hyphaeon-gen")
HYPHAEON_GEN_SRC = REPO_ROOT / "src"
if str(BASE / "scripts") not in sys.path:
    sys.path.insert(0, str(BASE / "scripts"))
if str(HYPHAEON_GEN_SRC) not in sys.path:
    sys.path.insert(0, str(HYPHAEON_GEN_SRC))

from _paper_contracts import preflight_require_paths  # noqa: E402

from run_tpk1_mg94_ladder import (  # noqa: E402
    CODON_TO_AA_IDX,
    compute_branch_probs_batch,
    sample_codon_cherries,
)
from hyphaeon_gen import (  # noqa: E402
    extract_k4_esm2_and_graph,
    infer_sparsej_landscape,
    load_hyphaeon_gen,
    prepare_alignment_bundle,
    simulate_coupled_tree,
)
from hyphaeon_gen.primitives import CODON_TO_AA_NP, build_multihit_qmut, compute_empirical_cf3x4, phi_cap_np  # noqa: E402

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

AA_CANON = "ACDEFGHIKLMNPQRSTVWY"


def parse_pdb_ca_and_plddt(pdb_path: Path):
    coords = []
    plddts = []
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                b = float(line[60:66])
                coords.append([x, y, z])
                plddts.append(b if b > 1.5 else 100.0 * b)
    return np.array(coords, dtype=np.float64), np.array(plddts, dtype=np.float64)


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Align mobile coordinates P [L, 3] onto centered target Q0 [L, 3]."""
    P0 = P - P.mean(axis=0, keepdims=True)
    Q0 = Q - Q.mean(axis=0, keepdims=True)
    H = P0.T @ Q0
    U, _S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    return P0 @ R.T


def build_site_ctmc_batch(Q_syn, Q_nsyn, pi_cf, w_site, alpha_vec, omega_vec, m_max=15.0):
    L = w_site.shape[0]
    Q_b = np.zeros((L, 61, 61), dtype=np.float64)
    pi_b = np.zeros((L, 61), dtype=np.float64)
    for i in range(L):
        wc = w_site[i, CODON_TO_AA_NP]
        wc_s = np.clip(wc - np.max(wc), -70.0, 0.0)
        pii = pi_cf * np.exp(wc_s)
        pii /= pii.sum()
        d = wc_s[None, :] - wc_s[:, None]
        Qi = float(alpha_vec[i]) * (Q_syn + float(omega_vec[i]) * Q_nsyn * phi_cap_np(d, m_max=m_max))
        np.fill_diagonal(Qi, 0.0)
        np.fill_diagonal(Qi, -Qi.sum(axis=1))
        Q_b[i] = Qi
        pi_b[i] = pii
    return Q_b, pi_b


def collect_var_aa_cherry_lls(Q_b, pi_b, c_scale, enc_codons, dist_mat):
    cherries = sample_codon_cherries(enc_codons, dist_mat)
    lls = []
    for d_raw, ti, tj in cherries:
        t_br = float(c_scale) * float(d_raw)
        P_b = compute_branch_probs_batch(Q_b, pi_b, np.array([t_br], dtype=np.float64))[:, 0, :, :]
        cx = enc_codons[:, ti]
        cy = enc_codons[:, tj]
        v_idx = np.nonzero((cx < 61) & (cy < 61))[0]
        if v_idx.size == 0:
            continue
        da = CODON_TO_AA_IDX[cx[v_idx]] != CODON_TO_AA_IDX[cy[v_idx]]
        idx = v_idx[da]
        if idx.size > 0:
            ltr = np.log(np.maximum(P_b[idx, cx[idx], cy[idx]], 1e-12))
            lls.extend(ltr.tolist())
    return np.array(lls, dtype=np.float64)


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, letter, fontsize=9.0, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x_fig + 0.022, y_fig, title, fontsize=6.9, fontweight="bold", color=INK, ha="left", va="center")


def main():
    dn_t = json.loads((DATA / "v4_denovo_fold_targets.json").read_text(encoding="utf-8"))["denovo_records"]["tpk1"]
    wt_pdb_p = DATA / "esmfold_cache" / f"{dn_t['wt']['sha16']}.pdb"
    r0_pdb_p = DATA / "esmfold_cache" / f"{dn_t['Rung0_and_1_Flat_CF3x4'][0]['sha16']}.pdb"
    r2_pdb_p = DATA / "esmfold_cache" / f"{dn_t['Rung2a_and_2b_Dispersed_ESM2_Boltzmann'][0]['sha16']}.pdb"
    ex_dir = REPO_ROOT / "examples" / "tpk1"
    preflight_require_paths(
        [
            ("v4_sparsej_checkpoint", REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"),
            ("tpk1_wt_esmfold_pdb", wt_pdb_p),
            ("tpk1_r0_denovo_pdb", r0_pdb_p),
            ("tpk1_r2a_denovo_pdb", r2_pdb_p),
        ],
        script_name="make_fig_tpk1_evaluation_tests.py",
        note="Pre-rendered paper/figures/fig_tpk1_evaluation_tests.{pdf,png} is checked into paper/figures/.",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Load authentic TPK1 datasets & models
    models = load_hyphaeon_gen(device="cpu")
    bundle = prepare_alignment_bundle(
        str(ex_dir / "tpk1_64mammals.fasta"),
        tree_path=str(ex_dir / "tpk1_64mammals.nwk"),
        gene_id="TPK1",
    )
    k4 = extract_k4_esm2_and_graph(
        "TPK1",
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=ex_dir / "tpk1_k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, models)

    r02 = json.loads((DATA / "tpk1/tpk1_v4_rungs0_2.json").read_text())
    r34 = json.loads((DATA / "tpk1/tpk1_v4_rungs3_4.json").read_text())
    fel_npz = np.load(DATA / "tpk1/tpk1_v4_fel_site_params.npz")
    meta = json.loads((DATA / "tpk1/tpk1_meta.json").read_text())
    b_npz = np.load(DATA / "tpk1/tpk1_bundle.npz")
    pos1 = b_npz["core_hg38_pos"].astype(int) + 1
    L = len(pos1)

    # 1) Authentic per-event variable-AA sister-species log-probabilities across rungs (exact Table 2 protocol)
    cod_b = b_npz["enc_codons"].astype(np.int64)
    dmat_b = b_npz["dist_mat"].astype(np.float64)
    pi_pos_b, pi_cf_b, _ = compute_empirical_cf3x4(cod_b, pseudocount=1e-3)
    dna_mle = r02["dna_mutation_mle"]
    _, Qs_mle, Qn_mle, _ = build_multihit_qmut(
        pi_pos_b, pi_cf_b, kappa=dna_mle["kappa"], delta_2h=dna_mle["delta_2h"], delta_3h=dna_mle["delta_3h"]
    )
    ones_L = np.ones(L, dtype=np.float64)
    zeros_w = np.zeros((L, 20), dtype=np.float64)
    c_r0 = float(r02["rungs"]["Rung0_MG94_MultiHit"]["biology"]["c_tree"])
    om_r0 = float(r02["rungs"]["Rung0_MG94_MultiHit"]["biology"]["omega"])
    Q0, pi0 = build_site_ctmc_batch(Qs_mle, Qn_mle, pi_cf_b, zeros_w, ones_L, ones_L * om_r0)
    ll_ch_r0 = collect_var_aa_cherry_lls(Q0, pi0, c_r0, cod_b, dmat_b)

    a_fel = fel_npz["alphas1"].astype(np.float64)
    om_fel = fel_npz["omegas1"].astype(np.float64)
    Q1, pi1 = build_site_ctmc_batch(Qs_mle, Qn_mle, pi_cf_b, zeros_w, a_fel, om_fel)
    ll_ch_r1 = collect_var_aa_cherry_lls(Q1, pi1, c_r0, cod_b, dmat_b)

    dna_2a = r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]
    _, Qs_2a, Qn_2a, _ = build_multihit_qmut(
        pi_pos_b, pi_cf_b,
        kappa=dna_2a.get("kappa", dna_mle["kappa"]),
        delta_2h=dna_2a.get("delta_2h", dna_mle["delta_2h"]),
        delta_3h=dna_2a.get("delta_3h", dna_mle["delta_3h"]),
    )
    b0_fit = float(dna_2a["beta_0"])
    om_2a = float(dna_2a["omega_e"])
    c_2a = float(dna_2a["c_tree"])
    k4_paper = np.load(DATA / "tpk1/tpk1_v4_k4_esm2.npz")
    w_2a = b0_fit * k4_paper["w_esm"].astype(np.float64)
    Q2a, pi2a = build_site_ctmc_batch(Qs_2a, Qn_2a, pi_cf_b, w_2a, ones_L, ones_L * om_2a)
    ll_ch_r2a = collect_var_aa_cherry_lls(Q2a, pi2a, c_2a, cod_b, dmat_b)

    c_r3 = 2.02976
    Q3, pi3 = build_site_ctmc_batch(land["Q_syn"], land["Q_nsyn"], pi_cf_b, land["w_r3"], land["alpha_r3"], land["omega_r3"])
    ll_ch_r3 = collect_var_aa_cherry_lls(Q3, pi3, c_r3, cod_b, dmat_b)

    # 2) Authentic 64-species ancestral-root simulation under Rung 0 (E=0) vs Rung 4 (Sparse-J)
    land_r0 = dict(land)
    land_r0["w_r3"] = zeros_w
    land_r0["rho_i"] = ones_L
    land_r0["w_r4_unary"] = zeros_w
    land_r0["alpha_r3"] = ones_L
    land_r0["omega_r3"] = ones_L * om_r0
    land_r0["nbrs"] = [[] for _ in range(L)]

    # Average over 8 authentic ancestral-root replicates for smooth, exact site frequencies at aromatic Tyr82
    idx_82 = int(np.where(pos1 == 82)[0][0])
    cnt_r0_82 = np.zeros(20, dtype=np.float64)
    cnt_r4_82 = np.zeros(20, dtype=np.float64)
    for rep in range(8):
        s0, _ = simulate_coupled_tree(
            bundle["tree_root"], bundle["taxa"], bundle["enc_codons"], land_r0, c_scale=c_r0, seed=100 + rep
        )
        s4, _ = simulate_coupled_tree(
            bundle["tree_root"], bundle["taxa"], bundle["enc_codons"], land, c_scale=2.18683, seed=100 + rep
        )
        cnt_r0_82 += np.bincount(CODON_TO_AA_NP[s0[idx_82]], minlength=20)
        cnt_r4_82 += np.bincount(CODON_TO_AA_NP[s4[idx_82]], minlength=20)
    p_r0_82 = cnt_r0_82 / cnt_r0_82.sum()
    p_r4_82 = cnt_r4_82 / cnt_r4_82.sum()
    obs_82 = bundle["enc_aas"][idx_82]
    obs_82 = obs_82[obs_82 < 20]
    p_nat_82 = np.bincount(obs_82, minlength=20).astype(np.float64)
    p_nat_82 /= p_nat_82.sum()

    def jsd_site(p, q, eps=1e-3):
        pe = (p + eps) / (1.0 + 20 * eps)
        qe = (q + eps) / (1.0 + 20 * eps)
        m = 0.5 * (pe + qe)
        return float(0.5 * np.sum(pe * np.log(pe / m)) + 0.5 * np.sum(qe * np.log(qe / m)))

    jsd_r0_82 = jsd_site(p_nat_82, p_r0_82)
    jsd_r4_82 = jsd_site(p_nat_82, p_r4_82)

    # 3) Authentic ESMFold PDB C-alpha coordinates for WT, De Novo Rung 0/1, and De Novo Rung 2a Boltzmann
    dn_t = json.loads((DATA / "v4_denovo_fold_targets.json").read_text())["denovo_records"]["tpk1"]
    dn_s = json.loads((DATA / "v4_ancestral_and_denovo_rungs0_2.json").read_text())["denovo_equilibrium_foldability"]["tpk1"]["equilibria"]
    wt_ca, wt_plddt = parse_pdb_ca_and_plddt(DATA / "esmfold_cache" / f"{dn_t['wt']['sha16']}.pdb")
    r0_ca, r0_plddt = parse_pdb_ca_and_plddt(DATA / "esmfold_cache" / f"{dn_t['Rung0_and_1_Flat_CF3x4'][0]['sha16']}.pdb")
    r2_ca, r2_plddt = parse_pdb_ca_and_plddt(DATA / "esmfold_cache" / f"{dn_t['Rung2a_and_2b_Dispersed_ESM2_Boltzmann'][0]['sha16']}.pdb")

    r0_info = dn_s["Rung0_and_1_Flat_CF3x4"]["samples"][0]
    r2_info = dn_s["Rung2a_and_2b_Dispersed_ESM2_Boltzmann"]["samples"][0]

    wt_centered = wt_ca - wt_ca.mean(axis=0, keepdims=True)
    # PCA optimal 2D viewing plane of wild-type TPK1
    _u, _s, vt_pca = np.linalg.svd(wt_centered, full_matrices=False)
    proj_axes = vt_pca[:2].T  # [3, 2]
    wt_2d = wt_centered @ proj_axes
    r0_2d = kabsch_align(r0_ca, wt_centered) @ proj_axes
    r2_2d = kabsch_align(r2_ca, wt_centered) @ proj_axes

    # 4) Authentic 3,181 TPK1 Deep Mutational Scanning single-mutant scores vs pure Delta E
    pg_rows = meta["proteingym"]
    wt_idx_vec = np.array([AA_CANON.index(r["ref_aa"]) for r in pg_rows], dtype=np.int64)
    ci_vec = np.array([int(r["core_idx"]) for r in pg_rows], dtype=np.int64)
    alt_vec = np.array([int(r["alt_idx"]) for r in pg_rows], dtype=np.int64)
    dms_y = np.array([float(r["dms_score"]) for r in pg_rows], dtype=np.float64)
    de_x = w_2a[ci_vec, alt_vec] - w_2a[ci_vec, wt_idx_vec]
    rho_sp = float(spearmanr(de_x, dms_y).correlation)

    # =========================================================================
    # RENDER 2x2 FIGURE (7.25 x 4.10 in)
    # =========================================================================
    fig = plt.figure(figsize=(7.25, 4.15), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, width_ratios=[1.0, 1.06], height_ratios=[1.0, 1.08],
        wspace=0.25, hspace=0.50, left=0.118, right=0.985, top=0.910, bottom=0.095
    )

    # -------------------------------------------------------------------------
    # PANEL A: Test 1 — Sister-species variable AA replacement fit
    # -------------------------------------------------------------------------
    draw_panel_header(fig, 0.014, 0.964, "A", "Test 1: Sister-species amino-acid replacement fit (Cherry Var-AA)")
    ax_a = fig.add_subplot(gs[0, 0])

    models_a = [
        ("R0: MG94\n(flat E = 0)", ll_ch_r0, float(r02["rungs"]["Rung0_MG94_MultiHit"]["cherry_decomp"]["var_aa_cond_ll"]), MUTED),
        ("R1: +FEL\n(site speed)", ll_ch_r1, float(r02["rungs"]["Rung1_MG94_MultiHit_FEL"]["cherry_decomp"]["var_aa_cond_ll"]), OCHRE),
        ("R2a: +K4 ESM-2\n(3D fold prior)", ll_ch_r2a, float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["cherry_decomp"]["var_aa_cond_ll"]), SAGE),
        ("R4: HyphAeon\n(updated + pair)", ll_ch_r3, float(r34["rungs"]["Rung4_HyphAeon_Full"]["cherry_decomp"]["var_aa_cond_ll"]), INDIGO),
    ]
    y_pos = np.arange(len(models_a))[::-1]

    for idx_m, (lbl, arr, mn, col) in enumerate(models_a):
        yp = y_pos[idx_m]
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_a.plot([q25, q75], [yp, yp], color=col, lw=3.8, alpha=0.35, solid_capstyle="round", zorder=2)
        ax_a.scatter([mn], [yp], s=30, color=col, edgecolor="white", linewidth=0.7, zorder=4)
        ax_a.text(
            mn + 0.12, yp + 0.22,
            f"mean = {mn:.3f} ({np.exp(mn) * 100:.1f}%/swap)",
            fontsize=5.0, fontweight="bold", color=col, va="center"
        )

    ax_a.axvline(np.log(1.0 / 60.0), color=TERRA, lw=0.65, ls=":")
    ax_a.text(np.log(1.0 / 60.0) - 0.08, 0.05, "blind 1/60\ncodon guess", fontsize=4.8, color=TERRA, ha="right")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([m[0] for m in models_a], fontsize=5.5, fontweight="bold")
    ax_a.set_xlim(-6.25, -0.85)
    ax_a.set_ylim(-0.45, 4.30)
    ax_a.set_xlabel(r"Log-probability $\log P(c_y \mid c_x, t)$ at variable-AA sister pairs", fontsize=5.8)
    ax_a.text(
        -0.95, 4.18,
        f"n = {len(ll_ch_r0)} variable-AA sister pairs:\nscores specific swaps, not stasis",
        fontsize=4.8, color=SUBINK, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=SURFACE, edgecolor=HAIR, lw=0.5),
    )

    # -------------------------------------------------------------------------
    # PANEL B: Test 2 — Forward 64-species simulation realism at Tyr82
    # -------------------------------------------------------------------------
    draw_panel_header(fig, 0.525, 0.964, "B", "Test 2: 64-species ancestral-root simulation realism (Site JSD)")
    ax_b = fig.add_subplot(gs[0, 1])

    disp_aas = ["Y", "F", "C", "N", "H", "R", "S", "D"]
    d_idx = [AA_CANON.index(a) for a in disp_aas]
    xb = np.arange(len(disp_aas))
    w_bar = 0.26

    ax_b.bar(xb - w_bar, p_nat_82[d_idx] * 100, width=w_bar, color=INK, alpha=0.88, label="Real 64 mammals (Tyr82)")
    ax_b.bar(
        xb, p_r0_82[d_idx] * 100, width=w_bar, color=TERRA, alpha=0.84,
        label=f"R0 MG94 sim (site JSD = {jsd_r0_82:.3f}, drifts)"
    )
    ax_b.bar(
        xb + w_bar, p_r4_82[d_idx] * 100, width=w_bar, color=SAGE, alpha=0.92,
        label=f"R4 HyphAeon sim (site JSD = {jsd_r4_82:.3f})"
    )

    ax_b.axvspan(-0.5, 1.5, color=SAGE_BG, alpha=0.60, zorder=0)
    ax_b.text(0.55, 108, "Native aromatic\npocket (Y \u2194 F)", ha="center", va="top", fontsize=5.0, fontweight="bold", color=SAGE)
    ax_b.annotate(
        "1-nt DNA neighbors (Cys/Asn/His)\nleak under E(s) = 0 (high Grantham)",
        xy=(2.0, p_r0_82[AA_CANON.index("C")] * 100 + 1.0),
        xytext=(4.5, 38.0),
        ha="center", va="center", fontsize=4.9, fontweight="bold", color=TERRA,
        arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.65, shrinkA=1, shrinkB=2),
    )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(disp_aas, fontsize=5.9, fontweight="bold")
    ax_b.set_ylim(0, 113)
    ax_b.set_ylabel("Simulated vs. real occupancy (%)", fontsize=5.8)
    ax_b.set_xlabel("Amino acid at TPK1 aromatic core codon 82 (Tyr82)", fontsize=5.8)
    ax_b.legend(loc="upper right", frameon=False, fontsize=4.9)

    # -------------------------------------------------------------------------
    # PANEL C: Test 3 — De novo equilibrium 3D foldability (ESMFold PDB traces)
    # -------------------------------------------------------------------------
    draw_panel_header(fig, 0.014, 0.452, "C", r"Test 3: De novo equilibrium 3D folding ($\mathbf{s}\sim\pi(\mathbf{s})$, unseeded draws)")
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.08)

    for sub_i, (mob_2d, col_tr, title_c, stat_c) in enumerate([
        (
            r0_2d,
            TERRA,
            "Rung 0 / FEL equilibrium",
            f"Unfolded random coil\npLDDT = {r0_info['mean_plddt']:.1f} | TM = {r0_info['tm_score']:.2f}\nRMSD = {r0_info['ca_rmsd']:.1f} \u00c5 ({r0_info['seq_identity']*100:.0f}% ID)",
        ),
        (
            r2_2d,
            SAGE,
            "Rung 2a–4 Boltzmann",
            f"Native TPK1 fold (gray = WT)\npLDDT = {r2_info['mean_plddt']:.1f} | TM = {r2_info['tm_score']:.2f}\nRMSD = {r2_info['ca_rmsd']:.2f} \u00c5 ({r2_info['seq_identity']*100:.0f}% ID)",
        ),
    ]):
        ax_c = fig.add_subplot(gs_c[sub_i])
        ax_c.set_facecolor(SURFACE)
        for sp in ("top", "right", "left", "bottom"):
            ax_c.spines[sp].set_visible(True)
            ax_c.spines[sp].set_color(HAIR)
            ax_c.spines[sp].set_linewidth(0.6)
        ax_c.plot(wt_2d[:, 0], wt_2d[:, 1], color="#CBD5E1", lw=1.25, zorder=2)
        ax_c.plot(mob_2d[:, 0], mob_2d[:, 1], color=col_tr, lw=1.15, alpha=0.92, zorder=3)
        ax_c.scatter(mob_2d[::12, 0], mob_2d[::12, 1], s=4.5, color=col_tr, zorder=4)

        lim = 33.0
        ax_c.set_xlim(-lim, lim)
        ax_c.set_ylim(-lim - 11.0, lim + 7.5)
        ax_c.set_aspect("equal", adjustable="box")
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        ax_c.text(0.0, lim + 4.8, title_c, ha="center", va="top", fontsize=5.4, fontweight="bold", color=col_tr)
        ax_c.text(
            0.0, -lim - 9.2, stat_c,
            ha="center", va="bottom", fontsize=4.7, fontweight="bold", color=INK
        )

    # -------------------------------------------------------------------------
    # PANEL D: Test 4 — Zero-shot mutation scoring on 3,181 TPK1 lab DMS variants
    # -------------------------------------------------------------------------
    draw_panel_header(fig, 0.525, 0.452, "D", f"Test 4: Zero-shot variant scoring (3,181 TPK1 DMS mutants, \u03c1 = {rho_sp:.3f})")
    ax_d = fig.add_subplot(gs[1, 1])

    ax_d.scatter(de_x, dms_y, s=3.5, color=MUTED, alpha=0.22, edgecolors="none", rasterized=True, zorder=1)

    qs = np.percentile(de_x, np.linspace(0, 100, 11))
    bx, by, bse = [], [], []
    for k in range(10):
        m = (de_x >= qs[k]) & (de_x <= qs[k + 1]) if k == 9 else (de_x >= qs[k]) & (de_x < qs[k + 1])
        if np.sum(m) >= 10:
            bx.append(float(np.mean(de_x[m])))
            by.append(float(np.mean(dms_y[m])))
            bse.append(float(np.std(dms_y[m]) / np.sqrt(np.sum(m))))
    bx, by, bse = np.array(bx), np.array(by), np.array(bse)
    ax_d.fill_between(bx, by - 1.96 * bse, by + 1.96 * bse, color=INDIGO, alpha=0.18, zorder=3)
    ax_d.plot(bx, by, "-o", color=INDIGO, lw=1.45, ms=3.2, zorder=4, label="DMS decile mean \u00b1 95% CI")

    mut_lookup = {
        (int(r["hg38_pos1"]), r["ref_aa"], r["alt_aa"]): (
            float(w_2a[int(r["core_idx"]), int(r["alt_idx"])] - w_2a[int(r["core_idx"]), AA_CANON.index(r["ref_aa"])]),
            float(r["dms_score"]),
        )
        for r in pg_rows
    }
    for key, lbl, xy_off, col in [
        ((47, "G", "P"), "G47P (turn clash)", (-12.9, 0.55), TERRA),
        ((73, "D", "A"), "D73A (active site)", (-6.8, -0.52), TERRA),
        ((155, "I", "V"), "I155V (core swap)", (-5.2, 1.82), SAGE),
        ((37, "N", "S"), "N37S (surface)", (0.8, 1.52), SAGE),
    ]:
        if key in mut_lookup:
            mx, my = mut_lookup[key]
            ax_d.scatter([mx], [my], s=22, color=col, edgecolor="white", linewidth=0.6, zorder=6)
            ax_d.annotate(
                lbl, xy=(mx, my), xytext=xy_off,
                fontsize=4.9, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="->", color=col, lw=0.6, shrinkA=1, shrinkB=2),
                zorder=7,
            )

    ax_d.set_xlim(-13.2, 4.2)
    ax_d.set_ylim(-0.68, 2.08)
    ax_d.set_xlabel(r"Predicted evolutionary fitness shift $\Delta E$ (nats, 0 lab training)", fontsize=5.8)
    ax_d.set_ylabel("Experimental TPK1 DMS activity score", fontsize=5.8)
    ax_d.legend(loc="lower right", frameon=False, fontsize=5.0)

    out_pdf = FIG_DIR / "fig_tpk1_evaluation_tests.pdf"
    out_png = FIG_DIR / "fig_tpk1_evaluation_tests.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
