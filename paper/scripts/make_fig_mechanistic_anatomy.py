#!/usr/bin/env python3
"""Generate Figure 6 (Mechanistic Anatomy & Bridge Path-Integral Verification) from locked v4 Rank-6 Sparse-J:
  A: FOXP3 pure centered log-fitness profiles w_i(a) under Rung 2a ESM-2 prior vs. alignment-updated Rung 3
  B: TPK1 active Rung 4 Sparse-J contact graph vs. 3D C-alpha contacts (<12 A), Asp54-Arg76 & Thr56 hub
  C: Sign-flipping 3D salt-bridge contact coupling J_{169,230} (4.5 A) & Hobolth-Stone bridge convergence to exact 3,721x3,721 exp(tQ)
"""

import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.special import logsumexp

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
REPO_ROOT = PAPER_DIR.parent if (PAPER_DIR.parent / "src" / "hyphaeon_gen").is_dir() else (PAPER_DIR.parent / "hyphaeon-gen")
REPO_SRC = REPO_ROOT / "src"
EXAMPLES_DIR = REPO_ROOT / "examples"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from _paper_contracts import preflight_require_paths  # noqa: E402

from hyphaeon_gen.inference import (
    load_hyphaeon_gen,
    prepare_alignment_bundle,
    infer_sparsej_landscape,
    _hobolth_stone_site_cache,
)
from hyphaeon_gen.esm2_priors import extract_k4_esm2_and_graph
from hyphaeon_gen.primitives import AA_ORDER, CODON_TO_AA_NP, phi_cap_np, log_phi_cap_np

INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"

INDIGO = "#2B4C7E"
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
    fig.text(x_fig + 0.024, y_fig, title, fontsize=7.1, fontweight="bold", color=INK, ha="left", va="center")


def load_wt_tpk1_ca(pdb_path: Path) -> np.ndarray:
    ca = []
    for ln in pdb_path.read_text().splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            ca.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    coords = np.array(ca, dtype=np.float64)
    return np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)


def run_locked_gene(gene: str, models: dict) -> dict:
    ex_dir = EXAMPLES_DIR / gene
    bundle = prepare_alignment_bundle(
        str(ex_dir / f"{gene}_64mammals.fasta"),
        tree_path=str(ex_dir / f"{gene}_64mammals.nwk"),
        gene_id=gene.upper(),
    )
    k4 = extract_k4_esm2_and_graph(
        gene.upper(),
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=ex_dir / f"{gene}_k4_esm2_cache.npz",
    )
    land = infer_sparsej_landscape(bundle, k4, models)

    d = PAPER_DIR / "data" / gene
    npz = np.load(d / f"{gene}_bundle.npz")
    r02 = json.loads((d / f"{gene}_v4_rungs0_2.json").read_text())
    beta_2a = float(r02["rungs"]["Rung2a_Dispersed_ESM2_CapHB"]["biology"]["beta_0"])

    w2 = beta_2a * land["w_esm"].astype(np.float64)
    w2 -= w2.mean(axis=1, keepdims=True)
    w3 = land["w_r3"].astype(np.float64)
    w3 -= w3.mean(axis=1, keepdims=True)

    return {
        "pos1": npz["core_hg38_pos"].astype(int) + 1,
        "enc_cod": bundle["enc_codons"],
        "enc_aa": bundle["enc_aas"],
        "w2": w2,
        "w3": w3,
        "land": land,
    }


def compute_exact_3721_bridge_convergence(tpk: dict, T: float = 0.45):
    """Exact 3,721x3,721 matrix exponential vs. Hobolth-Stone bridge convergence on TPK1 Lys169-Glu230 (4.5 A)."""
    lt = tpk["land"]
    cod = tpk["enc_cod"]
    aas = tpk["enc_aa"]
    i, j = 168, 229  # 1-based Lys169-Glu230 (4.5 A direct salt-bridge charge inversion)
    ke_taxa = [t for t in range(cod.shape[1]) if AA_ORDER[aas[i, t]] == "K" and AA_ORDER[aas[j, t]] == "E"]
    ek_taxa = [t for t in range(cod.shape[1]) if AA_ORDER[aas[i, t]] == "E" and AA_ORDER[aas[j, t]] == "K"]
    cx1, cx2 = int(cod[i, ke_taxa[0]]), int(cod[j, ke_taxa[0]])
    cy1, cy2 = int(cod[i, ek_taxa[0]]), int(cod[j, ek_taxa[0]])

    pi_cf = lt["pi_cf"]
    Qs, Qn = lt["Q_syn"], lt["Q_nsyn"]
    w0_pair = np.stack([lt["w_r3"][i], lt["w_r3"][j]], axis=0)
    wa_pair = np.stack([lt["w_r4_unary"][i], lt["w_r4_unary"][j]], axis=0)
    a_pair = np.array([lt["alpha_r3"][i], lt["alpha_r3"][j]], dtype=np.float64)
    o_pair = np.array([lt["omega_r3"][i], lt["omega_r3"][j]], dtype=np.float64)
    ao_pair = a_pair * o_pair
    J = lt["pair_map"][(i, j)]
    aa_c = CODON_TO_AA_NP

    # Exact 3,721 x 3,721 coupled symmetric eigendecomposition
    E2 = wa_pair[0, aa_c][:, None] + wa_pair[1, aa_c][None, :] + J[np.ix_(aa_c, aa_c)]
    E2_flat = E2.reshape(-1)
    pi2 = (pi_cf[:, None] * pi_cf[None, :]).reshape(-1) * np.exp(E2_flat - E2_flat.max())
    pi2 /= pi2.sum()

    Q2 = np.zeros((3721, 3721), dtype=np.float64)
    for c1 in range(61):
        for c2 in range(61):
            s = c1 * 61 + c2
            r0 = a_pair[0] * (Qs[c1, :] + o_pair[0] * Qn[c1, :] * phi_cap_np(E2[:, c2] - E2[c1, c2], 15.0))
            r0[c1] = 0.0
            Q2[s, np.arange(61) * 61 + c2] = r0
            r1 = a_pair[1] * (Qs[c2, :] + o_pair[1] * Qn[c2, :] * phi_cap_np(E2[c1, :] - E2[c1, c2], 15.0))
            r1[c2] = 0.0
            Q2[s, c1 * 61 + np.arange(61)] = r1
    np.fill_diagonal(Q2, -Q2.sum(axis=1))

    sq = np.sqrt(pi2)
    isq = 1.0 / sq
    S2 = 0.5 * (((sq[:, None] * Q2) * isq[None, :]) + ((sq[:, None] * Q2) * isq[None, :]).T)
    ev, U = np.linalg.eigh(S2)
    ev = np.minimum(ev, 0.0)
    s_x, s_y = cx1 * 61 + cx2, cy1 * 61 + cy2
    p_exact = isq[s_x] * float(np.sum(U[s_x, :] * np.exp(T * ev) * U[s_y, :])) * sq[s_y]
    log_p_exact = math.log(p_exact)

    # Uncoupled Rung 3 61x61 proposals + Hobolth-Stone uniformization bridge caches
    caches = []
    log_p0 = 0.0
    for idx_s, (cx, cy) in enumerate([(cx1, cy1), (cx2, cy2)]):
        wc = w0_pair[idx_s, aa_c]
        wc -= wc.max()
        p1 = pi_cf * np.exp(wc)
        p1 /= p1.sum()
        q1 = a_pair[idx_s] * (Qs + o_pair[idx_s] * Qn * phi_cap_np(wc[None, :] - wc[:, None], 15.0))
        np.fill_diagonal(q1, 0.0)
        np.fill_diagonal(q1, -q1.sum(axis=1))
        s1 = np.sqrt(p1)
        is1 = 1.0 / s1
        e1, u1 = np.linalg.eigh(0.5 * ((s1[:, None] * q1 * is1[None, :]) + (s1[:, None] * q1 * is1[None, :]).T))
        e1 = np.minimum(e1, 0.0)
        p_ab = is1[cx] * float(np.sum(u1[cx] * np.exp(T * e1) * u1[cy])) * s1[cy]
        log_p0 += math.log(p_ab)
        caches.append(_hobolth_stone_site_cache(q1, p_ab, T, cx, cy))

    true_delta = log_p_exact - log_p0

    # Sample 4,096 authentic Hobolth-Stone 2-site interleaved bridges and evaluate Eq. (3) log W(H)
    q_nsyn_aa = np.zeros((61, 20), dtype=np.float64)
    for c_src in range(61):
        np.add.at(q_nsyn_aa[c_src], aa_c, Qn[c_src])
    phi_dw0 = phi_cap_np(w0_pair[:, None, :] - w0_pair[:, :, None], 15.0)
    nbr2 = [[(1, J)], [(0, J.T)]]

    rng = np.random.default_rng(20261216)
    n_pool = 4096
    lws = np.zeros(n_pool, dtype=np.float64)
    aa_init = np.array([aa_c[cx1], aa_c[cx2]], dtype=np.int64)
    w_loc_init = wa_pair.copy()
    w_loc_init[0] += J[:, aa_init[1]]
    w_loc_init[1] += J[aa_init[0], :]
    de_init = w_loc_init - w_loc_init[[0, 1], aa_init][:, None]
    sd_init = ao_pair * np.sum(q_nsyn_aa[[cx1, cx2]] * (phi_cap_np(de_init, 15.0) - phi_dw0[[0, 1], aa_init]), axis=-1)
    dlam_init = float(np.sum(sd_init))

    for m in range(n_pool):
        jmps = []
        for si, ca in enumerate(caches):
            n = int(rng.choice(ca["ns"], p=ca["pn"]))
            if n == 0:
                continue
            ts = np.sort(rng.uniform(0.0, T, size=n))
            c_prev = ca["cx"]
            for sm in range(1, n):
                wv = ca["R"][c_prev, :] * ca["u_vecs"][n - sm]
                ws = float(wv.sum())
                c_nxt = int(rng.choice(61, p=wv / ws))
                if c_nxt != c_prev:
                    jmps.append((float(ts[sm - 1]), si, c_prev, c_nxt))
                c_prev = c_nxt
            if ca["cy"] != c_prev:
                jmps.append((float(ts[n - 1]), si, c_prev, ca["cy"]))
        jmps.sort(key=lambda z: z[0])

        c_cur = np.array([cx1, cx2], dtype=np.int64)
        aa_cur = aa_init.copy()
        w_loc = w_loc_init.copy()
        site_dlam = sd_init.copy()
        dlam = dlam_init
        lw, t_prev = 0.0, 0.0
        for tc, si, co, cn in jmps:
            if tc > t_prev:
                lw -= (tc - t_prev) * dlam
            t_prev = tc
            ao, an = int(aa_c[co]), int(aa_c[cn])
            c_cur[si] = cn
            if ao == an:
                de_s = w_loc[si] - w_loc[si, ao]
                nsd = float(ao_pair[si] * np.sum(q_nsyn_aa[cn] * (phi_cap_np(de_s, 15.0) - phi_dw0[si, ao])))
                dlam += nsd - float(site_dlam[si])
                site_dlam[si] = nsd
            else:
                de_j = float(w_loc[si, an] - w_loc[si, ao])
                dw0_j = float(w0_pair[si, an] - w0_pair[si, ao])
                lw += float(log_phi_cap_np(de_j, 15.0)) - float(log_phi_cap_np(dw0_j, 15.0))
                aa_cur[si] = an
                for jj, Jm in nbr2[si]:
                    w_loc[jj] += Jm[an, :] - Jm[ao, :]
                du_t = w_loc - w_loc[[0, 1], aa_cur][:, None]
                nsds = ao_pair * np.sum(q_nsyn_aa[c_cur] * (phi_cap_np(du_t, 15.0) - phi_dw0[[0, 1], aa_cur]), axis=-1)
                dlam = float(np.sum(nsds))
                site_dlam = nsds
        if T > t_prev:
            lw -= (T - t_prev) * dlam
        lws[m] = lw

    m_grid = [2, 4, 8, 16, 32, 64, 256, 1024]
    means, p16, p84 = [], [], []
    for M in m_grid:
        n_rep = n_pool // M
        blocks = lws[: n_rep * M].reshape(n_rep, M)
        ests = logsumexp(blocks, axis=1) - math.log(M)
        means.append(float(np.mean(ests)))
        p16.append(float(np.percentile(ests, 16)))
        p84.append(float(np.percentile(ests, 84)))
    wn = np.exp(lws - logsumexp(lws))
    ess_frac = float((1.0 / np.sum(wn * wn)) / n_pool)
    full_err = abs(float(logsumexp(lws) - math.log(n_pool)) - true_delta)
    return {
        "m_grid": np.array(m_grid, dtype=np.float64),
        "means": np.array(means) * 1e3,  # milli-nats for crisp axis ticks
        "p16": np.array(p16) * 1e3,
        "p84": np.array(p84) * 1e3,
        "true_delta_mnat": true_delta * 1e3,
        "ess_pct": 100.0 * ess_frac,
        "full_err": full_err,
    }


def main():
    if "HYPHAEON_PAPER_EXTERNAL_ROOT" in os.environ:
        ext_root = Path(os.environ["HYPHAEON_PAPER_EXTERNAL_ROOT"])
        esm_cache_dir = ext_root / "hyphaeon_gen_paper" / "data" / "esmfold_cache"
    else:
        ext_root = REPO_ROOT.parent
        esm_cache_dir = (
            PAPER_DIR / "data" / "esmfold_cache"
            if (PAPER_DIR / "data" / "esmfold_cache").is_dir()
            else (ext_root / "hyphaeon_gen_paper" / "data" / "esmfold_cache")
        )
    wt_pdb_p = esm_cache_dir / "f0559a57916fe347.pdb"
    preflight_require_paths(
        [
            ("v4_sparsej_checkpoint", REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"),
            ("tpk1_wt_esmfold_pdb", wt_pdb_p),
        ],
        script_name="make_fig_mechanistic_anatomy.py",
        note="Pre-rendered paper/figures/fig_mechanistic_anatomy.{pdf,png} is checked into paper/figures/.",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    models = load_hyphaeon_gen(device="cpu")
    fox = run_locked_gene("foxp3", models)
    tpk = run_locked_gene("tpk1", models)
    dist3d = load_wt_tpk1_ca(wt_pdb_p)
    conv = compute_exact_3721_bridge_convergence(tpk)

    fig = plt.figure(figsize=(7.25, 5.05), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.0, 1.12], hspace=0.58,
        left=0.075, right=0.985, top=0.930, bottom=0.095,
    )

    # =========================================================================
    # PANEL A: 1x3 Pure Centered Log-Fitness Shifts on FOXP3 ClinVar Sites
    # =========================================================================
    draw_panel_header(
        fig, 0.015, 0.972, "A",
        r"Pure protein log-fitness profiles $w_i(a)$: K=4 ESM-2 prior vs. alignment-updated Rung 3",
    )
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.28)
    showcase = [
        (331, "F", "V", "Pathogenic", "FOXP3 F331V (N-term pathogenic)", TERRA),
        (367, "F", "L", "Pathogenic", "FOXP3 F367L (Forkhead pathogenic)", TERRA),
        (299, "R", "Q", "Benign", "FOXP3 R299Q (N-term benign)", PLUM),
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
            if abs(v3 - v2) > 0.30:
                ax.annotate(
                    "", xy=(v3, r_y), xytext=(v2, r_y),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.28", color=SUBINK, lw=0.85, shrinkA=2, shrinkB=2),
                    zorder=2,
                )
            ax.scatter([v2], [r_y], color=OCHRE, marker="o", s=24, edgecolor="white", lw=0.5, zorder=4,
                       label="Rung 2a (ESM-2)" if (idx_s == 0 and r_y == 0) else None)
            ax.scatter([v3], [r_y], color=SAGE, marker="D", s=24, edgecolor="white", lw=0.5, zorder=5,
                       label="Rung 3 (+alignment)" if (idx_s == 0 and r_y == 0) else None)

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
        vmin_x = min(float(w2_s[aa_rows].min()), float(w3_s[aa_rows].min()))
        vmax_x = max(float(w2_s[aa_rows].max()), float(w3_s[aa_rows].max()))
        ax.set_xlim(min(-4.2, vmin_x - 1.2), max(6.8, vmax_x + 2.4))
        ax.set_ylim(-0.85, len(aa_rows) - 0.3)
        ax.set_xlabel(r"Centered $w_i(a)$ (nats)", fontsize=6.1, color=SUBINK)
        ax.set_title(sub_title, loc="left", fontsize=6.4, fontweight="bold", color=SUBINK, pad=4)
        ax.grid(axis="x", color=HAIR, lw=0.45)
        if idx_s == 0:
            ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.48), frameon=False, fontsize=5.2, handletextpad=0.2)

    # =========================================================================
    # BOTTOM ROW: B (TPK1 Sparse-J 3D Contact Graph), C1 (J_{169,230}), C2 (Path Integral vs exact exp(tQ))
    # =========================================================================
    n_cand_undir = len(tpk['land']['pair_map']) // 2
    n_act_undir = sum(1 for (a, b), J in tpk['land']['pair_map'].items() if a < b and float(np.linalg.norm(J)) > 1e-8)
    draw_panel_header(
        fig, 0.015, 0.488, "B",
        f"TPK1 active Rung 4 contacts ({n_act_undir:,}/{n_cand_undir:,})",
    )
    draw_panel_header(
        fig, 0.365, 0.488, "C",
        "Charge-inverting 3D contact $J_{169,230}$ (4.5 \u00c5) and exact 3,721\u00d73,721 bridge convergence",
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.05, 0.88, 1.10], wspace=0.36)

    # B: TPK1 Contact Map
    ax_b = fig.add_subplot(gs_bot[0])
    L_tpk = len(tpk["pos1"])
    ii_3d, jj_3d = np.where(
        (dist3d < 12.0)
        & (np.arange(L_tpk)[:, None] < np.arange(L_tpk)[None, :])
        & (np.abs(np.arange(L_tpk)[:, None] - np.arange(L_tpk)[None, :]) > 4)
    )
    ax_b.scatter(jj_3d + 1, ii_3d + 1, s=2.2, color="#CBD5E1", alpha=0.7, marker="s", lw=0, zorder=1, label=r"3D C$\alpha$ < 12 Å")

    act_x, act_y, act_f = [], [], []
    t56_partners = []
    J169_230 = None
    for (a, b), J in tpk["land"]["pair_map"].items():
        if a >= b:
            continue
        fn = float(np.linalg.norm(J))
        if fn <= 1e-8:
            continue
        pa, pb = int(tpk["pos1"][a]), int(tpk["pos1"][b])
        act_x.append(max(pa, pb)); act_y.append(min(pa, pb)); act_f.append(fn)
        if pa == 56 or pb == 56:
            oth = pb if pa == 56 else pa
            t56_partners.append((fn, oth, float(dist3d[pa - 1, pb - 1])))
        if {pa, pb} == {169, 230}:
            J169_230 = J.copy() if pa == 169 else J.T.copy()

    ax_b.scatter(act_x, act_y, s=4.8, color=INDIGO, alpha=0.78, lw=0, zorder=3, label=f"Active R4 ({len(act_f)})")
    ax_b.plot([1, L_tpk], [1, L_tpk], color=HAIR, lw=0.7, zorder=2)
    for _, oth, dang in sorted(t56_partners, reverse=True)[:5]:
        lx, ly = min(56, oth), max(56, oth)
        col_pt = SAGE if dang < 12.0 else TERRA
        ax_b.scatter([lx], [ly], color=col_pt, s=20, edgecolor="white", lw=0.5, zorder=5)
        ax_b.plot([56, lx], [56, ly], color=col_pt, lw=0.65, ls=":", zorder=4)
    # Mark conserved #1 salt bridge Asp54-Arg76 (upper triangle: x=76, y=54) and variable charge-inversion Lys169-Glu230 (x=230, y=169)
    ax_b.scatter([76], [54], color=TERRA, marker="D", s=26, edgecolor="white", lw=0.5, zorder=6)
    ax_b.annotate(
        "Asp54\u2013Arg76\n(conserved #1)",
        xy=(79, 52), xytext=(126, 26),
        fontsize=4.8, fontweight="bold", color=TERRA, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.70, shrinkA=1, shrinkB=2),
        zorder=7,
    )
    d169_230 = float(dist3d[168, 229])
    ax_b.scatter([230], [169], color=OCHRE, marker="*", s=65, edgecolor=INK, lw=0.5, zorder=6)
    ax_b.annotate(
        f"Lys169\u2013Glu230\n({d169_230:.1f} \u00c5)",
        xy=(223, 169), xytext=(10, 165),
        fontsize=5.1, fontweight="bold", color=OCHRE_DK, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=OCHRE_DK, lw=0.75, shrinkA=1, shrinkB=2),
        zorder=7,
    )
    ax_b.text(8, 236, "Lower: Thr56 hub", fontsize=5.3, fontweight="bold", color=SAGE)
    ax_b.set_xlim(1, L_tpk)
    ax_b.set_ylim(L_tpk, 1)
    ax_b.set_xlabel("TPK1 codon", fontsize=6.2, color=SUBINK)
    ax_b.set_ylabel("TPK1 codon", fontsize=6.2, color=SUBINK)
    ax_b.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.01), frameon=False, fontsize=5.1, ncol=2, columnspacing=0.7, handletextpad=0.2)

    # C1: J_{169,230} Sign-Flipping 3D Salt-Bridge Contact Heatmap (4.5 A)
    ax_c1 = fig.add_subplot(gs_bot[1])
    idx169 = int(np.where(tpk["pos1"] == 169)[0][0])
    idx230 = int(np.where(tpk["pos1"] == 230)[0][0])
    obs169 = sorted(set(int(x) for x in tpk["enc_aa"][idx169] if x < 20))
    obs230 = sorted(set(int(x) for x in tpk["enc_aa"][idx230] if x < 20))
    J_sub = J169_230[np.ix_(obs169, obs230)]
    cmap_div = LinearSegmentedColormap.from_list("div_tpk", [TERRA, "#FFFFFF", INDIGO])
    vlim = max(abs(float(J_sub.min())), abs(float(J_sub.max())), 0.16)
    ax_c1.imshow(J_sub, cmap=cmap_div, vmin=-vlim, vmax=vlim, aspect="auto")
    for r_i in range(len(obs169)):
        for c_i in range(len(obs230)):
            val = float(J_sub[r_i, c_i])
            tcol = "white" if abs(val) > 0.56 * vlim else INK
            ax_c1.text(c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=5.5, fontweight="bold", color=tcol)
    wt169_aa = AA_ORDER[int(tpk["enc_aa"][idx169, 0])]
    wt230_aa = AA_ORDER[int(tpk["enc_aa"][idx230, 0])]
    ax_c1.set_xticks(np.arange(len(obs230)))
    ax_c1.set_xticklabels([f"{AA_ORDER[a]}" + ("*" if AA_ORDER[a] == wt230_aa else "") for a in obs230], fontsize=5.8)
    ax_c1.set_yticks(np.arange(len(obs169)))
    ax_c1.set_yticklabels([f"{AA_ORDER[a]}169" + ("*" if AA_ORDER[a] == wt169_aa else "") for a in obs169], fontsize=5.6)
    ax_c1.set_xlabel("Site 230 residue (* = human WT)", fontsize=6.0, color=SUBINK)
    ax_c1.set_title(r"$J_{169,230}(a,b)$ (nats)", loc="left", fontsize=6.4, fontweight="bold", color=SUBINK, pad=4)

    # C2: Hobolth-Stone Uniformization Bridge Convergence to Exact 3,721 x 3,721 exp(t Q_{169,230})
    ax_c2 = fig.add_subplot(gs_bot[2])
    mg = conv["m_grid"]
    ax_c2.axhline(conv["true_delta_mnat"], color=TERRA, ls="--", lw=1.15, zorder=2,
                  label=rf"Exact $3,721{{\times}}3,721$ $\exp(tQ)$ (+{conv['true_delta_mnat']:.1f})")
    ax_c2.axhline(0.0, color=HAIR, lw=0.65, zorder=1)
    ax_c2.fill_between(mg, conv["p16"], conv["p84"], color=INDIGO, alpha=0.15, lw=0, zorder=2, label="Bridge 16–84% spread")
    ax_c2.plot(mg, conv["means"], "-o", color=INDIGO, lw=1.4, ms=4.0, markeredgecolor="white", markeredgewidth=0.5,
               zorder=4, label="Hobolth–Stone bridge mean (Eq. 3)")

    # Mark M = 4 (train), M = 8 (val), and M = 64 (eval)
    for m_mark, txt_m, y_off, va_m in [
        (4, "M=4\n(train)", -34.0, "top"),
        (8, "M=8\n(val)", +24.0, "bottom"),
        (64, "M=64\n(eval)", +24.0, "bottom"),
    ]:
        idx_m = int(np.where(mg == m_mark)[0][0])
        ym = float(conv["means"][idx_m])
        ax_c2.scatter([m_mark], [ym], s=28, facecolor="none", edgecolor=SAGE, lw=1.1, zorder=5)
        ax_c2.annotate(txt_m, xy=(m_mark, ym), xytext=(m_mark, ym + y_off),
                       fontsize=4.8, fontweight="bold", color=SAGE, ha="center", va=va_m,
                       arrowprops=dict(arrowstyle="->", color=SAGE, lw=0.7, shrinkA=1, shrinkB=3))

    ax_c2.text(
        0.98, 0.035,
        f"(K169,E230)\u2192(E169,K230), 4,096 pool: ESS {conv['ess_pct']:.1f}%, err {conv['full_err']:.1e} nats",
        transform=ax_c2.transAxes, fontsize=4.35, color=SUBINK, ha="right",
    )
    ax_c2.set_xscale("log", base=2)
    ax_c2.set_xticks([2, 4, 8, 32, 64, 256, 1024])
    ax_c2.set_xticklabels(["2", "4", "8", "32", "64", "256", "1024"], fontsize=5.3)
    ax_c2.set_xlim(1.6, 1350)
    ax_c2.set_ylim(-14, conv["true_delta_mnat"] + 46.0)
    ax_c2.set_xlabel(r"Sampled uniformization bridges $M$", fontsize=6.0, color=SUBINK)
    ax_c2.set_ylabel(r"Coupled gain $\Delta\log P \times 10^3$ (mnats)", fontsize=5.9, color=SUBINK)
    ax_c2.set_title("Bridge match to coupled matrix exp.", loc="left", fontsize=6.3, fontweight="bold", color=SUBINK, pad=4)
    ax_c2.grid(axis="y", color=HAIR, lw=0.45)
    ax_c2.legend(loc="center right", bbox_to_anchor=(1.0, 0.43), frameon=False, fontsize=4.85, handletextpad=0.3)

    fig.savefig(FIG_DIR / "fig_mechanistic_anatomy.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig_mechanistic_anatomy.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
    print(f"SAVED {FIG_DIR / 'fig_mechanistic_anatomy.pdf'} and .png")


if __name__ == "__main__":
    main()
