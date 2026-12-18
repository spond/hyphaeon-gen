"""Rung 4b: Conserved-Contact Epistatic Completion Pathway.

Provides an explicit alternative pathway alongside Rung 4 (`Sparse-J`) when natural phylogenetic
co-substitutions are sparse or absent (e.g. ultraconserved hydrophobic cores, catalytic pockets,
or host-receptor interfaces where purifying selection prevents either residue from mutating on
the tree, causing `Sparse-J`'s ReLU gate to prune ~60% of 3D contacts).

Components:
  1. Bidirectional, spatially disjoint `ESM-2` masked-marginal contact couplings (`sep >= 2`).
  2. Burial-screened 4-channel physicochemical + WT-anchored one-sided steric overpacking clash.
  3. Optional `--pdb` structure-assisted completion: backbone `N-CA-C-CB` sidechain orientation,
     10 A coordination burial including buried prosthetic `HETATM` chromophores/cofactors
     (`CRO`, `GYS`, `GDP`, `HEM`, `FMN`), homodimer `J_ii` self-contacts, NCS-deduplicated
     directional partner/DNA fields, holo-`ESM-2` marginals, and WT-annihilating 3-body cliques `K_{ijk}`.
  4. Support separation: smooth `pair_map` regularization for variant scoring decoupled from
     discrete `called_support_edges` (which vetoes independently mutating non-comutating sites
     to preserve phylogenetic/viral specificity)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch

from .esm2_priors import load_esm2_650m_context
from .primitives import AA_ORDER, AA_TO_IDX

# Canonical zero-mean, unit-variance 4-channel amino-acid basis [4, 20] in AA_ORDER = "ACDEFGHIKLMNPQRSTVWY":
#   0: net formal charge (pH 7.4), 1: Kyte-Doolittle hydropathy, 2: sidechain volume (A^3), 3: aromaticity
_RAW_CHARGE = np.array([0, 0, -1.0, -1.0, 0, 0, +0.25, 0, +1.0, 0, 0, 0, 0, 0, +1.0, 0, 0, 0, 0, 0], dtype=np.float64)
_RAW_HYDRO = np.array([1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3], dtype=np.float64)
_RAW_VOL = np.array([88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6], dtype=np.float64)
_RAW_AROM = np.array([0, 0, 0, 0, 1.0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0, 1.0], dtype=np.float64)

PHI_PHYSICOCHEM_BASIS = np.stack(
    [
        (_RAW_CHARGE - _RAW_CHARGE.mean()) / np.std(_RAW_CHARGE),
        (_RAW_HYDRO - _RAW_HYDRO.mean()) / np.std(_RAW_HYDRO),
        (_RAW_VOL - _RAW_VOL.mean()) / np.std(_RAW_VOL),
        (_RAW_AROM - _RAW_AROM.mean()) / np.std(_RAW_AROM),
    ],
    axis=0,
)

UNIVERSAL_CONTACT_THETA = np.diag([-1.0, +0.6, -0.4, +0.3])
UNIVERSAL_CONTACT_J = PHI_PHYSICOCHEM_BASIS.T @ UNIVERSAL_CONTACT_THETA @ PHI_PHYSICOCHEM_BASIS

_THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "MSE": "M",
}
_SOLVENT_IGNORE = {"HOH", "WAT", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "ACT", "CL", "NA", "K", "DMS", "TRS"}
_NUCLEIC_RESNAMES = {"DA", "DC", "DG", "DT", "A", "C", "G", "U", "DI", "DU"}
_NUCLEOTIDE_COFACTORS = {"GDP", "GTP", "GNP", "GCP", "ATP", "ADP", "ANP", "FMN", "FAD", "NAD", "NAP"}
_AROMATIC_CHROMOPHORES = {"CRO", "CR2", "GYS", "PIA", "NRQ", "CH6", "NYC", "HEM", "HEC", "RET", "BLA", "CYC", "RFB"}
_PROSTHETIC_HETATM = _NUCLEOTIDE_COFACTORS | _AROMATIC_CHROMOPHORES


def compute_onesided_steric_clash_matrix(
    wt_u: int,
    wt_v: int,
    *,
    tolerance_sd: float = 0.35,
    cap_sd: float = 3.5,
) -> np.ndarray:
    """WT-anchored asymmetric steric overpacking matrix J_steric[20, 20] in exact 4-point zero-WT-marginal gauge:
    0 clash on Small+Small double cavities, >0 compensatory rescue on Large+Small, and <0 clash on Large+Large."""
    v = PHI_PHYSICOCHEM_BASIS[2]
    dv_u = v - float(v[int(wt_u)])
    dv_v = v - float(v[int(wt_v)])
    excess = np.clip(dv_u[:, None] + dv_v[None, :] - float(tolerance_sd), 0.0, float(cap_sd))
    e_raw = -(excess ** 2)
    wu, wv = int(wt_u), int(wt_v)
    return e_raw - e_raw[:, wv : wv + 1] - e_raw[wu : wu + 1, :] + e_raw[wu, wv]


def project_stagewise_frob_residual(j_cand: np.ndarray, j_prev: Optional[np.ndarray]) -> np.ndarray:
    """Subtract the positive collinear Frobenius projection of `j_cand` onto an earlier stage's `j_prev`
    so Rung 4b boosts only the residual unexplained by Rung 4a (`Sparse-J`)."""
    if j_prev is None:
        return j_cand
    denom = float(np.sum(j_prev * j_prev))
    if denom <= 1e-12:
        return j_cand
    coef = float(np.sum(j_cand * j_prev)) / denom
    if coef <= 0.0:
        return j_cand
    return j_cand - min(coef, 1.0) * j_prev


def hoeffding_decompose_coupling(
    j_mat: np.ndarray,
    q_u: Optional[np.ndarray] = None,
    q_v: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Hoeffding / functional ANOVA decomposition `J = P_1^{(q)}(J) + J^{perp_q}` under product
    measure `q_u x q_v` (`sum_b J^{perp_q}[a,b] q_v[b] == 0` and `sum_a q_u[a] J^{perp_q}[a,b] == 0`)."""
    jm = np.asarray(j_mat, dtype=np.float64)
    qu = np.full(20, 0.05, dtype=np.float64) if q_u is None else (np.asarray(q_u, dtype=np.float64) / max(float(np.sum(q_u)), 1e-12))
    qv = np.full(20, 0.05, dtype=np.float64) if q_v is None else (np.asarray(q_v, dtype=np.float64) / max(float(np.sum(q_v)), 1e-12))
    m_u = jm @ qv
    m_v = qu @ jm
    m_0 = float(qu @ m_u)
    p1 = m_u[:, None] + m_v[None, :] - m_0
    return p1, jm - p1


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return float("nan")
    b1u = b1 / n1
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    nv, nw = float(np.linalg.norm(v)), float(np.linalg.norm(w))
    if nv < 1e-8 or nw < 1e-8:
        return float("nan")
    return math.degrees(math.atan2(float(np.dot(np.cross(b1u, v), w)), float(np.dot(v, w))))


def compute_pdb_backbone_ramachandran_and_crowding_potentials(
    pdb_path: Union[str, Path],
    orig_codon_pos_1based: np.ndarray,
    wt_aa_indices: np.ndarray,
) -> np.ndarray:
    """Orthogonal 3D structural base learner `h_struct3d[L, 20]` (zero-mean per site) computed strictly
    from wild-type PDB backbone `(N, CA, C, O)` torsional/H-bond geometry and `5.5 A` all-heavy-atom
    sidechain crowding, with automatic `pLDDT >= 70` (predicted PDBs) / `B-factor <= 85` (experimental PDBs)
    confidence gating so disordered loops never inject spurious dihedral penalties."""
    p = Path(pdb_path)
    pos_arr = np.asarray(orig_codon_pos_1based, dtype=np.int64)
    L = int(pos_arr.size)
    if not p.is_file() or L == 0:
        return np.zeros((L, 20), dtype=np.float64)

    pos_to_idx = {int(pos): i for i, pos in enumerate(pos_arr.tolist())}
    wt_seq = "".join(AA_ORDER[int(a)] for a in wt_aa_indices)

    is_pred_plddt = False
    chain_res_aa: Dict[str, Dict[int, str]] = {}
    bb_atoms: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    ca_bfac: Dict[Tuple[str, int], float] = {}
    heavy_by_chain_res: Dict[Tuple[str, int], List[np.ndarray]] = {}
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("HEADER", "TITLE", "REMARK", "COMPND")):
                up_hdr = line.upper()
                if any(k in up_hdr for k in ("ALPHAFOLD", "ESMFOLD", "OMEGAFOLD", "COLABFOLD", "PLDDT")):
                    is_pred_plddt = True
                continue
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            if line[16].strip() not in ("", "A", "1") or line[26].strip() != "":
                continue
            rname = line[17:20].strip().upper()
            if rname in _SOLVENT_IGNORE:
                continue
            elem = line[76:78].strip().upper() if len(line) >= 78 else ""
            aname = line[12:16].strip().upper()
            if elem == "H" or aname.startswith("H"):
                continue
            cid = line[21].strip() or "A"
            try:
                rseq = int(line[22:26].strip())
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
                bfac = float(line[60:66].strip()) if len(line) >= 66 and line[60:66].strip() else 20.0
            except ValueError:
                continue
            heavy_by_chain_res.setdefault((cid, rseq), []).append(xyz)
            if line.startswith("ATOM  ") and rname in _THREE_TO_ONE:
                if aname == "CA":
                    chain_res_aa.setdefault(cid, {})[rseq] = _THREE_TO_ONE[rname]
                    ca_bfac[(cid, rseq)] = bfac
                if aname in ("N", "CA", "C", "O", "CB"):
                    bb_atoms.setdefault((cid, rseq), {})[aname] = xyz

    best_cid = None
    best_map: Dict[int, int] = {}
    best_score = (-1, 0.0)
    for cid, rmap in chain_res_aa.items():
        rseqs = sorted(rmap.keys())
        if not rseqs:
            continue
        direct = {r: pos_to_idx[r] for r in rseqs if r in pos_to_idx}
        id_d = (sum(1 for r, ii in direct.items() if rmap[r] == wt_seq[ii]) / float(len(direct))) if direct else 0.0
        cm, cc, ci = direct, len(direct), id_d
        if ci < 0.70 or cc < min(15, max(3, L // 4)):
            shifts = {int(pos_arr[iw]) - anc for anc in (rseqs[0], rseqs[len(rseqs) // 2], rseqs[-1]) for iw in range(L) if wt_seq[iw] == rmap[anc]}
            for sh in shifts:
                mp = {r: pos_to_idx[r + sh] for r in rseqs if (r + sh) in pos_to_idx}
                if len(mp) >= min(L, min(15, max(3, L // 4))):
                    ids = sum(1 for r, ii in mp.items() if rmap[r] == wt_seq[ii]) / float(len(mp))
                    if (ids > ci + 0.05) or (abs(ids - ci) <= 0.05 and len(mp) > cc):
                        ci, cc, cm = ids, len(mp), mp
        if (cc, ci) > best_score and ci >= 0.65:
            best_score = (cc, ci)
            best_cid, best_map = cid, cm

    if best_cid is None or not best_map:
        return np.zeros((L, 20), dtype=np.float64)

    chain_b_vals = [v for (c, _), v in ca_bfac.items() if c == best_cid]
    plddt_unit_scale = 100.0 if (is_pred_plddt and chain_b_vals and max(chain_b_vals) <= 1.0) else 1.0

    def _is_confident_res(rseq_q: int) -> bool:
        bf = ca_bfac.get((best_cid, rseq_q), 20.0)
        if is_pred_plddt:
            return (bf * plddt_unit_scale) >= 70.0
        return bf <= 85.0

    all_heavy_pts, all_heavy_rseq = [], []
    for (cid, rseq), pts in heavy_by_chain_res.items():
        if cid == best_cid and _is_confident_res(rseq):
            for pt in pts:
                all_heavy_pts.append(pt)
                all_heavy_rseq.append(rseq)
    heavy_mat = np.stack(all_heavy_pts, axis=0) if all_heavy_pts else np.zeros((0, 3))
    heavy_rseq_arr = np.asarray(all_heavy_rseq, dtype=np.int64)
    oxy_list = [(rseq, ad["O"]) for (cid, rseq), ad in bb_atoms.items() if cid == best_cid and "O" in ad and _is_confident_res(rseq)]

    idx_g, idx_p = AA_TO_IDX["G"], AA_TO_IDX["P"]
    beta_fav = [AA_TO_IDX[c] for c in "VITFYW"]
    beta_branched = [AA_TO_IDX[c] for c in "VITP"]
    v_std = PHI_PHYSICOCHEM_BASIS[2]
    h_3d = np.zeros((L, 20), dtype=np.float64)

    for rseq, ii in best_map.items():
        if not _is_confident_res(rseq):
            continue
        ad = bb_atoms.get((best_cid, rseq), {})
        if not ("N" in ad and "CA" in ad and "C" in ad):
            continue
        n_pt, ca_pt, c_pt = ad["N"], ad["CA"], ad["C"]
        cb_pt = ad.get("CB")
        if cb_pt is None:
            bv, cv = ca_pt - n_pt, c_pt - ca_pt
            bn, cn = bv / max(float(np.linalg.norm(bv)), 1e-8), cv / max(float(np.linalg.norm(cv)), 1e-8)
            an = np.cross(bn, cn)
            an = an / max(float(np.linalg.norm(an)), 1e-8)
            cb_pt = ca_pt - 0.58273431 * bn + 0.56802827 * cn - 0.54067466 * an

        ad_prev = bb_atoms.get((best_cid, rseq - 1), {}) if _is_confident_res(rseq - 1) else {}
        ad_next = bb_atoms.get((best_cid, rseq + 1), {}) if _is_confident_res(rseq + 1) else {}
        phi = _dihedral_deg(ad_prev["C"], n_pt, ca_pt, c_pt) if "C" in ad_prev else float("nan")
        psi = _dihedral_deg(n_pt, ca_pt, c_pt, ad_next["N"]) if "N" in ad_next else float("nan")
        has_nh_hb = any(abs(rseq - ro) >= 3 and float(np.linalg.norm(n_pt - o_pt)) <= 3.45 for ro, o_pt in oxy_list)

        vec = np.zeros(20, dtype=np.float64)
        if math.isfinite(phi) and 38.0 <= phi <= 145.0:
            vec[:] -= 2.2
            vec[beta_branched] -= 0.8
            vec[idx_g] = +0.6
        if math.isfinite(phi):
            if not (-88.0 <= phi <= -40.0):
                vec[idx_p] -= 2.4
            elif has_nh_hb:
                vec[idx_p] -= 2.0
            else:
                vec[idx_p] += 0.7
        elif has_nh_hb:
            vec[idx_p] -= 1.8
        if math.isfinite(phi) and math.isfinite(psi) and (-165.0 <= phi <= -95.0) and (95.0 <= psi <= 175.0) and has_nh_hb:
            vec[beta_fav] += 0.35
            vec[idx_g] -= 0.75
        if len(heavy_mat) > 0:
            nonlocal_m = np.abs(heavy_rseq_arr - rseq) >= 2
            if np.any(nonlocal_m):
                n_crowd = int(np.sum(np.linalg.norm(heavy_mat[nonlocal_m] - cb_pt[None, :], axis=-1) <= 5.5))
                if n_crowd >= 10:
                    dv_exp = np.maximum(0.0, v_std - float(v_std[int(wt_aa_indices[ii])]) - 0.25)
                    vec -= (0.45 * min((n_crowd - 8.0) / 10.0, 1.8)) * (dv_exp * dv_exp)

        vec -= np.mean(vec)
        h_3d[ii] = vec
    return h_3d


@torch.no_grad()
def extract_rung4b_plm_couplings(
    wt_aa: np.ndarray,
    enc_aas: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_feat: np.ndarray,
    device: torch.device,
    *,
    orig_codon_pos_1based: Optional[np.ndarray] = None,
    min_contact_prob: float = 0.25,
    min_seq_sep: int = 2,
    entropy_damp: float = 0.5,
    batch_size: int = 32,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Extract bidirectional symmetrized 0.5*(L_{u->v} + L_{v->u}^T) ESM-2 zero-sum couplings on conserved contacts,
    partitioning partner masks into spatially disjoint color classes (|v1 - v2| >= 8 and C_{v1,v2} < 0.20)."""
    L = int(len(wt_aa))
    pos_1b = np.asarray(orig_codon_pos_1based, dtype=np.int64) if orig_codon_pos_1based is not None else np.arange(1, L + 1, dtype=np.int64)

    aa_ent = np.zeros(L, dtype=np.float64)
    obs_frac = np.zeros(L, dtype=np.float64)
    n_taxa = max(1, int(enc_aas.shape[1]))
    for i in range(L):
        col = enc_aas[i]
        valid = col[col < 20]
        obs_frac[i] = float(len(valid)) / float(n_taxa)
        if len(valid) > 1:
            cnts = np.bincount(valid, minlength=20).astype(np.float64)
            p = cnts[cnts > 0] / float(len(valid))
            aa_ent[i] = float(-np.sum(p * np.log(p)))

    cand_pairs: Dict[Tuple[int, int], float] = {}
    all_cp: Dict[Tuple[int, int], float] = {}
    for idx_e in range(len(edge_src)):
        u, v = int(edge_src[idx_e]), int(edge_dst[idx_e])
        if u == v:
            continue
        u0, v0 = (u, v) if u < v else (v, u)
        cp = float(edge_feat[idx_e, 0])
        if cp > all_cp.get((u0, v0), 0.0):
            all_cp[(u0, v0)] = cp
        if abs(int(pos_1b[v0]) - int(pos_1b[u0])) >= int(min_seq_sep) and cp >= float(min_contact_prob):
            if cp > cand_pairs.get((u0, v0), 0.0):
                cand_pairs[(u0, v0)] = cp

    if not cand_pairs:
        return {}

    dir_targets: Dict[int, List[int]] = {}
    for u0, v0 in sorted(cand_pairs.keys()):
        dir_targets.setdefault(u0, []).append(v0)
        dir_targets.setdefault(v0, []).append(u0)

    esm_ctx = load_esm2_650m_context(device)
    model = esm_ctx["model"]
    bc = esm_ctx["batch_converter"]
    aa_tok_ids = torch.as_tensor(esm_ctx["aa_tok_ids"], dtype=torch.long, device=device)
    mask_idx = esm_ctx["mask_idx"]

    wt_seq = "".join(AA_ORDER[int(a)] for a in wt_aa)
    _, _, wt_tokens = bc([("wt", wt_seq)])
    wt_tokens = wt_tokens.to(device)

    dir_mats: Dict[Tuple[int, int], np.ndarray] = {}
    eff_bs = max(4, min(int(batch_size), (32 * 250 * 250) // max(L * L, 1)))
    for u, vs in sorted(dir_targets.items()):
        color_groups: List[List[int]] = []
        for v_cand in sorted(vs):
            placed = False
            for grp in color_groups:
                if all(
                    abs(v_cand - vp) >= 8 and all_cp.get((min(v_cand, vp), max(v_cand, vp)), 0.0) < 0.20
                    for vp in grp
                ):
                    grp.append(v_cand)
                    placed = True
                    break
            if not placed:
                color_groups.append([v_cand])

        for grp in color_groups:
            rows = wt_tokens.repeat(20, 1)
            rows[:, 1 + u] = aa_tok_ids
            for vp in grp:
                rows[:, 1 + vp] = mask_idx
            logits_chunks = []
            for s0 in range(0, 20, eff_bs):
                e0 = min(20, s0 + eff_bs)
                res = model(rows[s0:e0], repr_layers=[], return_contacts=False)
                logits_chunks.append(res["logits"][:, :, aa_tok_ids].float().cpu())
                del res
            logits_all = torch.cat(logits_chunks, dim=0)
            log_probs = torch.log_softmax(logits_all, dim=-1).numpy().astype(np.float64)
            for vp in grp:
                dir_mats[(u, vp)] = log_probs[:, 1 + vp, :]

    if device.type == "mps":
        torch.mps.empty_cache()

    out_couplings: Dict[Tuple[int, int], np.ndarray] = {}
    for (u0, v0), cp in sorted(cand_pairs.items()):
        m_uv = dir_mats.get((u0, v0))
        m_vu = dir_mats.get((v0, u0))
        if m_uv is None or m_vu is None:
            continue
        raw = 0.5 * (m_uv + m_vu.T)
        j_zs = raw - raw.mean(axis=1, keepdims=True) - raw.mean(axis=0, keepdims=True) + raw.mean()
        cov_w = math.sqrt(max(obs_frac[u0] * obs_frac[v0], 0.0))
        cons_w = cp * cov_w * math.exp(-float(entropy_damp) * (aa_ent[u0] + aa_ent[v0]))
        out_couplings[(u0, v0)] = cons_w * j_zs
    return out_couplings


def compute_anisotropic_burial_pdb_couplings(
    pdb_path: Union[str, Path],
    orig_codon_pos_1based: np.ndarray,
    wt_aa_indices: Optional[np.ndarray] = None,
    *,
    onesided_steric: bool = True,
    steric_kappa: float = 0.45,
    steric_tol_sd: float = 0.35,
) -> Dict[str, object]:
    """Parse backbone N, CA, C, CB coordinates (plus buried prosthetic HETATM chromophores/cofactors),
    automatically resolving domain-vs-UniProt residue offsets, and return `burial`, `orient_map`, and `j_aniso_pairs`."""
    p = Path(pdb_path)
    if not p.is_file():
        raise FileNotFoundError(f"PDB structure file not found: {p}")

    pos_arr = np.asarray(orig_codon_pos_1based, dtype=np.int64)
    L = int(pos_arr.size)
    pos_to_idx = {int(pos): i for i, pos in enumerate(pos_arr.tolist())}
    wt_seq = "".join(AA_ORDER[int(a)] for a in wt_aa_indices) if wt_aa_indices is not None else None

    chain_res_aa: Dict[str, Dict[int, str]] = {}
    bb_atoms: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    prosthetic_pts_by_chain: Dict[str, List[np.ndarray]] = {}
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            is_atom = line.startswith("ATOM  ")
            is_het = line.startswith("HETATM")
            if not (is_atom or is_het):
                continue
            if line[16].strip() not in ("", "A", "1") or line[26].strip() != "":
                continue
            rname = line[17:20].strip().upper()
            cid = line[21].strip() or "A"
            if is_het and rname in _PROSTHETIC_HETATM:
                elem = line[76:78].strip().upper() if len(line) >= 78 else ""
                anm_h = line[12:16].strip().upper()
                if elem != "H" and not anm_h.startswith("H"):
                    try:
                        prosthetic_pts_by_chain.setdefault(cid, []).append(
                            np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
                        )
                    except ValueError:
                        pass
                continue
            if not is_atom or rname not in _THREE_TO_ONE:
                continue
            aname = line[12:16].strip()
            if aname not in ("N", "CA", "C", "CB"):
                continue
            try:
                rseq = int(line[22:26].strip())
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except ValueError:
                continue
            if aname == "CA":
                chain_res_aa.setdefault(cid, {})[rseq] = _THREE_TO_ONE[rname]
            bb_atoms.setdefault((cid, rseq), {})[aname] = xyz

    best_cid = None
    best_map: Dict[int, int] = {}
    best_score = (-1, 0.0)
    for cid, rmap in chain_res_aa.items():
        rseqs = sorted(rmap.keys())
        if not rseqs:
            continue
        direct = {r: pos_to_idx[r] for r in rseqs if r in pos_to_idx}
        id_d = (sum(1 for r, ii in direct.items() if rmap[r] == wt_seq[ii]) / float(len(direct))) if (wt_seq is not None and direct) else (1.0 if direct else 0.0)
        cand_m, cand_cnt, cand_id = direct, len(direct), id_d
        if wt_seq is not None and (cand_id < 0.70 or cand_cnt < min(15, max(3, L // 4))):
            shifts = set()
            for anchor in (rseqs[0], rseqs[len(rseqs) // 2], rseqs[-1]):
                for idx_w in range(L):
                    if wt_seq[idx_w] == rmap[anchor]:
                        shifts.add(int(pos_arr[idx_w]) - anchor)
            for sh in shifts:
                mp = {r: pos_to_idx[r + sh] for r in rseqs if (r + sh) in pos_to_idx}
                if len(mp) >= min(L, min(15, max(3, L // 4))):
                    id_s = sum(1 for r, ii in mp.items() if rmap[r] == wt_seq[ii]) / float(len(mp))
                    if (id_s > cand_id + 0.05) or (abs(id_s - cand_id) <= 0.05 and len(mp) > cand_cnt):
                        cand_id, cand_cnt, cand_m = id_s, len(mp), mp
        if (cand_cnt, cand_id) > best_score and (wt_seq is None or cand_id >= 0.65):
            best_score = (cand_cnt, cand_id)
            best_cid, best_map = cid, cand_m

    ca_xyz = np.full((L, 3), np.nan, dtype=np.float64)
    cb_xyz = np.full((L, 3), np.nan, dtype=np.float64)
    u_vec = np.zeros((L, 3), dtype=np.float64)
    valid = np.zeros(L, dtype=bool)
    if best_cid is not None:
        for rseq, ii in best_map.items():
            ad = bb_atoms.get((best_cid, rseq), {})
            if "CA" not in ad:
                continue
            ca = ad["CA"]
            cb = ad.get("CB")
            if cb is None and "N" in ad and "C" in ad:
                b_v, c_v = ca - ad["N"], ad["C"] - ca
                bn = b_v / max(float(np.linalg.norm(b_v)), 1e-8)
                cn = c_v / max(float(np.linalg.norm(c_v)), 1e-8)
                an = np.cross(bn, cn)
                an = an / max(float(np.linalg.norm(an)), 1e-8)
                cb = ca - 0.58273431 * bn + 0.56802827 * cn - 0.54067466 * an
            if cb is None:
                cb = ca
            ca_xyz[ii], cb_xyz[ii] = ca, cb
            dv = cb - ca
            dn = float(np.linalg.norm(dv))
            if dn > 1e-6:
                u_vec[ii] = dv / dn
            valid[ii] = True

    burial = np.zeros(L, dtype=np.float64)
    orient_map = np.zeros((L, L), dtype=np.float32)
    j_aniso: Dict[Tuple[int, int], np.ndarray] = {}
    if int(np.sum(valid)) < 2:
        return {"burial": burial, "orient_map": orient_map, "j_aniso_pairs": j_aniso}

    v_idx = np.flatnonzero(valid)
    pts = cb_xyz[v_idx]
    dmat_v = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    coord = np.sum((dmat_v > 0.1) & (dmat_v <= 10.0), axis=1).astype(np.float64)
    prosthetic_all = prosthetic_pts_by_chain.get(best_cid, []) if best_cid is not None else []
    if not prosthetic_all:
        prosthetic_all = [arr for arr_l in prosthetic_pts_by_chain.values() for arr in arr_l]
    if prosthetic_all:
        p_pts = np.stack(prosthetic_all, axis=0)
        d_het = np.linalg.norm(pts[:, None, :] - p_pts[None, :, :], axis=-1)
        min_d_het = np.min(d_het, axis=1)
        het_equiv = np.sum(d_het <= 8.5, axis=1).astype(np.float64) / 3.0
        coord = coord + np.where(min_d_het <= 8.5, het_equiv, 0.0)
    burial[v_idx] = np.clip(coord / 16.0, 0.0, 1.0)

    m_chg = np.outer(PHI_PHYSICOCHEM_BASIS[0], PHI_PHYSICOCHEM_BASIS[0])
    m_pack_no_vol = +0.6 * np.outer(PHI_PHYSICOCHEM_BASIS[1], PHI_PHYSICOCHEM_BASIS[1]) + 0.3 * np.outer(PHI_PHYSICOCHEM_BASIS[3], PHI_PHYSICOCHEM_BASIS[3])
    m_pack_sym = m_pack_no_vol - 0.4 * np.outer(PHI_PHYSICOCHEM_BASIS[2], PHI_PHYSICOCHEM_BASIS[2])

    for a_i in range(len(v_idx)):
        i = int(v_idx[a_i])
        for b_i in range(a_i + 1, len(v_idx)):
            j = int(v_idx[b_i])
            dij = float(dmat_v[a_i, b_i])
            if dij > 10.5 or dij < 1e-6:
                continue
            rij = (cb_xyz[j] - cb_xyz[i]) / dij
            has_u = (np.linalg.norm(u_vec[i]) > 0.5) and (np.linalg.norm(u_vec[j]) > 0.5)
            g_or = 1.0 / (1.0 + math.exp(-float(np.clip(2.5 * float(np.dot(u_vec[i], rij) - np.dot(u_vec[j], rij)), -40.0, 40.0)))) if has_u else 0.5
            orient_map[i, j] = orient_map[j, i] = float(g_or)
            c_pack = 1.0 / (1.0 + math.exp(float(np.clip((dij - 7.0) / 1.2, -40.0, 40.0))))
            c_elec = 1.0 / (1.0 + math.exp(float(np.clip((dij - 8.5) / 1.5, -40.0, 40.0))))
            w_pack = g_or * c_pack * (0.25 + 0.75 * 0.5 * (burial[i] + burial[j]))
            w_elec = g_or * c_elec * (0.35 + 0.65 * burial[i] * burial[j])
            if w_pack >= 0.05 or w_elec >= 0.05:
                if onesided_steric and wt_aa_indices is not None:
                    j_st = compute_onesided_steric_clash_matrix(int(wt_aa_indices[i]), int(wt_aa_indices[j]), tolerance_sd=float(steric_tol_sd))
                    j_aniso[(i, j)] = -w_elec * m_chg + w_pack * (m_pack_no_vol + float(steric_kappa) * j_st)
                else:
                    j_aniso[(i, j)] = -w_elec * m_chg + w_pack * m_pack_sym
    return {"burial": burial, "orient_map": orient_map, "j_aniso_pairs": j_aniso}


def parse_pdb_homodimer_and_directional_partner(
    pdb_path: Union[str, Path],
    orig_codon_pos_1based: np.ndarray,
    wt_aa_indices: np.ndarray,
    *,
    cutoff_angstrom: float = 6.5,
    sharpness_angstrom: float = 1.2,
) -> Dict[str, object]:
    """Extract homodimer self-contacts J_ii, cross-subunit pairs, NCS-deduplicated directional partner/DNA/chromophore
    fields, and closest heteromeric partner sequence for holo-ESM2."""
    p = Path(pdb_path)
    if not p.is_file():
        raise FileNotFoundError(f"PDB structure file not found: {p}")

    pos_arr = np.asarray(orig_codon_pos_1based, dtype=np.int64)
    L = int(pos_arr.size)
    pos_to_idx = {int(pos): i for i, pos in enumerate(pos_arr.tolist())}
    wt_seq = "".join(AA_ORDER[int(a)] for a in wt_aa_indices)

    chain_residues: Dict[str, Dict[int, str]] = {}
    residue_atoms: Dict[Tuple[str, int, str], List[np.ndarray]] = {}
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            if line[16].strip() not in ("", "A", "1") or line[26].strip() != "":
                continue
            resname = line[17:20].strip().upper()
            if resname in _SOLVENT_IGNORE:
                continue
            elem = line[76:78].strip().upper() if len(line) >= 78 else ""
            aname = line[12:16].strip().upper()
            if elem == "H" or aname.startswith("H"):
                continue
            cid = line[21].strip() or "A"
            try:
                rseq = int(line[22:26].strip())
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except ValueError:
                continue
            if line.startswith("ATOM  ") and resname in _THREE_TO_ONE:
                chain_residues.setdefault(cid, {})[rseq] = _THREE_TO_ONE[resname]
            residue_atoms.setdefault((cid, rseq, resname), []).append(xyz)

    focal_chains: Set[str] = set()
    chain_offset_to_site: Dict[str, Dict[int, int]] = {}
    for cid, rmap in chain_residues.items():
        rseqs = sorted(rmap.keys())
        if not rseqs:
            continue
        direct = {r: pos_to_idx[r] for r in rseqs if r in pos_to_idx}
        best_cnt = len(direct)
        best_id = sum(1 for r, ii in direct.items() if rmap[r] == wt_seq[ii]) / float(len(direct)) if direct else 0.0
        best_map = direct
        if best_id < 0.70 or best_cnt < min(15, max(3, L // 5)):
            shifts = set()
            for anc in (rseqs[0], rseqs[len(rseqs) // 2], rseqs[-1]):
                for iw in range(L):
                    if wt_seq[iw] == rmap[anc]:
                        shifts.add(int(pos_arr[iw]) - anc)
            for sh in shifts:
                mp = {r: pos_to_idx[r + sh] for r in rseqs if (r + sh) in pos_to_idx}
                if len(mp) >= min(L, min(15, max(3, L // 4))):
                    id_s = sum(1 for r, ii in mp.items() if rmap[r] == wt_seq[ii]) / float(len(mp))
                    if (id_s > best_id + 0.05) or (abs(id_s - best_id) <= 0.05 and len(mp) > best_cnt):
                        best_id, best_cnt, best_map = id_s, len(mp), mp
        if best_cnt >= min(L, min(15, max(3, L // 5))) and best_id >= 0.75:
            focal_chains.add(cid)
            chain_offset_to_site[cid] = best_map

    h_partner = np.zeros((L, 20), dtype=np.float64)
    j_homo_diag = np.zeros((L, 20), dtype=np.float64)
    j_homo_pairs: Dict[Tuple[int, int], np.ndarray] = {}
    if not focal_chains:
        return {"h_partner_dir": h_partner, "j_homodimer_diag": j_homo_diag, "j_homodimer_pairs": j_homo_pairs, "partner_protein_seq": None}

    primary_focal = max(sorted(focal_chains), key=lambda c: len(chain_offset_to_site.get(c, {})))
    focal_pts_by_site: List[Optional[np.ndarray]] = [None] * L
    for (cid, rseq, rname), pts in residue_atoms.items():
        if cid == primary_focal and rname in _THREE_TO_ONE:
            ii = chain_offset_to_site[primary_focal].get(rseq)
            if ii is not None:
                focal_pts_by_site[ii] = np.stack(pts, axis=0)

    diag_ucj = np.diag(UNIVERSAL_CONTACT_J).copy()
    diag_ucj -= np.mean(diag_ucj)
    for oc in [c for c in sorted(focal_chains) if c != primary_focal]:
        other_by_site: Dict[int, np.ndarray] = {}
        for (cid, rseq, rname), pts in residue_atoms.items():
            if cid == oc and rname in _THREE_TO_ONE:
                jj = chain_offset_to_site[oc].get(rseq)
                if jj is not None:
                    other_by_site[jj] = np.stack(pts, axis=0)
        n_close = 0
        close_dists: List[Tuple[int, int, float]] = []
        for i in range(L):
            pi = focal_pts_by_site[i]
            if pi is None:
                continue
            for j, pj in other_by_site.items():
                d_ij = float(np.min(np.linalg.norm(pi[:, None, :] - pj[None, :, :], axis=-1)))
                if d_ij < 5.5:
                    n_close += 1
                if d_ij < 9.5:
                    close_dists.append((i, j, d_ij))
        if n_close >= 5:
            for i, j, d_ij in close_dists:
                c_ij = 1.0 / (1.0 + math.exp(float(np.clip((d_ij - cutoff_angstrom) / sharpness_angstrom, -40.0, 40.0))))
                if i == j and c_ij >= 0.10:
                    j_homo_diag[i] += c_ij * diag_ucj
                elif i != j and c_ij >= 0.20:
                    u0, v0 = (i, j) if i < j else (j, i)
                    j_homo_pairs[(u0, v0)] = j_homo_pairs.get((u0, v0), np.zeros((20, 20))) + 0.5 * c_ij * UNIVERSAL_CONTACT_J

    pf_all = [x for x in focal_pts_by_site if x is not None]
    pf_pts = np.concatenate(pf_all, axis=0) if pf_all else np.zeros((0, 3))
    nonfocal_prot = [c for c in sorted(chain_residues.keys()) if c not in focal_chains]
    keep_partner_chains: Set[str] = set()
    best_partner_seq: Optional[str] = None
    best_partner_contacts = 0
    if nonfocal_prot and len(pf_pts) > 0:
        seq_groups: Dict[str, List[str]] = {}
        for pc in nonfocal_prot:
            rmap = chain_residues[pc]
            sig = "".join(rmap[k] for k in sorted(rmap.keys()))
            placed = False
            for ksig in seq_groups:
                a_s, b_s = (sig, ksig) if len(sig) <= len(ksig) else (ksig, sig)
                if len(a_s) >= 10 and a_s in b_s:
                    seq_groups[ksig].append(pc)
                    placed = True
                    break
            if not placed:
                seq_groups[sig] = [pc]
        for _, grp in seq_groups.items():
            best_pc = max(
                grp,
                key=lambda pc: sum(
                    1
                    for (cid, _, _), pts in residue_atoms.items()
                    if cid == pc and float(np.min(np.linalg.norm(pf_pts[:, None, :] - np.stack(pts)[None, :, :], axis=-1))) < 8.0
                ),
            )
            n_ct = sum(
                1
                for (cid, _, _), pts in residue_atoms.items()
                if cid == best_pc and float(np.min(np.linalg.norm(pf_pts[:, None, :] - np.stack(pts)[None, :, :], axis=-1))) < 8.0
            )
            if n_ct >= 3:
                keep_partner_chains.add(best_pc)
                if n_ct > best_partner_contacts:
                    best_partner_contacts = n_ct
                    rmap_b = chain_residues[best_pc]
                    best_partner_seq = "".join(rmap_b[k] for k in sorted(rmap_b.keys()))

    phi_dna = np.array([-1.6, -1.0, +0.4, +0.8], dtype=np.float64)
    phi_gdp = np.array([-1.4, -0.6, +0.5, +1.0], dtype=np.float64)
    phi_chr = np.array([-0.2, +0.5, +0.9, +1.5], dtype=np.float64)
    partner_items: List[Tuple[np.ndarray, np.ndarray]] = []
    for (cid, _, rname), pts in residue_atoms.items():
        arr = np.stack(pts, axis=0)
        if cid in keep_partner_chains and rname in _THREE_TO_ONE:
            partner_items.append((arr, PHI_PHYSICOCHEM_BASIS[:, AA_TO_IDX[_THREE_TO_ONE[rname]]]))
        elif cid not in focal_chains and rname in _NUCLEIC_RESNAMES:
            partner_items.append((arr, phi_dna))
        elif cid == primary_focal and rname in _NUCLEOTIDE_COFACTORS:
            partner_items.append((arr, phi_gdp))
        elif (cid == primary_focal or len(pf_pts) > 0) and rname in _AROMATIC_CHROMOPHORES:
            if cid == primary_focal or float(np.min(np.linalg.norm(pf_pts[:, None, :] - arr[None, :, :], axis=-1))) < 6.0:
                partner_items.append((arr, phi_chr))

    if partner_items:
        for i in range(L):
            pi = focal_pts_by_site[i]
            if pi is None:
                continue
            phi_acc = np.zeros(4, dtype=np.float64)
            for p_arr, phi_p in partner_items:
                dp = float(np.min(np.linalg.norm(pi[:, None, :] - p_arr[None, :, :], axis=-1)))
                if dp < cutoff_angstrom + 3.0 * sharpness_angstrom:
                    c_ip = 1.0 / (1.0 + math.exp(float(np.clip((dp - cutoff_angstrom) / sharpness_angstrom, -40.0, 40.0))))
                    phi_acc += c_ip * (UNIVERSAL_CONTACT_THETA @ phi_p)
            if float(np.linalg.norm(phi_acc)) > 1e-8:
                vec = PHI_PHYSICOCHEM_BASIS.T @ phi_acc
                vec -= np.mean(vec)
                h_partner[i] = vec

    return {
        "h_partner_dir": h_partner,
        "j_homodimer_diag": j_homo_diag,
        "j_homodimer_pairs": j_homo_pairs,
        "partner_protein_seq": best_partner_seq,
    }


@torch.no_grad()
def extract_holo_complex_esm2_logp(
    wt_aa: np.ndarray,
    partner_seq: str,
    device: torch.device,
    linker_len: int = 25,
) -> np.ndarray:
    """Compute 6-strided ESM-2 masked marginals [L, 20] on `focal_wt + 'G'*linker_len + partner_seq`."""
    L = len(wt_aa)
    wt_seq = "".join(AA_ORDER[int(a)] for a in wt_aa)
    holo_seq = wt_seq + ("G" * int(linker_len)) + str(partner_seq)

    esm_ctx = load_esm2_650m_context(device)
    model = esm_ctx["model"]
    bc = esm_ctx["batch_converter"]
    aa_tok_ids = torch.as_tensor(esm_ctx["aa_tok_ids"], dtype=torch.long, device=device)
    mask_idx = esm_ctx["mask_idx"]

    _, _, base_toks = bc([("holo", holo_seq)])
    batch = base_toks.repeat(6, 1).clone()
    for offset in range(6):
        if offset < L:
            pos_idx = torch.arange(offset, L, 6, dtype=torch.long)
            batch[offset, 1 + pos_idx] = mask_idx
    batch = batch.to(device)
    out_buf = torch.zeros((L, 20), dtype=torch.float32, device=device)
    for s in range(0, 6, 3):
        e = min(6, s + 3)
        res = model(batch[s:e], repr_layers=[], return_contacts=False)
        logits_aa = res["logits"].index_select(-1, aa_tok_ids).float()
        for bi, offset in enumerate(range(s, e)):
            if offset < L:
                pos_idx = torch.arange(offset, L, 6, device=device)
                out_buf[pos_idx] = torch.log_softmax(logits_aa[bi, 1 + pos_idx, :], dim=-1)
        del res, logits_aa
    if device.type == "mps":
        torch.mps.empty_cache()
    lp = out_buf.cpu().numpy().astype(np.float64)
    lp -= lp.mean(axis=-1, keepdims=True)
    return lp


@torch.no_grad()
def extract_wt_annihilating_3body_clique_tensors(
    wt_aa: np.ndarray,
    clique_sites_0b: List[int],
    device: torch.device,
    *,
    partner_seq: Optional[str] = None,
    linker_len: int = 25,
    flank_window: int = 64,
    batch_size: int = 64,
) -> Dict[Tuple[int, int, int], np.ndarray]:
    """Extract exact S_3-symmetrized, WT-annihilating 3-body interaction tensors K_{ijk}[20, 20, 20]
    on dense combinatorial cliques S (3 <= |S| <= 6), keeping k=1 and k=2 identically unchanged (0.0)."""
    sites = sorted(set(int(s) for s in clique_sites_0b))
    if len(sites) < 3 or len(sites) > 6:
        return {}

    L = len(wt_aa)
    w_start = max(0, sites[0] - int(flank_window))
    w_end = min(L, sites[-1] + int(flank_window) + 1)
    sub_seq = "".join(AA_ORDER[int(a)] for a in wt_aa[w_start:w_end])
    if partner_seq:
        sub_seq = sub_seq + ("G" * int(linker_len)) + str(partner_seq)
    local_sites = [s - w_start for s in sites]

    esm_ctx = load_esm2_650m_context(device)
    model = esm_ctx["model"]
    bc = esm_ctx["batch_converter"]
    aa_tok_ids = torch.as_tensor(esm_ctx["aa_tok_ids"], dtype=torch.long, device=device)
    mask_idx = esm_ctx["mask_idx"]

    _, _, base_toks = bc([("sub", sub_seq)])
    base_toks = base_toks.to(device)
    grid_a = aa_tok_ids.repeat_interleave(20)
    grid_b = aa_tok_ids.tile(20)

    n_s = len(sites)
    triples = [(a_i, b_i, c_i) for a_i in range(n_s) for b_i in range(a_i + 1, n_s) for c_i in range(b_i + 1, n_s)]
    out_tensors: Dict[Tuple[int, int, int], np.ndarray] = {}
    eff_bs = max(8, min(int(batch_size), (64 * 145 * 145) // max(len(sub_seq) * len(sub_seq), 1)))

    def _cond_pair_to_third(loc_u: int, loc_v: int, loc_w: int) -> np.ndarray:
        rows = base_toks.repeat(400, 1)
        rows[:, 1 + loc_u] = grid_a
        rows[:, 1 + loc_v] = grid_b
        rows[:, 1 + loc_w] = mask_idx
        buf = np.zeros((400, 20), dtype=np.float64)
        for s0 in range(0, 400, eff_bs):
            e0 = min(400, s0 + eff_bs)
            res = model(rows[s0:e0], repr_layers=[], return_contacts=False)
            logits_w = res["logits"][:, 1 + loc_w, :].index_select(-1, aa_tok_ids).float()
            buf[s0:e0] = torch.log_softmax(logits_w, dim=-1).cpu().numpy().astype(np.float64)
            del res, logits_w
        return buf.reshape(20, 20, 20)

    for ia, ib, ic in triples:
        gi, gj, gk = sites[ia], sites[ib], sites[ic]
        li, lj, lk = local_sites[ia], local_sites[ib], local_sites[ic]
        t_ijk = _cond_pair_to_third(li, lj, lk)
        t_ikj = np.transpose(_cond_pair_to_third(li, lk, lj), (0, 2, 1))
        t_jki = np.transpose(_cond_pair_to_third(lj, lk, li), (2, 0, 1))
        k_sym = (t_ijk + t_ikj + t_jki) / 3.0
        wi, wj, wk = int(wt_aa[gi]), int(wt_aa[gj]), int(wt_aa[gk])
        out_tensors[(gi, gj, gk)] = (
            k_sym
            - k_sym[wi : wi + 1, :, :]
            - k_sym[:, wj : wj + 1, :]
            - k_sym[:, :, wk : wk + 1]
            + k_sym[wi : wi + 1, wj : wj + 1, :]
            + k_sym[wi : wi + 1, :, wk : wk + 1]
            + k_sym[:, wj : wj + 1, wk : wk + 1]
            - k_sym[wi, wj, wk]
        )

    if device.type == "mps":
        torch.mps.empty_cache()
    return out_tensors


def score_3body_clique_ddE(
    k3_map: Dict[Tuple[int, int, int], np.ndarray],
    mut_sites_0b: List[int],
    mut_aas: List[int],
) -> float:
    """Evaluate sum_{i < j < k in mut} K_{ijk}[b_i, b_j, b_k] on a variant of depth >= 3."""
    if not k3_map or len(mut_sites_0b) < 3:
        return 0.0
    pairs = sorted(zip((int(s) for s in mut_sites_0b), (int(a) for a in mut_aas)), key=lambda x: x[0])
    m_len = len(pairs)
    tot = 0.0
    for a_i in range(m_len - 2):
        u1, b1 = pairs[a_i]
        for b_i in range(a_i + 1, m_len - 1):
            u2, b2 = pairs[b_i]
            for c_i in range(b_i + 1, m_len):
                u3, b3 = pairs[c_i]
                kt = k3_map.get((u1, u2, u3))
                if kt is not None:
                    tot += float(kt[b1, b2, b3])
    return tot


def apply_rung4b_pathway(
    bundle: dict,
    es_p: np.ndarray,
    ed_p: np.ndarray,
    ef_p: np.ndarray,
    land_state: dict,
    fitch_fn,
    device: torch.device,
    *,
    rung4b: bool = False,
    pdb_path: Optional[Union[str, Path]] = None,
    plm_contact_scale: Optional[float] = None,
    physicochem_contact_scale: Optional[float] = None,
    anisotropic_pdb_scale: Optional[float] = None,
    holo_pdb_scale: Optional[float] = None,
    branch_indep_veto_gamma: Optional[float] = None,
    contact_call_min_prob: float = 0.65,
) -> dict:
    """Apply Rung 4b conserved-contact completion pathway in-place on `land_state` when phylogenetic
    co-substitutions are sparse, returning metadata describing active Rung 4a vs Rung 4b edges."""
    sc_plm = float(0.25 if (rung4b and plm_contact_scale is None) else (plm_contact_scale or 0.0))
    sc_phy = float(0.15 if (rung4b and physicochem_contact_scale is None) else (physicochem_contact_scale or 0.0))
    sc_ani = float(0.20 if (rung4b and pdb_path is not None and anisotropic_pdb_scale is None) else (anisotropic_pdb_scale or 0.0))
    sc_hol = float(0.25 if (rung4b and pdb_path is not None and holo_pdb_scale is None) else (holo_pdb_scale or 0.0))
    veto_g = float(0.50 if (rung4b and branch_indep_veto_gamma is None) else (branch_indep_veto_gamma or 0.0))

    for pname, pval in (
        ("plm_contact_scale", sc_plm),
        ("physicochem_contact_scale", sc_phy),
        ("anisotropic_pdb_scale", sc_ani),
        ("holo_pdb_scale", sc_hol),
        ("branch_indep_veto_gamma", veto_g),
    ):
        if not math.isfinite(pval) or pval < 0.0:
            raise ValueError(f"{pname} must be finite and >= 0.0, got {pval!r}.")
    cc_prob = float(contact_call_min_prob)
    if not math.isfinite(cc_prob) or not (0.0 <= cc_prob <= 1.0):
        raise ValueError(f"contact_call_min_prob must lie in [0.0, 1.0], got {contact_call_min_prob!r}.")

    L = int(land_state["L"])
    pos_1b = bundle["orig_codon_pos_1based"]
    aas = bundle["enc_aas"].astype(np.int64)
    ref_aa = land_state["ref_complete_aa"]
    pair_map = land_state["pair_map"]
    nbrs = land_state["nbrs"]
    alpha_sym_map = land_state["alpha_sym_map"]
    edge_meta_map = land_state["edge_meta_map"]
    rank_r = int(land_state["rank_r"])

    base_pair_map = {k: v.copy() for k, v in pair_map.items()}
    called_support_edges: Set[Tuple[int, int]] = {(i, j) for (i, j) in pair_map if i < j}
    edge_support_source: Dict[Tuple[int, int], str] = {e: "rung4a_phylo_sparsej" for e in called_support_edges}

    is_active = (sc_plm > 0.0) or (sc_phy > 0.0) or (pdb_path is not None and (sc_ani > 0.0 or sc_hol > 0.0))
    if not is_active:
        land_state["base_pair_map"] = base_pair_map
        land_state["called_support_edges"] = called_support_edges
        land_state["edge_support_source"] = edge_support_source
        return {"rung4b_active": False, "n_rung4a_edges": len(called_support_edges), "n_rung4b_called_edges": 0}

    k4_feat_lookup: Dict[Tuple[int, int], np.ndarray] = {}
    cand_cp: Dict[Tuple[int, int], float] = {}
    deg_cp = np.zeros(L, dtype=np.float64)
    for idx_k in range(len(es_p)):
        uk, vk = int(es_p[idx_k]), int(ed_p[idx_k])
        if uk < vk:
            k4_feat_lookup[(uk, vk)] = ef_p[idx_k].copy()
            cp_v = max(float(ef_p[idx_k, 0]), 0.0)
            cand_cp[(uk, vk)] = max(cand_cp.get((uk, vk), 0.0), cp_v)
            deg_cp[uk] += cp_v
            deg_cp[vk] += cp_v
    seq_burial = np.clip(deg_cp / 4.0, 0.0, 1.0)

    mut_mask, parent_bidx = fitch_fn(bundle["tree_root"], bundle["taxa"], aas)
    n_mut_br = mut_mask.sum(axis=1)
    has_p = parent_bidx >= 0
    safe_p = np.maximum(parent_bidx, 0)

    def _has_comut(u0: int, v0: int) -> bool:
        if mut_mask.shape[1] == 0:
            return False
        mi, mj = mut_mask[u0], mut_mask[v0]
        return bool(np.any((mi & mj) | (has_p & mi & mj[safe_p]) | (has_p & mj & mi[safe_p])))

    def _veto_w(u0: int, v0: int) -> float:
        if veto_g <= 0.0 or _has_comut(u0, v0):
            return 1.0
        return math.exp(-veto_g * float(min(int(n_mut_br[u0]), int(n_mut_br[v0]))))

    def _accum_edge(u0: int, v0: int, j_delta: np.ndarray):
        if (u0, v0) in pair_map:
            j_new = pair_map[(u0, v0)] + j_delta
            pair_map[(u0, v0)] = j_new
            pair_map[(v0, u0)] = j_new.T
            nbrs[u0] = [(jj, j_new if jj == v0 else jm) for jj, jm in nbrs[u0]]
            nbrs[v0] = [(jj, j_new.T if jj == u0 else jm) for jj, jm in nbrs[v0]]
        else:
            pair_map[(u0, v0)] = j_delta
            pair_map[(v0, u0)] = j_delta.T
            nbrs[u0].append((v0, j_delta))
            nbrs[v0].append((u0, j_delta.T))
            alpha_sym_map.setdefault((u0, v0), np.zeros(rank_r, dtype=np.float64))
            edge_meta_map.setdefault((u0, v0), k4_feat_lookup.get((u0, v0), np.zeros(6, dtype=np.float32)))
            edge_support_source.setdefault((u0, v0), "continuous_prior_only")

    j4b_accum: Dict[Tuple[int, int], np.ndarray] = {}
    if sc_plm > 0.0:
        plm_j = extract_rung4b_plm_couplings(ref_aa, aas, es_p, ed_p, ef_p, device, orig_codon_pos_1based=pos_1b)
        for (u0, v0), jm in sorted(plm_j.items()):
            j4b_accum[(u0, v0)] = j4b_accum.get((u0, v0), np.zeros((20, 20))) + sc_plm * _veto_w(u0, v0) * jm

    if pdb_path is not None and sc_ani > 0.0:
        aniso = compute_anisotropic_burial_pdb_couplings(pdb_path, pos_1b, wt_aa_indices=ref_aa, onesided_steric=True)
        for (u0, v0), jm_a in sorted(aniso["j_aniso_pairs"].items()):
            j4b_accum[(u0, v0)] = j4b_accum.get((u0, v0), np.zeros((20, 20))) + sc_ani * jm_a
            if abs(int(pos_1b[v0]) - int(pos_1b[u0])) >= 5 and (u0, v0) not in called_support_edges:
                unrefuted = _has_comut(u0, v0) or (min(int(n_mut_br[u0]), int(n_mut_br[v0])) <= 1)
                if unrefuted and float(np.linalg.norm(jm_a)) >= 0.35:
                    called_support_edges.add((u0, v0))
                    edge_support_source[(u0, v0)] = "rung4b_conserved_contact"
    elif sc_phy > 0.0:
        m_chg = np.outer(PHI_PHYSICOCHEM_BASIS[0], PHI_PHYSICOCHEM_BASIS[0])
        m_pack_nv = +0.6 * np.outer(PHI_PHYSICOCHEM_BASIS[1], PHI_PHYSICOCHEM_BASIS[1]) + 0.3 * np.outer(PHI_PHYSICOCHEM_BASIS[3], PHI_PHYSICOCHEM_BASIS[3])
        for (u0, v0), cp_v in sorted(cand_cp.items()):
            if cp_v < 0.15:
                continue
            vw = _veto_w(u0, v0)
            w_p = sc_phy * vw * cp_v * (0.35 + 0.65 * 0.5 * (seq_burial[u0] + seq_burial[v0]))
            w_e = sc_phy * vw * cp_v * (0.35 + 0.65 * seq_burial[u0] * seq_burial[v0])
            j_st = compute_onesided_steric_clash_matrix(int(ref_aa[u0]), int(ref_aa[v0]), tolerance_sd=0.35)
            j4b_accum[(u0, v0)] = j4b_accum.get((u0, v0), np.zeros((20, 20))) + (-w_e * m_chg + w_p * (m_pack_nv + 0.45 * j_st))
            if cp_v >= cc_prob and abs(int(pos_1b[v0]) - int(pos_1b[u0])) >= 5 and (u0, v0) not in called_support_edges:
                if _has_comut(u0, v0) or (min(int(n_mut_br[u0]), int(n_mut_br[v0])) <= 1):
                    called_support_edges.add((u0, v0))
                    edge_support_source[(u0, v0)] = "rung4b_conserved_contact"

    # Hoeffding ANOVA orthogonalization (nu_1 = 0.80, nu_2 = 1.35) + stagewise Rung-4a Frobenius residual projection:
    for (u0, v0), jb_raw in sorted(j4b_accum.items()):
        p1, j_perp = hoeffding_decompose_coupling(jb_raw)
        jb_res = project_stagewise_frob_residual(0.80 * p1 + 1.35 * j_perp, base_pair_map.get((u0, v0)))
        _accum_edge(u0, v0, jb_res)

    if pdb_path is not None and sc_hol > 0.0:
        hd = parse_pdb_homodimer_and_directional_partner(pdb_path, pos_1b, ref_aa)
        h_3d = compute_pdb_backbone_ramachandran_and_crowding_potentials(pdb_path, pos_1b, ref_aa)
        sc_3d = 2.0 * sc_hol  # 0.50 default when sc_hol == 0.25
        beta_0 = max(float(land_state.get("beta_0", 0.8409375)), 1e-6)
        land_state["w_r4_unary"] = land_state["w_r4_unary"] + sc_hol * (hd["h_partner_dir"] + hd["j_homodimer_diag"]) + sc_3d * h_3d
        for (u0, v0), j_h in sorted(hd["j_homodimer_pairs"].items()):
            _accum_edge(u0, v0, sc_hol * j_h)
        if hd["partner_protein_seq"]:
            w_holo = extract_holo_complex_esm2_logp(ref_aa, hd["partner_protein_seq"], device)
            land_state["w_esm"] = 0.50 * land_state["w_esm"] + 0.50 * w_holo + (sc_3d / beta_0) * h_3d
        else:
            land_state["w_esm"] = land_state["w_esm"] + (sc_3d / beta_0) * h_3d

    land_state["base_pair_map"] = base_pair_map
    land_state["called_support_edges"] = called_support_edges
    land_state["edge_support_source"] = edge_support_source
    n_r4a = sum(1 for v in edge_support_source.values() if v == "rung4a_phylo_sparsej")
    n_r4b = sum(1 for v in edge_support_source.values() if v == "rung4b_conserved_contact")
    return {
        "rung4b_active": True,
        "pdb_used": str(pdb_path) if pdb_path is not None else None,
        "plm_contact_scale": sc_plm,
        "physicochem_contact_scale": sc_phy,
        "anisotropic_pdb_scale": sc_ani,
        "holo_pdb_scale": sc_hol,
        "branch_indep_veto_gamma": veto_g,
        "n_rung4a_edges": n_r4a,
        "n_rung4b_called_edges": n_r4b,
        "n_continuous_prior_edges": len(edge_meta_map) - (n_r4a + n_r4b),
    }

