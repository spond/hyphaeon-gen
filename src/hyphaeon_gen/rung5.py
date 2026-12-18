"""Rung 5: ACL Empirical-Bayes & Assay Observation Layer.

Maps evolutionary fixation energy `Delta E` from Rung 4 (`Sparse-J`) + Rung 4b (conserved-contact
completion) to laboratory deep mutational scanning (DMS) phenotypes via:
  1. ACL inverse-Simpson phylogenetic effective sample size `N_{eff,i} * H_{ACL,i}` + conserved
     surface-exposure shrinkage between `K=4 ESM-2` and global `Rung 4/4b`.
  2. Potts-gauge-invariant sublinear `(2 / k)^alpha` damping of added contact unary marginals at `k >= 3`.
  3. Assay-specific observation links `g(E)` (`identity`, `proteolysis-floor`, `abundance-burial`,
     `survival-cliff`), explicitly separating `specific_contact_ddE` from `nonspecific_floor_epistasis`.
  4. Provenance & hierarchical protein-then-assay bootstrap CIs."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .primitives import compute_site_acl_tree_weights


@dataclass(frozen=True)
class ProvenanceContract:
    alignment_sha256: str
    tree_sha256: str
    hyperparams_sha256: str
    model_revision: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "alignment_sha256": self.alignment_sha256,
            "tree_sha256": self.tree_sha256,
            "hyperparams_sha256": self.hyperparams_sha256,
            "model_revision": self.model_revision,
        }


def compute_provenance_contract(
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    hyperparams: Dict[str, object],
    model_revision: str = "hyphaeon_gen_v4",
) -> ProvenanceContract:
    h_aln = hashlib.sha256(np.ascontiguousarray(enc_codons, dtype=np.int64).tobytes()).hexdigest()
    h_tree = hashlib.sha256(np.ascontiguousarray(np.round(dist_mat, 8), dtype=np.float64).tobytes()).hexdigest()
    hp_json = json.dumps(hyperparams, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    h_hp = hashlib.sha256(hp_json).hexdigest()
    return ProvenanceContract(alignment_sha256=h_aln, tree_sha256=h_tree, hyperparams_sha256=h_hp, model_revision=str(model_revision))


def compute_acl_effective_polymorphism(
    enc_aas: np.ndarray,
    *,
    dist_mat: Optional[np.ndarray] = None,
    enc_codons: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute clade-debiased sitewise effective polymorphism `N_{eff,i} * H_{ACL,i}` where
    `N_{eff,i} = 1 / sum_t w_{ACL,i,t}^2` is the inverse-Simpson phylogenetic effective sample size."""
    L = int(enc_aas.shape[0])
    out = np.zeros(L, dtype=np.float64)
    use_acl = (
        dist_mat is not None
        and enc_codons is not None
        and dist_mat.shape == (enc_aas.shape[1], enc_aas.shape[1])
        and enc_codons.shape == enc_aas.shape
    )
    w_acl_mat = compute_site_acl_tree_weights(dist_mat, enc_codons < 61) if use_acl else None

    for i in range(L):
        col = enc_aas[i]
        valid_mask = col < 20
        n_obs = int(np.sum(valid_mask))
        if n_obs <= 1:
            continue
        if w_acl_mat is not None:
            wi = w_acl_mat[i, valid_mask].astype(np.float64)
            w_sum = float(np.sum(wi))
            if w_sum > 1e-12:
                wi = wi / w_sum
                n_eff = 1.0 / max(float(np.sum(wi * wi)), 1e-12)
                p_acl = np.bincount(col[valid_mask], weights=wi, minlength=20)
                p_nz = p_acl[p_acl > 1e-15]
                h_acl = float(-np.sum(p_nz * np.log(p_nz)))
                out[i] = n_eff * h_acl
                continue
        valid_aa = col[valid_mask]
        cnts = np.bincount(valid_aa, minlength=20).astype(np.float64)
        p = cnts[cnts > 0] / float(n_obs)
        out[i] = float(n_obs) * float(-np.sum(p * np.log(p)))
    return out


def summarize_depth_composition(
    scored_rows: List[dict],
    *,
    total_col: str = "delta_E_rung4_sparsej",
    interaction_col: str = "epistatic_ddE_rung4",
) -> Dict[int, Dict[str, float]]:
    """Compute `R_k = Var(I_k) / (Var(A_k) + Var(I_k))` per mutation depth `k >= 2`."""
    by_k: Dict[int, List[tuple]] = {}
    for r in scored_rows:
        k = int(r["depth"])
        if k >= 2 and total_col in r and interaction_col in r:
            tot = float(r[total_col])
            inter = float(r[interaction_col])
            by_k.setdefault(k, []).append((tot - inter, inter))
    out: Dict[int, Dict[str, float]] = {}
    for k, pairs in sorted(by_k.items()):
        arr = np.asarray(pairs, dtype=np.float64)
        var_a = float(np.var(arr[:, 0])) if len(arr) > 1 else 0.0
        var_i = float(np.var(arr[:, 1])) if len(arr) > 1 else 0.0
        denom = var_a + var_i
        out[k] = {"n_variants": float(len(arr)), "var_additive": var_a, "var_interaction": var_i, "R_k": (var_i / denom) if denom > 1e-15 else 0.0}
    return out


def hierarchical_selection_balanced_bootstrap(
    assay_rows: List[dict],
    baseline_rows: Optional[List[dict]] = None,
    *,
    metric_col: str = "sp_all",
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-stage hierarchical bootstrap (protein cluster -> assay) for Selection-balanced Spearman."""
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if not assay_rows:
        raise ValueError("assay_rows must be non-empty.")

    rng = np.random.default_rng(seed)
    base_by_dms = {}
    if baseline_rows is not None:
        for r in baseline_rows:
            bv = float(r[metric_col])
            if not math.isfinite(bv):
                raise ValueError(f"Non-finite baseline {metric_col}={bv!r} for {r.get('DMS_id')!r}.")
            base_by_dms[r["DMS_id"]] = bv
        missing = [r["DMS_id"] for r in assay_rows if r["DMS_id"] not in base_by_dms]
        if missing:
            raise ValueError(f"DMS_id(s) missing from baseline_rows: {missing[:5]}")

    by_sel: Dict[str, Dict[str, List[tuple]]] = {}
    for r in assay_rows:
        val = float(r[metric_col])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite {metric_col}={val!r} for {r.get('DMS_id')!r}.")
        bval = base_by_dms.get(r["DMS_id"], 0.0)
        by_sel.setdefault(str(r["Selection Type"]), {}).setdefault(str(r["UniProt_ID"]), []).append((val, bval))

    def _point_est(idx_col: int) -> float:
        return float(np.mean([np.mean([np.mean([x[idx_col] for x in al]) for al in pm.values()]) for pm in by_sel.values()]))

    pt = _point_est(0)
    pt_b = _point_est(1) if baseline_rows is not None else 0.0
    boot_vals = np.empty(int(n_boot), dtype=np.float64)
    boot_diffs = np.empty(int(n_boot), dtype=np.float64)
    sel_keys = sorted(by_sel.keys())
    prot_lists = {s: sorted(by_sel[s].keys()) for s in sel_keys}

    for b in range(int(n_boot)):
        s_v, s_d = [], []
        for s in sel_keys:
            prots = prot_lists[s]
            picks = rng.integers(0, len(prots), size=len(prots))
            p_v, p_d = [], []
            for pi in picks:
                al = by_sel[s][prots[int(pi)]]
                a_picks = rng.integers(0, len(al), size=len(al))
                mv = sum(al[int(ai)][0] for ai in a_picks) / len(al)
                mb = sum(al[int(ai)][1] for ai in a_picks) / len(al)
                p_v.append(mv)
                p_d.append(mv - mb)
            s_v.append(sum(p_v) / len(p_v))
            s_d.append(sum(p_d) / len(p_d))
        boot_vals[b] = sum(s_v) / len(s_v)
        boot_diffs[b] = sum(s_d) / len(s_d)

    res = {
        "estimate": round(pt, 5),
        "ci95_low": round(float(np.percentile(boot_vals, 2.5)), 5),
        "ci95_high": round(float(np.percentile(boot_vals, 97.5)), 5),
    }
    if baseline_rows is not None:
        res["delta_vs_baseline"] = round(pt - pt_b, 5)
        res["delta_ci95_low"] = round(float(np.percentile(boot_diffs, 2.5)), 5)
        res["delta_ci95_high"] = round(float(np.percentile(boot_diffs, 97.5)), 5)
        res["prob_gt_baseline"] = round(float(np.mean(boot_diffs > 0.0)), 4)
    return res


def prepare_rung5_context(
    land: dict,
    *,
    rung5: bool = False,
    score_regime: str = "evolutionary",
    enc_aas: Optional[np.ndarray] = None,
    dist_mat: Optional[np.ndarray] = None,
    enc_codons: Optional[np.ndarray] = None,
    eb_prior_k: float = 4.0,
    surface_exposure_scale: Optional[float] = None,
    depth_unary_alpha: Optional[float] = None,
    clique3_scale: Optional[float] = None,
    observation_link: str = "identity",
    floor_margin_nats: float = 4.0,
) -> dict:
    """Validate and precompute Rung 5 site-shrinkage and burial arrays for `score_mutation_specs`."""
    eff_regime = "empirical-bayes" if (rung5 and score_regime == "evolutionary") else score_regime
    eff_surf = float(0.40 if (rung5 and surface_exposure_scale is None) else (surface_exposure_scale or 0.0))
    eff_dalpha = float(1.0 if (rung5 and depth_unary_alpha is None) else (depth_unary_alpha or 0.0))
    eff_c3 = float(0.35 if (rung5 and clique3_scale is None) else (clique3_scale or 0.0))

    if eff_regime not in ("evolutionary", "empirical-bayes", "plm"):
        raise ValueError(f"Unsupported score_regime '{eff_regime}'; expected 'evolutionary', 'empirical-bayes', or 'plm'.")
    if observation_link not in ("identity", "proteolysis-floor", "abundance-burial", "survival-cliff"):
        raise ValueError(
            f"Unsupported observation_link '{observation_link}'; expected 'identity', 'proteolysis-floor', 'abundance-burial', or 'survival-cliff'."
        )
    if not math.isfinite(float(eb_prior_k)) or float(eb_prior_k) <= 0.0:
        raise ValueError(f"eb_prior_k must be finite and > 0, got {eb_prior_k}.")
    if not math.isfinite(eff_surf) or not (0.0 <= eff_surf <= 1.0):
        raise ValueError(f"surface_exposure_scale must lie in [0.0, 1.0], got {surface_exposure_scale}.")
    if not math.isfinite(float(floor_margin_nats)) or float(floor_margin_nats) <= 0.0:
        raise ValueError(f"floor_margin_nats must be finite and > 0, got {floor_margin_nats}.")
    if not math.isfinite(eff_dalpha) or eff_dalpha < 0.0:
        raise ValueError(f"depth_unary_alpha must be finite and >= 0, got {depth_unary_alpha}.")
    if not math.isfinite(eff_c3) or eff_c3 < 0.0:
        raise ValueError(f"clique3_scale must be finite and >= 0, got {clique3_scale}.")

    L = int(land["L_core"])
    deg_c = np.zeros(L, dtype=np.float64)
    em_map = land.get("edge_meta_map", {})
    if em_map:
        for (u_e, v_e), ef_v in em_map.items():
            if 0 <= int(u_e) < int(v_e) < L and len(ef_v) > 0:
                cp_v = max(float(ef_v[0]), 0.0)
                deg_c[int(u_e)] += cp_v
                deg_c[int(v_e)] += cp_v
    else:
        for ii in range(L):
            deg_c[ii] = 0.35 * float(len(land["nbrs"][ii]))

    eff_poly: Optional[np.ndarray] = None
    w_esm_scaled: Optional[np.ndarray] = None
    if eff_regime in ("empirical-bayes", "plm"):
        if "w_esm" not in land:
            raise ValueError(f"score_regime='{eff_regime}' requires 'w_esm' in landscape archive.")
        beta_0 = float(land.get("calib", {}).get("beta_0", 0.84))
        w_esm_scaled = beta_0 * np.asarray(land["w_esm"], dtype=np.float64)
        if eff_regime == "empirical-bayes":
            aas_src = enc_aas if enc_aas is not None else land.get("enc_aas")
            if aas_src is None:
                raise ValueError("Rung 5 / score_regime='empirical-bayes' requires `enc_aas` from alignment bundle.")
            dm_src = dist_mat if dist_mat is not None else land.get("dist_mat")
            cod_src = enc_codons if enc_codons is not None else land.get("enc_codons")
            eff_poly = compute_acl_effective_polymorphism(aas_src, dist_mat=dm_src, enc_codons=cod_src)
            if eff_surf > 0.0:
                eff_poly = np.maximum(eff_poly * (1.0 - eff_surf * np.exp(-0.5 * deg_c)), 0.0)

    is_active = (eff_regime != "evolutionary") or (observation_link != "identity") or (eff_dalpha > 0.0) or (eff_c3 > 0.0)
    return {
        "active": is_active,
        "rung5": bool(rung5),
        "score_regime": eff_regime,
        "eb_prior_k": float(eb_prior_k),
        "depth_unary_alpha": eff_dalpha,
        "clique3_scale": eff_c3,
        "observation_link": observation_link,
        "floor_margin_nats": float(floor_margin_nats),
        "eff_poly": eff_poly,
        "w_esm_scaled": w_esm_scaled,
        "site_burial": np.clip(deg_c / 4.0, 0.0, 1.0),
    }


def enrich_variant_row_with_rung5(
    row_out: dict,
    parsed_steps: List[tuple],
    wt_aa: np.ndarray,
    land: dict,
    energy_r4_fn,
    e_wt_r4: float,
    de_r4: float,
    dde_epi: float,
    ctx: dict,
) -> dict:
    """Compute Rung 5 ACL Empirical-Bayes, gauge-invariant multi-mutant damping, and observation-link fields."""
    if not ctx["active"]:
        return row_out

    k_depth = len(parsed_steps)
    regime = ctx["score_regime"]
    w_esm_s = ctx["w_esm_scaled"]
    eff_poly = ctx["eff_poly"]
    eb_k = ctx["eb_prior_k"]

    if regime == "evolutionary":
        active_score = float(de_r4)
    elif regime == "plm":
        active_score = sum(float(w_esm_s[idx, alt_i] - w_esm_s[idx, cur_wt]) for idx, _, cur_wt, alt_i in parsed_steps)
    else:
        dp = float(max(0, k_depth - 2) ** 2) * 4.0
        eb_corr = 0.0
        for idx, _, cur_wt, alt_i in parsed_steps:
            s_seq = wt_aa.copy()
            s_seq[idx] = alt_i
            d1_r4_i = float(energy_r4_fn(s_seq) - e_wt_r4)
            d1_esm_i = float(w_esm_s[idx, alt_i] - w_esm_s[idx, cur_wt])
            lam = 0.25 + 0.75 * ((eff_poly[idx] + dp) / (eff_poly[idx] + dp + eb_k))
            eb_corr += (1.0 - lam) * (d1_esm_i - d1_r4_i)
        active_score = float(de_r4) + eb_corr

    if ctx["depth_unary_alpha"] > 0.0 and k_depth >= 3:
        base_pm = land.get("base_pair_map", {})
        added_u = 0.0
        for idx, _, cur_wt, alt_i in parsed_steps:
            for jj, Jm in land["nbrs"][idx]:
                j_base = base_pm.get((idx, jj))
                j_raw = Jm if j_base is None else (Jm - j_base)
                j_g = j_raw - j_raw.mean(axis=1, keepdims=True) - j_raw.mean(axis=0, keepdims=True) + j_raw.mean()
                wt_j = int(wt_aa[jj])
                added_u += float(j_g[alt_i, wt_j] - j_g[cur_wt, wt_j])
        active_score += ((2.0 / float(k_depth)) ** ctx["depth_unary_alpha"] - 1.0) * added_u

    obs_link = ctx["observation_link"]
    if obs_link == "abundance-burial":
        from .rung4b import PHI_PHYSICOCHEM_BASIS

        h_ch = PHI_PHYSICOCHEM_BASIS[1]
        bur = ctx["site_burial"]
        dp = float(max(0, k_depth - 2) ** 2) * 4.0
        ab_delta = 0.0
        for idx, _, cur_wt, alt_i in parsed_steps:
            s_seq = wt_aa.copy()
            s_seq[idx] = alt_i
            u_i = float(energy_r4_fn(s_seq) - e_wt_r4)
            if regime == "plm" and w_esm_s is not None:
                u_i = float(w_esm_s[idx, alt_i] - w_esm_s[idx, cur_wt])
            elif regime == "empirical-bayes" and w_esm_s is not None and eff_poly is not None:
                d1_e = float(w_esm_s[idx, alt_i] - w_esm_s[idx, cur_wt])
                lam = 0.25 + 0.75 * ((eff_poly[idx] + dp) / (eff_poly[idx] + dp + eb_k))
                u_i = u_i + (1.0 - lam) * (d1_e - u_i)
            bi = float(bur[idx])
            dh_loss = max(0.0, float(h_ch[cur_wt] - h_ch[alt_i]))
            ab_delta += ((0.40 + 0.60 * bi) - 1.0) * u_i - 0.50 * bi * dh_loss
        active_score += ab_delta
        row_out["observation_link"] = obs_link

    row_out["specific_contact_ddE"] = round(float(dde_epi), 5)
    row_out["delta_E_rung5"] = round(float(active_score), 5)
    row_out["predicted_damage_score"] = round(float(-active_score), 5)
    if regime != "evolutionary":
        row_out["score_regime"] = regime

    if obs_link in ("proteolysis-floor", "survival-cliff"):
        m_f = ctx["floor_margin_nats"]

        def _g_obs(u_val: float) -> float:
            if obs_link == "proteolysis-floor":
                return float(np.logaddexp(0.0, u_val + m_f) - np.logaddexp(0.0, m_f))
            return float(-np.logaddexp(0.0, -(u_val + m_f)) + np.logaddexp(0.0, -m_f))

        g_tot = _g_obs(active_score)
        g_singles = 0.0
        sum_u = 0.0
        dp = float(max(0, k_depth - 2) ** 2) * 4.0
        for idx, _, cur_wt, alt_i in parsed_steps:
            s_seq = wt_aa.copy()
            s_seq[idx] = alt_i
            u_i = float(energy_r4_fn(s_seq) - e_wt_r4)
            if regime == "plm" and w_esm_s is not None:
                u_i = float(w_esm_s[idx, alt_i] - w_esm_s[idx, cur_wt])
            elif regime == "empirical-bayes" and w_esm_s is not None and eff_poly is not None:
                d1_e = float(w_esm_s[idx, alt_i] - w_esm_s[idx, cur_wt])
                lam = 0.25 + 0.75 * ((eff_poly[idx] + dp) / (eff_poly[idx] + dp + eb_k))
                u_i = u_i + (1.0 - lam) * (d1_e - u_i)
            sum_u += u_i
            g_singles += _g_obs(u_i)
        row_out["observation_link"] = obs_link
        row_out["observed_score_g"] = round(g_tot, 5)
        row_out["observed_epistasis_I_g"] = round(g_tot - g_singles, 5)
        row_out["nonspecific_floor_epistasis"] = round((g_tot - g_singles) - (active_score - sum_u), 5)
    return row_out

