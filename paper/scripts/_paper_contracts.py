"""Shared reproducibility, metric, provenance, and strict-JSON contracts for paper/scripts/."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import rankdata


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_strict_json(path: Union[str, Path]) -> Any:
    """Parse JSON while rejecting non-standard bare NaN/Infinity/-Infinity tokens (R15)."""
    p = Path(path)

    def _reject_const(tok: str):
        raise ValueError(f"Non-standard JSON constant {tok!r} encountered in {p}.")

    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_const)


def sanitize_nonfinite_with_reasons(obj: Any, *, field_path: str = "") -> Tuple[Any, List[str]]:
    """Convert non-finite floats (NaN/Inf) to None while recording every sanitized path."""
    replaced: List[str] = []

    def _walk(val: Any, cur: str) -> Any:
        if isinstance(val, (float, np.floating)):
            fv = float(val)
            if not math.isfinite(fv):
                replaced.append(cur or "<root>")
                return None
            return fv
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            return int(val)
        if isinstance(val, dict):
            return {k: _walk(v, f"{cur}.{k}" if cur else str(k)) for k, v in val.items()}
        if isinstance(val, list):
            return [_walk(v, f"{cur}[{idx}]") for idx, v in enumerate(val)]
        return val

    return _walk(obj, field_path), replaced


def dump_strict_json(payload: Any, path: Union[str, Path], *, indent: int = 2) -> Path:
    """Atomically write strict RFC-8259 JSON (`allow_nan=False`) via temp file + `os.replace` (R15)."""
    dst = Path(path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=indent, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_p, dst)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise
    return dst


def preflight_require_paths(
    required: Sequence[Tuple[str, Union[str, Path]]],
    *,
    script_name: str,
    note: str = "",
) -> None:
    """Validate all external prerequisites before compute or opening output files (R13)."""
    missing = [(label, Path(p)) for label, p in required if not Path(p).exists()]
    if not missing:
        return
    lines = [f"[{script_name}] Missing {len(missing)} required prerequisite path(s):"]
    for label, p in missing:
        lines.append(f"  - {label}: {p}")
    if note:
        lines.append(note)
    raise FileNotFoundError("\n".join(lines))


def resolve_r3_checkpoint_payload(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve Rung-3 weights & calibration across combined v4 (`r3_state_dict`) and legacy (`state_dict`) schemas (R14)."""
    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint payload must be a dict, got {type(ckpt).__name__}.")
    has_r3 = "r3_state_dict" in ckpt
    has_legacy = "state_dict" in ckpt
    if has_r3 and has_legacy:
        r3_sd = ckpt["r3_state_dict"]
        leg_sd = ckpt["state_dict"]
        if r3_sd.keys() != leg_sd.keys() or any(
            not np.array_equal(np.asarray(r3_sd[k]), np.asarray(leg_sd[k])) for k in r3_sd
        ):
            raise ValueError("Checkpoint contains conflicting 'r3_state_dict' and 'state_dict' entries.")
        state_dict = r3_sd
        schema = "combined_v4_with_matching_legacy_alias"
    elif has_r3:
        state_dict = ckpt["r3_state_dict"]
        schema = "combined_v4_sparsej"
    elif has_legacy:
        state_dict = ckpt["state_dict"]
        schema = "legacy_rung3_only"
    else:
        raise KeyError(
            f"Checkpoint dict lacks both 'r3_state_dict' and 'state_dict'; available keys: {sorted(ckpt.keys())}."
        )
    for req in ("cfg", "calib"):
        if req not in ckpt:
            raise KeyError(f"Checkpoint dict is missing required key '{req}'.")
    return {
        "schema": schema,
        "state_dict": state_dict,
        "r4_state_dict": ckpt.get("r4_state_dict"),
        "cfg": dict(ckpt["cfg"]),
        "calib": dict(ckpt["calib"]),
        "r4_cfg": dict(ckpt["r4_cfg"]) if "r4_cfg" in ckpt else None,
        "m_max": float(ckpt.get("m_max", 15.0)),
    }


def auroc_score_strict(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Tie-aware Mann-Whitney AUROC returning `None` (never `NaN`) when undefined."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    if yt.shape != ys.shape or yt.size == 0:
        return None
    if not np.all(np.isfinite(ys)):
        raise ValueError("auroc_score_strict received non-finite score(s).")
    if not np.all((yt == 0) | (yt == 1)):
        raise ValueError("auroc_score_strict requires binary {0, 1} labels.")
    n1 = int(np.sum(yt == 1))
    n0 = int(np.sum(yt == 0))
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(ys, method="average")
    return float((float(np.sum(ranks[yt == 1])) - n1 * (n1 + 1) / 2.0) / float(n1 * n0))


def average_precision_tie_aware(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Permutation-invariant threshold-grouped Average Precision (R03).

    Groups identical scores at each distinct threshold u_1 > u_2 > ... > u_M:
        AP = sum_{m=1}^M (p_m / n_1) * (tp_m / c_m)
    where p_m is positives at u_m, tp_m = sum_{j<=m} p_j, and c_m = sum_{j<=m} n_j.
    Matches standard step-wise AP when scores are untied and equals prevalence n_1 / N
    when all scores are tied. Returns `None` when n_1 == 0 or n_0 == 0.
    """
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    if yt.shape != ys.shape or yt.size == 0:
        return None
    if not np.all(np.isfinite(ys)):
        raise ValueError("average_precision_tie_aware received non-finite score(s).")
    if not np.all((yt == 0) | (yt == 1)):
        raise ValueError("average_precision_tie_aware requires binary {0, 1} labels.")
    n1 = int(np.sum(yt == 1))
    n0 = int(np.sum(yt == 0))
    if n1 == 0 or n0 == 0:
        return None

    # Sort unique score thresholds in descending order
    uniq_desc = np.unique(ys)[::-1]
    cum_tp = 0
    cum_n = 0
    ap = 0.0
    for u in uniq_desc:
        mask = ys == u
        p_m = int(np.sum(yt[mask] == 1))
        n_m = int(np.sum(mask))
        cum_tp += p_m
        cum_n += n_m
        if p_m > 0:
            ap += (float(p_m) / float(n1)) * (float(cum_tp) / float(cum_n))
    return float(ap)


def sample_stratified_unique_tip_pairs(
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    strata: Sequence[Tuple[float, float, int]] = ((0.0, 0.15, 5), (0.15, 0.35, 6), (0.35, float("inf"), 5)),
) -> Tuple[List[Tuple[float, int, int]], Dict[str, Any]]:
    """Select distance-stratified tip pairs without replacement (never duplicating scarce pairs, R02/S02)."""
    _, N = enc_codons.shape
    pairs: List[Tuple[float, int, int]] = []
    for i in range(N):
        for j in range(i + 1, N):
            d = float(dist_mat[i, j])
            if d > 0.0:
                pairs.append((d, i, j))
    pairs.sort()

    picked: List[Tuple[float, int, int]] = []
    seen_pairs = set()
    stratum_counts: List[Dict[str, Any]] = []
    for idx_s, (lo, hi, need) in enumerate(strata):
        if idx_s == 0:
            grp = [p for p in pairs if lo < p[0] <= hi]
        elif math.isinf(hi):
            grp = [p for p in pairs if p[0] > lo]
        else:
            grp = [p for p in pairs if lo < p[0] <= hi]
        m = len(grp)
        take = min(int(need), m)
        chosen_s: List[Tuple[float, int, int]] = []
        if take > 0:
            if take == m:
                sel_idx = list(range(m))
            else:
                # Evenly spaced strictly increasing indices across [0, m - 1]
                step = max(1, m // take)
                sel_idx = []
                used_local = set()
                for k in range(take):
                    cand = min(m - 1, k * step)
                    while cand in used_local and cand + 1 < m:
                        cand += 1
                    while cand in used_local and cand - 1 >= 0:
                        cand -= 1
                    used_local.add(cand)
                    sel_idx.append(cand)
                sel_idx.sort()
            for si in sel_idx:
                p = grp[si]
                if (p[1], p[2]) not in seen_pairs:
                    seen_pairs.add((p[1], p[2]))
                    chosen_s.append(p)
                    picked.append(p)
        stratum_counts.append(
            {
                "range": [lo, None if math.isinf(hi) else hi],
                "requested": int(need),
                "available": m,
                "selected_unique": len(chosen_s),
            }
        )

    meta = {
        "selection_rule": "distance_stratified_unique_tip_pairs",
        "n_requested_total": int(sum(s[2] for s in strata)),
        "n_selected_unique_pairs": len(picked),
        "strata": stratum_counts,
    }
    return picked, meta


def build_provenance_banner(sources: Sequence[Tuple[str, str]]) -> Optional[str]:
    """Build a figure watermark derived from *every* loaded input's version tier (R11).

    Each element of `sources` is `(input_label, tier)` where `tier` is e.g. `"v4_locked"`,
    `"v3_mg94"`, or `"preliminary"`. Returns `None` only when *all* inputs are `"v4_locked"`.
    """
    if not sources:
        return None
    non_v4 = [(lbl, tier) for lbl, tier in sources if tier != "v4_locked"]
    if not non_v4:
        return None
    v4_count = len(sources) - len(non_v4)
    details = ", ".join(f"{lbl}={tier}" for lbl, tier in non_v4)
    if v4_count > 0:
        return f"Mixed provenance ({v4_count}/{len(sources)} v4_locked; fallback: {details})"
    tiers = sorted({tier for _, tier in non_v4})
    return f"Preliminary {'/'.join(tiers)} inputs ({details})"


def preserve_legacy_root_sim_update(rung_entry: Dict[str, Any], ancestral_sim: Dict[str, Any]) -> Dict[str, Any]:
    """Idempotently attach `simulation_64taxa` without overwriting `simulation_64taxa_hg38_root_legacy` (R17)."""
    out = dict(rung_entry)
    cur_sim = out.get("simulation_64taxa")
    if "simulation_64taxa_hg38_root_legacy" not in out:
        if isinstance(cur_sim, dict) and cur_sim.get("seeding") != "exact_felsenstein_ancestral_root_posterior":
            out["simulation_64taxa_hg38_root_legacy"] = cur_sim
    out["simulation_64taxa"] = ancestral_sim
    return out
