"""Phylogenetically dispersed K=4 ESM-2 (650M) priors and tree-whitened co-evolution graph builder."""

import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .primitives import (
    AA_ORDER,
    compute_invariant_mds_coordinates,
    compute_site_acl_tree_weights,
    select_k_dispersed_medoids,
)

K4_CACHE_SCHEMA = "hyphaeon_k4_esm2_cache_v2"

# Explicit allowlist of pinned v0.4.0 bundled offline example caches:
# file_sha256 -> expected input_sha256 (verified bit-for-bit against bundled FASTA + Newick + v4 checkpoint).
VERIFIED_BUNDLED_EXAMPLE_CACHES: Dict[str, str] = {
    "b261fd2eb2f918b383d6a7f834b3adfa73367e6b1c8c138552f5537a14f5abf6": "4340f07b1214bdafffd1dff85451b99f7858af2224ab44835c95b1a1322d6fd8",
    "e97ba758774c948ef85956851812729818b6de41cde829c69fb80fe66b2f7bd6": "e1f853160278bd3be0f84fd278201262d15fb7da8b3ded34ac9b5f21b8a3bb99",
}

_ESM2_CACHE: Dict[str, dict] = {}


def normalize_npz_path(path: Union[str, Path]) -> Path:
    """Normalize a `.npz` path so save and lookup always address the exact same filename."""
    p = Path(path)
    if p.suffix.lower() != ".npz":
        return Path(f"{p}.npz")
    return p


def compute_k4_cache_fingerprint(
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    r3_model,
    k_medoids: int = 4,
    k_long: int = 16,
    k_coevo: int = 8,
    z_thresh: float = 1.5,
    exclude_indices: Optional[Sequence[int]] = None,
) -> str:
    """Compute deterministic SHA-256 binding K=4 priors & graph to input alignment, tree, options, and backbone."""
    if enc_codons is None or enc_aas is None or dist_mat is None:
        raise ValueError("enc_codons, enc_aas, and dist_mat are required to verify K=4 cache identity.")
    ec = np.ascontiguousarray(np.asarray(enc_codons, dtype=np.int64))
    ea = np.ascontiguousarray(np.asarray(enc_aas, dtype=np.int64))
    dm = np.ascontiguousarray(np.round(np.asarray(dist_mat, dtype=np.float64), 9))
    h = hashlib.sha256()
    meta: Dict[str, object] = {
        "schema": "hyphaeon_k4_esm2_input_v2",
        "ec_shape": list(ec.shape),
        "ea_shape": list(ea.shape),
        "dm_shape": list(dm.shape),
        "k_medoids": int(k_medoids),
        "k_long": int(k_long),
        "k_coevo": int(k_coevo),
        "z_thresh": round(float(z_thresh), 8),
        "esm_backbone": "esm2_t33_650M_UR50D_fp32_mask6",
    }
    if exclude_indices:
        meta["exclude_indices_sorted"] = sorted({int(i) for i in exclude_indices})
    h.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
    h.update(ec.tobytes())
    h.update(ea.tobytes())
    h.update(dm.tobytes())
    if r3_model is not None and hasattr(r3_model, "aeon"):
        for name, param in r3_model.aeon.named_parameters():
            h.update(name.encode("utf-8"))
            arr = np.ascontiguousarray(param.detach().cpu().float().numpy())
            h.update(arr.tobytes())
    else:
        h.update(b"no_r3_model")
    return h.hexdigest()


def save_verified_k4_cache(
    cache_path: Union[str, Path],
    payload: dict,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    r3_model,
    k_medoids: int = 4,
    k_long: int = 16,
    k_coevo: int = 8,
    z_thresh: float = 1.5,
    exclude_indices: Optional[Sequence[int]] = None,
) -> Path:
    """Atomically write a v2-versioned, input-bound K=4 ESM-2 cache archive."""
    norm_p = normalize_npz_path(cache_path)
    norm_p.parent.mkdir(parents=True, exist_ok=True)
    fp = compute_k4_cache_fingerprint(
        enc_codons,
        enc_aas,
        dist_mat,
        r3_model,
        k_medoids=k_medoids,
        k_long=k_long,
        k_coevo=k_coevo,
        z_thresh=z_thresh,
        exclude_indices=exclude_indices,
    )
    to_save = {
        "cache_schema": np.array(K4_CACHE_SCHEMA),
        "input_sha256": np.array(fp),
        "f_esm": np.asarray(payload["f_esm"], dtype=np.float32),
        "sigma_esm": np.asarray(payload["sigma_esm"], dtype=np.float32),
        "medoid_idx": np.asarray(payload["medoid_idx"], dtype=np.int16),
        "medoid_weights": np.asarray(payload["medoid_weights"], dtype=np.float32),
        "edge_src": np.asarray(payload["edge_src"], dtype=np.int32),
        "edge_dst": np.asarray(payload["edge_dst"], dtype=np.int32),
        "edge_rev": np.asarray(payload["edge_rev"], dtype=np.int32),
        "edge_feat": np.asarray(payload["edge_feat"], dtype=np.float32).reshape(-1, 6),
    }
    tmp_p = norm_p.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}.npz"
    try:
        np.savez_compressed(tmp_p, **to_save)
        os.replace(tmp_p, norm_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    return norm_p


def load_esm2_650m_context(device: torch.device) -> dict:
    """Lazily load MIT-licensed ESM-2 (650M) in float32 via fair-esm."""
    key = str(device)
    if key in _ESM2_CACHE:
        return _ESM2_CACHE[key]
    import esm

    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().float().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    ctx = {
        "model": model,
        "alphabet": alphabet,
        "batch_converter": alphabet.get_batch_converter(),
        "aa_tok_ids": [alphabet.get_idx(aa) for aa in AA_ORDER],
        "mask_idx": alphabet.mask_idx,
        "pad_idx": alphabet.padding_idx,
        "repr_layer": 33,
    }
    _ESM2_CACHE[key] = ctx
    return ctx


def whiten_mat(dist_mat: np.ndarray, eps_rel: float = 0.05) -> np.ndarray:
    """Compute inverse square root of centered phylogenetic covariance matrix."""
    n = dist_mat.shape[0]
    h = np.eye(n, dtype=np.float64) - np.ones((n, n), dtype=np.float64) / max(n, 1)
    v = -0.5 * (h @ dist_mat.astype(np.float64) @ h)
    v = 0.5 * (v + v.T)
    evals, evecs = np.linalg.eigh(v)
    evals = np.maximum(evals, 0.0)
    eps = eps_rel * max(float(np.mean(evals)), 1e-4)
    inv_sqrt = 1.0 / np.sqrt(evals + eps)
    w = (evecs * inv_sqrt[None, :]) @ evecs.T
    return w.astype(np.float32)


def apc_correct_np(s: np.ndarray) -> np.ndarray:
    """Apply Average Product Correction (APC) and zero the diagonal."""
    s_out = s.copy()
    np.fill_diagonal(s_out, 0.0)
    row_m = s_out.mean(axis=1, keepdims=True)
    tot_m = max(float(s_out.mean()), 1e-8)
    s_apc = s_out - (row_m @ row_m.T) / tot_m
    np.fill_diagonal(s_apc, 0.0)
    return s_apc.astype(np.float32)


def apc_correct_torch(s: torch.Tensor) -> torch.Tensor:
    """Apply Average Product Correction (APC) on torch tensor and zero diagonal."""
    s_out = s.clone()
    s_out.fill_diagonal_(0.0)
    row_m = s_out.mean(dim=1, keepdim=True)
    tot_m = torch.clamp(s_out.mean(), min=1e-8)
    s_apc = s_out - (row_m @ row_m.T) / tot_m
    s_apc.fill_diagonal_(0.0)
    return s_apc


def phylo_coevo_matrix(enc_aas: np.ndarray, w_mat: np.ndarray) -> np.ndarray:
    """Compute tree-whitened one-hot MSA co-evolution score matrix with APC."""
    l_core, n_taxa = enc_aas.shape
    x = np.zeros((l_core, n_taxa, 20), dtype=np.float32)
    valid = enc_aas < 20
    li, ni = np.nonzero(valid)
    x[li, ni, enc_aas[li, ni]] = 1.0
    cnt = np.maximum(valid.sum(axis=1, keepdims=True), 1).astype(np.float32)
    mean_x = x.sum(axis=1, keepdims=True) / cnt[:, :, None]
    x = (x - mean_x) * valid[:, :, None]
    xw = np.einsum("tu,lua->lta", w_mat, x)
    norms = np.linalg.norm(xw.reshape(l_core, -1), axis=1, keepdims=True)
    active = norms[:, 0] > 1e-3
    xw_n = np.zeros_like(xw)
    xw_n[active] = xw[active] / norms[active, None]
    m = np.einsum("lta,lua->ltu", xw_n, xw_n).reshape(l_core, n_taxa * n_taxa)
    s_sq = np.clip(m @ m.T, 0.0, None)
    s = np.sqrt(s_sq + 1e-12)
    return apc_correct_np(s)


def zscore_long_range(s: np.ndarray, core_pos: np.ndarray) -> np.ndarray:
    """Z-score pairwise score matrix using upper-triangle long-range pairs (sep >= 5)."""
    l_core = s.shape[0]
    if l_core < 2:
        return np.zeros_like(s, dtype=np.float32)
    pos_i64 = core_pos.astype(np.int64)
    sep_mat = np.abs(pos_i64[:, None] - pos_i64[None, :])
    iu = np.triu(np.ones((l_core, l_core), dtype=bool), k=1)
    mask = iu & (sep_mat >= 5)
    if not np.any(mask) or l_core < 10:
        idx_mat = np.abs(np.arange(l_core)[:, None] - np.arange(l_core)[None, :])
        mask_idx = iu & (idx_mat >= 5)
        mask = mask_idx if np.any(mask_idx) else iu
    vals = s[mask]
    mu = float(np.mean(vals)) if vals.size > 0 else 0.0
    sd = max(float(np.std(vals)) if vals.size > 0 else 1.0, 1e-6)
    z = (s - mu) / sd
    np.fill_diagonal(z, 0.0)
    z = 0.5 * (z + z.T)
    return z.astype(np.float32)


def infer_medoids_esm2_fp32(
    esm_ctx: dict,
    gid: str,
    seqs: List[str],
    device: torch.device,
    pad_64: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Run strictly-float32 ESM-2 (650M) on K gap-stripped medoid sequences."""
    model = esm_ctx["model"]
    batch_converter = esm_ctx["batch_converter"]
    aa_tok_ids = esm_ctx["aa_tok_ids"]
    mask_idx = esm_ctx["mask_idx"]
    pad_idx = esm_ctx["pad_idx"]

    K = len(seqs)
    c_list: List[np.ndarray] = []
    token_list: List[torch.Tensor] = []
    lens: List[int] = []

    with torch.inference_mode():
        for k, seq in enumerate(seqs):
            Lk = len(seq)
            lens.append(Lk)
            if Lk == 0:
                c_list.append(np.zeros((0, 0), dtype=np.float32))
                token_list.append(torch.empty((1, 0), dtype=torch.long))
                continue
            _, _, toks = batch_converter([(f"{gid}_m{k}", seq)])
            token_list.append(toks)
            toks_dev = toks.to(device)
            out_un = model(toks_dev, repr_layers=[], return_contacts=True)
            c_sub = out_un["contacts"][0, :Lk, :Lk].float().cpu().numpy()
            c_sub = 0.5 * (c_sub + c_sub.T)
            np.fill_diagonal(c_sub, 0.0)
            c_list.append(c_sub.astype(np.float32))
            del out_un, toks_dev
            if device.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()

        valid_ks = [k for k in range(K) if lens[k] > 0]
        logp_list: List[np.ndarray] = [np.zeros((lens[k], 20), dtype=np.float32) for k in range(K)]
        if valid_ks:
            max_tok_len = max(int(token_list[k].shape[1]) for k in valid_ks)
            tgt_len = (((max_tok_len + 63) // 64) * 64) if pad_64 else max_tok_len

            n_masked = 6 * len(valid_ks)
            masked_batch = torch.full((n_masked, tgt_len), pad_idx, dtype=torch.long)
            meta_rows: List[Tuple[int, int, int]] = []
            row_i = 0
            for k in valid_ks:
                Lk = lens[k]
                toks = token_list[k][0]
                tlen = toks.shape[0]
                for offset in range(6):
                    masked_batch[row_i, :tlen] = toks
                    if offset < Lk:
                        pos_idx = torch.arange(offset, Lk, 6, dtype=torch.long)
                        masked_batch[row_i, 1 + pos_idx] = mask_idx
                    meta_rows.append((k, offset, Lk))
                    row_i += 1

            masked_batch = masked_batch.to(device)
            mb_size = 6 if tgt_len <= 768 else 3
            aa_tok_t = torch.as_tensor(aa_tok_ids, dtype=torch.long, device=device)

            per_k_buf = {k: torch.zeros((lens[k], 20), dtype=torch.float32, device=device) for k in valid_ks}
            for s in range(0, n_masked, mb_size):
                e = min(n_masked, s + mb_size)
                out_mk = model(masked_batch[s:e], repr_layers=[], return_contacts=False)
                logits_aa = out_mk["logits"].index_select(-1, aa_tok_t).float()
                del out_mk
                for bi, r_idx in enumerate(range(s, e)):
                    k, offset, Lk = meta_rows[r_idx]
                    if offset < Lk:
                        pos_idx = torch.arange(offset, Lk, 6, device=device)
                        per_k_buf[k][pos_idx] = torch.log_softmax(logits_aa[bi, 1 + pos_idx, :], dim=-1)
                del logits_aa
                if device.type == "mps" and tgt_len > 768:
                    torch.mps.empty_cache()

            for k in valid_ks:
                logp_list[k] = per_k_buf[k].cpu().numpy().astype(np.float32)
            del per_k_buf, masked_batch, aa_tok_t
            if device.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()

    return logp_list, c_list


def compute_aeon_coevo_z(
    r3_model,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    core_pos: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute tree-whitened APC Z-score matrix s_aeon_z [L, L] directly from r3_model.aeon."""
    L, N = enc_codons.shape
    if N < 3 or L < 2:
        return np.zeros((L, L), dtype=np.float32)
    w_np = whiten_mat(dist_mat.astype(np.float64))
    mds_np = compute_invariant_mds_coordinates(
        dist_mat.astype(np.float64), enc_codons=enc_codons.astype(np.int64), n_components=4
    )
    valid_LxN = enc_codons < 61

    with torch.inference_mode():
        r3_model._hook_outputs.clear()
        ec = torch.from_numpy(enc_codons.astype(np.int64)).unsqueeze(-1).to(device)
        ea = torch.from_numpy(enc_aas.astype(np.int64)).unsqueeze(-1).to(device)
        dm = torch.from_numpy(dist_mat.astype(np.float32)).to(device).unsqueeze(0).repeat(L, 1, 1)
        mc = torch.from_numpy(mds_np.astype(np.float32)).to(device).unsqueeze(0).repeat(L, 1, 1)
        pad = torch.from_numpy(~valid_LxN).to(device)
        r3_model.aeon(
            ec, ea, dist_matrix=dm, mds_coords=mc, padding_mask=pad, return_hidden=True, max_memory_mb=16384
        )
        last_nodes = (
            r3_model._hook_outputs[0]
            if len(r3_model._hook_outputs) == 1
            else torch.cat(r3_model._hook_outputs, dim=0)
        )
        r3_model._hook_outputs.clear()

        h_aa = last_nodes[:, 1:, 192:].float()
        v_t = torch.from_numpy(valid_LxN.astype(np.float32)).to(device).unsqueeze(-1)
        denom = torch.clamp(v_t.sum(dim=1, keepdim=True), min=1.0)
        mean_h = (h_aa * v_t).sum(dim=1, keepdim=True) / denom
        h_aa = (h_aa - mean_h) * v_t

        w_t = torch.from_numpy(w_np).to(device)
        hw = torch.einsum("tu,luc->ltc", w_t, h_aa)
        nrm = torch.linalg.norm(hw.reshape(L, -1), dim=1, keepdim=True).unsqueeze(-1)
        hw_n = hw / torch.clamp(nrm, min=1e-6)
        ma = torch.einsum("ltc,luc->ltu", hw_n, hw_n).reshape(L, N * N)
        s_ae = torch.sqrt(torch.clamp(ma @ ma.T, min=0.0) + 1e-12)
        s_aeon_apc = apc_correct_torch(s_ae).cpu().numpy()
        del ec, ea, dm, mc, pad, last_nodes, h_aa, w_t, hw, nrm, hw_n, ma, s_ae
        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    return zscore_long_range(s_aeon_apc, core_pos)


def extract_k4_esm2_and_graph(
    gid: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    r3_model,
    device: torch.device,
    cache_path: Optional[Union[str, Path]] = None,
    k_medoids: int = 4,
    k_long: int = 16,
    k_coevo: int = 8,
    z_thresh: float = 1.5,
    overwrite_cache: bool = False,
    exclude_indices: Optional[Sequence[int]] = None,
) -> dict:
    """Compute (or load verified cached) K=4 dispersed float32 ESM-2 priors & 6-feature symmetric graph."""
    if enc_codons is None or enc_aas is None or dist_mat is None:
        raise ValueError("enc_codons, enc_aas, and dist_mat must be provided.")
    L, N = enc_aas.shape
    if enc_codons.shape != (L, N) or dist_mat.shape != (N, N) or L < 1 or N < 1:
        raise ValueError(
            f"Incompatible shapes for extract_k4_esm2_and_graph: enc_codons={enc_codons.shape}, "
            f"enc_aas={enc_aas.shape}, dist_mat={dist_mat.shape}."
        )

    norm_cache_p = normalize_npz_path(cache_path) if cache_path is not None else None
    expected_fp = compute_k4_cache_fingerprint(
        enc_codons,
        enc_aas,
        dist_mat,
        r3_model,
        k_medoids=k_medoids,
        k_long=k_long,
        k_coevo=k_coevo,
        z_thresh=z_thresh,
        exclude_indices=exclude_indices,
    )

    if norm_cache_p is not None and norm_cache_p.exists() and not overwrite_cache:
        file_sha = hashlib.sha256(norm_cache_p.read_bytes()).hexdigest()
        with np.load(norm_cache_p, allow_pickle=False) as npz:
            files = set(npz.files)
            req = {"f_esm", "sigma_esm", "edge_src", "edge_dst", "edge_rev", "edge_feat"}
            if not req.issubset(files):
                raise ValueError(
                    f"Invalid K=4 cache archive at {norm_cache_p}: missing required arrays {sorted(req - files)}."
                )
            if "cache_schema" in files and "input_sha256" in files:
                schema_val = str(npz["cache_schema"].item())
                cached_fp = str(npz["input_sha256"].item())
                if schema_val != K4_CACHE_SCHEMA:
                    raise ValueError(
                        f"Unsupported K=4 cache schema '{schema_val}' at {norm_cache_p} (expected '{K4_CACHE_SCHEMA}')."
                    )
                if cached_fp != expected_fp:
                    raise ValueError(
                        f"K=4 cache input mismatch at {norm_cache_p}: cached archive belongs to a different "
                        f"alignment, tree, option set, or model. Pass a fresh --out-dir/--k4-cache or --overwrite-cache."
                    )
            else:
                # Unversioned legacy cache: accept ONLY if pinned bundled example digest matches both file & input.
                pinned_input = VERIFIED_BUNDLED_EXAMPLE_CACHES.get(file_sha)
                if pinned_input is None or pinned_input != expected_fp:
                    raise ValueError(
                        f"Unversioned or mismatched legacy K=4 cache at {norm_cache_p} does not match the current "
                        f"alignment/tree/options. Pass a fresh --out-dir/--k4-cache or --overwrite-cache."
                    )

            f_esm = npz["f_esm"].astype(np.float32)
            sigma_esm = npz["sigma_esm"].astype(np.float32)
            es = npz["edge_src"].astype(np.int32)
            ed = npz["edge_dst"].astype(np.int32)
            er = npz["edge_rev"].astype(np.int32)
            ef = npz["edge_feat"].astype(np.float32)

            if f_esm.shape != (L, 20) or sigma_esm.shape != (L, 20):
                raise ValueError(
                    f"K=4 cache shape mismatch at {norm_cache_p}: expected ({L}, 20), got {f_esm.shape} / {sigma_esm.shape}."
                )
            E_dir = int(es.size)
            if ed.shape != (E_dir,) or er.shape != (E_dir,) or ef.shape != (E_dir, 6):
                raise ValueError(f"Corrupt K=4 cache edge arrays at {norm_cache_p}.")
            if not (np.all(np.isfinite(f_esm)) and np.all(np.isfinite(sigma_esm)) and np.all(np.isfinite(ef))):
                raise ValueError(f"Non-finite values in K=4 cache at {norm_cache_p}.")
            if E_dir > 0:
                if np.min(es) < 0 or np.max(es) >= L or np.min(ed) < 0 or np.max(ed) >= L:
                    raise ValueError(f"Out-of-bounds edge indices in K=4 cache at {norm_cache_p}.")
                if np.min(er) < 0 or np.max(er) >= E_dir or not np.array_equal(er[er], np.arange(E_dir, dtype=np.int32)):
                    raise ValueError(f"Invalid reverse-edge map in K=4 cache at {norm_cache_p}.")

            if "medoid_idx" in files and "medoid_weights" in files:
                med_idx = npz["medoid_idx"].astype(np.int16)
                med_w = npz["medoid_weights"].astype(np.float32)
            else:
                chosen_legacy = select_k_dispersed_medoids(
                    dist_mat.astype(np.float64),
                    enc_codons.astype(np.int64),
                    k=min(k_medoids, max(N, 1)),
                    exclude_indices=exclude_indices,
                )
                dist_sub_l = dist_mat[np.ix_(chosen_legacy, chosen_legacy)].astype(np.float64)
                cod_sub_l = enc_codons[:, chosen_legacy].astype(np.int64)
                med_idx = np.asarray(chosen_legacy, dtype=np.int16)
                med_w = compute_site_acl_tree_weights(
                    dist_sub_l, np.ones((1, len(chosen_legacy)), dtype=bool), eps_rel=0.02, enc_codons=cod_sub_l
                )[0].astype(np.float32)

            return {
                "f_esm": f_esm,
                "sigma_esm": sigma_esm,
                "medoid_idx": med_idx,
                "medoid_weights": med_w,
                "edge_src": es,
                "edge_dst": ed,
                "edge_rev": er,
                "edge_feat": ef,
            }

    core_pos = np.arange(L, dtype=np.int64)
    chosen = select_k_dispersed_medoids(
        dist_mat.astype(np.float64),
        enc_codons.astype(np.int64),
        k=min(k_medoids, max(N, 1)),
        exclude_indices=exclude_indices,
    )
    K = len(chosen)

    seqs: List[str] = []
    valid_cols_per_k: List[np.ndarray] = []
    med_valid_LxK = np.zeros((L, K), dtype=bool)
    for k_i, t_idx in enumerate(chosen):
        col_aa = enc_aas[:, t_idx]
        v_idx = np.nonzero(col_aa < 20)[0]
        valid_cols_per_k.append(v_idx)
        med_valid_LxK[v_idx, k_i] = True
        seqs.append("".join(AA_ORDER[int(a)] for a in col_aa[v_idx]))

    esm_ctx = load_esm2_650m_context(device)
    logp_list, c_list = infer_medoids_esm2_fp32(esm_ctx, gid, seqs, device, pad_64=True)

    dist_sub = dist_mat[np.ix_(chosen, chosen)].astype(np.float64)
    cod_sub = enc_codons[:, chosen].astype(np.int64)
    w_site_med = compute_site_acl_tree_weights(dist_sub, med_valid_LxK, eps_rel=0.02, enc_codons=cod_sub)
    has_any_med = med_valid_LxK.any(axis=1)
    w_site_med[~has_any_med] = 0.0

    v_med = compute_site_acl_tree_weights(
        dist_sub, np.ones((1, K), dtype=bool), eps_rel=0.02, enc_codons=cod_sub
    )[0]

    f_mapped = np.zeros((K, L, 20), dtype=np.float64)
    C_sum = np.zeros((L, L), dtype=np.float64)
    W_pair = np.zeros((L, L), dtype=np.float64)
    for k_i in range(K):
        v_idx = valid_cols_per_k[k_i]
        if v_idx.size == 0:
            continue
        f_mapped[k_i, v_idx, :] = logp_list[k_i].astype(np.float64)
        wk = float(v_med[k_i])
        if wk > 0.0:
            C_sum[np.ix_(v_idx, v_idx)] += wk * c_list[k_i].astype(np.float64)
            W_pair[np.ix_(v_idx, v_idx)] += wk

    f_esm_bar = np.einsum("lk,kla->la", w_site_med, f_mapped)
    diff_f = f_mapped - f_esm_bar[None, :, :]
    var_esm = np.einsum("lk,kla->la", w_site_med, diff_f * diff_f)
    sigma_esm = np.sqrt(np.maximum(var_esm, 0.0))
    if np.any(~has_any_med):
        f_esm_bar[~has_any_med] = -math.log(20.0)
        sigma_esm[~has_any_med] = 0.0

    C_bar = np.where(W_pair > 1e-12, C_sum / np.maximum(W_pair, 1e-12), 0.0).astype(np.float32)
    C_bar = 0.5 * (C_bar + C_bar.T)
    np.fill_diagonal(C_bar, 0.0)

    s_aeon_z = compute_aeon_coevo_z(r3_model, enc_codons, enc_aas, dist_mat, core_pos, device)
    s_phylo_apc = phylo_coevo_matrix(enc_aas.astype(np.int64), whiten_mat(dist_mat.astype(np.float64)))
    s_phylo_z = zscore_long_range(s_phylo_apc, core_pos)

    undirected_pairs = set()
    for i in range(L):
        long_cands = []
        for j in range(L):
            if i == j:
                continue
            sep = abs(i - j)
            if 1 <= sep <= 4:
                undirected_pairs.add((i, j) if i < j else (j, i))
            elif sep >= 5:
                long_cands.append((float(C_bar[i, j]), j))
        long_cands.sort(key=lambda x: -x[0])
        for _, j in long_cands[:k_long]:
            undirected_pairs.add((i, j) if i < j else (j, i))

        sep_vec = np.abs(core_pos - i)
        cand_idx = np.nonzero((sep_vec >= 5) & (s_aeon_z[i] >= z_thresh))[0]
        if cand_idx.size > 0:
            order = np.argsort(-s_aeon_z[i, cand_idx])
            for j in cand_idx[order[:k_coevo]].tolist():
                undirected_pairs.add((i, j) if i < j else (j, i))

    sigma_site_mean = sigma_esm.mean(axis=-1)
    pairs_sorted = sorted(undirected_pairs)
    src_list, dst_list, rev_list, feat_list = [], [], [], []
    for k_e, (a, b) in enumerate(pairs_sorted):
        c_val = float(C_bar[a, b])
        sep = abs(a - b)
        is_loc = 1.0 if sep <= 4 else 0.0
        log1p_sep = float(np.log1p(sep))
        ae_z = float(np.clip(s_aeon_z[a, b], -5.0, 10.0) / 5.0)
        ph_z = float(np.clip(s_phylo_z[a, b], -5.0, 10.0) / 5.0)
        sig_edge = 0.5 * (float(sigma_site_mean[a]) + float(sigma_site_mean[b]))
        feat = [c_val, is_loc, log1p_sep, ae_z, ph_z, sig_edge]
        idx_fwd, idx_bwd = 2 * k_e, 2 * k_e + 1
        src_list.extend([a, b])
        dst_list.extend([b, a])
        rev_list.extend([idx_bwd, idx_fwd])
        feat_list.extend([feat, feat])

    out = {
        "f_esm": f_esm_bar.astype(np.float32),
        "sigma_esm": sigma_esm.astype(np.float32),
        "medoid_idx": np.asarray(chosen, dtype=np.int16),
        "medoid_weights": v_med.astype(np.float32),
        "edge_src": np.asarray(src_list, dtype=np.int32),
        "edge_dst": np.asarray(dst_list, dtype=np.int32),
        "edge_rev": np.asarray(rev_list, dtype=np.int32),
        "edge_feat": np.asarray(feat_list, dtype=np.float32).reshape(-1, 6),
    }
    if norm_cache_p is not None:
        save_verified_k4_cache(
            norm_cache_p,
            out,
            enc_codons,
            enc_aas,
            dist_mat,
            r3_model,
            k_medoids=k_medoids,
            k_long=k_long,
            k_coevo=k_coevo,
            z_thresh=z_thresh,
            exclude_indices=exclude_indices,
        )
    return out
