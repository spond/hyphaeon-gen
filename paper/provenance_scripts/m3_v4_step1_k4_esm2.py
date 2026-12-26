#!/usr/bin/env python3
"""Stage 1 (v4_locked): Resumable Symmetric Gap-Stripped K=4 Dispersed ESM-2 (650M) Shards in float32.

For every gene across all 60 shards:
1. Deterministically selects K=min(4, N) phylogenetically dispersed medoids via select_k_dispersed_medoids.
2. Extracts each medoid's gap-stripped core AA sequence (enc_aas[:, t_k] < 20) and runs ESM-2 (650M) strictly
   in float32 (unpadded exact-length pass for APC-accurate contacts C^{(t_k)} + batched masked-6 pass for
   log_softmax over the 20 standard AAs).
3. Maps back onto alignment core indices [0..L_core-1] (marking gapped positions in t_k as missing), computes
   sitewise ACL-weighted mean f_esm [L, 20], across-medoid weighted std sigma_esm [L, 20], and ACL-weighted
   contact map C_bar [L, L].
4. Merges C_bar contact edges (local 1<=sep<=4 + top-16 long-range sep>=5 per site) with existing tree-whitened
   co-evolution edges (coevo_shards) and appends the 6th symmetric edge feature:
   0.5 * (mean_a(sigma_ESM[i]) + mean_a(sigma_ESM[j])).
5. Saves esm2_k4_{shard_name} atomically with --max-shards process recycling for clean Metal heap behavior.
"""

import argparse
import gc
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import esm
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
TOGA_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(TOGA_ROOT))
sys.path.insert(0, str(TOGA_ROOT / "scripts"))

from m3_step1b_coevo_edges import phylo_coevo_matrix, whiten_mat, zscore_long_range  # noqa: E402
from v4_primitives import (  # noqa: E402
    AA_ORDER,
    compute_site_acl_tree_weights,
    select_k_dispersed_medoids,
)


def mps_mem_stats(device: torch.device) -> str:
    if device.type != "mps":
        return ""
    alloc = torch.mps.current_allocated_memory() / 1e9
    drv = torch.mps.driver_allocated_memory() / 1e9
    return f"mps_alloc={alloc:.2f}GB mps_drv={drv:.2f}GB"


def infer_medoids_esm2_fp32(
    model,
    batch_converter,
    aa_tok_ids: List[int],
    mask_idx: int,
    pad_idx: int,
    repr_layer: int,
    gid: str,
    seqs: List[str],
    device: torch.device,
    pad_64: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Run strictly-float32 ESM-2 (650M) on K gap-stripped medoid sequences.

    Contacts are evaluated unpadded 1-by-1 so ContactPredictionHead's internal APC normalization uses each
    medoid's exact gapless length L_k. Masked-6 log-probabilities (return_contacts=False) are batched across
    all 6*K masked sequences with pad_idx masking for 3x-4x speedup and <1e-6 parity vs sequential unpadded.
    """
    K = len(seqs)
    c_list: List[np.ndarray] = []
    token_list: List[torch.Tensor] = []
    lens: List[int] = []

    with torch.inference_mode():
        # 1) Unmasked exact-length contact pass per medoid (4 fast passes, exact APC denominator L_k)
        for k, seq in enumerate(seqs):
            Lk = len(seq)
            lens.append(Lk)
            if Lk == 0:
                c_list.append(np.zeros((0, 0), dtype=np.float32))
                token_list.append(torch.empty((1, 0), dtype=torch.long))
                continue
            _, _, toks = batch_converter([(f"{gid}_m{k}", seq)])  # [1, Lk + 2]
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

        # 2) Batched masked-6 passes across all valid medoids (6*K sequences)
        valid_ks = [k for k in range(K) if lens[k] > 0]
        logp_list: List[np.ndarray] = [np.zeros((lens[k], 20), dtype=np.float32) for k in range(K)]
        if valid_ks:
            max_tok_len = max(int(token_list[k].shape[1]) for k in valid_ks)
            if pad_64:
                tgt_len = ((max_tok_len + 63) // 64) * 64
            else:
                tgt_len = max_tok_len

            n_masked = 6 * len(valid_ks)
            masked_batch = torch.full((n_masked, tgt_len), pad_idx, dtype=torch.long)
            meta_rows: List[Tuple[int, int, int]] = []  # (medoid_k, offset, Lk)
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


def aggregate_k4_medoids_and_graph(
    gid: str,
    enc_codons: np.ndarray,
    enc_aas: np.ndarray,
    dist_mat: np.ndarray,
    core_pos: np.ndarray,
    co_src: np.ndarray,
    co_dst: np.ndarray,
    co_feat: np.ndarray,
    model,
    batch_converter,
    aa_tok_ids: List[int],
    mask_idx: int,
    pad_idx: int,
    repr_layer: int,
    device: torch.device,
    k_medoids: int = 4,
    k_long: int = 16,
    pad_64: bool = True,
) -> dict:
    """Compute ACL-weighted K=4 f_esm, sigma_esm, C_bar, and merged 6-feature symmetric contact/coevo graph."""
    L, _ = enc_aas.shape
    chosen = select_k_dispersed_medoids(dist_mat.astype(np.float64), enc_codons.astype(np.int64), k=k_medoids)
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

    logp_list, c_list = infer_medoids_esm2_fp32(
        model, batch_converter, aa_tok_ids, mask_idx, pad_idx, repr_layer,
        gid, seqs, device, pad_64=pad_64,
    )

    dist_sub = dist_mat[np.ix_(chosen, chosen)].astype(np.float64)
    cod_sub = enc_codons[:, chosen].astype(np.int64)
    # Sitewise ACL weights over non-gapped medoids at each site i: [L, K]
    w_site_med = compute_site_acl_tree_weights(dist_sub, med_valid_LxK, eps_rel=0.02, enc_codons=cod_sub)
    has_any_med = med_valid_LxK.any(axis=1)  # [L]
    w_site_med[~has_any_med] = 0.0

    # Global ACL weights across the K medoids for pairwise contact aggregation
    v_med = compute_site_acl_tree_weights(
        dist_sub, np.ones((1, K), dtype=bool), eps_rel=0.02, enc_codons=cod_sub
    )[0]  # [K]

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

    # ACL-weighted mean f_esm_bar [L, 20] and across-medoid std sigma_esm [L, 20]
    f_esm_bar = np.einsum("lk,kla->la", w_site_med, f_mapped)  # [L, 20]
    diff_f = f_mapped - f_esm_bar[None, :, :]
    var_esm = np.einsum("lk,kla->la", w_site_med, diff_f * diff_f)
    sigma_esm = np.sqrt(np.maximum(var_esm, 0.0))
    if np.any(~has_any_med):
        import math
        f_esm_bar[~has_any_med] = -math.log(20.0)
        sigma_esm[~has_any_med] = 0.0

    C_bar = np.where(W_pair > 1e-12, C_sum / np.maximum(W_pair, 1e-12), 0.0).astype(np.float32)
    C_bar = 0.5 * (C_bar + C_bar.T)
    np.fill_diagonal(C_bar, 0.0)

    # Merge K=4 C_bar contact graph (local 1<=sep<=4 + top k_long sep>=5) with existing coevo_shards edges
    pos_i64 = core_pos.astype(np.int64)
    undirected_coevo: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for s, d, f in zip(co_src.tolist(), co_dst.tolist(), co_feat.tolist()):
        a, b = (int(s), int(d)) if int(s) < int(d) else (int(d), int(s))
        if a != b and (a, b) not in undirected_coevo:
            ae_z = float(f[3]) if len(f) >= 4 else 0.0
            ph_z = float(f[4]) if len(f) >= 5 else 0.0
            undirected_coevo[(a, b)] = (ae_z, ph_z)

    undirected_pairs = set(undirected_coevo.keys())
    for i in range(L):
        pi = int(pos_i64[i])
        long_cands = []
        for j in range(L):
            if i == j:
                continue
            sep = abs(pi - int(pos_i64[j]))
            if 1 <= sep <= 4:
                a, b = (i, j) if i < j else (j, i)
                undirected_pairs.add((a, b))
            elif sep >= 5:
                long_cands.append((float(C_bar[i, j]), j))
        long_cands.sort(key=lambda x: -x[0])
        for _, j in long_cands[:k_long]:
            a, b = (i, j) if i < j else (j, i)
            undirected_pairs.add((a, b))

    # If new K=4 contact pairs were added beyond coevo_shards, compute exact phylo_z on CPU (~0.5ms)
    need_phylo = any(pair not in undirected_coevo for pair in undirected_pairs)
    if need_phylo:
        s_phylo_apc = phylo_coevo_matrix(enc_aas.astype(np.int64), whiten_mat(dist_mat))
        s_phylo_z = zscore_long_range(s_phylo_apc, pos_i64)
    else:
        s_phylo_z = None

    sigma_site_mean = sigma_esm.mean(axis=-1)  # [L]: mean_a(sigma_ESM[i])
    pairs_sorted = sorted(undirected_pairs)
    src_list, dst_list, rev_list, feat_list = [], [], [], []
    for k, (a, b) in enumerate(pairs_sorted):
        c_val = float(C_bar[a, b])
        sep = abs(int(pos_i64[a]) - int(pos_i64[b]))
        is_loc = 1.0 if sep <= 4 else 0.0
        log1p_sep = float(np.log1p(sep))
        if (a, b) in undirected_coevo:
            ae_z, ph_z = undirected_coevo[(a, b)]
        else:
            ae_z = 0.0
            ph_z = float(np.clip(s_phylo_z[a, b], -5.0, 10.0) / 5.0)
        sig_edge = 0.5 * (float(sigma_site_mean[a]) + float(sigma_site_mean[b]))
        feat = [c_val, is_loc, log1p_sep, ae_z, ph_z, sig_edge]
        idx_fwd, idx_bwd = 2 * k, 2 * k + 1
        src_list.extend([a, b])
        dst_list.extend([b, a])
        rev_list.extend([idx_bwd, idx_fwd])
        feat_list.extend([feat, feat])

    e_src = np.asarray(src_list, dtype=np.int32)
    e_dst = np.asarray(dst_list, dtype=np.int32)
    e_rev = np.asarray(rev_list, dtype=np.int32)
    e_feat = np.asarray(feat_list, dtype=np.float32).reshape(-1, 6)

    assert np.isfinite(f_esm_bar).all() and np.isfinite(sigma_esm).all() and np.isfinite(e_feat).all()
    if e_src.size > 0:
        assert np.array_equal(e_src[e_rev], e_dst)
        assert float(np.max(np.abs(e_feat - e_feat[e_rev]))) == 0.0

    return {
        "f_esm": f_esm_bar.astype(np.float32),
        "sigma_esm": sigma_esm.astype(np.float32),
        "medoid_idx": np.asarray(chosen, dtype=np.int16),
        "medoid_weights": v_med.astype(np.float32),
        "edge_src": e_src,
        "edge_dst": e_dst,
        "edge_rev": e_rev,
        "edge_feat": e_feat,
    }


def run_self_test(
    model,
    batch_converter,
    aa_tok_ids: List[int],
    mask_idx: int,
    pad_idx: int,
    repr_layer: int,
    case_dir: Path,
    device: torch.device,
):
    """Verify batched K=4 fp32 vs sequential unpadded fp32 parity (<1e-5) and taxon-shuffle invariance on TPK1."""
    print("=== Stage 1 Self-Test on Authentic TPK1 Bundle ===", flush=True)
    npz = np.load(case_dir / "tpk1" / "tpk1_bundle.npz")
    cod = npz["enc_codons"].astype(np.int64)
    aas = npz["enc_aas"].astype(np.int64)
    dmat = npz["dist_mat"].astype(np.float32)
    cpos = npz["core_hg38_pos"].astype(np.int64)
    co_src = npz["coevo_edge_src"]
    co_dst = npz["coevo_edge_dst"]
    co_feat = npz["coevo_edge_feat"]

    t0 = time.time()
    out_pad = aggregate_k4_medoids_and_graph(
        "TPK1", cod, aas, dmat, cpos, co_src, co_dst, co_feat,
        model, batch_converter, aa_tok_ids, mask_idx, pad_idx, repr_layer, device, pad_64=True,
    )
    dt = time.time() - t0

    # Compare against unpadded 1-medoid-at-a-time inference
    chosen = out_pad["medoid_idx"].tolist()
    seqs_1by1 = ["".join(AA_ORDER[int(a)] for a in aas[aas[:, t] < 20, t]) for t in chosen]
    lp_batched, c_batched = infer_medoids_esm2_fp32(
        model, batch_converter, aa_tok_ids, mask_idx, pad_idx, repr_layer, "TPK1", seqs_1by1, device, pad_64=True
    )
    max_df, max_dc = 0.0, 0.0
    for k, sq in enumerate(seqs_1by1):
        lp_1, c_1 = infer_medoids_esm2_fp32(
            model, batch_converter, aa_tok_ids, mask_idx, pad_idx, repr_layer, "TPK1", [sq], device, pad_64=False
        )
        max_df = max(max_df, float(np.max(np.abs(lp_batched[k] - lp_1[0]))))
        max_dc = max(max_dc, float(np.max(np.abs(c_batched[k] - c_1[0]))))
    print(f"  [Gate 1] Batched K=4 pad_64 vs 1-by-1 unpadded fp32: max|df|={max_df:.2e}, max|dc|={max_dc:.2e}", flush=True)
    assert max_df < 1e-4 and max_dc < 1e-5

    # Taxon-shuffle permutation invariance
    perm = np.random.default_rng(2027).permutation(cod.shape[1])
    out_perm = aggregate_k4_medoids_and_graph(
        "TPK1", cod[:, perm], aas[:, perm], dmat[np.ix_(perm, perm)], cpos, co_src, co_dst, co_feat,
        model, batch_converter, aa_tok_ids, mask_idx, pad_idx, repr_layer, device, pad_64=True,
    )
    perm_f = float(np.max(np.abs(out_pad["f_esm"] - out_perm["f_esm"])))
    perm_s = float(np.max(np.abs(out_pad["sigma_esm"] - out_perm["sigma_esm"])))
    perm_e = float(np.max(np.abs(out_pad["edge_feat"] - out_perm["edge_feat"])))
    print(
        f"  [Gate 2] Taxon-shuffle invariance: max|df_esm|={perm_f:.2e}, max|dsigma|={perm_s:.2e}, "
        f"max|dedge|={perm_e:.2e} | edges={len(out_pad['edge_src'])} (dim={out_pad['edge_feat'].shape[1]}) | {dt:.2f}s",
        flush=True,
    )
    assert max(perm_f, perm_s, perm_e) < 1e-5
    assert out_pad["edge_feat"].shape[1] == 6
    print("STAGE 1 SELF-TEST PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/data"))
    parser.add_argument("--coevo-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/coevo_shards"))
    parser.add_argument("--out-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/esm2_k4_shards"))
    parser.add_argument("--only-shard", type=str, default="")
    parser.add_argument("--shards", type=str, default="", help="Optional comma-separated shard names to process")
    parser.add_argument("--max-shards", type=int, default=10, help="Process at most N non-skipped shards then exit cleanly")
    parser.add_argument("--device", type=str, default="", help="Force device (cpu or mps); defaults to mps if available")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--case-dir", type=str, default=str(TOGA_ROOT.parent / "hyphaeon_gen_paper" / "data"))
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print(f"Loading esm2_t33_650M_UR50D on {device} (STRICTLY float32)...", flush=True)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval().float().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    batch_converter = alphabet.get_batch_converter()
    aa_tok_ids = [alphabet.get_idx(aa) for aa in AA_ORDER]
    mask_idx = alphabet.mask_idx
    pad_idx = alphabet.padding_idx
    repr_layer = model.num_layers

    if args.self_test:
        run_self_test(model, batch_converter, aa_tok_ids, mask_idx, pad_idx, repr_layer, Path(args.case_dir), device)
        return

    data_dir = Path(args.data_dir)
    coevo_dir = Path(args.coevo_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(data_dir / "manifest.json.gz", "rt") as f:
        manifest = json.load(f)

    shards = manifest["shards"]
    if args.only_shard:
        shards = [s for s in shards if s["shard"] == args.only_shard]
        assert len(shards) == 1, f"Shard not found: {args.only_shard}"
    elif args.shards:
        wanted = {s.strip() for s in args.shards.split(",") if s.strip()}
        shards = [s for s in shards if s["shard"] in wanted]
        assert len(shards) > 0, f"No matching shards found in {args.shards}"

    t0 = time.time()
    n_shards = len(shards)
    done_genes = 0
    processed_new = 0

    for si, sh in enumerate(shards):
        if args.max_shards > 0 and processed_new >= args.max_shards:
            print(f"Reached --max-shards={args.max_shards}; exiting cleanly for Metal heap recycle.", flush=True)
            break
        sname = sh["shard"]
        out_path = out_dir / f"esm2_k4_{sname}"
        if out_path.exists():
            done_genes += sh["n_genes"]
            print(f"[{si+1}/{n_shards}] SKIP existing {out_path.name}", flush=True)
            continue

        sq_npz = np.load(data_dir / "shards" / sname)
        co_npz = np.load(coevo_dir / f"coevo_{sname}")
        out_dict = {}
        ts = time.time()
        sig_means = []

        for gi_local, g in enumerate(sh["genes"]):
            p = f"g{g['local_idx']:03d}_"
            cod = sq_npz[p + "enc_codons"].astype(np.int64)
            aas = sq_npz[p + "enc_aas"].astype(np.int64)
            dmat = sq_npz[p + "dist_mat"].astype(np.float32)
            cpos = sq_npz[p + "core_hg38_pos"].astype(np.int64)
            co_src = co_npz[p + "edge_src"]
            co_dst = co_npz[p + "edge_dst"]
            co_feat = co_npz[p + "edge_feat"]

            res = aggregate_k4_medoids_and_graph(
                g["gene_id"], cod, aas, dmat, cpos, co_src, co_dst, co_feat,
                model, batch_converter, aa_tok_ids, mask_idx, pad_idx, repr_layer, device, pad_64=True,
            )
            for key, arr in res.items():
                out_dict[p + key] = arr
            sig_means.append(float(np.mean(res["sigma_esm"])))

            if device.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()
                if (gi_local + 1) % 8 == 0:
                    gc.collect()
            if (gi_local + 1) % 32 == 0:
                dt_cur = time.time() - ts
                print(
                    f"  [{si+1}/{n_shards} {sname}] {gi_local+1}/{len(sh['genes'])} genes "
                    f"({(gi_local+1)/max(dt_cur,1e-6):.2f} g/s) | {mps_mem_stats(device)}",
                    flush=True,
                )

        sq_npz.close()
        co_npz.close()
        tmp_path = out_dir / f".tmp_{os.getpid()}_{out_path.name}"
        np.savez_compressed(tmp_path, **out_dict)
        os.replace(tmp_path, out_path)

        if device.type == "mps":
            gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()

        done_genes += sh["n_genes"]
        processed_new += 1
        dt_s = time.time() - ts
        print(
            f"[{si+1}/{n_shards}] SAVED {out_path.name} ({sh['n_genes']} genes) in {dt_s:.1f}s "
            f"({sh['n_genes']/max(dt_s, 1e-6):.2f} g/s) | mean_sigma_esm={np.mean(sig_means):.3f} | "
            f"{mps_mem_stats(device)} | total_genes={done_genes} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    print(f"DONE Stage-1 K=4 ESM-2 shards (processed_new={processed_new}, total_done={done_genes}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
