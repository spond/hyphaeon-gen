#!/usr/bin/env python3
"""Constant-Shape `(40, 192)` Exact 20-AA Bidirectional ESM-2 Contact Teacher Extractor.

Operates strictly on Stage-B context-clade records (`v4_stageb_{shard}.pt`, where `medoid_aa`,
`pi_site`, and `edge_feat` come 100% from context clade T_in with zero leakage from held-out T_out).

Key speed & accuracy design:
1. Selects up to `max_edges` (default 5) spatially diverse, high-confidence 3D contacts
   (c_esm >= 0.30, 5 <= |v - u| <= win_len - 32) per gene, spanning both ultraconserved core
   contacts and semi-conserved contacts.
2. Evaluates each contact pair (u, v) in ONE single constant-shape `(40, win_len + 2 -> 192)`
   float32 forward pass (rows 0..19: u mutated across 20 AAs with v masked; rows 20..39: v mutated
   across 20 AAs with u masked), eliminating dynamic Metal shader recompilation on Apple MPS.
3. Projects every raw symmetrized coupling 0.5*(M_{u->v} + M_{v->u}^T) into the exact Rung-3
   equilibrium gauge:
       J_e^{ESM,(pi)} = (I - 1 pi_u^T) R_e (I - pi_v 1^T).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import esm
import numpy as np
import torch

from rank6_distill_primitives import (
    AA_ORDER,
    install_numpy_pickle_shim,
    project_matrix_pi_gauge_torch,
    save_atomic,
    tighten_candidate_graph,
)


def select_diverse_contact_edges(
    uu: np.ndarray,
    uv: np.ndarray,
    c_esm: np.ndarray,
    sep: np.ndarray,
    max_edges: int = 5,
    min_cp: float = 0.30,
    max_idx_span: int = 156,
) -> List[int]:
    """Greedily pick up to `max_edges` spatially dispersed long-range contacts sorted by c_esm."""
    idx_span = np.abs(uv - uu)
    valid = np.nonzero((c_esm >= float(min_cp)) & (sep >= 5) & (idx_span <= int(max_idx_span)))[0]
    if valid.size == 0:
        valid = np.nonzero((c_esm >= 0.25) & (sep >= 2) & (idx_span <= int(max_idx_span)))[0]
    if valid.size == 0:
        return []

    order = valid[np.argsort(-c_esm[valid], kind="mergesort")]
    chosen: List[int] = []
    used_centers: List[float] = []
    # Pass 1: spatially dispersed across different parts of the protein
    for ei in order.tolist():
        mid = 0.5 * float(int(uu[ei]) + int(uv[ei]))
        if all(abs(mid - c) >= 12.0 for c in used_centers):
            chosen.append(int(ei))
            used_centers.append(mid)
            if len(chosen) >= int(max_edges):
                return chosen
    # Pass 2: fill remaining budget with next strongest contacts
    chosen_set = set(chosen)
    for ei in order.tolist():
        if int(ei) not in chosen_set:
            chosen.append(int(ei))
            chosen_set.add(int(ei))
            if len(chosen) >= int(max_edges):
                break
    return chosen


@torch.inference_mode()
def extract_gene_esm2_teacher_constshape(
    rec: dict,
    model,
    batch_converter,
    aa_tok_ids: torch.Tensor,
    mask_idx: int,
    pad_idx: int,
    device: torch.device,
    max_edges: int = 5,
    min_cp: float = 0.30,
    win_aa: int = 190,
) -> dict:
    """Extract exact bidirectional pi-gauge ESM-2 contact teacher matrices using constant `(40, 192)` batches."""
    L = int(rec["L_core"])
    es = rec["edge_src"].numpy() if torch.is_tensor(rec["edge_src"]) else np.asarray(rec["edge_src"])
    ed = rec["edge_dst"].numpy() if torch.is_tensor(rec["edge_dst"]) else np.asarray(rec["edge_dst"])
    ef = rec["edge_feat"].numpy() if torch.is_tensor(rec["edge_feat"]) else np.asarray(rec["edge_feat"])

    undir_dir_idx = np.nonzero(es < ed)[0]
    if undir_dir_idx.size == 0 or L <= 2:
        return {"undir_edge_idx": np.zeros(0, dtype=np.int32), "j_pi": np.zeros((0, 20, 20), dtype=np.float16)}

    uu = es[undir_dir_idx]
    uv = ed[undir_dir_idx]
    uf = ef[undir_dir_idx]
    c_esm = uf[:, 0]
    sep = np.rint(np.expm1(uf[:, 2].astype(np.float64))).astype(np.int64)

    sel_local = select_diverse_contact_edges(
        uu, uv, c_esm, sep, max_edges=max_edges, min_cp=min_cp, max_idx_span=win_aa - 24
    )
    if not sel_local:
        return {"undir_edge_idx": np.zeros(0, dtype=np.int32), "j_pi": np.zeros((0, 20, 20), dtype=np.float16)}

    med_aa = rec["medoid_aa"].numpy() if torch.is_tensor(rec["medoid_aa"]) else np.asarray(rec["medoid_aa"])
    pi_site = rec["pi_site"].float() if torch.is_tensor(rec["pi_site"]) else torch.from_numpy(rec["pi_site"]).float()

    out_dir_indices: List[int] = []
    out_j_pi: List[np.ndarray] = []

    for k in sel_local:
        u0, v0 = int(uu[k]), int(uv[k])
        if L <= win_aa:
            w0, w1 = 0, L
        else:
            mid = (u0 + v0) // 2
            w0 = max(0, min(mid - win_aa // 2, L - win_aa))
            w1 = w0 + win_aa
        if not (w0 <= u0 < w1 and w0 <= v0 < w1):
            continue

        # Strictly unpadded exact-length tokens -> padding_mask is None in fair-esm (avoids MPS masked_fill stall!)
        sub_seq = "".join(AA_ORDER[min(max(int(a), 0), 19)] for a in med_aa[w0:w1])
        _, _, wt_tok_cpu = batch_converter([("w", sub_seq)])
        wt_dev = wt_tok_cpu.to(device)  # [1, L_sub + 2], zero pad_idx tokens!

        lu = 1 + (u0 - w0)
        lv = 1 + (v0 - w0)

        b_uv = wt_dev.repeat(20, 1)
        b_uv[:, lu] = aa_tok_ids
        b_uv[:, lv] = int(mask_idx)
        log_uv = model(b_uv, repr_layers=[], return_contacts=False)["logits"]
        lp_uv = torch.log_softmax(log_uv[:, lv, :].index_select(-1, aa_tok_ids).float(), dim=-1)
        del log_uv, b_uv

        b_vu = wt_dev.repeat(20, 1)
        b_vu[:, lv] = aa_tok_ids
        b_vu[:, lu] = int(mask_idx)
        log_vu = model(b_vu, repr_layers=[], return_contacts=False)["logits"]
        lp_vu = torch.log_softmax(log_vu[:, lu, :].index_select(-1, aa_tok_ids).float(), dim=-1)
        del log_vu, b_vu

        raw_sym = 0.5 * (lp_uv + lp_vu.T).cpu()
        j_pi = project_matrix_pi_gauge_torch(raw_sym, pi_site[u0], pi_site[v0])

        out_dir_indices.append(int(undir_dir_idx[k]))
        out_j_pi.append(j_pi.numpy().astype(np.float16))

    if not out_dir_indices:
        return {"undir_edge_idx": np.zeros(0, dtype=np.int32), "j_pi": np.zeros((0, 20, 20), dtype=np.float16)}

    return {
        "undir_edge_idx": np.asarray(out_dir_indices, dtype=np.int32),
        "j_pi": np.stack(out_j_pi, axis=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_r3_stageb"))
    ap.add_argument("--out-dir", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga/cache_v4_esm2_teacher"))
    ap.add_argument("--shards", type=str, required=True)
    ap.add_argument("--max-genes", type=int, default=96, help="Max teacher genes per shard (0 = all 256)")
    ap.add_argument("--max-edges", type=int, default=5)
    ap.add_argument("--min-cp", type=float, default=0.30)
    ap.add_argument("--win-aa", type=int, default=128)
    ap.add_argument("--k-esm-lr", type=int, default=6)
    ap.add_argument("--k-coevo-lr", type=int, default=4)
    ap.add_argument("--coevo-z-min", type=float, default=2.0)
    ap.add_argument("--device", type=str, default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    install_numpy_pickle_shim()
    dev = torch.device(args.device) if args.device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    print(f"Loading ESM-2-650M in float32 (const shape 40x192) on {dev}...", flush=True)
    t_load = time.time()
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(dev)
    batch_converter = alphabet.get_batch_converter()
    aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in AA_ORDER], dtype=torch.long, device=dev)
    mask_idx = alphabet.mask_idx
    pad_idx = alphabet.padding_idx
    print(f"Loaded ESM-2-650M in {time.time() - t_load:.1f}s", flush=True)

    shard_list = [s.strip() for s in args.shards.split(",") if s.strip()]
    for sname in shard_list:
        out_file = out_dir / f"esm2_teacher_{sname}.pt"
        if out_file.exists() and not args.overwrite:
            print(f"[SKIP] {out_file} already exists.", flush=True)
            continue
        in_file = cache_dir / f"v4_stageb_{sname}.pt"
        assert in_file.exists(), f"Missing Stage-B shard cache: {in_file}"
        recs = torch.load(in_file, map_location="cpu", weights_only=False)
        n_do = len(recs) if args.max_genes <= 0 else min(len(recs), int(args.max_genes))

        t0 = time.time()
        shard_payload: Dict[str, dict] = {}
        n_edges_tot = 0
        for idx in range(n_do):
            rec = recs[idx]
            L = int(rec["L_core"])
            es_np = rec["edge_src"].numpy() if torch.is_tensor(rec["edge_src"]) else np.asarray(rec["edge_src"])
            ed_np = rec["edge_dst"].numpy() if torch.is_tensor(rec["edge_dst"]) else np.asarray(rec["edge_dst"])
            er_np = rec["edge_rev"].numpy() if torch.is_tensor(rec["edge_rev"]) else np.asarray(rec["edge_rev"])
            ef_np = rec["edge_feat"].numpy() if torch.is_tensor(rec["edge_feat"]) else np.asarray(rec["edge_feat"])
            ns, nd, nr, nf, _, _ = tighten_candidate_graph(
                L, es_np, ed_np, er_np, ef_np,
                k_esm_lr=args.k_esm_lr, k_coevo_lr=args.k_coevo_lr, coevo_z_min=args.coevo_z_min,
            )
            rec_pruned = {
                "L_core": L,
                "medoid_aa": rec["medoid_aa"],
                "pi_site": rec["pi_site"],
                "edge_src": ns,
                "edge_dst": nd,
                "edge_rev": nr,
                "edge_feat": nf,
            }
            out_g = extract_gene_esm2_teacher_constshape(
                rec_pruned,
                model,
                batch_converter,
                aa_tok_ids,
                mask_idx,
                pad_idx,
                dev,
                max_edges=args.max_edges,
                min_cp=args.min_cp,
                win_aa=args.win_aa,
            )
            shard_payload[rec["gene_id"]] = out_g
            n_edges_tot += int(len(out_g["undir_edge_idx"]))
            if (idx + 1) % 24 == 0 or (idx + 1) == n_do:
                el = time.time() - t0
                rate = el / (idx + 1)
                print(
                    f"  [{sname}] {idx+1}/{n_do} genes | edges/gene={n_edges_tot/(idx+1):.1f} | "
                    f"{rate:.2f}s/gene | elapsed={el:.1f}s",
                    flush=True,
                )
                if dev.type == "mps":
                    torch.mps.empty_cache()

        save_atomic(
            {
                "shard": sname,
                "max_genes": n_do,
                "max_edges": args.max_edges,
                "min_cp": args.min_cp,
                "win_aa": args.win_aa,
                "genes": shard_payload,
            },
            out_file,
        )
        print(f"Saved {out_file} ({len(shard_payload)} genes, total teacher edges={n_edges_tot})", flush=True)


if __name__ == "__main__":
    main()
