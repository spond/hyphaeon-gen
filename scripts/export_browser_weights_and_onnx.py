#!/usr/bin/env python3
"""Export browser `.hgw` weights, INT8 ONNX ESM-2 tiers (35M / 150M / 650M),
teacher-distilled 35M & 150M browser heads, and pre-cached showcase packs.

Run heavy PyTorch/ESM-2 steps on m3.local (never on thin client hosts).
Usage:
  python3 scripts/export_browser_weights_and_onnx.py \
      --out-dir /tmp/hyphaeon_browser_export \
      --distill-tiers 35m,150m \
      --export-onnx \
      --export-packs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hyphaeon_gen.inference import load_hyphaeon_gen  # noqa: E402
from hyphaeon_gen.primitives import (  # noqa: E402
    AA_ORDER,
    CODON_TO_AA_NP,
    compute_equilibrium_aa_marginal_torch,
    compute_invariant_mds_coordinates,
    compute_site_acl_tree_weights,
    compute_site_teff,
    compute_w_esm_and_entropy_torch,
    select_k_dispersed_medoids,
)
from hyphaeon_gen.esm2_priors import (  # noqa: E402
    compute_aeon_coevo_z,
    phylo_coevo_matrix,
    whiten_mat,
    zscore_long_range,
)
from hyphaeon_gen.sparsej import SparseJRung4Rank6Head  # noqa: E402

HGW_MAGIC = b"HGW1\x00\x00\x00\x00"

BLIND_EB_CONSTANTS = {
    "alpha_floor": 0.25,
    "alpha_span": 0.75,
    "kappa_eb": 8.0,
    "degree_damp": 0.55,
    "degree_scale": 0.50,
    "depth_weight": 0.0,
    "depth_offset": 2.0,
}

ESM_TIER_SPECS = {
    "35m": {"hub_fn": "esm2_t12_35M_UR50D", "onnx_name": "esm2_t12_35m_int8.onnx"},
    "150m": {"hub_fn": "esm2_t30_150M_UR50D", "onnx_name": "esm2_t30_150m_int8.onnx"},
    "650m": {"hub_fn": "esm2_t33_650M_UR50D", "onnx_name": "esm2_t33_650m_int8.onnx"},
}


def iter_active_r3_tensors(r3_state: Dict[str, torch.Tensor]) -> List[Tuple[str, torch.Tensor]]:
    """Keep strictly active Rung-3 encoder/head tensors, omitting dead/unused weights."""
    keep_prefixes = (
        "aeon.pos_embedding",
        "aeon.root_token",
        "aeon.codon_embedding.weight",
        "aeon.aa_embedding.weight",
        "aeon.mds_proj.",
        "aeon.row_norms.",
        "site_head.",
    )
    active_layer_parts = (
        ".phylo_w1",
        ".rope_freqs",
        ".alpha_skip",
        ".q_proj.",
        ".k_proj.",
        ".v_proj.",
        ".out_proj.",
    )
    out: List[Tuple[str, torch.Tensor]] = []
    for k in sorted(r3_state.keys()):
        if k.startswith(keep_prefixes):
            out.append((k, r3_state[k]))
        elif k.startswith("aeon.row_layers.") and any(p in k for p in active_layer_parts):
            out.append((k, r3_state[k]))
    return out


def write_hgw(
    out_path: Path,
    tier: str,
    calib: Dict[str, float],
    r4_cfg: Dict[str, Any],
    m_max: float,
    r3_state: Dict[str, torch.Tensor],
    r4_state: Dict[str, torch.Tensor],
    use_fp16_weights: bool = True,
) -> Path:
    """Serialize compact aligned little-endian binary `.hgw` model pack."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs: List[Tuple[str, torch.Tensor]] = []
    for k, v in iter_active_r3_tensors(r3_state):
        pairs.append((f"r3.{k}", v))
    for k in sorted(r4_state.keys()):
        pairs.append((f"r4.{k}", r4_state[k]))

    manifest_tensors: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    offset = 0
    for name, ten in pairs:
        arr = ten.detach().cpu().contiguous()
        if use_fp16_weights and arr.ndim >= 2 and arr.numel() >= 128 and arr.dtype in (torch.float32, torch.float16, torch.bfloat16):
            np_arr = arr.to(torch.float16).numpy()
            dtype_tag = "f16"
        else:
            np_arr = arr.to(torch.float32).numpy()
            dtype_tag = "f32"
        raw = np_arr.tobytes(order="C")
        pad = (-len(raw)) % 4
        if pad:
            raw = raw + (b"\x00" * pad)
        manifest_tensors.append({
            "name": name,
            "dtype": dtype_tag,
            "shape": list(np_arr.shape),
            "offset": offset,
            "nbytes": len(np_arr.tobytes(order="C")),
        })
        chunks.append(raw)
        offset += len(raw)

    header = {
        "format": "HYPHAEON_WASM_V1",
        "tier": str(tier),
        "calib": {
            "kappa_0": float(calib["kappa_0"]),
            "delta_2h": float(calib["delta_2h"]),
            "delta_3h": float(calib["delta_3h"]),
            "beta_0": float(calib["beta_0"]),
            "c_tree": float(calib.get("c_tree", 1.0)),
            "c_0": float(calib.get("c_0", 1.0)),
            "omega_0": float(calib.get("omega_0", 0.37820269)),
            "m_max": float(m_max),
        },
        "r4_cfg": dict(r4_cfg),
        "blind_eb": dict(BLIND_EB_CONSTANTS),
        "tensors": manifest_tensors,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_h = (-len(header_bytes)) % 4
    header_padded = header_bytes + (b" " * pad_h)

    with open(out_path, "wb") as fh:
        fh.write(HGW_MAGIC)
        fh.write(struct.pack("<I", len(header_padded)))
        fh.write(header_padded)
        for ch in chunks:
            fh.write(ch)
    print(f"[HGW] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(manifest_tensors)} tensors)")
    return out_path


class OnnxSafeRotaryEmbedding(nn.Module):
    """Stateless ONNX-traceable RoPE replacing fair-esm's length-cached RotaryEmbedding."""

    def __init__(self, inv_freq: torch.Tensor, max_seq_len: int = 2048):
        super().__init__()
        t = torch.arange(max_seq_len, dtype=inv_freq.dtype, device=inv_freq.device)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_buf", emb.cos().unsqueeze(0))
        self.register_buffer("sin_buf", emb.sin().unsqueeze(0))

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = k.shape[-2]
        cos = self.cos_buf[:, :seq_len, :]
        sin = self.sin_buf[:, :seq_len, :]
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q_rot = (q * cos) + (torch.cat((-q2, q1), dim=-1) * sin)
        k_rot = (k * cos) + (torch.cat((-k2, k1), dim=-1) * sin)
        return q_rot, k_rot


class Esm2PriorAndContactONNX(nn.Module):
    """ONNX-clean wrapper around fair-esm ESM-2 returning log-softmax AA priors and 3D contacts."""

    def __init__(self, esm_model: nn.Module, aa_tok_ids: Sequence[int]):
        super().__init__()
        self.model = esm_model.eval().float()
        # Replace cached RoPE modules so ONNX dynamic seq_len slices cleanly at any length <= 2048
        for layer in self.model.layers:
            if getattr(layer.self_attn, "rot_emb", None) is not None:
                inv_f = layer.self_attn.rot_emb.inv_freq.detach().clone()
                layer.self_attn.rot_emb = OnnxSafeRotaryEmbedding(inv_f)
        self.register_buffer("aa_tok_ids", torch.tensor(list(aa_tok_ids), dtype=torch.long))
        self.register_buffer("pos_buf", torch.arange(2048, dtype=torch.long))
        self.num_attn_channels = int(len(esm_model.layers) * esm_model.attention_heads)
        self.pad_idx = int(esm_model.padding_idx)
        self.mask_idx = int(esm_model.mask_idx)
        self.eos_idx = int(esm_model.eos_idx)
        self.embed_scale = float(esm_model.embed_scale)
        self.token_dropout = bool(esm_model.token_dropout)
        self.append_eos = bool(esm_model.contact_head.append_eos)
        self.prepend_bos = bool(esm_model.contact_head.prepend_bos)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        padding_mask = input_ids.eq(self.pad_idx)
        x = self.embed_scale * self.model.embed_tokens(input_ids)
        if self.token_dropout:
            is_mask = input_ids.eq(self.mask_idx)
            x = torch.where(is_mask.unsqueeze(-1), torch.zeros_like(x), x)
            mask_ratio_train = 0.15 * 0.8
            src_lengths = (~padding_mask).sum(dim=-1).to(x.dtype).clamp(min=1.0)
            mask_ratio_obs = is_mask.sum(dim=-1).to(x.dtype) / src_lengths
            scale = ((1.0 - mask_ratio_train) / (1.0 - mask_ratio_obs).clamp(min=1e-4)).unsqueeze(-1).unsqueeze(-1)
            x = x * scale
        valid_f = (~padding_mask).to(x.dtype)
        x = x * valid_f.unsqueeze(-1)

        # (B, T, E) -> (T, B, E)
        x = x.transpose(0, 1)
        attn_weights = []
        for layer in self.model.layers:
            x, attn = layer(x, self_attn_padding_mask=padding_mask, need_head_weights=True)
            attn_weights.append(attn.transpose(1, 0))

        x = self.model.emb_layer_norm_after(x).transpose(0, 1)
        logits = self.model.lm_head(x)
        aa_logits = logits.index_select(-1, self.aa_tok_ids)
        aa_logprobs = F.log_softmax(aa_logits, dim=-1)

        # B x L x H x T x T
        attentions = torch.stack(attn_weights, dim=1)
        attn_mask = valid_f.unsqueeze(1) * valid_f.unsqueeze(2)
        attentions = attentions * attn_mask.unsqueeze(1).unsqueeze(1)
        if self.append_eos:
            eos_mask = input_ids.ne(self.eos_idx).to(attentions.dtype)
            eos_2d = eos_mask.unsqueeze(1) * eos_mask.unsqueeze(2)
            attentions = attentions * eos_2d.unsqueeze(1).unsqueeze(1)
            attentions = attentions[..., :-1, :-1]
        if self.prepend_bos:
            attentions = attentions[..., 1:, 1:]

        seqlen = attentions.shape[3]
        att = attentions.reshape(attentions.shape[0], self.num_attn_channels, seqlen, seqlen)
        att = att + att.transpose(-1, -2)
        # APC
        a_sum = att.sum(dim=-1, keepdim=True)
        a_sum2 = att.sum(dim=-2, keepdim=True)
        a_tot = att.sum(dim=(-1, -2), keepdim=True).clamp(min=1e-12)
        att_apc = att - (a_sum * a_sum2) / a_tot
        # zero diagonal on dynamic (seqlen, seqlen) without torch.eye constant tracing
        pos_idx = self.pos_buf[:seqlen]
        diag_mask = pos_idx.unsqueeze(0).ne(pos_idx.unsqueeze(1)).to(att_apc.dtype)
        att_apc = att_apc * diag_mask.unsqueeze(0).unsqueeze(0)
        att_ch = att_apc.permute(0, 2, 3, 1)
        contacts = torch.sigmoid(self.model.contact_head.regression(att_ch).squeeze(3))
        contacts = 0.5 * (contacts + contacts.transpose(-1, -2)) * diag_mask.unsqueeze(0)
        return aa_logprobs, contacts


def export_onnx_tier(tier: str, out_dir: Path) -> Path:
    import esm
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    spec = ESM_TIER_SPECS[tier]
    hub_fn = getattr(esm.pretrained, spec["hub_fn"])
    esm_model, alphabet = hub_fn()
    esm_model = esm_model.eval().float().cpu()
    aa_tok_ids = [alphabet.get_idx(aa) for aa in AA_ORDER]
    wrapper = Esm2PriorAndContactONNX(esm_model, aa_tok_ids).eval()

    # Sample input with padding AND mask so dynamic shapes + mask/pad branches trace cleanly
    dummy_tokens = torch.full((2, 14), int(alphabet.padding_idx), dtype=torch.long)
    bc = alphabet.get_batch_converter()
    _, _, btok = bc([("s0", "MKTAYIAKQR"), ("s1", "MKTAYIAK")])
    dummy_tokens[:, : btok.shape[1]] = btok
    dummy_tokens[1, 3] = int(alphabet.mask_idx)

    with torch.no_grad():
        ref_out = esm_model(dummy_tokens, repr_layers=[], return_contacts=True)
        ref_lp = F.log_softmax(ref_out["logits"][:, :, aa_tok_ids], dim=-1).numpy()
        ref_c = ref_out["contacts"].numpy()
        ref_c = 0.5 * (ref_c + ref_c.transpose(0, 2, 1))
        for b in range(ref_c.shape[0]):
            np.fill_diagonal(ref_c[b], 0.0)
        w_lp, w_c = wrapper(dummy_tokens)
        assert float(np.max(np.abs(w_lp.numpy() - ref_lp))) < 1e-4, "Wrapper logp mismatch"
        # Compare unpadded sample 0 contacts
        assert float(np.max(np.abs(w_c[0, :10, :10].numpy() - ref_c[0, :10, :10]))) < 1e-4, "Wrapper contact mismatch"

    fp32_p = out_dir / f"tmp_{tier}_fp32.onnx"
    q8_p = out_dir / spec["onnx_name"]
    torch.onnx.export(
        wrapper,
        (dummy_tokens,),
        str(fp32_p),
        input_names=["input_ids"],
        output_names=["aa_logprobs", "contacts"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "aa_logprobs": {0: "batch", 1: "seq_len"},
            "contacts": {0: "batch", 1: "res_i", 2: "res_j"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Check if external data files were created (happens near 2GB threshold, here 650M fp32 is ~2.6GB!)
    ext_files = list(out_dir.glob(f"tmp_{tier}_fp32.onnx*"))
    print(f"[ONNX] Exported {tier} fp32 artifacts: {[p.name for p in ext_files]}")
    extra_opts = {"DisableShapeInference": True} if tier == "650m" else {}
    quantize_dynamic(
        model_input=str(fp32_p),
        model_output=str(q8_p),
        weight_type=QuantType.QInt8,
        per_channel=True,
        use_external_data_format=False,
        extra_options=extra_opts,
    )
    for ep in ext_files:
        ep.unlink(missing_ok=True)

    # Verify single-file ONNX loads and tracks PyTorch on a different dynamic length (L=23)
    sess = ort.InferenceSession(str(q8_p), providers=["CPUExecutionProvider"])
    _, _, test_tok = bc([("t0", "MVLSPADKTNVKAAWGKVGAHAG")])
    with torch.no_grad():
        t_ref = esm_model(test_tok, repr_layers=[], return_contacts=True)
        t_lp = F.log_softmax(t_ref["logits"][:, :, aa_tok_ids], dim=-1).numpy()
        t_c = t_ref["contacts"].numpy()
        t_c = 0.5 * (t_c + t_c.transpose(0, 2, 1))
        np.fill_diagonal(t_c[0], 0.0)
    o_lp, o_c = sess.run(None, {"input_ids": test_tok.numpy().astype(np.int64)})
    lp_err = float(np.max(np.abs(o_lp[:, 1:-1, :] - t_lp[:, 1:-1, :])))
    c_err = float(np.max(np.abs(o_c - t_c)))
    print(f"[ONNX] Verified {q8_p.name} ({q8_p.stat().st_size / 1e6:.1f} MB): max |d_logp|={lp_err:.4f}, max |d_contact|={c_err:.4f}")
    return q8_p


def extract_medoids_fast(wrapper_or_model, alphabet, aa_tok_ids, seqs: List[str], device: torch.device) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    bc = alphabet.get_batch_converter()
    pad_idx = int(alphabet.padding_idx)
    toks_list: List[torch.Tensor] = []
    lens: List[int] = []
    for k, seq in enumerate(seqs):
        lens.append(len(seq))
        _, _, toks = bc([(f"m{k}", seq)])
        toks_list.append(toks[0])
    max_t = max(int(t.shape[0]) for t in toks_list)
    tgt_len = ((max_t + 63) // 64) * 64
    logp_list: List[np.ndarray] = []
    c_list: List[np.ndarray] = []
    if device.type == "mps" and max_t > 384:
        for k, tok in enumerate(toks_list):
            Lk = lens[k]
            t_pad = ((int(tok.shape[0]) + 63) // 64) * 64
            b1 = torch.full((1, t_pad), pad_idx, dtype=torch.long)
            b1[0, : tok.shape[0]] = tok
            with torch.inference_mode():
                lp_b, c_b = wrapper_or_model(b1.to(device))
                lp_np = lp_b[0, 1 : 1 + Lk, :].float().cpu().numpy().astype(np.float32)
                c_np = c_b[0, :Lk, :Lk].float().cpu().numpy()
                del lp_b, c_b
            torch.mps.empty_cache()
            logp_list.append(lp_np)
            c_sub = 0.5 * (c_np + c_np.T)
            np.fill_diagonal(c_sub, 0.0)
            c_list.append(c_sub.astype(np.float32))
        return logp_list, c_list

    batch = torch.full((len(seqs), tgt_len), pad_idx, dtype=torch.long)
    for k, tok in enumerate(toks_list):
        batch[k, : tok.shape[0]] = tok
    with torch.inference_mode():
        lp_b, c_b = wrapper_or_model(batch.to(device))
        lp_np = lp_b.float().cpu().numpy()
        c_np = c_b.float().cpu().numpy()
    if device.type == "mps":
        torch.mps.empty_cache()
    for k, Lk in enumerate(lens):
        logp_list.append(lp_np[k, 1 : 1 + Lk, :].astype(np.float32))
        c_sub = 0.5 * (c_np[k, :Lk, :Lk] + c_np[k, :Lk, :Lk].T)
        np.fill_diagonal(c_sub, 0.0)
        c_list.append(c_sub.astype(np.float32))
    return logp_list, c_list


def distill_browser_tier(
    tier: str,
    ckpt_path: Path,
    toga_root: Path,
    n_train_genes: int,
    epochs: int,
    out_dir: Path,
    device: torch.device,
    esm_k4_dir: Path | None = None,
) -> Path:
    import esm

    loaded = load_hyphaeon_gen(str(ckpt_path), device=str(device))
    t_r3 = loaded["r3_model"]
    t_r4 = loaded["r4_head"]
    cal = loaded["calib"]
    r4_cfg = loaded["r4_cfg"]
    m_max = float(loaded["m_max"])

    hub_fn = getattr(esm.pretrained, ESM_TIER_SPECS[tier]["hub_fn"])
    esm_model, alphabet = hub_fn()
    aa_tok_ids = [alphabet.get_idx(aa) for aa in AA_ORDER]
    esm_wrapper = Esm2PriorAndContactONNX(esm_model, aa_tok_ids).eval().to(device)

    data_shards_dir = toga_root / "data" / "shards"
    esm_shards_dir = esm_k4_dir if esm_k4_dir is not None else (toga_root / "esm2_k4_shards")
    train_data_shards = sorted(f for f in os.listdir(data_shards_dir) if f.startswith("train_shard_"))
    records: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    print(f"[Distill {tier}] Extracting K=4 features and 650M teacher targets for up to {n_train_genes} alignments...")
    for s_name in train_data_shards:
        if len(records) >= n_train_genes:
            break
        suffix = s_name.replace("train_shard_", "")
        e_name = f"esm2_k4_train_shard_{suffix}"
        if not (esm_shards_dir / e_name).exists():
            continue
        dz = np.load(data_shards_dir / s_name, allow_pickle=False)
        ez = np.load(esm_shards_dir / e_name, allow_pickle=False)
        gids = sorted({k.split("_", 1)[0] for k in dz.files if k.endswith("_enc_codons")})
        for gid in gids:
            if len(records) >= n_train_genes:
                break
            ec = dz[f"{gid}_enc_codons"].astype(np.int64)
            ea = dz[f"{gid}_enc_aas"].astype(np.int64)
            L, N = ec.shape
            if L < 30 or L > 750 or N < 4:
                continue
            dm = dz[f"{gid}_dist_mat"].astype(np.float64)
            f_650 = ez[f"{gid}_f_esm"].astype(np.float32)
            s_650 = ez[f"{gid}_sigma_esm"].astype(np.float32)
            es_650 = ez[f"{gid}_edge_src"].astype(np.int64)
            ed_650 = ez[f"{gid}_edge_dst"].astype(np.int64)
            ef_650 = ez[f"{gid}_edge_feat"].astype(np.float32)
            med_idx = ez[f"{gid}_medoid_idx"].astype(np.int64)

            # Tier ESM-2 K=4 extraction on the exact same K=4 medoids & ACL weights
            seqs_k: List[str] = []
            valid_cols: List[np.ndarray] = []
            med_valid = np.zeros((L, len(med_idx)), dtype=bool)
            for ki, ti in enumerate(med_idx.tolist()):
                col_a = ea[:, ti]
                vi = np.nonzero(col_a < 20)[0]
                if len(vi) == 0:
                    vi = np.array([0], dtype=np.int64)
                    seqs_k.append("M")
                else:
                    seqs_k.append("".join(AA_ORDER[int(a)] for a in col_a[vi]))
                    med_valid[vi, ki] = True
                valid_cols.append(vi)

            logp_k, c_k = extract_medoids_fast(esm_wrapper, alphabet, aa_tok_ids, seqs_k, device)
            dist_sub = dm[np.ix_(med_idx, med_idx)]
            cod_sub = ec[:, med_idx]
            w_site_med = compute_site_acl_tree_weights(dist_sub, med_valid, eps_rel=0.02, enc_codons=cod_sub)
            has_any = med_valid.any(axis=1)
            w_site_med[~has_any] = 0.0
            v_med = compute_site_acl_tree_weights(dist_sub, np.ones((1, len(med_idx)), dtype=bool), eps_rel=0.02, enc_codons=cod_sub)[0]

            f_map = np.zeros((len(med_idx), L, 20), dtype=np.float64)
            C_sum = np.zeros((L, L), dtype=np.float64)
            W_pair = np.zeros((L, L), dtype=np.float64)
            for ki, vi in enumerate(valid_cols):
                if not med_valid[:, ki].any():
                    continue
                f_map[ki, vi, :] = logp_k[ki]
                wk = float(v_med[ki])
                if wk > 0:
                    C_sum[np.ix_(vi, vi)] += wk * c_k[ki]
                    W_pair[np.ix_(vi, vi)] += wk
            f_tier = np.einsum("lk,kla->la", w_site_med, f_map)
            diff_f = f_map - f_tier[None, :, :]
            s_tier = np.sqrt(np.maximum(np.einsum("lk,kla->la", w_site_med, diff_f * diff_f), 0.0))
            if np.any(~has_any):
                f_tier[~has_any] = -math.log(20.0)
                s_tier[~has_any] = 0.0
            C_tier = np.where(W_pair > 1e-12, C_sum / np.maximum(W_pair, 1e-12), 0.0).astype(np.float32)
            C_tier = 0.5 * (C_tier + C_tier.T)
            np.fill_diagonal(C_tier, 0.0)

            # Shared frozen aeon encoding!
            valid_LxN = ec < 61
            acl_np = compute_site_acl_tree_weights(dm, valid_LxN, eps_rel=0.02, enc_codons=ec)
            mds_np = compute_invariant_mds_coordinates(dm, enc_codons=ec, n_components=4)
            teff_np = compute_site_teff(dm, valid_LxN, enc_codons=ec)
            log_pi_aa = np.full(20, -math.log(20.0), dtype=np.float32)
            # Gene CF3x4 codon equilibrium
            from hyphaeon_gen.primitives import compute_empirical_cf3x4
            _, pi_cf, pi_aa = compute_empirical_cf3x4(ec)
            log_pi_aa_t = torch.from_numpy(np.log(np.maximum(pi_aa, 1e-12)).astype(np.float32)).to(device)
            pi_cf_t = torch.from_numpy(pi_cf.astype(np.float32)).to(device)

            with torch.inference_mode():
                # Frozen aeon pass once for both teacher & student!
                out_t = t_r3.encode_clade(
                    ec, ea, dm,
                    torch.from_numpy(f_650).to(device),
                    torch.from_numpy(s_650).to(device),
                    log_pi_aa_t,
                    precomputed_acl_mds_teff=(acl_np, mds_np, teff_np),
                )
                sf_650 = out_t["site_feat"]
                mu_sigma_acl = sf_650[:, : 2 * 384].detach().cpu()  # [L, 768] fixed backbone output
                w_650 = out_t["w_site"].detach().cpu()
                log_a_650 = torch.log(out_t["alpha_site"].clamp(min=1e-6)).detach().cpu()
                o_650 = (out_t["omega_e"] - 1.0).detach().cpu()
                pi_site_650 = compute_equilibrium_aa_marginal_torch(out_t["w_site"], pi_cf_t, t_r3.codon_to_aa).detach()

                es_t = torch.from_numpy(es_650).to(device)
                ed_t = torch.from_numpy(ed_650).to(device)
                ef_t = torch.from_numpy(ef_650).to(device)
                alpha_e_t, u_t, gate_e_t, fro_e_t, fro_eq_e_t, nf_t, _ = t_r4.epi_head.compute_alpha_u(
                    sf_650, es_t, ed_t, ef_t, pi_site_650, w_site=out_t["w_site"],
                )
                rho_t, _, _, _ = t_r4.rho_head(nf_t, es_t, fro_e_t, fro_eq_e_t)
                # Teacher sparse J tables J_e [E, 20, 20] + rho_t [L]
                if es_t.numel() > 0:
                    J_t = torch.einsum("er,era,erb->eab", alpha_e_t, u_t[es_t], u_t[ed_t]).detach().cpu()
                else:
                    J_t = torch.zeros((0, 20, 20), dtype=torch.float32)

            # Tier edge features replacing col 0 (C_bar) & col 5 (sigma_edge) on candidate edges
            sig_m_tier = s_tier.mean(axis=-1)
            ef_tier = ef_650.copy()
            ef_tier[:, 0] = C_tier[es_650, ed_650]
            ef_tier[:, 5] = 0.5 * (sig_m_tier[es_650] + sig_m_tier[ed_650])

            records.append({
                "mu_sigma_acl": mu_sigma_acl,
                "f_tier": torch.from_numpy(f_tier.astype(np.float32)),
                "s_tier": torch.from_numpy(s_tier.astype(np.float32)),
                "log_pi_aa": log_pi_aa_t.cpu(),
                "pi_cf": pi_cf_t.cpu(),
                "teff": torch.from_numpy(teff_np.astype(np.float32)),
                "es": torch.from_numpy(es_650),
                "ed": torch.from_numpy(ed_650),
                "ef_tier": torch.from_numpy(ef_tier.astype(np.float32)),
                "t_w": w_650,
                "t_log_a": log_a_650,
                "t_o": o_650,
                "t_J": J_t,
                "t_rho": rho_t.detach().cpu(),
            })

            if len(records) % 40 == 0:
                print(f"[Distill {tier}] {len(records)}/{n_train_genes} extracted ({time.perf_counter() - t0:.1f}s)")

    print(f"[Distill {tier}] Prepared {len(records)} training genes in {time.perf_counter() - t0:.1f}s")
    del esm_wrapper, esm_model
    if device.type == "mps":
        torch.mps.empty_cache()

    # Student heads initialized from promoted checkpoint
    import copy
    s_site_head = copy.deepcopy(t_r3.site_head).to(device).train()
    s_r4 = copy.deepcopy(t_r4).to(device).train()
    for p in s_site_head.parameters():
        p.requires_grad_(True)
    for p in s_r4.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(list(s_site_head.parameters()) + list(s_r4.parameters()), lr=1.5e-3, weight_decay=1e-4)
    beta_0_t = t_r3.beta_0.detach().to(device)
    codon_to_aa_t = t_r3.codon_to_aa.detach().to(device)
    rng = np.random.default_rng(42)

    for ep in range(epochs):
        order = rng.permutation(len(records))
        tot_loss = 0.0
        for idx in order:
            rec = records[int(idx)]
            opt.zero_grad(set_to_none=True)
            f_t = rec["f_tier"].to(device)
            s_t = rec["s_tier"].to(device)
            lpa = rec["log_pi_aa"].to(device)
            pcf = rec["pi_cf"].to(device)
            teff_t = rec["teff"].to(device)
            w_esm_s, h_esm_s = compute_w_esm_and_entropy_torch(f_t, lpa)
            log1p_t = torch.log1p(torch.clamp(teff_t, min=0.0)).unsqueeze(-1)
            sf_s = torch.cat([rec["mu_sigma_acl"].to(device), w_esm_s, s_t, h_esm_s, log1p_t], dim=-1)

            w_s, alpha_s, omega_s, _, _, _ = s_site_head(sf_s, w_esm_s, teff_t, beta_0_t)
            loss_r3 = (
                F.mse_loss(w_s, rec["t_w"].to(device))
                + 0.25 * F.mse_loss(torch.log(alpha_s.clamp(min=1e-6)), rec["t_log_a"].to(device))
                + 0.25 * F.mse_loss(omega_s - 1.0, rec["t_o"].to(device))
            )

            pi_site_s = compute_equilibrium_aa_marginal_torch(w_s, pcf, codon_to_aa_t)
            es_t = rec["es"].to(device)
            ed_t = rec["ed"].to(device)
            ef_t = rec["ef_tier"].to(device)
            alpha_e, u_s, gate_e, fro_e, fro_eq_e, nf_s, _ = s_r4.epi_head.compute_alpha_u(
                sf_s.detach(), es_t, ed_t, ef_t, pi_site_s.detach(), w_site=w_s.detach(),
            )
            rho_s, _, _, _ = s_r4.rho_head(nf_s, es_t, fro_e, fro_eq_e)
            loss_r4 = 2.0 * F.mse_loss(rho_s, rec["t_rho"].to(device))
            if es_t.numel() > 0:
                J_s = torch.einsum("er,era,erb->eab", alpha_e, u_s[es_t], u_s[ed_t])
                loss_r4 = loss_r4 + F.mse_loss(J_s, rec["t_J"].to(device))

            loss = loss_r3 + loss_r4
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(s_site_head.parameters()) + list(s_r4.parameters()), 2.0)
            opt.step()
            tot_loss += float(loss.item())
        print(f"[Distill {tier}] Epoch {ep + 1}/{epochs} mean_loss={tot_loss / max(len(records), 1):.5f}")

    # Assemble distilled state dicts
    r3_distilled = {k: v.clone() for k, v in t_r3.state_dict().items()}
    for k, v in s_site_head.state_dict().items():
        r3_distilled[f"site_head.{k}"] = v.detach().cpu().clone()
    r4_distilled = {k: v.detach().cpu().clone() for k, v in s_r4.state_dict().items()}

    return write_hgw(
        out_dir / f"hyphaeon_r3r4_{tier}.hgw",
        tier=tier,
        calib=cal,
        r4_cfg=r4_cfg,
        m_max=m_max,
        r3_state=r3_distilled,
        r4_state=r4_distilled,
        use_fp16_weights=True,
    )


def build_showcase_packs(ckpt_path: Path, out_dir: Path, device: torch.device) -> None:
    packs_dir = out_dir / "packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_hyphaeon_gen(str(ckpt_path), device=str(device))

    for gene in ("tpk1", "foxp3"):
        gdir = REPO_ROOT / "examples" / gene
        fa_p = gdir / f"{gene}_64mammals.fasta"
        nwk_p = gdir / f"{gene}_64mammals.nwk"
        k4_p = gdir / f"{gene}_k4_esm2_cache.npz"
        land_p = gdir / f"{gene}_landscape.hyphy3.json"
        if not (fa_p.exists() and nwk_p.exists() and k4_p.exists()):
            print(f"[Packs] Skipping {gene}: missing example files")
            continue
        with np.load(k4_p, allow_pickle=False) as k4z:
            pack_k4 = {
                "f_esm": np.round(k4z["f_esm"], 5).tolist(),
                "sigma_esm": np.round(k4z["sigma_esm"], 5).tolist(),
                "edge_src": k4z["edge_src"].astype(int).tolist(),
                "edge_dst": k4z["edge_dst"].astype(int).tolist(),
                "edge_feat": np.round(k4z["edge_feat"], 5).tolist(),
            }
            if "medoid_idx" in k4z.files:
                pack_k4["medoid_idx"] = k4z["medoid_idx"].astype(int).tolist()
            if "medoid_weights" in k4z.files:
                pack_k4["medoid_weights"] = np.round(k4z["medoid_weights"], 6).tolist()
            if "edge_rev" in k4z.files:
                pack_k4["edge_rev"] = k4z["edge_rev"].astype(int).tolist()
        # Also include summary metrics from landscape json if present
        meta_ref = {}
        if land_p.exists():
            ld = json.loads(land_p.read_text(encoding="utf-8"))
            meta_ref = {
                "gene_id": ld.get("gene_id", gene.upper()),
                "reference_taxon": ld.get("reference_taxon", "hg38"),
                "c_tree_r3": ld.get("c_tree_r3"),
                "c_tree_r4": ld.get("c_tree_r4"),
            }
        pack = {
            "id": gene,
            "title": f"{gene.upper()} (64 mammals)",
            "subtitle": "Globular kinase + 3D contacts (TPK1, 243 codons)" if gene == "tpk1" else "Regulatory disorder + Forkhead (FOXP3, 431 codons)",
            "fasta": fa_p.read_text(encoding="utf-8"),
            "newick": nwk_p.read_text(encoding="utf-8"),
            "k4_cache": pack_k4,
            "meta": meta_ref,
        }
        out_p = packs_dir / f"{gene}_64mammals.pack.json"
        out_p.write_text(json.dumps(pack, separators=(",", ":")), encoding="utf-8")
        print(f"[Packs] Wrote {out_p} ({out_p.stat().st_size / 1e3:.1f} KB)")

    # Build unaligned 16-mammal raw coding CDS FASTA from TPK1 (100% authentic gaps stripped!)
    tpk1_fa = (REPO_ROOT / "examples" / "tpk1" / "tpk1_64mammals.fasta").read_text(encoding="utf-8")
    taxa_seqs: List[Tuple[str, str]] = []
    cur_n, cur_s = None, []
    for line in tpk1_fa.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur_n is not None:
                taxa_seqs.append((cur_n, "".join(cur_s)))
            cur_n = s[1:].split()[0]
            cur_s = []
        else:
            cur_s.append(s)
    if cur_n is not None:
        taxa_seqs.append((cur_n, "".join(cur_s)))

    pick_idx = sorted(set([0] + np.linspace(1, len(taxa_seqs) - 1, 15, dtype=int).tolist()))[:16]
    raw_lines: List[str] = []
    for idx in pick_idx:
        nm, seq = taxa_seqs[idx]
        clean_dna = "".join(ch for ch in seq.upper() if ch in "ACGT")
        # Keep multiple of 3, trim trailing terminal stop if any
        rem = len(clean_dna) % 3
        if rem:
            clean_dna = clean_dna[: len(clean_dna) - rem]
        if clean_dna[-3:] in ("TAA", "TAG", "TGA"):
            clean_dna = clean_dna[:-3]
        raw_lines.append(f">{nm}")
        raw_lines.append(clean_dna)
    raw_pack = {
        "id": "tpk1_raw16",
        "title": "TPK1 Raw Unaligned CDS (16 mammals)",
        "subtitle": "Unaligned coding FASTA with no tree: triggers live SQUINT codon alignment + BUSHWHACKER tree + HyphAeon-Gen",
        "fasta": "\n".join(raw_lines) + "\n",
        "newick": "",
        "k4_cache": None,
        "meta": {"gene_id": "TPK1_RAW16", "unaligned": True},
    }
    raw_p = packs_dir / "tpk1_unaligned_16mammals.pack.json"
    raw_p.write_text(json.dumps(raw_pack, separators=(",", ":")), encoding="utf-8")
    print(f"[Packs] Wrote {raw_p} ({raw_p.stat().st_size / 1e3:.1f} KB)")
    del loaded


def upload_to_hf(out_dir: Path, repo_id: str, token: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    for tier, spec in ESM_TIER_SPECS.items():
        onnx_p = out_dir / spec["onnx_name"]
        if onnx_p.exists():
            print(f"[HF] Uploading onnx/{onnx_p.name} ({onnx_p.stat().st_size / 1e6:.1f} MB)...")
            api.upload_file(
                path_or_fileobj=str(onnx_p),
                path_in_repo=f"onnx/{onnx_p.name}",
                repo_id=repo_id,
                repo_type="model",
            )
    for tier in ESM_TIER_SPECS:
        hgw_p = out_dir / f"hyphaeon_r3r4_{tier}.hgw"
        if hgw_p.exists():
            print(f"[HF] Uploading wasm_weights/{hgw_p.name}...")
            api.upload_file(
                path_or_fileobj=str(hgw_p),
                path_in_repo=f"wasm_weights/{hgw_p.name}",
                repo_id=repo_id,
                repo_type="model",
            )
    print(f"[HF] Upload complete to https://huggingface.co/{repo_id}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(REPO_ROOT / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt"))
    ap.add_argument("--toga-root", type=str, default=os.path.expanduser("~/hyphaeon_gen_toga"))
    ap.add_argument("--esm-k4-dir", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="/tmp/hyphaeon_browser_export")
    ap.add_argument("--distill-tiers", type=str, default="35m,150m")
    ap.add_argument("--n-train-genes", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--export-packs", action="store_true")
    ap.add_argument("--upload-hf", action="store_true")
    ap.add_argument("--hf-repo", type=str, default="sergeilkp/hyphaeon-gen")
    ap.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN", ""))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = Path(args.ckpt)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 1. Export native 650M .hgw
    hgw_650 = out_dir / "hyphaeon_r3r4_650m.hgw"
    if not (hgw_650.exists() and hgw_650.stat().st_size > 1_000_000):
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        write_hgw(
            hgw_650,
            tier="650m",
            calib=ckpt["calib"],
            r4_cfg=ckpt["r4_cfg"],
            m_max=float(ckpt["m_max"]),
            r3_state=ckpt["r3_state_dict"],
            r4_state=ckpt["r4_state_dict"],
            use_fp16_weights=True,
        )

    # 2. Build showcase packs first (<2s)
    if args.export_packs:
        build_showcase_packs(ckpt_p, out_dir, dev)

    # 3. Distill light browser .hgw heads for 35M and 150M
    tiers = [t.strip().lower() for t in args.distill_tiers.split(",") if t.strip()]
    for tier in tiers:
        if tier in ("35m", "150m"):
            hgw_t = out_dir / f"hyphaeon_r3r4_{tier}.hgw"
            if hgw_t.exists() and hgw_t.stat().st_size > 1_000_000:
                print(f"[Distill {tier}] Reusing existing {hgw_t}")
                continue
            distill_browser_tier(
                tier=tier,
                ckpt_path=ckpt_p,
                toga_root=Path(args.toga_root),
                n_train_genes=args.n_train_genes,
                epochs=args.epochs,
                out_dir=out_dir,
                device=dev,
                esm_k4_dir=Path(args.esm_k4_dir) if args.esm_k4_dir else None,
            )

    # 4. Export INT8 ONNX models
    if args.export_onnx:
        for tier in ("35m", "150m", "650m"):
            q8_p = out_dir / ESM_TIER_SPECS[tier]["onnx_name"]
            if q8_p.exists() and q8_p.stat().st_size > 1_000_000:
                print(f"[ONNX] Reusing existing {q8_p}")
                continue
            export_onnx_tier(tier, out_dir)

    # 5. Optional Hugging Face upload
    if args.upload_hf:
        if not args.hf_token:
            raise ValueError("--upload-hf requires HF_TOKEN or --hf-token")
        upload_to_hf(out_dir, args.hf_repo, args.hf_token)


if __name__ == "__main__":
    main()
