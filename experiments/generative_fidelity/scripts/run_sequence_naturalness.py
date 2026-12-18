#!/usr/bin/env python3
"""Multi-Modal Protein & Coding-DNA 'Naturalness' Benchmark for HyphAeon-Gen.

Evaluates all simulated trajectories from `structural_deterioration` alongside the empirical
non-hg38 natural mammalian orthologs (TPK1 and FOXP3) across six orthogonal naturalness judges:

  1. ProGen2-Medium (764M causal autoregressive PLM, UniRef90+BFD30; zero ESM lineage):
     Exact bidirectional joint log-likelihood per residue & sequence perplexity.
  2. ProteinMPNN (v_48_020 crystal-structure inverse folding MPNN; zero PLM/MSA lineage):
     Exact 3D-backbone-conditioned autoregressive log-likelihood log P(a | X_WT) averaged
     across M=8 common-random-number decoding orders on full-atom WT backbones.
  3. ProtBert (420M Rostlab masked PLM, UniRef100; zero ESM lineage):
     Strided masked pseudo-log-likelihood (PLL) AND 1024-D embedding Mahalanobis / Frechet
     Protein Distance (FPD) relative to the natural mammalian ortholog cloud.
  4. ESM-2 (650M) Strided Masked PLL (explicit self-prior circularity control):
     Quantifies how strongly ESM-2 rewards its own Rung-2a prior relative to independent PLMs.
  5. HMMER3 Profile HMM (pyhmmer built strictly from non-hg38 natural mammalian orthologs):
     Family homology log-odds bit-score per residue.
  6. Biophysical Peptide & Mammalian Coding-DNA (CDS) Naturalness:
     - Guruprasad Instability Index (< 40 stable), GRAVY hydropathy, isoelectric point (pI),
     - Cross-codon C3pG1 CpG dinucleotide O/E ratio & whole-CDS CpG O/E ratio,
     - Within-amino-acid synonymous codon usage divergence (RSCU JSD) vs. natural mammals.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
VENDOR_MPNN = EXP_DIR / "vendor" / "proteinmpnn"
STRUCT_RESULTS_DIR = EXP_DIR / "data" / "structural_deterioration"
CODE_REPO = EXP_DIR.parent.parent
RESULTS_DIR = EXP_DIR / "data" / "sequence_naturalness"
CACHE_DIR = EXP_DIR / "cache" / "sequence_naturalness"

if str(VENDOR_MPNN) not in sys.path:
    sys.path.insert(0, str(VENDOR_MPNN))

from hyphaeon_gen import prepare_alignment_bundle  # noqa: E402
from hyphaeon_gen.primitives import AA_ORDER, CODON_TO_AA_NP, SENSE_CODONS  # noqa: E402

MODEL_SPECS_ORDER = [
    "M0_Neutral",
    "R0_MG94",
    "R1_FEL",
    "R2a_ESM2",
    "R2b_ExcessFEL",
    "R3_HyphAeon_Site",
    "R4a_Unary_RhoW",
    "R4_SparseJ",
]


def atomic_write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# =============================================================================
# 1. Pure Mathematical & Nucleotide / Biophysical Naturalness Metrics
# =============================================================================


def compute_cpg_metrics(nt_seq: str) -> Dict[str, float]:
    """Compute whole-CDS CpG O/E and cross-codon boundary C3pG1 O/E on an in-frame coding sequence."""
    s = nt_seq.upper().replace("U", "T")
    n = len(s)
    if n < 6 or (n % 3) != 0:
        raise ValueError(f"Expected coding sequence of length >= 6 divisible by 3, got {n}")
    n_cod = n // 3

    # Overall CpG O/E = [N_CG / (n - 1)] / [(N_C / n) * (N_G / n)]
    p_c = s.count("C") / float(n)
    p_g = s.count("G") / float(n)
    obs_cg = sum(1 for i in range(n - 1) if s[i : i + 2] == "CG") / float(n - 1)
    cpg_oe_all = float(obs_cg / (p_c * p_g)) if (p_c * p_g) > 1e-12 else 1.0

    # Cross-codon boundary C3pG1 O/E = P(pos3 == 'C' and next_pos1 == 'G') / [P(pos3 == 'C') * P(pos1 == 'G')]
    pos3 = [s[3 * k + 2] for k in range(n_cod - 1)]
    next_pos1 = [s[3 * (k + 1)] for k in range(n_cod - 1)]
    p_c3 = sum(1 for b in pos3 if b == "C") / float(len(pos3))
    p_g1 = sum(1 for b in next_pos1 if b == "G") / float(len(next_pos1))
    obs_c3g1 = sum(1 for b3, b1 in zip(pos3, next_pos1) if b3 == "C" and b1 == "G") / float(len(pos3))
    c3g1_oe = float(obs_c3g1 / (p_c3 * p_g1)) if (p_c3 * p_g1) > 1e-12 else 1.0

    # GC3 content
    gc3 = sum(1 for k in range(n_cod) if s[3 * k + 2] in ("G", "C")) / float(n_cod)
    return {
        "cpg_oe_total": cpg_oe_all,
        "cpg_oe_c3g1_boundary": c3g1_oe,
        "gc3": float(gc3),
    }


def compute_synonymous_codon_table(nt_seqs: Sequence[str], pseudocount: float = 0.0) -> Dict[int, np.ndarray]:
    """Count codon frequencies within each of the 20 amino acids across one or more CDS strings."""
    cod_to_idx = {c: idx for idx, c in enumerate(SENSE_CODONS)}
    aa_to_cods = {a_i: np.nonzero(CODON_TO_AA_NP == a_i)[0] for a_i in range(20)}
    counts61 = np.zeros(61, dtype=np.float64)
    for seq in nt_seqs:
        s = seq.upper().replace("U", "T")
        for k in range(0, len(s) - 2, 3):
            trip = s[k : k + 3]
            if trip in cod_to_idx:
                counts61[cod_to_idx[trip]] += 1.0

    table: Dict[int, np.ndarray] = {}
    for a_i, c_idxs in aa_to_cods.items():
        sub = counts61[c_idxs] + float(pseudocount)
        tot = float(sub.sum())
        if tot > 0.0:
            table[a_i] = sub / tot
        else:
            table[a_i] = np.full(c_idxs.size, 1.0 / float(c_idxs.size), dtype=np.float64)
    return table


def compute_rscu_jsd(nt_seq: str, ref_syn_probs: Dict[int, np.ndarray]) -> float:
    """Amino-acid-deconfounded synonymous codon usage JSD across degenerate amino acids present in nt_seq."""
    cod_to_idx = {c: idx for idx, c in enumerate(SENSE_CODONS)}
    aa_to_cods = {a_i: np.nonzero(CODON_TO_AA_NP == a_i)[0] for a_i in range(20)}
    counts61 = np.zeros(61, dtype=np.float64)
    s = nt_seq.upper().replace("U", "T")
    for k in range(0, len(s) - 2, 3):
        trip = s[k : k + 3]
        if trip in cod_to_idx:
            counts61[cod_to_idx[trip]] += 1.0

    weighted_jsd = 0.0
    total_deg_weight = 0.0
    for a_i, c_idxs in aa_to_cods.items():
        if c_idxs.size <= 1:
            continue  # Skip Met and Trp (1 codon each)
        sub = counts61[c_idxs]
        n_a = float(sub.sum())
        if n_a < 1.0:
            continue
        p = sub / n_a
        q = ref_syn_probs[a_i]
        m = 0.5 * (p + q)
        kl_pm = float(np.sum(np.where(p > 0.0, p * np.log(np.maximum(p, 1e-30) / np.maximum(m, 1e-30)), 0.0)))
        kl_qm = float(np.sum(np.where(q > 0.0, q * np.log(np.maximum(q, 1e-30) / np.maximum(m, 1e-30)), 0.0)))
        jsd_a = 0.5 * (kl_pm + kl_qm)
        weighted_jsd += n_a * jsd_a
        total_deg_weight += n_a

    return float(weighted_jsd / total_deg_weight) if total_deg_weight > 0.0 else 0.0


def compute_peptide_biophysics(aa_seq: str) -> Dict[str, float]:
    """Compute Guruprasad instability index, GRAVY hydropathy, pI, and aromaticity via Biopython."""
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    pa = ProteinAnalysis(aa_seq)
    return {
        "instability_index": float(pa.instability_index()),
        "gravy": float(pa.gravy()),
        "isoelectric_point": float(pa.isoelectric_point()),
        "aromaticity": float(pa.aromaticity()),
    }


def compute_frechet_embedding_distance(emb_group: np.ndarray, emb_ref: np.ndarray, eps: float = 1e-5) -> float:
    """Exact Wasserstein-2 / Frechet distance ||mu1-mu2||^2 + Tr(C1 + C2 - 2*(C1^{1/2} C2 C1^{1/2})^{1/2})."""
    X = np.asarray(emb_group, dtype=np.float64)
    Y = np.asarray(emb_ref, dtype=np.float64)
    mu_x = np.mean(X, axis=0)
    mu_y = np.mean(Y, axis=0)
    diff_sq = float(np.sum((mu_x - mu_y) ** 2))
    if X.shape[0] < 2 or Y.shape[0] < 2:
        return diff_sq

    # Project onto combined centered span for O(min(N, D)^3) exact symmetric eigendecomposition
    Xc = X - mu_x[None, :]
    Yc = Y - mu_y[None, :]
    basis_src = np.vstack([Xc, Yc])
    _, _, vt = np.linalg.svd(basis_src, full_matrices=False)
    Xp = Xc @ vt.T
    Yp = Yc @ vt.T
    k = Xp.shape[1]
    eye = eps * np.eye(k, dtype=np.float64)
    Cx = (Xp.T @ Xp) / float(max(X.shape[0] - 1, 1)) + eye
    Cy = (Yp.T @ Yp) / float(max(Y.shape[0] - 1, 1)) + eye

    ev_x, vec_x = np.linalg.eigh(0.5 * (Cx + Cx.T))
    sqrt_Cx = (vec_x * np.sqrt(np.maximum(ev_x, 0.0))[None, :]) @ vec_x.T
    prod = sqrt_Cx @ Cy @ sqrt_Cx
    ev_p, _ = np.linalg.eigh(0.5 * (prod + prod.T))
    tr_cov = float(np.trace(Cx) + np.trace(Cy) - 2.0 * np.sum(np.sqrt(np.maximum(ev_p, 0.0))))
    return max(0.0, diff_sq + max(0.0, tr_cov))


# =============================================================================
# 2. Neural & Profile-HMM Orthogonal Naturalness Judges
# =============================================================================


def score_progen2_causal(seqs_by_hash: Dict[str, str], device: str = "mps") -> Dict[str, Dict[str, float]]:
    """Bidirectional exact causal log-likelihood & perplexity under ProGen2-Medium (764M)."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("hugohrban/progen2-medium", trust_remote_code=True)
    cfg = AutoConfig.from_pretrained("hugohrban/progen2-medium", trust_remote_code=True)
    ProGenCls = get_class_from_dynamic_module("modeling_progen.ProGenForCausalLM", "hugohrban/progen2-medium")
    # Patch only the ProGen dynamic class hierarchy (never global PreTrainedModel!)
    for cls in ProGenCls.__mro__:
        if cls.__name__.startswith("ProGen"):
            if "all_tied_weights_keys" not in cls.__dict__:
                cls.all_tied_weights_keys = {}
            if not hasattr(cls, "get_head_mask"):
                cls.get_head_mask = lambda self, hm, n_layers, is_attention_chunked=False: [None] * n_layers
    model = ProGenCls(cfg)
    # Ensure any submodules (ProGenModel) also carry these two attributes on their own class
    for sub in model.modules():
        scls = sub.__class__
        if scls.__name__.startswith("ProGen"):
            if "all_tied_weights_keys" not in scls.__dict__:
                scls.all_tied_weights_keys = {}
            if not hasattr(scls, "get_head_mask"):
                scls.get_head_mask = lambda self, hm, n_layers, is_attention_chunked=False: [None] * n_layers
    model.load_state_dict(load_file(hf_hub_download("hugohrban/progen2-medium", "model.safetensors")), strict=True)
    model.eval().to(device)

    aa_tok_ids = torch.tensor([tok.encode(a)[0] for a in AA_ORDER], dtype=torch.long, device=device)
    aa_to_pos20 = {a: i for i, a in enumerate(AA_ORDER)}
    print(f"[ProGen2-medium] Loaded on {device} in {time.time()-t0:.1f}s; scoring {len(seqs_by_hash)} unique sequences...", flush=True)

    # Group by exact length so there is zero padding ambiguity
    by_len: Dict[int, List[Tuple[str, str]]] = {}
    for h, s in seqs_by_hash.items():
        by_len.setdefault(len(s), []).append((h, s))

    out: Dict[str, Dict[str, float]] = {}
    batch_sz = 16
    with torch.no_grad():
        for L, items in sorted(by_len.items()):
            for start in range(0, len(items), batch_sz):
                chunk = items[start : start + batch_sz]
                fwd_strs = ["1" + s + "2" for _, s in chunk]
                rev_strs = ["2" + s[::-1] + "1" for _, s in chunk]
                fwd_ids = torch.tensor([tok.encode(fs) for fs in fwd_strs], dtype=torch.long, device=device)
                rev_ids = torch.tensor([tok.encode(rs) for rs in rev_strs], dtype=torch.long, device=device)

                # logits[:, k, :] predicts token at index k+1 (positions 0..L-1 predict the L amino acids)
                logits_f = model(fwd_ids).logits[:, :L, :].float()
                logits_r = model(rev_ids).logits[:, :L, :].float()

                # Full-vocab causal log-prob AND 20-AA normalized causal log-prob
                lp_full_f = torch.log_softmax(logits_f, dim=-1)
                lp_full_r = torch.log_softmax(logits_r, dim=-1)
                lp_aa20_f = torch.log_softmax(logits_f.index_select(-1, aa_tok_ids), dim=-1)
                lp_aa20_r = torch.log_softmax(logits_r.index_select(-1, aa_tok_ids), dim=-1)

                for bi, (h, s) in enumerate(chunk):
                    tgt_f = fwd_ids[bi, 1 : L + 1]
                    tgt_r = rev_ids[bi, 1 : L + 1]
                    aa_idx_f = torch.tensor([aa_to_pos20[c] for c in s], dtype=torch.long, device=device)
                    aa_idx_r = torch.tensor([aa_to_pos20[c] for c in s[::-1]], dtype=torch.long, device=device)

                    ar = torch.arange(L, device=device)
                    ll_full = 0.5 * (
                        float(lp_full_f[bi, ar, tgt_f].mean().item())
                        + float(lp_full_r[bi, ar, tgt_r].mean().item())
                    )
                    ll_aa20 = 0.5 * (
                        float(lp_aa20_f[bi, ar, aa_idx_f].mean().item())
                        + float(lp_aa20_r[bi, ar, aa_idx_r].mean().item())
                    )
                    out[h] = {
                        "progen2_ll": ll_aa20,
                        "progen2_ll_full_vocab": ll_full,
                        "progen2_perplexity": float(math.exp(-ll_aa20)),
                    }
    del model
    if device == "mps":
        import torch as _t
        _t.mps.empty_cache()
    return out


def score_protbert_pll_and_embeddings(
    seqs_by_hash: Dict[str, str], device: str = "mps", stride: int = 8
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Strided masked PLL + unmasked 1024-D mean embeddings under Rostlab/prot_bert."""
    import torch
    from transformers import BertForMaskedLM, BertTokenizer

    t0 = time.time()
    tok = BertTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
    model = BertForMaskedLM.from_pretrained("Rostlab/prot_bert", low_cpu_mem_usage=False).eval().to(device)
    aa_tok_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA_ORDER], dtype=torch.long, device=device)
    aa_to_pos20 = {a: i for i, a in enumerate(AA_ORDER)}
    mask_id = int(tok.mask_token_id)
    cls_id = int(tok.cls_token_id)
    sep_id = int(tok.sep_token_id)
    print(f"[ProtBert] Loaded on {device} in {time.time()-t0:.1f}s; scoring {len(seqs_by_hash)} sequences...", flush=True)

    by_len: Dict[int, List[Tuple[str, str]]] = {}
    for h, s in seqs_by_hash.items():
        by_len.setdefault(len(s), []).append((h, s))

    pll_out: Dict[str, float] = {}
    emb_out: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for L, items in sorted(by_len.items()):
            # 1. Unmasked embeddings in batches of 32
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                ids_mat = torch.tensor(
                    [[cls_id] + [int(aa_tok_ids[aa_to_pos20[c]].item()) for c in s] + [sep_id] for _, s in chunk],
                    dtype=torch.long,
                    device=device,
                )
                out_u = model(input_ids=ids_mat, output_hidden_states=True)
                hidden = out_u.hidden_states[-1][:, 1 : L + 1, :].mean(dim=1).float().cpu().numpy()
                for bi, (h, _) in enumerate(chunk):
                    emb_out[h] = hidden[bi].astype(np.float64)

            # 2. Strided masked PLL (exact coverage of all L positions across `stride` passes)
            for st in range(0, len(items), 8):
                chunk = items[st : st + 8]
                B = len(chunk)
                base_ids = torch.tensor(
                    [[cls_id] + [int(aa_tok_ids[aa_to_pos20[c]].item()) for c in s] + [sep_id] for _, s in chunk],
                    dtype=torch.long,
                    device=device,
                )
                masked_rows = base_ids.unsqueeze(1).repeat(1, stride, 1).view(B * stride, L + 2).clone()
                for off in range(stride):
                    pos = torch.arange(off, L, stride, device=device)
                    if pos.numel() > 0:
                        masked_rows[off::stride, 1 + pos] = mask_id

                logits = model(input_ids=masked_rows).logits.view(B, stride, L + 2, -1)
                lp_20 = torch.log_softmax(logits.index_select(-1, aa_tok_ids).float(), dim=-1)

                for bi, (h, s) in enumerate(chunk):
                    site_lps = np.zeros(L, dtype=np.float64)
                    for off in range(stride):
                        for p in range(off, L, stride):
                            site_lps[p] = float(lp_20[bi, off, 1 + p, aa_to_pos20[s[p]]].item())
                    pll_out[h] = float(np.mean(site_lps))

    del model
    if device == "mps":
        torch.mps.empty_cache()
    return pll_out, emb_out


def score_esm2_pll_self_prior_audit(
    seqs_by_hash: Dict[str, str], device: str = "mps", stride: int = 8
) -> Dict[str, float]:
    """Strided masked PLL under ESM-2 (650M) to quantify prior self-preference circularity."""
    import esm
    import torch

    t0 = time.time()
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()
    aa_tok_ids = torch.tensor([alphabet.get_idx(a) for a in AA_ORDER], dtype=torch.long, device=device)
    aa_to_pos20 = {a: i for i, a in enumerate(AA_ORDER)}
    mask_idx = int(alphabet.mask_idx)
    print(f"[ESM-2 650M] Loaded on {device} in {time.time()-t0:.1f}s; scoring {len(seqs_by_hash)} sequences...", flush=True)

    by_len: Dict[int, List[Tuple[str, str]]] = {}
    for h, s in seqs_by_hash.items():
        by_len.setdefault(len(s), []).append((h, s))

    pll_out: Dict[str, float] = {}
    with torch.no_grad():
        for L, items in sorted(by_len.items()):
            for st in range(0, len(items), 6):
                chunk = items[st : st + 6]
                B = len(chunk)
                _, _, toks = batch_converter([(h, s) for h, s in chunk])
                toks = toks.to(device)  # [B, L + 2]
                masked_rows = toks.unsqueeze(1).repeat(1, stride, 1).view(B * stride, L + 2).clone()
                for off in range(stride):
                    pos = torch.arange(off, L, stride, device=device)
                    if pos.numel() > 0:
                        masked_rows[off::stride, 1 + pos] = mask_idx

                logits = model(masked_rows, repr_layers=[], return_contacts=False)["logits"]
                logits = logits.view(B, stride, L + 2, -1)
                lp_20 = torch.log_softmax(logits.index_select(-1, aa_tok_ids).float(), dim=-1)

                for bi, (h, s) in enumerate(chunk):
                    site_lps = np.zeros(L, dtype=np.float64)
                    for off in range(stride):
                        for p in range(off, L, stride):
                            site_lps[p] = float(lp_20[bi, off, 1 + p, aa_to_pos20[s[p]]].item())
                    pll_out[h] = float(np.mean(site_lps))

    del model
    if device == "mps":
        torch.mps.empty_cache()
    return pll_out


def ensure_wt_full_atom_pdbs(wt_refs: Dict[str, dict], device: str = "mps") -> Dict[str, Path]:
    """Generate full-atom (N, CA, C, O) WT backbone PDBs for ProteinMPNN inverse folding."""
    pdb_dir = RESULTS_DIR / "wt_backbones"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    paths = {tid: pdb_dir / f"{tid}_wt_esmfold.pdb" for tid in wt_refs}
    if all(p.exists() for p in paths.values()):
        return paths

    import torch
    from transformers import EsmForProteinFolding

    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=False).eval().to(device)
    with torch.no_grad():
        for tid, wmeta in wt_refs.items():
            if not paths[tid].exists():
                pdb_txt = model.infer_pdb(wmeta["wt_aa_seq"])
                paths[tid].write_text(pdb_txt, encoding="utf-8")
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return paths


def score_proteinmpnn_inverse_folding(
    wt_pdb_paths: Dict[str, Path],
    seqs_by_target_and_hash: Dict[str, Dict[str, str]],
    n_orders: int = 8,
    seed: int = 42,
) -> Dict[Tuple[str, str], float]:
    """Exact 3D-backbone-conditioned log P(a | X_WT) per residue under ProteinMPNN (v_48_020)."""
    import urllib.request
    import torch
    import protein_mpnn_utils as pmu

    ckpt_path = VENDOR_MPNN / "v_48_020.pt"
    if not ckpt_path.exists():
        ckpt_path = CACHE_DIR / "v_48_020.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        if not ckpt_path.exists():
            urllib.request.urlretrieve(
                "https://github.com/dauparas/ProteinMPNN/raw/main/vanilla_model_weights/v_48_020.pt",
                str(ckpt_path),
            )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mpnn = pmu.ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        augment_eps=0.0,
        k_neighbors=ckpt["num_edges"],
    )
    mpnn.load_state_dict(ckpt["model_state_dict"])
    mpnn.eval()  # Runs in milliseconds on CPU in float32 with zero MPS scatter quirks!

    mpnn_alphabet = "ACDEFGHIKLMNPQRSTVWYX"
    aa_to_mpnn = {c: i for i, c in enumerate(mpnn_alphabet)}

    out: Dict[Tuple[str, str], float] = {}
    t0 = time.time()
    with torch.no_grad():
        for tid, pdb_p in wt_pdb_paths.items():
            pdb_dict_list = pmu.parse_PDB(str(pdb_p))
            X, S_wt, mask, _, chain_M, chain_encoding_all, _, _, _, _, chain_M_pos, _, residue_idx, _, _, _, _, _, _, _ = (
                pmu.tied_featurize(pdb_dict_list, torch.device("cpu"), None)
            )
            L = int(S_wt.shape[1])
            X_rep = X.repeat(n_orders, 1, 1, 1)
            mask_rep = mask.repeat(n_orders, 1)
            chain_M_rep = (chain_M * chain_M_pos).repeat(n_orders, 1)
            res_idx_rep = residue_idx.repeat(n_orders, 1)
            chain_enc_rep = chain_encoding_all.repeat(n_orders, 1)

            # Common-random-number decoding orders shared across EVERY sequence of target `tid`!
            g = torch.Generator(device="cpu")
            g.manual_seed(seed + (101 if tid == "TPK1" else 202))
            randn_shared = torch.randn((n_orders, L), generator=g)

            items = list(seqs_by_target_and_hash[tid].items())
            chunk_sz = 8
            for st in range(0, len(items), chunk_sz):
                chunk = items[st : st + chunk_sz]
                B = len(chunk)
                BN = B * n_orders
                s_idx = torch.tensor(
                    [[aa_to_mpnn[c] for c in seq] for _, seq in chunk],
                    dtype=torch.long,
                ).repeat_interleave(n_orders, dim=0)  # [B * n_orders, L]
                log_probs = mpnn(
                    X.repeat(BN, 1, 1, 1),
                    s_idx,
                    mask.repeat(BN, 1),
                    (chain_M * chain_M_pos).repeat(BN, 1),
                    residue_idx.repeat(BN, 1),
                    chain_encoding_all.repeat(BN, 1),
                    randn_shared.repeat(B, 1),
                )
                nll_bn = pmu._scores(s_idx, log_probs, mask.repeat(BN, 1)).view(B, n_orders)
                means = (-nll_bn.mean(dim=1)).tolist()
                for (h, _), val in zip(chunk, means):
                    out[(tid, h)] = float(val)

    print(f"[ProteinMPNN] Scored {len(out)} target-sequences ({n_orders} orders each) in {time.time()-t0:.2f}s", flush=True)
    return out


def score_hmmer_profile_non_hg38(
    nat_orthologs_by_target: Dict[str, List[dict]],
    seqs_by_target_and_hash: Dict[str, Dict[str, str]],
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Build HMMER3 profile HMM strictly from non-hg38 natural mammals & score all sequences."""
    import pyhmmer

    alpha = pyhmmer.easel.Alphabet.amino()
    builder = pyhmmer.plan7.Builder(alpha)
    bg = pyhmmer.plan7.Background(alpha)

    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    for tid, nat_list in nat_orthologs_by_target.items():
        msa = pyhmmer.easel.TextMSA(
            name=tid.encode("utf-8"),
            sequences=[
                pyhmmer.easel.TextSequence(name=r["taxon"].encode("utf-8"), sequence=r["aa_seq"])
                for r in nat_list
            ],
        ).digitize(alpha)
        hmm, _, _ = builder.build_msa(msa, bg)

        items = list(seqs_by_target_and_hash[tid].items())
        dig_seqs = [
            pyhmmer.easel.TextSequence(name=h.encode("utf-8"), sequence=s).digitize(alpha)
            for h, s in items
        ]
        hits = list(pyhmmer.hmmer.hmmsearch(hmm, dig_seqs, Z=1, T=-200.0))[0]
        hit_map = {}
        for hit in hits:
            nm = hit.name.decode("utf-8") if isinstance(hit.name, bytes) else str(hit.name)
            hit_map[nm] = (float(hit.score), float(hit.evalue))

        for h, s in items:
            sc, ev = hit_map.get(h, (-25.0, 1.0))
            out[(tid, h)] = {
                "hmmer_bitscore": sc,
                "hmmer_bits_per_res": sc / float(len(s)),
                "hmmer_evalue": ev,
            }
    return out


# =============================================================================
# 3. End-to-End Execution & Cohort Summarization
# =============================================================================


def extract_natural_mammals() -> Tuple[Dict[str, List[dict]], Dict[str, Dict[int, np.ndarray]]]:
    """Extract gapless non-hg38 natural mammal orthologs (protein + CDS) & natural synonymous codon tables."""
    specs = [
        ("TPK1", "tpk1", slice(0, 243)),
        ("FOXP3_Forkhead", "foxp3", slice(336, 421)),
    ]
    nat_by_tid: Dict[str, List[dict]] = {}
    ref_rscu_full_by_tid: Dict[str, Dict[int, np.ndarray]] = {}

    for tid, sub, sl_fold in specs:
        ex_dir = CODE_REPO / "examples" / sub
        b = prepare_alignment_bundle(
            str(ex_dir / f"{sub}_64mammals.fasta"),
            tree_path=str(ex_dir / f"{sub}_64mammals.nwk"),
            gene_id=tid,
        )
        cod = b["enc_codons"]
        taxa = b["taxa"]
        wt_aa_fold = CODON_TO_AA_NP[cod[sl_fold, 0]]

        # Collect all non-hg38 gapless orthologs on the domain AND full-gene sense-codon strings
        recs = []
        full_nt_pool = []
        for t_i in range(1, cod.shape[1]):
            col_full = cod[:, t_i]
            valid_full = col_full[col_full < 61]
            if valid_full.size >= 30:
                full_nt_pool.append("".join(SENSE_CODONS[int(c)] for c in valid_full))

            col_dom = cod[sl_fold, t_i]
            if np.all(col_dom < 61):
                aa_str = "".join(AA_ORDER[int(CODON_TO_AA_NP[int(c)])] for c in col_dom)
                nt_dom = "".join(SENSE_CODONS[int(c)] for c in col_dom)
                nt_full_clean = "".join(SENSE_CODONS[int(c)] for c in valid_full)
                h = __import__("hashlib").sha256(aa_str.encode("utf-8")).hexdigest()[:16]
                recs.append(
                    {
                        "target_id": tid,
                        "taxon": taxa[t_i],
                        "sha16": h,
                        "aa_seq": aa_str,
                        "nt_seq": nt_dom,
                        "nt_seq_full": nt_full_clean,
                        "aa_div_from_wt": float(np.mean(CODON_TO_AA_NP[col_dom] != wt_aa_fold)),
                    }
                )
        nat_by_tid[tid] = recs
        ref_rscu_full_by_tid[tid] = compute_synonymous_codon_table(full_nt_pool, pseudocount=0.5)

    return nat_by_tid, ref_rscu_full_by_tid


def summarize_vals(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
    }


def evaluate_cached_protein_judges(
    wt_refs: Dict[str, dict],
    nat_by_tid: Dict[str, List[dict]],
    all_seqs_by_hash: Dict[str, str],
    by_tid_and_hash: Dict[str, Dict[str, str]],
    device: str = "mps",
) -> Tuple[
    Dict[Tuple[str, str], float],
    Dict[Tuple[str, str], Dict[str, float]],
    Dict[str, Dict[str, float]],
    Dict[str, float],
    Dict[str, np.ndarray],
    Dict[str, float],
    Dict[str, Dict[str, float]],
]:
    """Evaluate all protein-level naturalness judges with persistent disk caching per sha16."""
    cache_dir = CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    json_cache_path = cache_dir / "protein_judge_scalars.json"
    emb_cache_path = cache_dir / "protbert_embeddings.npz"

    scalar_cache: Dict[str, Any] = {"mpnn": {}, "progen2": {}, "protbert_pll": {}, "esm2_pll": {}}
    if json_cache_path.exists():
        scalar_cache.update(json.loads(json_cache_path.read_text(encoding="utf-8")))

    protbert_emb: Dict[str, np.ndarray] = {}
    if emb_cache_path.exists():
        with np.load(emb_cache_path) as z:
            for k in z.files:
                protbert_emb[k] = np.asarray(z[k], dtype=np.float32)

    wt_pdbs = ensure_wt_full_atom_pdbs(wt_refs, device=device)

    # 1. ProteinMPNN (per (tid, sha16))
    missing_mpnn: Dict[str, Dict[str, str]] = {tid: {} for tid in by_tid_and_hash}
    for tid, hmap in by_tid_and_hash.items():
        for h, s in hmap.items():
            if f"{tid}:{h}" not in scalar_cache["mpnn"]:
                missing_mpnn[tid][h] = s
    if any(missing_mpnn.values()):
        new_mpnn = score_proteinmpnn_inverse_folding(wt_pdbs, missing_mpnn, n_orders=8, seed=2026)
        for (tid, h), v in new_mpnn.items():
            scalar_cache["mpnn"][f"{tid}:{h}"] = float(v)
        json_cache_path.write_text(json.dumps(scalar_cache), encoding="utf-8")
    mpnn_scores = {(tid, h): float(scalar_cache["mpnn"][f"{tid}:{h}"]) for tid, hm in by_tid_and_hash.items() for h in hm}

    # 2. HMMER3 profile HMM (takes <0.1s; always exact)
    hmmer_scores = score_hmmer_profile_non_hg38(nat_by_tid, by_tid_and_hash)

    # 3. ProGen2-Medium causal language model
    missing_pg = {h: s for h, s in all_seqs_by_hash.items() if h not in scalar_cache["progen2"]}
    if missing_pg:
        new_pg = score_progen2_causal(missing_pg, device=device)
        scalar_cache["progen2"].update(new_pg)
        json_cache_path.write_text(json.dumps(scalar_cache), encoding="utf-8")
    progen2_scores = {h: scalar_cache["progen2"][h] for h in all_seqs_by_hash}

    # 4. ProtBert PLL + 1024-D embedding
    missing_pb = {h: s for h, s in all_seqs_by_hash.items() if (h not in scalar_cache["protbert_pll"]) or (h not in protbert_emb)}
    if missing_pb:
        new_pll, new_emb = score_protbert_pll_and_embeddings(missing_pb, device=device, stride=8)
        scalar_cache["protbert_pll"].update(new_pll)
        protbert_emb.update(new_emb)
        json_cache_path.write_text(json.dumps(scalar_cache), encoding="utf-8")
        np.savez_compressed(emb_cache_path, **protbert_emb)
    protbert_pll = {h: float(scalar_cache["protbert_pll"][h]) for h in all_seqs_by_hash}

    # 5. ESM-2 650M PLL (circularity audit)
    missing_esm = {h: s for h, s in all_seqs_by_hash.items() if h not in scalar_cache["esm2_pll"]}
    if missing_esm:
        new_esm = score_esm2_pll_self_prior_audit(missing_esm, device=device, stride=8)
        scalar_cache["esm2_pll"].update(new_esm)
        json_cache_path.write_text(json.dumps(scalar_cache), encoding="utf-8")
    esm2_pll = {h: float(scalar_cache["esm2_pll"][h]) for h in all_seqs_by_hash}

    # 6. Biophysical summary
    biophys_cache = {h: compute_peptide_biophysics(s) for h, s in all_seqs_by_hash.items()}
    return mpnn_scores, hmmer_scores, progen2_scores, protbert_pll, protbert_emb, esm2_pll, biophys_cache


def run_benchmark(device: str = "mps") -> Path:
    t_start = time.time()
    traj_doc = json.loads((STRUCT_RESULTS_DIR / "simulated_trajectories.json").read_text(encoding="utf-8"))
    struct_sum = json.loads(
        (STRUCT_RESULTS_DIR / "structural_deterioration_summary.json").read_text(encoding="utf-8")
    )
    with (STRUCT_RESULTS_DIR / "trajectory_metrics.csv").open("r", encoding="utf-8") as fh:
        tm_lookup = {
            (r["target_id"], r["experiment_arm"], r["model_key"], r["horizon_label"], int(r["rep"])): float(
                r["esmfold_tm"]
            )
            for r in csv.DictReader(fh)
        }

    nat_by_tid, ref_rscu_by_tid = extract_natural_mammals()

    # Collect all unique protein sequences (simulated + natural mammal orthologs + WT)
    all_seqs_by_hash: Dict[str, str] = {}
    by_tid_and_hash: Dict[str, Dict[str, str]] = {"TPK1": {}, "FOXP3_Forkhead": {}}

    for tid, wmeta in traj_doc["wt_references"].items():
        all_seqs_by_hash[wmeta["wt_sha16"]] = wmeta["wt_aa_seq"]
        by_tid_and_hash[tid][wmeta["wt_sha16"]] = wmeta["wt_aa_seq"]

    for tid, nlist in nat_by_tid.items():
        for nr in nlist:
            all_seqs_by_hash[nr["sha16"]] = nr["aa_seq"]
            by_tid_and_hash[tid][nr["sha16"]] = nr["aa_seq"]

    for rec in traj_doc["records"]:
        h = rec["sha16"]
        s = rec["aa_seq"]
        tid = rec["target_id"]
        all_seqs_by_hash[h] = s
        by_tid_and_hash[tid][h] = s

    # Run all 5 protein-level judges + 1 CDS/biophysical judge (with persistent sha16 disk cache)
    mpnn_scores, hmmer_scores, progen2_scores, protbert_pll, protbert_emb, esm2_pll, biophys_cache = (
        evaluate_cached_protein_judges(
            traj_doc["wt_references"], nat_by_tid, all_seqs_by_hash, by_tid_and_hash, device=device
        )
    )

    # Score natural mammal reference cloud first (including ProtBert centroid & PCA Mahalanobis)
    nat_emb_ref: Dict[str, Dict[str, Any]] = {}
    natural_scored_rows: Dict[str, List[dict]] = {}
    natural_summary: Dict[str, Any] = {}

    for tid, nlist in nat_by_tid.items():
        embs_nat = np.stack([protbert_emb[r["sha16"]] for r in nlist], axis=0)
        mu_nat = np.mean(embs_nat, axis=0)
        nat_emb_ref[tid] = {"embs": embs_nat, "mu": mu_nat}

        nrows = []
        for nr in nlist:
            h = nr["sha16"]
            cpg = compute_cpg_metrics(nr["nt_seq_full"])
            rscu_j = compute_rscu_jsd(nr["nt_seq_full"], ref_rscu_by_tid[tid])
            emb_l2 = float(np.linalg.norm(protbert_emb[h] - mu_nat))
            row = {
                "target_id": tid,
                "cohort": "Natural_Mammals_NonHg38",
                "taxon": nr["taxon"],
                "sha16": h,
                "aa_div_from_wt": nr["aa_div_from_wt"],
                **progen2_scores[h],
                "proteinmpnn_ll": mpnn_scores[(tid, h)],
                "protbert_pll": protbert_pll[h],
                "protbert_emb_l2_to_nat": emb_l2,
                "esm2_650m_pll": esm2_pll[h],
                **hmmer_scores[(tid, h)],
                **biophys_cache[h],
                **cpg,
                "rscu_jsd_vs_nat": rscu_j,
            }
            nrows.append(row)
        natural_scored_rows[tid] = nrows
        natural_summary[tid] = {
            metric: summarize_vals([r[metric] for r in nrows])
            for metric in (
                "aa_div_from_wt",
                "progen2_ll",
                "progen2_perplexity",
                "proteinmpnn_ll",
                "protbert_pll",
                "protbert_emb_l2_to_nat",
                "esm2_650m_pll",
                "hmmer_bitscore",
                "hmmer_bits_per_res",
                "instability_index",
                "gravy",
                "cpg_oe_total",
                "cpg_oe_c3g1_boundary",
                "gc3",
                "rscu_jsd_vs_nat",
            )
        }

    # Score all 647 simulated snapshots
    sim_scored_rows: List[dict] = []
    for rec in traj_doc["records"]:
        tid = rec["target_id"]
        h = rec["sha16"]
        cpg = compute_cpg_metrics(rec["nt_seq_full"])
        rscu_j = compute_rscu_jsd(rec["nt_seq_full"], ref_rscu_by_tid[tid])
        emb_l2 = float(np.linalg.norm(protbert_emb[h] - nat_emb_ref[tid]["mu"]))
        tm_key = (tid, rec["experiment_arm"], rec["model_key"], rec["horizon_label"], int(rec["rep"]))

        # Standardize ESM-2 vs independent ProGen2/MPNN relative to natural mammal SD (self-preference audit!)
        ns = natural_summary[tid]
        z_esm2 = (esm2_pll[h] - ns["esm2_650m_pll"]["mean"]) / max(ns["esm2_650m_pll"]["std"], 1e-6)
        z_pg2 = (progen2_scores[h]["progen2_ll"] - ns["progen2_ll"]["mean"]) / max(ns["progen2_ll"]["std"], 1e-6)
        z_mpnn = (mpnn_scores[(tid, h)] - ns["proteinmpnn_ll"]["mean"]) / max(ns["proteinmpnn_ll"]["std"], 1e-6)

        sim_scored_rows.append(
            {
                "target_id": tid,
                "experiment_arm": rec["experiment_arm"],
                "model_key": rec["model_key"],
                "horizon_label": rec["horizon_label"],
                "t_tree": rec["t_tree"],
                "beta_scale": rec["beta_scale"],
                "rep": rec["rep"],
                "sha16": h,
                "aa_div_from_root": rec["aa_div_from_root"],
                "esmfold_tm": tm_lookup.get(tm_key),
                **progen2_scores[h],
                "proteinmpnn_ll": mpnn_scores[(tid, h)],
                "protbert_pll": protbert_pll[h],
                "protbert_emb_l2_to_nat": emb_l2,
                "esm2_650m_pll": esm2_pll[h],
                "z_esm2_vs_nat": float(z_esm2),
                "z_progen2_vs_nat": float(z_pg2),
                "z_mpnn_vs_nat": float(z_mpnn),
                "esm2_circularity_excess_z": float(z_esm2 - 0.5 * (z_pg2 + z_mpnn)),
                **hmmer_scores[(tid, h)],
                **biophys_cache[h],
                **cpg,
                "rscu_jsd_vs_nat": rscu_j,
            }
        )

    # Aggregate branch-length naturalness curves & stationary (t = inf) comparison table
    branch_naturalness: Dict[str, Dict[str, Any]] = {}
    stationary_table: List[dict] = []

    for tid in ("TPK1", "FOXP3_Forkhead"):
        branch_naturalness[tid] = {}
        sub = [r for r in sim_scored_rows if r["target_id"] == tid and r["experiment_arm"] == "branch_length_wt_root"]
        horizons = sorted({r["horizon_label"] for r in sub if r["horizon_label"] != "inf"}, key=float) + ["inf"]

        # Add Natural Mammals reference row to stationary_table
        ns = natural_summary[tid]
        stationary_table.append(
            {
                "target_id": tid,
                "model_key": "Natural_Mammals",
                "aa_div_mean": ns["aa_div_from_wt"]["mean"],
                "progen2_ll_mean": ns["progen2_ll"]["mean"],
                "progen2_ppl_mean": ns["progen2_perplexity"]["mean"],
                "proteinmpnn_ll_mean": ns["proteinmpnn_ll"]["mean"],
                "protbert_pll_mean": ns["protbert_pll"]["mean"],
                "protbert_fpd_to_nat": 0.0,
                "protbert_emb_l2_mean": ns["protbert_emb_l2_to_nat"]["mean"],
                "esm2_650m_pll_mean": ns["esm2_650m_pll"]["mean"],
                "esm2_circularity_excess_z": 0.0,
                "hmmer_bits_per_res_mean": ns["hmmer_bits_per_res"]["mean"],
                "instability_index_mean": ns["instability_index"]["mean"],
                "frac_stable_ii_lt_40": float(
                    np.mean([r["instability_index"] < 40.0 for r in natural_scored_rows[tid]])
                ),
                "cpg_oe_c3g1_mean": ns["cpg_oe_c3g1_boundary"]["mean"],
                "cpg_oe_total_mean": ns["cpg_oe_total"]["mean"],
                "rscu_jsd_mean": ns["rscu_jsd_vs_nat"]["mean"],
            }
        )

        for m_key in MODEL_SPECS_ORDER:
            mrow = [r for r in sub if r["model_key"] == m_key]
            by_h: Dict[str, Any] = {}
            for h_lbl in horizons:
                hr = [r for r in mrow if r["horizon_label"] == h_lbl]
                if not hr:
                    continue
                embs_h = np.stack([protbert_emb[r["sha16"]] for r in hr], axis=0)
                fpd_val = compute_frechet_embedding_distance(embs_h, nat_emb_ref[tid]["embs"])
                by_h[h_lbl] = {
                    "t_tree": hr[0]["t_tree"],
                    "aa_div": summarize_vals([r["aa_div_from_root"] for r in hr]),
                    "progen2_ll": summarize_vals([r["progen2_ll"] for r in hr]),
                    "progen2_perplexity": summarize_vals([r["progen2_perplexity"] for r in hr]),
                    "proteinmpnn_ll": summarize_vals([r["proteinmpnn_ll"] for r in hr]),
                    "protbert_pll": summarize_vals([r["protbert_pll"] for r in hr]),
                    "protbert_emb_l2": summarize_vals([r["protbert_emb_l2_to_nat"] for r in hr]),
                    "protbert_fpd_to_nat": fpd_val,
                    "esm2_650m_pll": summarize_vals([r["esm2_650m_pll"] for r in hr]),
                    "esm2_circularity_excess_z": summarize_vals([r["esm2_circularity_excess_z"] for r in hr]),
                    "hmmer_bits_per_res": summarize_vals([r["hmmer_bits_per_res"] for r in hr]),
                    "instability_index": summarize_vals([r["instability_index"] for r in hr]),
                    "cpg_oe_c3g1_boundary": summarize_vals([r["cpg_oe_c3g1_boundary"] for r in hr]),
                    "cpg_oe_total": summarize_vals([r["cpg_oe_total"] for r in hr]),
                    "rscu_jsd_vs_nat": summarize_vals([r["rscu_jsd_vs_nat"] for r in hr]),
                }
            branch_naturalness[tid][m_key] = by_h

            inf_hr = [r for r in mrow if r["horizon_label"] == "inf"]
            inf_b = by_h["inf"]
            stationary_table.append(
                {
                    "target_id": tid,
                    "model_key": m_key,
                    "aa_div_mean": inf_b["aa_div"]["mean"],
                    "progen2_ll_mean": inf_b["progen2_ll"]["mean"],
                    "progen2_ppl_mean": inf_b["progen2_perplexity"]["mean"],
                    "proteinmpnn_ll_mean": inf_b["proteinmpnn_ll"]["mean"],
                    "protbert_pll_mean": inf_b["protbert_pll"]["mean"],
                    "protbert_fpd_to_nat": inf_b["protbert_fpd_to_nat"],
                    "protbert_emb_l2_mean": inf_b["protbert_emb_l2"]["mean"],
                    "esm2_650m_pll_mean": inf_b["esm2_650m_pll"]["mean"],
                    "esm2_circularity_excess_z": inf_b["esm2_circularity_excess_z"]["mean"],
                    "hmmer_bits_per_res_mean": inf_b["hmmer_bits_per_res"]["mean"],
                    "instability_index_mean": inf_b["instability_index"]["mean"],
                    "frac_stable_ii_lt_40": float(np.mean([r["instability_index"] < 40.0 for r in inf_hr])),
                    "cpg_oe_c3g1_mean": inf_b["cpg_oe_c3g1_boundary"]["mean"],
                    "cpg_oe_total_mean": inf_b["cpg_oe_total"]["mean"],
                    "rscu_jsd_mean": inf_b["rscu_jsd_vs_nat"]["mean"],
                }
            )

    # Write flat CSVs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "naturalness_trajectory_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sim_scored_rows[0].keys()))
        w.writeheader()
        w.writerows(sim_scored_rows)

    with (RESULTS_DIR / "stationary_naturalness_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stationary_table[0].keys()))
        w.writeheader()
        w.writerows(stationary_table)

    payload = {
        "schema": "hyphaeon_sequence_naturalness_summary_v1",
        "elapsed_sec": round(time.time() - t_start, 2),
        "evaluators": {
            "progen2": "hugohrban/progen2-medium (764M bidirectional causal autoregressive PLM, zero ESM weights)",
            "proteinmpnn": "dauparas/ProteinMPNN v_48_020 (3D crystal-backbone inverse folding, 8 CRN orders, zero PLM/MSA)",
            "protbert": "Rostlab/prot_bert (420M UniRef100 masked PLM, stride-8 PLL + 1024-D embedding Frechet distance)",
            "esm2_self_prior_control": "esm2_t33_650M_UR50D (stride-8 PLL prior self-preference circularity audit)",
            "hmmer3": "pyhmmer plan7 HMM built strictly on non-hg38 natural mammal orthologs",
            "cds_and_biophysics": "Whole-CDS & cross-codon C3pG1 CpG O/E, AA-deconfounded RSCU JSD, Guruprasad Instability Index, GRAVY",
        },
        "natural_mammals_reference": natural_summary,
        "stationary_naturalness_table": stationary_table,
        "branch_naturalness_curves": branch_naturalness,
    }
    out_p = RESULTS_DIR / "sequence_naturalness_summary.json"
    atomic_write_json(payload, out_p)
    print(f"[naturalness] Completed all 6 evaluators in {payload['elapsed_sec']}s -> {out_p}", flush=True)
    return out_p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    args = ap.parse_args()
    run_benchmark(device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
