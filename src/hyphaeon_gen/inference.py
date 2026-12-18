"""End-to-end HyphAeon-Gen v4 (Sparse-J) inference, 6-rung evolutionary ladder, epistasis ranking,
forward coupled Gillespie simulation, de novo Boltzmann sampling, and multi-mutant Delta E scoring.
"""

import csv
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy.linalg import eigh as scipy_eigh
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import chi2, fisher_exact

from . import aeon_backbone as aeon_model
from .esm2_priors import extract_k4_esm2_and_graph, normalize_npz_path
from .primitives import (
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    CODON_TO_IDX,
    HAMMING_NT_NP,
    MIN_REL_LOG_FITNESS,
    SENSE_CODONS,
    HyphAeonGenV4Rung3,
    SymTreeFelsensteinFn,
    build_leaf_liks,
    build_multihit_qmut,
    build_reversible_codon_q_and_sym_torch,
    compile_level_tree,
    compute_empirical_cf3x4,
    compute_equilibrium_aa_marginal_torch,
    felsenstein_tree_lls_torch,
    install_numpy_pickle_shim,
    log_phi_cap_np,
    neighbor_joining_from_dist,
    phi_cap_np,
    select_k_dispersed_medoids,
)
from .sparsej import (
    SparseJRung4Head,
    run_ancestral_posterior_coupled_mh,
    run_stationary_coupled_mh_sparsej,
    tighten_candidate_graph,
)

SUMMARY_SCHEMA = "hyphaeon_gen_summary_v2"
LANDSCAPE_NPZ_SCHEMA = "hyphaeon_landscape_npz_v2"
STOP_CODONS = {"TAA", "TAG", "TGA"}
VALID_IUPAC_NUC_CHARS = set("ACGTUNRYSWKMBDHV-")
GAP_CODON = 64
GAP_AA = 20

EPISTATIC_PAIR_COLUMNS = [
    "rank",
    "idx_i_0based",
    "idx_j_0based",
    "codon_i_1based",
    "codon_j_1based",
    "ref_aa_i",
    "ref_aa_j",
    "seq_sep",
    "idx_sep_compact",
    "J_frobenius",
    "J_ref_pair",
    "esm2_contact_prob",
    "aeon_coevo_z",
    "phylo_coevo_z",
    "coevo_z_is_clipped",
    "n_branches_total",
    "n_branches_mut_i",
    "n_branches_mut_j",
    "n_same_branch_co_mut",
    "n_parent_child_only_co_mut",
    "n_same_or_parent_child_co_mut",
    "same_branch_fisher_p_unadjusted",
    "branch_co_mut_fisher_p",
    "top_favorable_pairs",
    "top_clash_pairs",
]


def _sha256_file(path: Optional[Union[str, Path]]) -> Optional[str]:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_eigh_np_f64(S_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric eigendecomposition in float64 rejecting non-finite inputs and checking outputs."""
    arr = np.asarray(S_np, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite entries (NaN/Inf) encountered in codon rate matrix.")
    try:
        evals, evecs = np.linalg.eigh(arr)
        if not (np.all(np.isfinite(evals)) and np.all(np.isfinite(evecs))):
            raise np.linalg.LinAlgError("Non-finite eigensystem from np.linalg.eigh")
        return evals, evecs
    except np.linalg.LinAlgError:
        if arr.ndim == 2:
            w, v = scipy_eigh(0.5 * (arr + arr.T), driver="evr", check_finite=True)
            return w, v
        L_b, K_b, _ = arr.shape
        ev_out = np.empty((L_b, K_b), dtype=np.float64)
        vec_out = np.empty((L_b, K_b, K_b), dtype=np.float64)
        for idx_s in range(L_b):
            mat = 0.5 * (arr[idx_s] + arr[idx_s].T)
            try:
                w_s, v_s = scipy_eigh(mat, driver="evr", check_finite=True)
            except Exception:
                w_s, v_s = scipy_eigh(mat, driver="ev", check_finite=True)
            if not (np.all(np.isfinite(w_s)) and np.all(np.isfinite(v_s))):
                raise RuntimeError(f"Non-finite eigendecomposition at site slice {idx_s}.")
            ev_out[idx_s] = w_s
            vec_out[idx_s] = v_s
        return ev_out, vec_out


def default_checkpoint_path() -> Path:
    """Locate the locked HyphAeon-Gen v4 Sparse-J checkpoint via $HYPHAEON_GEN_CHECKPOINT or source tree."""
    env_ckpt = os.environ.get("HYPHAEON_GEN_CHECKPOINT", "").strip()
    if env_ckpt:
        env_p = Path(env_ckpt).expanduser()
        if not env_p.is_file():
            raise FileNotFoundError(
                f"Environment variable HYPHAEON_GEN_CHECKPOINT points to a missing file: {env_p}"
            )
        return env_p

    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir.parent.parent / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt",
        pkg_dir / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Could not locate hyphaeon_gen_v4_sparsej.pt. Code-only wheel/sdist installations omit "
        "CC-BY-NC-4.0 model weights; run from a repository checkout, pass --checkpoint "
        "/path/to/hyphaeon_gen_v4_sparsej.pt, or set $HYPHAEON_GEN_CHECKPOINT."
    )


def select_best_device(requested: Optional[str] = None) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_hyphaeon_gen(
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None,
) -> dict:
    """Load the locked Rung 3 + Rung 4 Sparse-J unified checkpoint."""
    install_numpy_pickle_shim()
    ckpt_p = Path(checkpoint_path) if checkpoint_path else default_checkpoint_path()
    dev = select_best_device(device)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)

    cal = dict(ck["calib"])
    cfg = dict(ck["cfg"])
    r4_cfg = dict(ck["r4_cfg"])
    m_max = float(ck.get("m_max", 15.0))

    aeon = aeon_model.PhyloAxialTransformer(
        num_tokens=cfg["num_tokens"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        window_size=cfg["window_size"],
        max_species=cfg["max_species"],
        dropout=0.0,
        max_k=cfg["max_k"],
        num_thresholds=cfg["num_thresholds"],
    )
    r3_model = HyphAeonGenV4Rung3(
        aeon,
        beta_0=cal["beta_0"],
        c_tree=cal["c_tree"],
        kappa_0=cal["kappa_0"],
        delta_2h=cal["delta_2h"],
        delta_3h=cal["delta_3h"],
        m_max=m_max,
    ).to(dev)
    r3_sd = ck.get("r3_state_dict", ck.get("state_dict"))
    r3_model.load_state_dict({k: v.to(dev) for k, v in r3_sd.items()}, strict=True)
    r3_model.eval()

    r4_head = SparseJRung4Head(
        in_dim=r4_cfg["in_dim"],
        node_dim=r4_cfg.get("node_dim", 64),
        edge_feat_dim=r4_cfg.get("edge_feat_dim", 6),
        rank=r4_cfg.get("rank", 4),
        init_gate_bias=r4_cfg.get("init_gate_bias", 0.25),
        rho_hidden=r4_cfg.get("rho_hidden", 32),
        rho_min=r4_cfg.get("rho_min", 0.55),
        rho_max=r4_cfg.get("rho_max", 1.05),
    ).to(dev)
    r4_head.load_state_dict({k: v.to(dev) for k, v in ck["r4_state_dict"].items()}, strict=True)
    r4_head.eval()

    return {
        "r3_model": r3_model,
        "r4_head": r4_head,
        "calib": cal,
        "cfg": cfg,
        "r4_cfg": r4_cfg,
        "m_max": m_max,
        "device": dev,
        "checkpoint_path": str(ckpt_p),
    }


class TreeNode:
    __slots__ = ("name", "length", "length_missing", "children", "parent")

    def __init__(self, name: str = "", length: float = 0.0, length_missing: bool = False):
        self.name = name
        self.length = length
        self.length_missing = length_missing
        self.children: List["TreeNode"] = []
        self.parent: Optional["TreeNode"] = None


def _strip_newick_comments(raw: str) -> str:
    """Strip NHX/BEAST [...] comments outside quotes while rejecting unbalanced brackets or quotes."""
    out: List[str] = []
    in_quote: Optional[str] = None
    bracket_depth = 0
    i, n = 0, len(raw)
    while i < n:
        ch = raw[i]
        if in_quote is not None:
            out.append(ch)
            if ch == in_quote:
                if i + 1 < n and raw[i + 1] == in_quote:
                    out.append(raw[i + 1])
                    i += 2
                    continue
                in_quote = None
            i += 1
            continue
        if bracket_depth > 0:
            if ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
            i += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            out.append(ch)
        elif ch == "[":
            bracket_depth = 1
        elif ch == "]":
            raise ValueError(f"Unmatched closing ']' in Newick string at index {i}.")
        else:
            out.append(ch)
        i += 1
    if in_quote is not None:
        raise ValueError(f"Unclosed quote ({in_quote}) in Newick string.")
    if bracket_depth != 0:
        raise ValueError("Unclosed '[' comment in Newick string.")
    return "".join(out)


def parse_newick(newick: str, *, require_branch_lengths: bool = False) -> TreeNode:
    """Strictly parse binary or multifurcating Newick strings with quote unescaping and length validation."""
    if not isinstance(newick, str):
        raise ValueError("Newick input must be a string.")
    s = _strip_newick_comments(newick).strip()
    if not s:
        raise ValueError("Empty Newick tree string.")
    if ";" in s:
        semi_idx = s.find(";")
        # Ignore semicolons inside quotes: scan outside quotes
        in_q: Optional[str] = None
        semi_pos: Optional[int] = None
        k = 0
        while k < len(s):
            c = s[k]
            if in_q is not None:
                if c == in_q:
                    if k + 1 < len(s) and s[k + 1] == in_q:
                        k += 2
                        continue
                    in_q = None
            elif c in ("'", '"'):
                in_q = c
            elif c == ";":
                semi_pos = k
                break
            k += 1
        if semi_pos is not None:
            trailing = s[semi_pos + 1 :].strip()
            if trailing:
                raise ValueError(f"Unexpected trailing content after ';' in Newick string: {trailing[:40]!r}")
            s = s[:semi_pos].strip()
    if not s:
        raise ValueError("Empty Newick tree before ';'.")

    root = TreeNode(length_missing=True)
    stack: List[TreeNode] = []
    curr = root
    expect_node = True
    has_label = False
    i, n = 0, len(s)

    while i < n:
        ch = s[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "(":
            if not expect_node:
                raise ValueError(f"Unexpected '(' at index {i} in Newick string.")
            child = TreeNode(length_missing=True)
            child.parent = curr
            curr.children.append(child)
            stack.append(curr)
            curr = child
            expect_node = True
            has_label = False
            i += 1
        elif ch == ",":
            if expect_node or not stack:
                raise ValueError(f"Unexpected ',' at index {i} in Newick string.")
            parent = stack[-1]
            sib = TreeNode(length_missing=True)
            sib.parent = parent
            parent.children.append(sib)
            curr = sib
            expect_node = True
            has_label = False
            i += 1
        elif ch == ")":
            if expect_node or not stack:
                raise ValueError(f"Unmatched or empty ')' at index {i} in Newick string.")
            curr = stack.pop()
            expect_node = False
            has_label = False
            i += 1
        elif ch == ":":
            if expect_node or not curr.length_missing:
                raise ValueError(f"Unexpected ':' at index {i} in Newick string.")
            i += 1
            j = i
            while j < n and s[j] not in ",()":
                j += 1
            tok = s[i:j].strip()
            if not tok:
                raise ValueError(f"Missing branch length after ':' at index {i}.")
            try:
                bl = float(tok)
            except ValueError as exc:
                raise ValueError(f"Invalid branch length {tok!r} in Newick string.") from exc
            if not math.isfinite(bl) or bl < 0.0:
                raise ValueError(f"Branch length must be finite and >= 0, got {tok!r}.")
            curr.length = bl
            curr.length_missing = False
            i = j
        elif ch in ("'", '"'):
            if not expect_node and has_label:
                raise ValueError(f"Unexpected quoted label at index {i} in Newick string.")
            if not curr.length_missing:
                raise ValueError(f"Label cannot appear after branch length at index {i}.")
            quote = ch
            i += 1
            chars: List[str] = []
            closed = False
            while i < n:
                if s[i] == quote:
                    if i + 1 < n and s[i + 1] == quote:
                        chars.append(quote)
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                chars.append(s[i])
                i += 1
            if not closed:
                raise ValueError(f"Unclosed {quote} quote in Newick string.")
            curr.name = "".join(chars)
            expect_node = False
            has_label = True
        else:
            if not expect_node and has_label:
                raise ValueError(f"Unexpected token at index {i} in Newick string.")
            if not curr.length_missing:
                raise ValueError(f"Token cannot appear after branch length at index {i}.")
            j = i
            while j < n and s[j] not in ":,() \t\r\n'\"":
                j += 1
            tok = s[i:j].strip()
            if not tok:
                raise ValueError(f"Unexpected character {s[i]!r} at index {i} in Newick string.")
            curr.name = tok
            expect_node = False
            has_label = True
            i = j

    if stack:
        raise ValueError(f"Unclosed '(' in Newick string ({len(stack)} open group(s)).")
    if expect_node:
        raise ValueError("Incomplete Newick tree expression.")

    # Iterative validation of leaves, duplicates, and branch lengths
    seen_leaves = set()
    check_stack = [root]
    while check_stack:
        u = check_stack.pop()
        if not u.children:
            if not u.name:
                raise ValueError("Newick tree contains an unnamed leaf node.")
            if u.name in seen_leaves:
                raise ValueError(f"Duplicate leaf name '{u.name}' in Newick tree.")
            seen_leaves.add(u.name)
        if require_branch_lengths and u is not root and u.length_missing:
            lbl = u.name or "<internal>"
            raise ValueError(
                f"Missing branch length on node '{lbl}' in Newick tree "
                "(pass --allow-missing-branch-lengths if zero-length topology branches are intended)."
            )
        for c in u.children:
            check_stack.append(c)
    return root


def _quote_newick_label(name: str) -> str:
    if not name:
        return ""
    if any(c.isspace() or c in "():,;[]'\"" for c in name):
        return "'" + name.replace("'", "''") + "'"
    return name


def _fmt_newick_len(length: float) -> str:
    val = float(length)
    if val == 0.0:
        return "0"
    return f"{val:.12g}"


def tree_to_newick(node: TreeNode) -> str:
    """Serialize `TreeNode` losslessly and iteratively (preserving quotes, internal labels, and small lengths)."""
    postorder: List[TreeNode] = []
    stack = [node]
    while stack:
        u = stack.pop()
        postorder.append(u)
        for c in u.children:
            stack.append(c)

    rendered: Dict[int, str] = {}
    for u in reversed(postorder):
        qname = _quote_newick_label(u.name)
        if not u.children:
            if u is node:
                rendered[id(u)] = f"{qname};"
            else:
                rendered[id(u)] = f"{qname}:{_fmt_newick_len(u.length)}"
        else:
            inner = ",".join(rendered[id(c)] for c in u.children)
            if u is node:
                rendered[id(u)] = f"({inner}){qname};"
            else:
                rendered[id(u)] = f"({inner}){qname}:{_fmt_newick_len(u.length)}"
    return rendered[id(node)]


def prune_tree_to_taxa(root: TreeNode, keep_set: set) -> Optional[TreeNode]:
    """Iteratively prune a Newick tree to `keep_set` leaves, collapsing degree-1 internal nodes."""
    postorder: List[TreeNode] = []
    stack = [root]
    while stack:
        u = stack.pop()
        postorder.append(u)
        for c in u.children:
            stack.append(c)

    pruned_map: Dict[int, Optional[TreeNode]] = {}
    for u in reversed(postorder):
        if not u.children:
            if u.name in keep_set:
                pruned_map[id(u)] = TreeNode(
                    name=u.name, length=float(u.length), length_missing=u.length_missing
                )
            else:
                pruned_map[id(u)] = None
        else:
            kept_ch = [pruned_map[id(c)] for c in u.children if pruned_map[id(c)] is not None]
            if not kept_ch:
                pruned_map[id(u)] = None
            elif len(kept_ch) == 1:
                only = kept_ch[0]
                only.length += float(u.length)
                only.length_missing = only.length_missing and u.length_missing
                pruned_map[id(u)] = only
            else:
                out = TreeNode(name=u.name, length=float(u.length), length_missing=u.length_missing)
                for kc in kept_ch:
                    kc.parent = out
                    out.children.append(kc)
                pruned_map[id(u)] = out
    res = pruned_map[id(root)]
    if res is not None:
        res.parent = None
    return res


def compute_patristic_matrix(root: TreeNode, taxa_order: List[str]) -> np.ndarray:
    """Exact pairwise patristic tree distances D[i, j] iteratively (recursion-free)."""
    leaves: Dict[str, TreeNode] = {}
    depths: Dict[int, float] = {}

    root.parent = None
    stack: List[Tuple[TreeNode, float]] = [(root, 0.0)]
    while stack:
        u, d_acc = stack.pop()
        depths[id(u)] = d_acc
        if not u.children:
            if u.name in leaves:
                raise ValueError(f"Duplicate leaf '{u.name}' encountered in tree.")
            leaves[u.name] = u
        for c in u.children:
            c.parent = u
            stack.append((c, d_acc + float(c.length)))

    anc_chains: List[Dict[int, float]] = []
    leaf_depths = np.zeros(len(taxa_order), dtype=np.float64)
    for ti, tname in enumerate(taxa_order):
        if tname not in leaves:
            raise ValueError(f"Taxon '{tname}' not found among tree leaves.")
        u = leaves[tname]
        leaf_depths[ti] = depths[id(u)]
        chain: Dict[int, float] = {}
        cur: Optional[TreeNode] = u
        while cur is not None:
            chain[id(cur)] = depths[id(cur)]
            cur = cur.parent
        anc_chains.append(chain)

    N = len(taxa_order)
    D = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        ci = anc_chains[i]
        di = leaf_depths[i]
        for j in range(i + 1, N):
            u = leaves[taxa_order[j]]
            lca_d = 0.0
            cur = u
            while cur is not None:
                if id(cur) in ci:
                    lca_d = ci[id(cur)]
                    break
                cur = cur.parent
            d_ij = max(0.0, di + leaf_depths[j] - 2.0 * lca_d)
            D[i, j] = D[j, i] = d_ij
    return D


def compile_tree_node_to_level_tree(raw_root: TreeNode, taxa_order: List[str]) -> dict:
    """Iteratively compile binary or multifurcating TreeNode into balanced binary compile_level_tree spec."""
    taxon_to_idx = {t: i for i, t in enumerate(taxa_order)}
    n_leaves = len(taxa_order)
    next_id = [n_leaves]
    children_map: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(n_leaves)}

    def merge_balanced(items: List[Tuple[int, float]]) -> Tuple[int, float]:
        while len(items) > 2:
            nxt_items: List[Tuple[int, float]] = []
            for idx in range(0, len(items), 2):
                if idx + 1 < len(items):
                    mid = next_id[0]
                    next_id[0] += 1
                    children_map[mid] = [items[idx], items[idx + 1]]
                    nxt_items.append((mid, 0.0))
                else:
                    nxt_items.append(items[idx])
            items = nxt_items
        uid = next_id[0]
        next_id[0] += 1
        children_map[uid] = [items[0], items[1]]
        return uid, 0.0

    postorder: List[TreeNode] = []
    stack = [raw_root]
    while stack:
        u = stack.pop()
        postorder.append(u)
        for c in u.children:
            stack.append(c)

    conv_map: Dict[int, Tuple[int, float]] = {}
    seen_leaf_indices = set()
    for u in reversed(postorder):
        if not u.children:
            if u.name not in taxon_to_idx:
                raise ValueError(f"Unknown leaf in tree: {u.name!r}")
            t_idx = taxon_to_idx[u.name]
            if t_idx in seen_leaf_indices:
                raise ValueError(f"Duplicate leaf '{u.name}' in compiled tree.")
            seen_leaf_indices.add(t_idx)
            conv_map[id(u)] = (t_idx, float(u.length))
        else:
            conv_ch = [conv_map[id(c)] for c in u.children]
            if len(conv_ch) == 1:
                cid, clen = conv_ch[0]
                conv_map[id(u)] = (cid, clen + float(u.length))
            else:
                uid, _ = merge_balanced(conv_ch)
                conv_map[id(u)] = (uid, float(u.length))

    root_id, _ = conv_map[id(raw_root)]
    return compile_level_tree(root_id, children_map, n_leaves, next_id[0])


def _encode_and_filter_codon_matrix(
    taxa: List[str],
    seqs: List[str],
    strip_all_gap_cols: bool = True,
    filter_columns: bool = True,
) -> dict:
    """Validate IUPAC coding alphabet and encode [L, N] sense codons / amino acids on the active taxon set."""
    lengths = {len(s) for s in seqs}
    if len(lengths) != 1:
        raise ValueError(f"FASTA sequences are not aligned to equal nucleotide length: {sorted(lengths)}")
    nt_len = next(iter(lengths))
    if nt_len == 0:
        raise ValueError("Aligned FASTA sequences are empty (0 nucleotides).")
    if nt_len % 3 != 0:
        raise ValueError(
            f"Aligned nucleotide length ({nt_len}) is not divisible by 3. Provide an in-frame codon alignment."
        )

    n_cod_raw = nt_len // 3
    N = len(taxa)
    enc_cod = np.full((n_cod_raw, N), GAP_CODON, dtype=np.int64)
    enc_aa = np.full((n_cod_raw, N), GAP_AA, dtype=np.int64)
    stop_counts = np.zeros(n_cod_raw, dtype=np.int64)
    gap_counts = np.zeros(n_cod_raw, dtype=np.int64)
    ambig_counts = np.zeros(n_cod_raw, dtype=np.int64)

    for ti, s in enumerate(seqs):
        bad_chars = set(s) - VALID_IUPAC_NUC_CHARS
        if bad_chars:
            for c in range(n_cod_raw):
                tri = s[3 * c : 3 * c + 3]
                if set(tri) - VALID_IUPAC_NUC_CHARS:
                    raise ValueError(
                        f"Sequence '{taxa[ti]}' contains invalid non-IUPAC character(s) {sorted(set(tri) - VALID_IUPAC_NUC_CHARS)} "
                        f"in codon {c + 1} ({tri!r})."
                    )
        for c in range(n_cod_raw):
            tri = s[3 * c : 3 * c + 3]
            ci = CODON_TO_IDX.get(tri)
            if ci is not None:
                enc_cod[c, ti] = ci
                enc_aa[c, ti] = AA_TO_IDX[CODON_TO_AA[tri]]
            elif tri in STOP_CODONS:
                stop_counts[c] += 1
            elif tri == "---":
                gap_counts[c] += 1
            else:
                ambig_counts[c] += 1

    if not filter_columns:
        return {
            "taxa": taxa,
            "seqs": seqs,
            "enc_codons": enc_cod,
            "enc_aas": enc_aa,
            "orig_codon_pos_1based": np.arange(1, n_cod_raw + 1, dtype=np.int64),
            "stripped_terminal_stop": False,
            "internal_stop_triplets_masked": int(stop_counts.sum()),
            "ambiguous_triplets_masked": int(ambig_counts.sum()),
            "gap_triplets_count": int(gap_counts.sum()),
        }

    keep_cols = np.ones(n_cod_raw, dtype=bool)
    stripped_terminal_stop = False
    if n_cod_raw > 1 and stop_counts[-1] > 0 and enc_cod[-1].min() == GAP_CODON:
        keep_cols[-1] = False
        stripped_terminal_stop = True

    if strip_all_gap_cols:
        has_sense = np.any(enc_cod < 61, axis=1)
        keep_cols = keep_cols & has_sense

    orig_pos_1based = (np.nonzero(keep_cols)[0] + 1).astype(np.int64)
    if orig_pos_1based.size == 0:
        raise ValueError("Alignment contains zero retained sense-codon columns after filtering.")

    internal_stops = int(stop_counts[keep_cols].sum())
    ambig_masked = int(ambig_counts[keep_cols].sum())
    gaps_kept = int(gap_counts[keep_cols].sum())
    return {
        "taxa": taxa,
        "enc_codons": enc_cod[keep_cols],
        "enc_aas": enc_aa[keep_cols],
        "orig_codon_pos_1based": orig_pos_1based,
        "stripped_terminal_stop": stripped_terminal_stop,
        "internal_stop_triplets_masked": internal_stops,
        "ambiguous_triplets_masked": ambig_masked,
        "gap_triplets_count": gaps_kept,
    }


def read_codon_fasta(
    fasta_path: str,
    strip_all_gap_cols: bool = True,
    *,
    allow_duplicate_headers: bool = False,
    filter_columns: bool = True,
) -> dict:
    """Read and strictly validate an aligned coding nucleotide FASTA (DNA/RNA) into [L, N] arrays."""
    records: List[Tuple[str, str]] = []
    cur_name: Optional[str] = None
    cur_chunks: List[str] = []
    with open(fasta_path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    records.append((cur_name, "".join(cur_chunks)))
                header = line[1:].strip()
                if not header:
                    raise ValueError(f"Empty FASTA header '>' at line {line_no} in {fasta_path}.")
                cur_name = header.split()[0]
                cur_chunks = []
            else:
                if cur_name is None:
                    raise ValueError(
                        f"Unexpected content before first '>' FASTA header at line {line_no} in {fasta_path}."
                    )
                cur_chunks.append(re.sub(r"\s+", "", line))
    if cur_name is not None:
        records.append((cur_name, "".join(cur_chunks)))

    if len(records) < 4:
        raise ValueError(f"Expected at least 4 aligned coding sequences in {fasta_path}, got {len(records)}.")

    raw_names = [nm for nm, _ in records]
    if not allow_duplicate_headers:
        seen_check = set()
        for nm in raw_names:
            if nm in seen_check:
                raise ValueError(
                    f"Duplicate FASTA taxon header '{nm}' in {fasta_path}. "
                    "Ensure unique taxon identifiers (first whitespace-delimited token)."
                )
            seen_check.add(nm)

    reserved_names = set(raw_names)
    used_names = set()
    dup_counters: Dict[str, int] = {}
    taxa: List[str] = []
    seqs: List[str] = []
    for name, seq in records:
        if name in used_names:
            k = dup_counters.get(name, 2)
            cand = f"{name}_dup{k}"
            while cand in reserved_names or cand in used_names:
                k += 1
                cand = f"{name}_dup{k}"
            dup_counters[name] = k + 1
            name = cand
        used_names.add(name)
        taxa.append(name)
        seqs.append(seq.upper().replace("U", "T"))

    return _encode_and_filter_codon_matrix(
        taxa, seqs, strip_all_gap_cols=strip_all_gap_cols, filter_columns=filter_columns
    )


def compute_pairwise_codon_distances(
    enc_codons: np.ndarray,
    *,
    taxa: Optional[List[str]] = None,
    allow_disjoint_pairs: bool = False,
    return_meta: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """Compute symmetric pairwise nucleotide JC69 distance matrix across sense codons."""
    from .primitives import CODON_NUC

    L, N = enc_codons.shape
    valid = enc_codons < 61
    safe_c = np.where(valid, enc_codons, 0)
    nucs = CODON_NUC[safe_c]  # [L, N, 3]

    D = np.zeros((N, N), dtype=np.float64)
    n_disjoint = 0
    n_floored = 0
    n_clipped = 0
    for i in range(N):
        vi = valid[:, i]
        ni = nucs[:, i, :]
        for j in range(i + 1, N):
            v_both = vi & valid[:, j]
            n_sites = int(v_both.sum())
            if n_sites == 0:
                if not allow_disjoint_pairs:
                    li = taxa[i] if taxa is not None else f"taxon_{i}"
                    lj = taxa[j] if taxa is not None else f"taxon_{j}"
                    raise ValueError(
                        f"Taxa '{li}' and '{lj}' have zero shared non-gap sense codons for NJ tree inference. "
                        "Provide a phylogeny via --tree, remove fragmentary sequences, or pass --allow-disjoint-pairs."
                    )
                n_disjoint += 1
                d_jc = 0.5
            else:
                diffs = float(np.sum(ni[v_both] != nucs[v_both, j, :]))
                raw_p = diffs / float(3 * n_sites)
                if raw_p > 0.72:
                    n_clipped += 1
                p = min(raw_p, 0.72)
                raw_jc = -0.75 * math.log(max(1.0 - (4.0 / 3.0) * p, 1e-6))
                if raw_jc < 1e-5:
                    n_floored += 1
                d_jc = max(1e-5, raw_jc)
            D[i, j] = D[j, i] = d_jc

    meta = {
        "n_disjoint_pairs": n_disjoint,
        "n_zero_diff_floored_pairs": n_floored,
        "n_saturated_clipped_pairs": n_clipped,
    }
    if return_meta:
        return D, meta
    return D


def build_tree_node_from_children_map(
    root_id: int,
    children_map: Dict[int, List[Tuple[int, float]]],
    taxa: List[str],
) -> TreeNode:
    """Iteratively construct a `TreeNode` hierarchy from `neighbor_joining_from_dist` output."""
    n_leaves = len(taxa)
    postorder: List[Tuple[int, float]] = []
    stack: List[Tuple[int, float]] = [(root_id, 0.0)]
    while stack:
        uid, blen = stack.pop()
        postorder.append((uid, blen))
        if uid >= n_leaves:
            for cid, clen in children_map[uid]:
                stack.append((cid, clen))

    built: Dict[int, TreeNode] = {}
    for uid, blen in reversed(postorder):
        if uid < n_leaves:
            built[uid] = TreeNode(name=taxa[uid], length=float(blen))
        else:
            node = TreeNode(name="", length=float(blen))
            for cid, _ in children_map[uid]:
                ch = built[cid]
                ch.parent = node
                node.children.append(ch)
            built[uid] = node
    return built[root_id]


def prepare_alignment_bundle(
    fasta_path: str,
    tree_path: Optional[str] = None,
    gene_id: Optional[str] = None,
    *,
    ref_taxon: Optional[str] = None,
    allow_duplicate_headers: bool = False,
    allow_missing_branch_lengths: bool = False,
    allow_disjoint_pairs: bool = False,
) -> dict:
    """Load FASTA + optional Newick tree into a validated bundle with consistent retained-taxon filtering."""
    raw_aln = read_codon_fasta(
        fasta_path,
        allow_duplicate_headers=allow_duplicate_headers,
        filter_columns=False,
    )
    raw_taxa = list(raw_aln["taxa"])
    raw_seqs = list(raw_aln["seqs"])
    gid = gene_id or Path(fasta_path).stem

    ref_taxon_name = ref_taxon if ref_taxon is not None else raw_taxa[0]
    if ref_taxon_name not in raw_taxa:
        raise ValueError(
            f"Requested reference taxon '{ref_taxon_name}' not found in FASTA ({len(raw_taxa)} taxa; "
            f"first 3: {raw_taxa[:3]})."
        )

    dropped_fasta_taxa: List[str] = []
    dropped_tree_taxa: List[str] = []
    raw_tree_taxa_count: Optional[int] = None
    distance_diagnostics = None

    if tree_path is not None:
        nwk_raw = Path(tree_path).read_text(encoding="utf-8").strip()
        raw_root = parse_newick(nwk_raw, require_branch_lengths=not allow_missing_branch_lengths)

        tree_leaves_list: List[str] = []
        t_stack = [raw_root]
        while t_stack:
            u = t_stack.pop()
            if not u.children:
                tree_leaves_list.append(u.name)
            for c in u.children:
                t_stack.append(c)
        raw_tree_taxa_count = len(tree_leaves_list)
        tree_leaves = set(tree_leaves_list)

        if ref_taxon_name not in tree_leaves:
            shared_preview = [t for t in raw_taxa if t in tree_leaves][:3]
            raise ValueError(
                f"Reference taxon '{ref_taxon_name}' is absent from Newick tree {tree_path} and would be pruned. "
                f"Pass --ref-taxon <name> for a shared taxon (e.g. {shared_preview})."
            )

        shared = [t for t in raw_taxa if t in tree_leaves]
        if len(shared) < 4:
            raise ValueError(
                f"Only {len(shared)} taxa match between FASTA ({len(raw_taxa)}) and Newick ({len(tree_leaves)}). "
                f"Check leaf names (example FASTA: {raw_taxa[:3]}, example Newick: {sorted(tree_leaves)[:3]})."
            )
        shared_set = set(shared)
        dropped_fasta_taxa = [t for t in raw_taxa if t not in shared_set]
        dropped_tree_taxa = sorted(t for t in tree_leaves if t not in shared_set)

        taxon_to_seq = dict(zip(raw_taxa, raw_seqs))
        kept_seqs = [taxon_to_seq[t] for t in shared]
        aln = _encode_and_filter_codon_matrix(shared, kept_seqs, strip_all_gap_cols=True, filter_columns=True)
        taxa = aln["taxa"]
        enc_cod = aln["enc_codons"]
        enc_aa = aln["enc_aas"]
        orig_pos = aln["orig_codon_pos_1based"]

        pruned_root = prune_tree_to_taxa(raw_root, set(taxa))
        if pruned_root is None:
            raise ValueError("Pruned Newick tree is empty.")
        pruned_root.length = 0.0
        dist_mat = compute_patristic_matrix(pruned_root, taxa)
        tree_spec = compile_tree_node_to_level_tree(pruned_root, taxa)
        newick_str = tree_to_newick(pruned_root)
        tree_source = "user_newick"
        root_node = pruned_root
    else:
        aln = _encode_and_filter_codon_matrix(raw_taxa, raw_seqs, strip_all_gap_cols=True, filter_columns=True)
        taxa = aln["taxa"]
        enc_cod = aln["enc_codons"]
        enc_aa = aln["enc_aas"]
        orig_pos = aln["orig_codon_pos_1based"]

        d_obs, distance_diagnostics = compute_pairwise_codon_distances(
            enc_cod, taxa=taxa, allow_disjoint_pairs=allow_disjoint_pairs, return_meta=True
        )
        root_id, children_map, n_nodes = neighbor_joining_from_dist(d_obs, enc_codons=enc_cod)
        tree_spec = compile_level_tree(root_id, children_map, len(taxa), n_nodes)
        root_node = build_tree_node_from_children_map(root_id, children_map, taxa)
        dist_mat = compute_patristic_matrix(root_node, taxa)
        newick_str = tree_to_newick(root_node)
        tree_source = "saitou_nei_nj"

    ref_taxon_idx = taxa.index(ref_taxon_name)
    return {
        "gene_id": gid,
        "taxa": taxa,
        "ref_taxon_name": ref_taxon_name,
        "ref_taxon_idx": int(ref_taxon_idx),
        "raw_fasta_taxa_count": len(raw_taxa),
        "raw_tree_taxa_count": raw_tree_taxa_count,
        "dropped_fasta_taxa": dropped_fasta_taxa,
        "dropped_tree_taxa": dropped_tree_taxa,
        "enc_codons": enc_cod,
        "enc_aas": enc_aa,
        "orig_codon_pos_1based": orig_pos,
        "dist_mat": dist_mat,
        "distance_diagnostics": distance_diagnostics,
        "tree_spec": tree_spec,
        "tree_root": root_node,
        "newick": newick_str,
        "tree_source": tree_source,
        "stripped_terminal_stop": aln["stripped_terminal_stop"],
        "internal_stop_triplets_masked": aln["internal_stop_triplets_masked"],
        "ambiguous_triplets_masked": aln["ambiguous_triplets_masked"],
        "gap_triplets_count": aln["gap_triplets_count"],
        "fasta_path": str(Path(fasta_path).resolve()),
        "tree_path": str(Path(tree_path).resolve()) if tree_path is not None else None,
    }


@torch.no_grad()
def infer_sparsej_landscape(
    bundle: dict,
    k4_priors: dict,
    models: dict,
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
    """Infer zero-shot Rung 2a, Rung 3, and Rung 4 Sparse-J (plus optional Rung 4b conserved-contact) parameters."""
    r3_model: HyphAeonGenV4Rung3 = models["r3_model"]
    r4_head: SparseJRung4Head = models["r4_head"]
    cal = models["calib"]
    r4_cfg = models["r4_cfg"]
    m_max = float(models["m_max"])
    dev = models["device"]

    cod = bundle["enc_codons"].astype(np.int64)
    aas = bundle["enc_aas"].astype(np.int64)
    dmat = bundle["dist_mat"].astype(np.float64)
    L, _ = cod.shape

    es_p, ed_p, er_p, ef_p, n_orig_u, n_cand_u = tighten_candidate_graph(
        L,
        k4_priors["edge_src"],
        k4_priors["edge_dst"],
        k4_priors["edge_rev"],
        k4_priors["edge_feat"],
        k_esm_lr=int(r4_cfg.get("k_esm_lr", 6)),
        k_coevo_lr=int(r4_cfg.get("k_coevo_lr", 4)),
        coevo_z_min=float(r4_cfg.get("coevo_z_min", 2.0)),
    )

    pi_pos, pi_cf, pi_aa = compute_empirical_cf3x4(cod, pseudocount=1e-3)
    log_pi_aa = np.log(np.maximum(pi_aa, 1e-12))
    Q_mut, Q_syn, Q_nsyn, qmut_db = build_multihit_qmut(
        pi_pos, pi_cf, kappa=cal["kappa_0"], delta_2h=cal["delta_2h"], delta_3h=cal["delta_3h"]
    )
    if qmut_db >= 1e-13:
        raise RuntimeError(f"Neutral Q_mut detailed balance violation: {qmut_db}")

    f_esm_t = torch.from_numpy(k4_priors["f_esm"].astype(np.float32))
    sig_t = torch.from_numpy(k4_priors["sigma_esm"].astype(np.float32))
    lpaa_t = torch.from_numpy(log_pi_aa.astype(np.float32))

    enc = r3_model.encode_clade(cod, aas, dmat, f_esm_t, sig_t, lpaa_t)
    w_esm = enc["w_esm"].cpu().numpy().astype(np.float64)
    w_r2a = float(cal["beta_0"]) * w_esm
    w_r3 = enc["w_site"].cpu().numpy().astype(np.float64)
    alpha_r3 = enc["alpha_site"].cpu().numpy().astype(np.float64)
    omega_r3 = enc["omega_e"].cpu().numpy().astype(np.float64)
    beta_i = enc["beta_i"].cpu().numpy().astype(np.float64)
    eta_i = enc["eta_i"].cpu().numpy().astype(np.float64)
    dh_r3 = enc["dh"].cpu().numpy().astype(np.float64)
    t_eff = enc["t_eff"].cpu().numpy().astype(np.float64)

    pi_site_t = compute_equilibrium_aa_marginal_torch(
        enc["w_site"], torch.from_numpy(pi_cf.astype(np.float32)).to(dev), r3_model.codon_to_aa
    )
    src_t = torch.from_numpy(es_p.astype(np.int64)).to(dev)
    dst_t = torch.from_numpy(ed_p.astype(np.int64)).to(dev)
    ef_t = torch.from_numpy(ef_p.astype(np.float32)).to(dev)

    hout = r4_head(enc["site_feat"], src_t, dst_t, ef_t, pi_site=pi_site_t)
    alpha_e = hout["alpha_e"].cpu().numpy().astype(np.float64)
    u_fac = hout["u_fac"].cpu().numpy().astype(np.float64)
    rho_i = hout["rho_i"].cpu().numpy().astype(np.float64)
    deg_act = hout["deg_active_i"].cpu().numpy().astype(np.float64)
    pi_site_np = pi_site_t.cpu().numpy().astype(np.float64)

    w_r4_unary = rho_i[:, None] * w_r3

    nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
    pair_map: Dict[Tuple[int, int], np.ndarray] = {}
    alpha_sym_map: Dict[Tuple[int, int], np.ndarray] = {}
    edge_meta_map: Dict[Tuple[int, int], np.ndarray] = {}
    max_sym_err = 0.0
    n_active_undir = 0
    j_fros_all, j_fros_act = [], []

    seen = set()
    for ef_i in range(len(es_p)):
        eb_i = int(er_p[ef_i])
        if (ef_i, eb_i) in seen or (eb_i, ef_i) in seen:
            continue
        seen.add((ef_i, eb_i))
        a, b = int(es_p[ef_i]), int(ed_p[ef_i])
        J_ab = np.einsum("r,ra,rb->ab", alpha_e[ef_i], u_fac[a], u_fac[b])
        J_ba = np.einsum("r,rb,ra->ba", alpha_e[eb_i], u_fac[b], u_fac[a])
        max_sym_err = max(max_sym_err, float(np.max(np.abs(J_ab - J_ba.T))))
        a_sym = 0.5 * (alpha_e[ef_i] + alpha_e[eb_i])
        J_sym = np.einsum("r,ra,rb->ab", a_sym, u_fac[a], u_fac[b])
        fro = float(np.linalg.norm(J_sym))
        j_fros_all.append(fro)
        if fro > 0.0:
            n_active_undir += 1
            j_fros_act.append(fro)
            nbrs[a].append((b, J_sym))
            nbrs[b].append((a, J_sym.T))
            pair_map[(a, b)] = J_sym
            pair_map[(b, a)] = J_sym.T
            if a < b:
                alpha_sym_map[(a, b)] = a_sym.copy()
                edge_meta_map[(a, b)] = ef_p[ef_i].copy()
            else:
                alpha_sym_map[(b, a)] = a_sym.copy()
                edge_meta_map[(b, a)] = ef_p[eb_i].copy()

    med_idxs = select_k_dispersed_medoids(dmat, cod, k=min(4, cod.shape[1]))
    ref_idx = int(bundle.get("ref_taxon_idx", 0))
    ref_taxon_name = str(bundle.get("ref_taxon_name", bundle["taxa"][ref_idx]))
    ref_raw_aa = aas[:, ref_idx].copy()
    ref_imputed_mask = ref_raw_aa >= 20
    med0_aa = aas[:, med_idxs[0]].copy()
    if np.any(med0_aa >= 20):
        med0_aa[med0_aa >= 20] = np.argmax(pi_site_np[med0_aa >= 20], axis=-1)
    ref_complete_aa = np.where(ref_raw_aa < 20, ref_raw_aa, med0_aa)

    from .rung4b import apply_rung4b_pathway

    r4b_state = {
        "L": L,
        "rank_r": int(u_fac.shape[1]),
        "ref_complete_aa": ref_complete_aa,
        "w_r4_unary": w_r4_unary,
        "w_esm": w_esm,
        "pair_map": pair_map,
        "nbrs": nbrs,
        "alpha_sym_map": alpha_sym_map,
        "edge_meta_map": edge_meta_map,
    }
    rung4b_meta = apply_rung4b_pathway(
        bundle,
        es_p,
        ed_p,
        ef_p,
        r4b_state,
        _fitch_branch_substitutions,
        dev,
        rung4b=rung4b,
        pdb_path=pdb_path,
        plm_contact_scale=plm_contact_scale,
        physicochem_contact_scale=physicochem_contact_scale,
        anisotropic_pdb_scale=anisotropic_pdb_scale,
        holo_pdb_scale=holo_pdb_scale,
        branch_indep_veto_gamma=branch_indep_veto_gamma,
        contact_call_min_prob=contact_call_min_prob,
    )
    w_r4_unary = r4b_state["w_r4_unary"]
    w_esm = r4b_state["w_esm"]
    w_r2a = float(cal["beta_0"]) * w_esm
    if rung4b_meta["rung4b_active"]:
        j_fros_act = [
            float(np.linalg.norm(pair_map[(i_k, j_k)]))
            for (i_k, j_k) in pair_map
            if i_k < j_k and float(np.linalg.norm(pair_map[(i_k, j_k)])) > 0.0
        ]
        n_active_undir = len(j_fros_act)

    ctx_med_bar = np.zeros((L, 20), dtype=np.float64)
    for m_idx in med_idxs:
        m_aa = aas[:, m_idx].copy()
        if np.any(m_aa >= 20):
            m_aa[m_aa >= 20] = np.argmax(pi_site_np[m_aa >= 20], axis=-1)
        for ii in range(L):
            for jj, Jm in nbrs[ii]:
                ctx_med_bar[ii] += Jm[:, int(m_aa[jj])] / float(len(med_idxs))
    w_eff_medoid = w_r4_unary + ctx_med_bar

    # Consistent background local field using ref_complete_aa (matching e_wt_ref)
    ctx_ref = np.zeros((L, 20), dtype=np.float64)
    for ii in range(L):
        for jj, Jm in nbrs[ii]:
            ctx_ref[ii] += Jm[:, int(ref_complete_aa[jj])]
    w_loc_ref = w_r4_unary + ctx_ref
    e_wt_ref = float(np.sum(w_r4_unary[np.arange(L), ref_complete_aa])) + sum(
        0.5 * float(Jm[int(ref_complete_aa[ii]), int(ref_complete_aa[jj])])
        for ii in range(L)
        for jj, Jm in nbrs[ii]
    )

    land = {
        "L_core": L,
        "m_max": m_max,
        "m_max_provenance": "checkpoint",
        "calib": {k: float(v) for k, v in cal.items()},
        "pi_pos": pi_pos,
        "pi_cf": pi_cf,
        "pi_aa": pi_aa,
        "log_pi_aa": log_pi_aa,
        "Q_mut": Q_mut,
        "Q_syn": Q_syn,
        "Q_nsyn": Q_nsyn,
        "f_esm": k4_priors["f_esm"].astype(np.float64),
        "sigma_esm": k4_priors["sigma_esm"].astype(np.float64),
        "w_esm": w_esm,
        "w_r2a": w_r2a,
        "w_r3": w_r3,
        "r3_sites_clamped_at_floor": int(np.sum(np.ptp(w_r3, axis=-1) > abs(MIN_REL_LOG_FITNESS))),
        "dh_r3": dh_r3,
        "t_eff": t_eff,
        "rho_i": rho_i,
        "w_r4_unary": w_r4_unary,
        "w_eff_medoid": w_eff_medoid,
        "alpha_r3": alpha_r3,
        "omega_r3": omega_r3,
        "beta_i": beta_i,
        "eta_i": eta_i,
        "pi_site": pi_site_np,
        "u_fac": u_fac,
        "nbrs": nbrs,
        "pair_map": pair_map,
        "base_pair_map": r4b_state["base_pair_map"],
        "called_support_edges": r4b_state["called_support_edges"],
        "edge_support_source": r4b_state["edge_support_source"],
        "rung4b_meta": rung4b_meta,
        "alpha_sym_map": alpha_sym_map,
        "edge_meta_map": edge_meta_map,
        "n_orig_undir_edges": n_orig_u,
        "n_undir_edges": n_cand_u,
        "n_active_undir_edges": n_active_undir,
        "active_undir_per_site": n_active_undir / float(max(L, 1)),
        "active_partners_per_site": 2.0 * n_active_undir / float(max(L, 1)),
        "sparse_zero_frac": 1.0 - (n_active_undir / float(max(n_cand_u, 1))),
        "overall_zero_frac_vs_initial_graph": 1.0 - (n_active_undir / float(max(n_orig_u, 1))),
        "mean_J_fro_active": float(np.mean(j_fros_act)) if j_fros_act else 0.0,
        "mean_rho_all": float(np.mean(rho_i)),
        "mean_rho_coupled": float(np.mean(rho_i[deg_act > 0])) if np.any(deg_act > 0) else 1.0,
        "max_sym_err": max_sym_err,
        "ref_taxon_name": ref_taxon_name,
        "ref_taxon_idx": ref_idx,
        "ref_raw_aa": ref_raw_aa,
        "ref_imputed_mask": ref_imputed_mask,
        "ref_imputed_count": int(np.sum(ref_imputed_mask)),
        "ref_complete_aa": ref_complete_aa,
        "w_loc_ref": w_loc_ref,
        "e_wt_ref": e_wt_ref,
    }
    land["db_61L_err"] = verify_61L_detailed_balance_sparsej(land, m_max=m_max, tol=1e-12)
    return land


def verify_61L_detailed_balance_sparsej(
    land: dict,
    m_max: float = 15.0,
    seed: int = 2027,
    n_moves: int = 40,
    tol: float = 1e-12,
) -> float:
    """Verify 61^L MultiHit microscopic detailed balance (< tol) across 1H/2H/3H and syn moves."""
    rng = np.random.default_rng(seed)
    L = int(land["L_core"])
    if L < 1:
        raise ValueError("Cannot verify detailed balance on empty landscape (L_core < 1).")
    w_u = land["w_r4_unary"]
    a_v = land["alpha_r3"]
    o_v = land["omega_r3"]
    nbrs = land["nbrs"]
    Q_syn = land["Q_syn"]
    Q_nsyn = land["Q_nsyn"]
    log_pi_cf = np.log(np.maximum(land["pi_cf"], 1e-300))

    def full_E(c_seq: np.ndarray) -> float:
        aa = CODON_TO_AA_NP[c_seq]
        e = float(np.sum(w_u[np.arange(L), aa]))
        for ii in range(L):
            ai = int(aa[ii])
            for jj, Jm in nbrs[ii]:
                e += 0.5 * float(Jm[ai, int(aa[jj])])
        return e

    # First run the legacy 40-move trajectory for deterministic error comparability, then audit 1H/2H/3H/syn explicitly
    nsyn_targets = [np.nonzero(Q_nsyn[c] > 0.0)[0] for c in range(61)]
    c_seq = rng.integers(0, 61, size=L)
    e_cur = full_E(c_seq)
    max_err = 0.0
    for _ in range(n_moves):
        pos = int(rng.integers(0, L))
        co = int(c_seq[pos])
        cn = int(rng.choice(nsyn_targets[co]))
        c_alt = c_seq.copy()
        c_alt[pos] = cn
        e_new = full_E(c_alt)
        de = e_new - e_cur
        qf = a_v[pos] * o_v[pos] * Q_nsyn[co, cn] * float(phi_cap_np(de, m_max=m_max))
        qb = a_v[pos] * o_v[pos] * Q_nsyn[cn, co] * float(phi_cap_np(-de, m_max=m_max))
        err = abs(
            (float(np.sum(log_pi_cf[c_seq])) + e_cur + math.log(max(qf, 1e-300)))
            - (float(np.sum(log_pi_cf[c_alt])) + e_new + math.log(max(qb, 1e-300)))
        )
        max_err = max(max_err, err)
        c_seq = c_alt
        e_cur = e_new

    # Explicit stratified audit across 1H, 2H, 3H nonsynonymous and synonymous moves
    for h_dist in (1, 2, 3):
        pairs_h = np.argwhere((HAMMING_NT_NP == h_dist) & (Q_nsyn > 0.0))
        if pairs_h.size > 0:
            idx_p = int(rng.integers(0, len(pairs_h)))
            co, cn = int(pairs_h[idx_p, 0]), int(pairs_h[idx_p, 1])
            pos = int(rng.integers(0, L))
            c_base = c_seq.copy()
            c_base[pos] = co
            c_alt = c_base.copy()
            c_alt[pos] = cn
            eb, ea = full_E(c_base), full_E(c_alt)
            de = ea - eb
            qf = a_v[pos] * o_v[pos] * Q_nsyn[co, cn] * float(phi_cap_np(de, m_max=m_max))
            qb = a_v[pos] * o_v[pos] * Q_nsyn[cn, co] * float(phi_cap_np(-de, m_max=m_max))
            err = abs(
                (float(np.sum(log_pi_cf[c_base])) + eb + math.log(max(qf, 1e-300)))
                - (float(np.sum(log_pi_cf[c_alt])) + ea + math.log(max(qb, 1e-300)))
            )
            max_err = max(max_err, err)

    syn_pairs = np.argwhere(Q_syn > 0.0)
    if syn_pairs.size > 0:
        idx_s = int(rng.integers(0, len(syn_pairs)))
        co, cn = int(syn_pairs[idx_s, 0]), int(syn_pairs[idx_s, 1])
        pos = int(rng.integers(0, L))
        c_base = c_seq.copy()
        c_base[pos] = co
        c_alt = c_base.copy()
        c_alt[pos] = cn
        eb, ea = full_E(c_base), full_E(c_alt)
        qf = a_v[pos] * Q_syn[co, cn]
        qb = a_v[pos] * Q_syn[cn, co]
        err = abs(
            (float(np.sum(log_pi_cf[c_base])) + eb + math.log(max(qf, 1e-300)))
            - (float(np.sum(log_pi_cf[c_alt])) + ea + math.log(max(qb, 1e-300)))
        )
        max_err = max(max_err, err)

    if max_err >= float(tol):
        raise RuntimeError(f"61^L detailed balance violation: max_err={max_err:.3e} >= tol={tol:.3e}")
    return max_err


def eval_single_q_felsenstein_f64(
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    pi_cf: np.ndarray,
    omega_0: float,
    c_tree: float,
    leaf_liks_N_L_61: np.ndarray,
    tree_spec: dict,
) -> float:
    """Exact float64 Felsenstein Tree LogL for site-homogeneous Rung 0 (returns -inf on zero-length conflicts)."""
    Q_off = Q_syn + float(omega_0) * Q_nsyn
    Q_0 = Q_off - np.diag(Q_off.sum(axis=-1))
    sq = np.sqrt(np.maximum(pi_cf, 1e-300))
    isq = 1.0 / sq
    S0 = 0.5 * ((sq[:, None] * Q_0 * isq[None, :]) + (sq[:, None] * Q_0 * isq[None, :]).T)
    evals, evecs = _safe_eigh_np_f64(S0)
    evals = np.minimum(evals, 0.0)
    U_T = evecs.T

    N, L, _ = leaf_liks_N_L_61.shape
    liks: List[Optional[np.ndarray]] = [None] * tree_spec["n_nodes"]
    lscs: List[Optional[np.ndarray]] = [None] * tree_spec["n_nodes"]
    for u in range(N):
        liks[u] = leaf_liks_N_L_61[u]
        lscs[u] = np.zeros(L, dtype=np.float64)

    sq_v = sq.reshape(1, 1, 61)
    isq_v = isq.reshape(1, 1, 61)
    for nodes_h, chL, chR, tL_np, tR_np in tree_spec["levels"]:
        M_h = len(nodes_h)
        c_all = np.concatenate([chL, chR])
        t_all = np.concatenate([tL_np, tR_np]) * float(c_tree)
        lik_ch = np.stack([liks[c] for c in c_all], axis=0)
        v_ch = (lik_ch * sq_v).reshape(-1, 61)
        vt = (v_ch @ evecs).reshape(2 * M_h, L, 61)
        exp_tl = np.exp(t_all[:, None] * evals[None, :])[:, None, :]
        back = ((vt * exp_tl).reshape(-1, 61) @ U_T).reshape(2 * M_h, L, 61)
        zero_t = (t_all <= 0.0)[:, None, None]
        msg = np.where(zero_t, lik_ch, np.maximum(back * isq_v, 0.0))
        acc = msg[:M_h] * msg[M_h:]
        raw_mx = np.max(acc, axis=-1, keepdims=True)
        if np.any(raw_mx <= 0.0):
            return -float("inf")
        mx = np.maximum(raw_mx, 1e-300)
        lik_p = acc / mx
        lsc_p = (
            np.stack([lscs[c] for c in chL], axis=0)
            + np.stack([lscs[c] for c in chR], axis=0)
            + np.log(mx[:, :, 0])
        )
        for idx_m, u in enumerate(nodes_h):
            liks[u] = lik_p[idx_m]
            lscs[u] = lsc_p[idx_m]

    raw_rp = np.sum(liks[tree_spec["root_id"]] * pi_cf[None, :], axis=-1)
    if np.any(raw_rp <= 0.0):
        return -float("inf")
    return float(np.sum(np.log(raw_rp) + lscs[tree_spec["root_id"]]))


@torch.no_grad()
def _forward_felsenstein_given_eigen(
    evals: torch.Tensor,
    evecs: torch.Tensor,
    U_T: torch.Tensor,
    pi_t: torch.Tensor,
    sq_t: torch.Tensor,
    isq_t: torch.Tensor,
    leaf_1xNxLxK: torch.Tensor,
    alpha_vec: torch.Tensor,
    c_tree: float,
    tree_spec: dict,
) -> torch.Tensor:
    """Evaluate exact Felsenstein site log-likelihoods from a cached eigensystem.

    Accepts either 1D `alpha_vec` of shape `[L]` (returning `[L]`) or batched 2D `alpha_vec`
    of shape `[B, L]` (returning `[B, L]`) so grid/bracket rate evaluations share one BLAS bmm pass.
    Preserves exact `P(0) = I` semantics and `-inf` conflict detection on zero-length branches.
    """
    dev = leaf_1xNxLxK.device
    dt = leaf_1xNxLxK.dtype
    min_floor = 1e-30 if dt == torch.float32 else 1e-300
    n_leaves = tree_spec["n_leaves"]
    n_nodes = tree_spec["n_nodes"]
    root_id = tree_spec["root_id"]
    L, K = evals.shape

    squeeze_b = alpha_vec.ndim == 1
    alpha_mat = alpha_vec.unsqueeze(0) if squeeze_b else alpha_vec  # [B, L]
    B = alpha_mat.shape[0]

    # evals: [L, K], alpha_mat: [B, L] -> evals_LK1B: [L, K, 1, B]
    evals_lk1b = evals.unsqueeze(2).unsqueeze(3) * alpha_mat.T.view(L, 1, 1, B)

    liks: List[Optional[torch.Tensor]] = [None] * n_nodes
    lscs: List[Optional[torch.Tensor]] = [None] * n_nodes
    for u in range(n_leaves):
        liks[u] = leaf_1xNxLxK[0, u].unsqueeze(0).expand(B, L, K)
        lscs[u] = torch.zeros((B, L), dtype=dt, device=dev)

    sq_v = sq_t.view(1, 1, L, K)
    isq_v = isq_t.view(1, 1, L, K)
    alpha_view = alpha_mat.view(1, B, L, 1)
    for nodes_h, chL, chR, tL_np, tR_np in tree_spec["levels"]:
        M_h = len(nodes_h)
        E_h = 2 * M_h
        EB = E_h * B
        c_all = np.concatenate([chL, chR])
        t_all = torch.tensor(np.concatenate([tL_np, tR_np]) * float(c_tree), dtype=dt, device=dev)
        lik_ch = torch.stack([liks[c] for c in c_all], dim=0)  # [E_h, B, L, K]
        V_mat = (lik_ch * sq_v).permute(2, 3, 0, 1).reshape(L, K, EB)
        Vt = torch.bmm(U_T, V_mat).view(L, K, E_h, B)
        exp_tl = torch.exp(evals_lk1b * t_all.view(1, 1, E_h, 1))
        dec = (Vt * exp_tl).reshape(L, K, EB)
        back = torch.bmm(evecs, dec).view(L, K, E_h, B).permute(2, 3, 0, 1)
        zero_eff = (t_all.view(E_h, 1, 1, 1) <= 0.0) | (alpha_view <= 0.0)
        msg = torch.where(zero_eff, lik_ch, torch.clamp(isq_v * back, min=0.0))
        acc = msg[:M_h] * msg[M_h:]
        raw_mx = acc.max(dim=-1, keepdim=True).values
        mx = torch.clamp(raw_mx, min=min_floor)
        lik_p = torch.where(raw_mx > 0.0, acc / mx, torch.zeros_like(acc))
        step_log = torch.where(
            raw_mx.squeeze(-1) > 0.0,
            torch.log(mx.squeeze(-1)),
            torch.full((M_h, B, L), -float("inf"), dtype=dt, device=dev),
        )
        lsc_p = (
            torch.stack([lscs[c] for c in chL], dim=0)
            + torch.stack([lscs[c] for c in chR], dim=0)
            + step_log
        )
        for idx_m, u in enumerate(nodes_h):
            liks[u] = lik_p[idx_m]
            lscs[u] = lsc_p[idx_m]

    raw_rp = (liks[root_id] * pi_t.unsqueeze(0)).sum(dim=-1)  # [B, L]
    rp = torch.clamp(raw_rp, min=min_floor)
    out = torch.where(
        (raw_rp > 0.0) & torch.isfinite(lscs[root_id]),
        torch.log(rp) + lscs[root_id],
        torch.full_like(raw_rp, -float("inf")),
    )
    return out[0] if squeeze_b else out


@torch.no_grad()
def fit_batched_site_rates(
    Q_syn_np: np.ndarray,
    Q_nsyn_np: np.ndarray,
    pi_cf_np: np.ndarray,
    w_site_np: np.ndarray,
    cod_LxN: np.ndarray,
    c_tree: float,
    tree_spec: dict,
    m_max: float = 15.0,
    deduplicate_zero_w: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decoupled sitewise MLE of (alpha_i, omega_i) across all L sites with float64 LRT verification."""
    _, N = cod_LxN.shape
    if deduplicate_zero_w:
        uniq_cod, inv_idx = np.unique(cod_LxN, axis=0, return_inverse=True)
        cod_use = uniq_cod
        w_use = np.zeros((uniq_cod.shape[0], 20), dtype=np.float64)
    else:
        inv_idx = None
        cod_use = cod_LxN
        w_use = w_site_np

    L = cod_use.shape[0]
    dev = device if device is not None else select_best_device()
    cpu = torch.device("cpu")
    Qs_64 = torch.from_numpy(Q_syn_np.astype(np.float64))
    Qn_64 = torch.from_numpy(Q_nsyn_np.astype(np.float64))
    picf_64 = torch.from_numpy(pi_cf_np.astype(np.float64))
    w_64 = torch.from_numpy(w_use.astype(np.float64))
    c2a_cpu = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)
    ones_64 = torch.ones(L, dtype=torch.float64)

    leaf_dev = build_leaf_liks(torch.from_numpy(cod_use), [np.ones(N, dtype=bool)], torch.float32, dev)
    leaf_cpu64 = build_leaf_liks(torch.from_numpy(cod_use), [np.ones(N, dtype=bool)], torch.float64, cpu)

    # When w_site == 0 (Rung 1 FEL), S depends only on scalar omega (never site index),
    # so we cache 1x61x61 float64 eigensystems per distinct scalar omega across grid + refinement + f64 LRT.
    zero_w_cache64: Dict[float, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    w_zero_1 = torch.zeros((1, 20), dtype=torch.float64)
    one_1 = torch.ones(1, dtype=torch.float64)

    def _get_zero_w_single_eig64(om_scalar: float):
        key = float(om_scalar)
        cached = zero_w_cache64.get(key)
        if cached is not None:
            return cached
        om_1 = torch.tensor([key], dtype=torch.float64)
        _, pi1, sq1, isq1, S1 = build_reversible_codon_q_and_sym_torch(
            Qs_64, Qn_64, picf_64, w_zero_1, one_1, om_1, c2a_cpu, m_max=m_max
        )
        ev1, evec1 = torch.linalg.eigh(S1[0])
        ev1 = torch.clamp(ev1, max=0.0)
        entry = (ev1, evec1, pi1[0], sq1[0], isq1[0])
        zero_w_cache64[key] = entry
        return entry

    def eigh_at_omega(om_vec_64: torch.Tensor, out_dtype: torch.dtype = torch.float32, out_dev: torch.device = dev):
        if deduplicate_zero_w:
            u_oms, inv_om = torch.unique(om_vec_64, return_inverse=True)
            if u_oms.numel() == 1:
                ev1, evec1, pi1, sq1, isq1 = _get_zero_w_single_eig64(float(u_oms[0].item()))
                ev_d = ev1.to(device=out_dev, dtype=out_dtype).unsqueeze(0).expand(L, -1)
                evec_d = evec1.to(device=out_dev, dtype=out_dtype).unsqueeze(0).expand(L, -1, -1)
                ut_d = evec_d.transpose(1, 2).contiguous()
                pi_d = pi1.to(device=out_dev, dtype=out_dtype).unsqueeze(0).expand(L, -1)
                sq_d = sq1.to(device=out_dev, dtype=out_dtype).unsqueeze(0).expand(L, -1)
                isq_d = isq1.to(device=out_dev, dtype=out_dtype).unsqueeze(0).expand(L, -1)
                return ev_d, evec_d, ut_d, pi_d, sq_d, isq_d
            entries = [_get_zero_w_single_eig64(float(v.item())) for v in u_oms]
            ev_u = torch.stack([e[0] for e in entries], dim=0).to(device=out_dev, dtype=out_dtype)
            evec_u = torch.stack([e[1] for e in entries], dim=0).to(device=out_dev, dtype=out_dtype)
            pi1 = entries[0][2].to(device=out_dev, dtype=out_dtype)
            sq1 = entries[0][3].to(device=out_dev, dtype=out_dtype)
            isq1 = entries[0][4].to(device=out_dev, dtype=out_dtype)
            idx_d = inv_om.to(device=out_dev)
            ev_d = ev_u[idx_d]
            evec_d = evec_u[idx_d]
            ut_d = evec_d.transpose(1, 2).contiguous()
            return (
                ev_d,
                evec_d,
                ut_d,
                pi1.unsqueeze(0).expand(L, -1),
                sq1.unsqueeze(0).expand(L, -1),
                isq1.unsqueeze(0).expand(L, -1),
            )

        _, pi_b64, sq64, isq64, S64 = build_reversible_codon_q_and_sym_torch(
            Qs_64, Qn_64, picf_64, w_64, ones_64, om_vec_64, c2a_cpu, m_max=m_max
        )
        ev64, evec64 = torch.linalg.eigh(S64)
        ev64 = torch.clamp(ev64, max=0.0)
        ev_d = ev64.to(device=out_dev, dtype=out_dtype)
        evec_d = evec64.to(device=out_dev, dtype=out_dtype)
        ut_d = evec_d.transpose(1, 2).contiguous()
        return (
            ev_d,
            evec_d,
            ut_d,
            pi_b64.to(device=out_dev, dtype=out_dtype),
            sq64.to(device=out_dev, dtype=out_dtype),
            isq64.to(device=out_dev, dtype=out_dtype),
        )

    alpha_grid = [0.001, 0.005, 0.015, 0.04, 0.10, 0.22, 0.45, 0.75, 1.0, 1.4, 2.0, 3.2, 5.5, 10.0, 22.0]
    omega_grid = [0.001, 0.005, 0.018, 0.05, 0.12, 0.25, 0.50, 0.75, 1.0, 1.4, 2.2, 4.0, 9.0, 20.0]
    alpha_grid_t = torch.tensor(alpha_grid, dtype=torch.float32, device=dev)
    alpha_grid_mat = alpha_grid_t.unsqueeze(1).expand(len(alpha_grid), L)  # [15, L]

    best_ll_null = torch.full((L,), -1e30, dtype=torch.float32, device=dev)
    best_a_null = torch.ones(L, dtype=torch.float32, device=dev)
    best_ll_alt = torch.full((L,), -1e30, dtype=torch.float32, device=dev)
    best_a_alt = torch.ones(L, dtype=torch.float32, device=dev)
    best_om_alt = torch.full((L,), 0.25, dtype=torch.float32, device=dev)

    eig_null = None
    for om_val in omega_grid:
        eig = eigh_at_omega(torch.full((L,), float(om_val), dtype=torch.float64))
        lls_b = _forward_felsenstein_given_eigen(*eig, leaf_dev, alpha_grid_mat, c_tree, tree_spec)  # [15, L]
        lls_mx, idx_mx = lls_b.max(dim=0)
        a_mx = alpha_grid_t[idx_mx]
        imp = lls_mx > best_ll_alt
        best_ll_alt = torch.where(imp, lls_mx, best_ll_alt)
        best_a_alt = torch.where(imp, a_mx, best_a_alt)
        best_om_alt = torch.where(imp, torch.full_like(best_om_alt, float(om_val)), best_om_alt)
        if abs(om_val - 1.0) < 1e-12:
            eig_null = eig
            imp_n = lls_mx > best_ll_null
            best_ll_null = torch.where(imp_n, lls_mx, best_ll_null)
            best_a_null = torch.where(imp_n, a_mx, best_a_null)

    if eig_null is None:
        raise RuntimeError("Null omega=1.0 grid point missing in fit_batched_site_rates.")
    for mult in (1.35, 1.15, 1.05):
        cand_pair = torch.stack(
            [torch.clamp(best_a_null / mult, 3.35e-4, 54.5), torch.clamp(best_a_null * mult, 3.35e-4, 54.5)],
            dim=0,
        )  # [2, L]
        lls_pair = _forward_felsenstein_given_eigen(*eig_null, leaf_dev, cand_pair, c_tree, tree_spec)
        for idx_p in (0, 1):
            imp_n = lls_pair[idx_p] > best_ll_null
            best_ll_null = torch.where(imp_n, lls_pair[idx_p], best_ll_null)
            best_a_null = torch.where(imp_n, cand_pair[idx_p], best_a_null)

    for mult in (1.35, 1.15, 1.06):
        eig_cur = eigh_at_omega(best_om_alt.cpu().double())
        cand_pair = torch.stack(
            [torch.clamp(best_a_alt / mult, 3.35e-4, 54.5), torch.clamp(best_a_alt * mult, 3.35e-4, 54.5)],
            dim=0,
        )
        lls_pair = _forward_felsenstein_given_eigen(*eig_cur, leaf_dev, cand_pair, c_tree, tree_spec)
        for idx_p in (0, 1):
            imp = lls_pair[idx_p] > best_ll_alt
            best_ll_alt = torch.where(imp, lls_pair[idx_p], best_ll_alt)
            best_a_alt = torch.where(imp, cand_pair[idx_p], best_a_alt)
        for fac in (1.0 / mult, mult):
            cand_om = torch.clamp(best_om_alt * fac, 3.35e-4, 54.5)
            eig_c = eigh_at_omega(cand_om.cpu().double())
            lls = _forward_felsenstein_given_eigen(*eig_c, leaf_dev, best_a_alt, c_tree, tree_spec)
            imp = lls > best_ll_alt
            best_ll_alt = torch.where(imp, lls, best_ll_alt)
            best_om_alt = torch.where(imp, cand_om, best_om_alt)

    a_null_64 = best_a_null.cpu().double()
    a_alt_64 = best_a_alt.cpu().double()
    om_alt_64 = best_om_alt.cpu().double()

    eig_n64 = eigh_at_omega(ones_64, out_dtype=torch.float64, out_dev=cpu)
    ll_null_64 = _forward_felsenstein_given_eigen(*eig_n64, leaf_cpu64, a_null_64, float(c_tree), tree_spec)

    eig_a64 = eigh_at_omega(om_alt_64, out_dtype=torch.float64, out_dev=cpu)
    ll_alt_64 = _forward_felsenstein_given_eigen(*eig_a64, leaf_cpu64, a_alt_64, float(c_tree), tree_spec)

    better_alt = ll_alt_64 >= ll_null_64
    final_ll = torch.where(better_alt, ll_alt_64, ll_null_64).numpy()
    final_a = torch.where(better_alt, a_alt_64, a_null_64).numpy()
    final_om = torch.where(better_alt, om_alt_64, ones_64).numpy()
    lrt = np.maximum(0.0, 2.0 * (final_ll - ll_null_64.numpy()))
    pvals = chi2.sf(lrt, df=1)

    if inv_idx is not None:
        return final_a[inv_idx], final_om[inv_idx], final_ll[inv_idx], pvals[inv_idx]
    return final_a, final_om, final_ll, pvals


_LGAMMA_385 = np.array([math.lgamma(k + 1) for k in range(385)], dtype=np.float64)
_STEPS_385 = np.arange(385, dtype=np.float64)


def _log_phi_cap_scalar(d: float, m_max: float = 15.0) -> float:
    """Fast scalar float64 log(phi_cap(d)) avoiding 0-D ndarray allocations inside jump loops."""
    u = 0.5 * abs(d)
    if u < 1e-4:
        u2 = u * u
        a_val = math.exp(-u) * (1.0 + u2 / 6.0 + (u2 * u2) / 120.0)
    else:
        a_val = -math.expm1(-2.0 * u) / (2.0 * u)
    em1_u = -math.expm1(-u)
    b_val = (em1_u * em1_u) / m_max
    return (d if d < 0.0 else 0.0) - 0.5 * math.log(a_val * a_val + b_val * b_val)


def _hobolth_stone_site_cache(Q0: np.ndarray, p_ab: float, T: float, cx: int, cy: int) -> dict:
    diag = -np.diag(Q0)
    mu = max(float(np.max(diag)) * 1.05, 1e-6)
    R = np.maximum(np.eye(61, dtype=np.float64) + Q0 / mu, 0.0)
    R /= R.sum(axis=1, keepdims=True)
    muT = mu * float(T)
    uncapped_steps = max(16, int(math.ceil(muT + 12.0 * math.sqrt(muT + 1.0))) + 8)
    n_steps = min(384, uncapped_steps)

    lmuT = math.log(max(muT, 1e-300))
    log_pois_all = -muT + _STEPS_385[:n_steps] * lmuT - _LGAMMA_385[:n_steps]
    log_pois_all[0] = -muT
    retained_pois_mass = float(np.sum(np.exp(np.minimum(log_pois_all, 0.0))))
    omitted_pois_mass = max(0.0, 1.0 - retained_pois_mass)

    u_vecs = np.empty((n_steps, 61), dtype=np.float64)
    u = np.zeros(61, dtype=np.float64)
    u[cy] = 1.0
    u_vecs[0] = u
    for n in range(1, n_steps):
        u = R @ u
        u_vecs[n] = u

    ua = u_vecs[:, cx]
    nz = np.nonzero(ua > 1e-300)[0]
    if nz.size == 0:
        nz = np.array([0], dtype=np.int64)
        pn = np.array([1.0], dtype=np.float64)
    else:
        lts = log_pois_all[nz] + np.log(ua[nz])
        lts -= scipy_logsumexp(lts)
        pn = np.exp(lts)
        pn /= pn.sum()
    cdf_pn = np.cumsum(pn)
    cdf_pn[-1] = 1.0
    return {
        "T": float(T),
        "cx": int(cx),
        "cy": int(cy),
        "log_p_ab": math.log(max(p_ab, 1e-300)),
        "ns": nz,
        "pn": pn,
        "cdf_pn": cdf_pn,
        "R": R,
        "u_vecs": u_vecs[: int(nz[-1]) + 1],
        "n_steps_cap": int(n_steps),
        "was_cap_hit": bool(uncapped_steps > 384),
        "omitted_poisson_mass": float(omitted_pois_mass),
    }


def _hobolth_stone_pair_caches_batch(
    Q0_v: np.ndarray,
    p_ab_vec: np.ndarray,
    T: float,
    cx_v: np.ndarray,
    cy_v: np.ndarray,
) -> Tuple[List[Tuple[int, int, np.ndarray, np.ndarray, float, int, np.ndarray, np.ndarray]], float, int, float]:
    """Vectorized [Lv, 61, 61] uniformization cache builder across all non-gapped sites of a tip pair."""
    Lv = Q0_v.shape[0]
    lv_ar = np.arange(Lv)
    diag = -np.diagonal(Q0_v, axis1=1, axis2=2)  # [Lv, 61]
    mu = np.maximum(np.max(diag, axis=1) * 1.05, 1e-6)  # [Lv]
    R_v = np.maximum(np.eye(61, dtype=np.float64)[None, :, :] + Q0_v / mu[:, None, None], 0.0)
    R_v /= R_v.sum(axis=-1, keepdims=True)

    muT = mu * float(T)
    uncapped_steps = np.maximum(16, np.ceil(muT + 12.0 * np.sqrt(muT + 1.0)).astype(np.int64) + 8)
    n_steps_v = np.minimum(384, uncapped_steps)
    max_steps = int(np.max(n_steps_v))

    lmuT = np.log(np.maximum(muT, 1e-300))  # [Lv]
    k_vec = _STEPS_385[:max_steps][None, :]  # [1, max_steps]
    log_pois_mat = -muT[:, None] + k_vec * lmuT[:, None] - _LGAMMA_385[:max_steps][None, :]  # [Lv, max_steps]
    log_pois_mat[:, 0] = -muT

    u_all = np.empty((max_steps, Lv, 61), dtype=np.float64)
    u_cur = np.zeros((Lv, 61), dtype=np.float64)
    u_cur[lv_ar, cy_v] = 1.0
    u_all[0] = u_cur
    for step_n in range(1, max_steps):
        u_cur = (R_v @ u_cur[:, :, None])[..., 0]
        u_all[step_n] = u_cur

    ua_mat = u_all[:, lv_ar, cx_v].T  # [Lv, max_steps]
    ll_cond_pair = float(np.sum(np.log(np.maximum(p_ab_vec, 1e-300))))
    n_trunc = int(np.sum(uncapped_steps > 384))
    max_omit = 0.0

    fast_caches: List[Tuple[int, int, np.ndarray, np.ndarray, float, int, np.ndarray, np.ndarray]] = []
    for vi in range(Lv):
        nst = int(n_steps_v[vi])
        lp = log_pois_mat[vi, :nst]
        ret_mass = float(np.sum(np.exp(np.minimum(lp, 0.0))))
        omit = max(0.0, 1.0 - ret_mass)
        if omit > max_omit:
            max_omit = omit

        ua = ua_mat[vi, :nst]
        nz = np.nonzero(ua > 1e-300)[0]
        if nz.size == 0:
            nz = np.array([0], dtype=np.int64)
            cdf = np.array([1.0], dtype=np.float64)
        else:
            lts = lp[nz] + np.log(ua[nz])
            lts -= float(np.max(lts))
            pn = np.exp(lts)
            pn /= pn.sum()
            cdf = np.cumsum(pn)
            cdf[-1] = 1.0
        max_nz = int(nz[-1])
        fast_caches.append(
            (
                int(cx_v[vi]),
                int(cy_v[vi]),
                nz,
                cdf,
                float(cdf[0]),
                int(nz[0]),
                R_v[vi],
                u_all[: max_nz + 1, vi, :],
            )
        )
    return fast_caches, ll_cond_pair, n_trunc, max_omit


def _count_true_sister_pairs(
    root: Optional[TreeNode], taxa: Optional[List[str]], pairs: List[Tuple[float, int, int]]
) -> Optional[int]:
    if root is None or taxa is None:
        return None
    leaf_parent: Dict[str, int] = {}
    stack = [root]
    while stack:
        u = stack.pop()
        if not u.children:
            leaf_parent[u.name] = id(u.parent) if u.parent is not None else -1
        for c in u.children:
            c.parent = u
            stack.append(c)
    cnt = 0
    for _, ti, tj in pairs:
        pi = leaf_parent.get(taxa[ti], -2)
        pj = leaf_parent.get(taxa[tj], -3)
        if pi >= 0 and pi == pj:
            cnt += 1
    return cnt


def eval_hobolth_stone_sparsej(
    land: dict,
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    c_tree: float,
    m_max: float = 15.0,
    n_bridges: int = 64,
    *,
    tree_root: Optional[TreeNode] = None,
    taxa: Optional[List[str]] = None,
) -> dict:
    """Evaluate 61-state MultiHit Hobolth-Stone bridge path-integral diagnostic across distance-stratified tip pairs."""
    if int(n_bridges) < 0:
        raise ValueError(f"n_bridges must be >= 0 (use 0 to skip bridge evaluation), got {n_bridges}.")
    n_bridges = int(n_bridges)
    if n_bridges == 0:
        return {
            "status": "not_requested",
            "sampling_protocol": "distance_stratified_upper_triangle_tip_pairs",
            "order_dependent_selection": True,
            "conditioning_direction": "ti_to_tj_unidirectional",
            "missing_data_handling": "pairwise_site_deletion_induced_subgraph",
            "n_cherries": 0,
            "n_pairs_selected": 0,
            "n_pairs_contributing": 0,
            "n_unique_tips": 0,
            "n_true_sister_pairs": 0,
            "n_bridges": 0,
            "n_cherry_codon_obs": 0,
            "n_sites_deleted_missing": 0,
            "r3_cherry_cond_ll_per_codon": None,
            "r4_hobolth_stone_delta_total_nats": None,
            "r4_hobolth_stone_delta_se_nats": None,
            "r4_hobolth_stone_delta_per_codon": None,
            "r4_cherry_cond_ll_per_codon": None,
            "mean_ESS": None,
            "min_ESS": None,
            "median_ESS": None,
            "n_truncated_site_caches": 0,
            "max_omitted_poisson_mass": 0.0,
        }

    L, N = enc_codons.shape
    iu, ju = np.triu_indices(N, k=1)
    dists = dist_mat[iu, ju]
    rng_p = np.random.default_rng(42)
    cherries: List[Tuple[float, int, int]] = []
    for pool, need in (
        (np.nonzero((dists > 1e-6) & (dists <= 0.15))[0], 5),
        (np.nonzero((dists > 0.15) & (dists <= 0.35))[0], 6),
        (np.nonzero(dists > 0.35)[0], 5),
    ):
        if pool.size > 0:
            for p in rng_p.choice(pool, size=min(need, pool.size), replace=False).tolist():
                cherries.append((float(c_tree * max(dists[p], 1e-5)), int(iu[p]), int(ju[p])))

    if not cherries:
        pos_pool = np.nonzero(dists > 1e-6)[0]
        if pos_pool.size > 0:
            for p in rng_p.choice(pos_pool, size=min(16, pos_pool.size), replace=False).tolist():
                cherries.append((float(c_tree * max(dists[p], 1e-5)), int(iu[p]), int(ju[p])))

    n_sister = _count_true_sister_pairs(tree_root, taxa, cherries)
    uniq_tips = len({idx for _, ti, tj in cherries for idx in (ti, tj)})

    w0 = land["w_r3"]
    w_att = land["w_r4_unary"]
    a0 = land["alpha_r3"]
    o0 = land["omega_r3"]
    Q_syn = land["Q_syn"]
    Q_nsyn = land["Q_nsyn"]
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT
    nbrs = land["nbrs"]

    w_c_raw = w0[:, CODON_TO_AA_NP]
    w_c = np.maximum(w_c_raw - np.max(w_c_raw, axis=-1, keepdims=True), MIN_REL_LOG_FITNESS)
    pi_b = land["pi_cf"][None, :] * np.exp(w_c)
    pi_b /= pi_b.sum(axis=-1, keepdims=True)
    delta_c = w_c[:, None, :] - w_c[:, :, None]
    Q0_b = a0[:, None, None] * (
        Q_syn[None, :, :] + o0[:, None, None] * Q_nsyn[None, :, :] * phi_cap_np(delta_c, m_max=m_max)
    )
    idx61 = np.arange(61)
    Q0_b[:, idx61, idx61] = 0.0
    Q0_b[:, idx61, idx61] = -Q0_b.sum(axis=-1)
    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S0_b = 0.5 * (
        (sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :])
        + (sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :]).transpose(0, 2, 1)
    )
    evals0_b, evecs0_b = _safe_eigh_np_f64(S0_b)
    evals0_b = np.minimum(evals0_b, 0.0)

    rng_hs = np.random.default_rng(2027)
    ll_r3_cond = 0.0
    ll_r3_stat = 0.0
    delta_pi_tot = 0.0
    var_delta_tot = 0.0
    n_pairs_obs = 0
    n_sites_deleted = 0
    n_contributing = 0
    n_trunc_caches = 0
    max_omitted_mass = 0.0
    ess_list: List[float] = []

    w0_shifted_aa = np.maximum(w0 - np.max(w0, axis=-1, keepdims=True), MIN_REL_LOG_FITNESS)

    for T, ti, tj in cherries:
        cx_all = enc_codons[:, ti]
        cy_all = enc_codons[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = len(valid)
        n_sites_deleted += int(L - Lv)
        if Lv == 0:
            continue
        n_contributing += 1
        n_pairs_obs += Lv
        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v, watt_v, a_v, o_v = w0_shifted_aa[valid], w_att[valid], a0[valid], o0[valid]
        ao_v = a_v * o_v
        lv_ar = np.arange(Lv)
        cx_v, cy_v = cx_all[valid].astype(np.int64), cy_all[valid].astype(np.int64)
        ll_r3_stat += float(np.sum(np.log(np.maximum(pi_b[valid, cx_v], 1e-300))))

        exp_tlam = np.exp(T * evals0_b[valid])
        u_cx = evecs0_b[valid, cx_v, :]
        u_cy = evecs0_b[valid, cy_v, :]
        p_ab_vec = isq_pi[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy_v]
        fast_caches, ll_pair_c, n_tr_pair, omit_pair = _hobolth_stone_pair_caches_batch(
            Q0_b[valid], p_ab_vec, T, cx_v, cy_v
        )
        ll_r3_cond += ll_pair_c
        n_trunc_caches += n_tr_pair
        if omit_pair > max_omitted_mass:
            max_omitted_mass = omit_pair

        phi_dw0_all = phi_cap_np(w0_v[:, None, :] - w0_v[:, :, None], m_max=m_max)
        aa_init = CODON_TO_AA_NP[cx_v]
        w_loc_init = watt_v.copy()
        for ii in range(Lv):
            for jj, Jm in nbr_v[ii]:
                w_loc_init[ii] += Jm[:, int(aa_init[jj])]
        de_init = w_loc_init - w_loc_init[lv_ar, aa_init][:, None]
        site_dlam_init = ao_v * np.sum(
            q_nsyn_aa[cx_v] * (phi_cap_np(de_init, m_max=m_max) - phi_dw0_all[lv_ar, aa_init]),
            axis=-1,
        )
        dlam_init = float(np.sum(site_dlam_init))
        touched_lists = [[vi] + [jj for jj, _ in nbr_v[vi]] for vi in range(Lv)]
        touched_arrs = [np.asarray(tl, dtype=np.int64) for tl in touched_lists]

        is_uncoupled = np.array([len(nbr_v[vi]) == 0 for vi in range(Lv)], dtype=bool)
        static_dlam_uncoupled = np.zeros((Lv, 61), dtype=np.float64)
        unc_idx = np.nonzero(is_uncoupled)[0]
        if unc_idx.size > 0:
            # At uncoupled sites (deg == 0), w_loc[vi] == watt_v[vi] is invariant across the entire path
            de_unc = watt_v[unc_idx, None, :] - watt_v[unc_idx, :, None]  # [Lu, 20_cur, 20_to]
            dphi_unc = phi_cap_np(de_unc, m_max=m_max) - phi_dw0_all[unc_idx]  # [Lu, 20_cur, 20_to]
            dphi_cod = dphi_unc[:, CODON_TO_AA_NP, :]  # [Lu, 61_cur, 20_to]
            static_dlam_uncoupled[unc_idx] = ao_v[unc_idx, None] * np.sum(
                q_nsyn_aa[None, :, :] * dphi_cod, axis=-1
            )

        lws = np.zeros(n_bridges, dtype=np.float64)
        rand_scalar = rng_hs.random
        rand_unif = rng_hs.uniform
        for m in range(n_bridges):
            jmps = []
            for vi, (cx_i, cy_i, ns_i, cdf_i, cdf0_i, ns0_i, R_i, uvecs_i) in enumerate(fast_caches):
                u_draw = rand_scalar()
                if u_draw < cdf0_i:
                    n = ns0_i
                else:
                    n = int(ns_i[int(np.searchsorted(cdf_i, u_draw, side="right"))])
                if n == 0:
                    continue
                ts = np.sort(rand_unif(0.0, T, size=n))
                c_prev = cx_i
                for sm in range(1, n):
                    wv = R_i[c_prev] * uvecs_i[n - sm]
                    ws = float(wv.sum())
                    if ws <= 0.0:
                        wv = R_i[c_prev]
                        ws = float(wv.sum())
                    cw = np.cumsum(wv)
                    c_nxt = min(60, int(np.searchsorted(cw, rand_scalar() * float(cw[-1]), side="right")))
                    if c_nxt != c_prev:
                        jmps.append((float(ts[sm - 1]), vi, c_prev, c_nxt))
                    c_prev = c_nxt
                if cy_i != c_prev:
                    jmps.append((float(ts[n - 1]), vi, c_prev, cy_i))
            jmps.sort(key=lambda z: z[0])

            c_cur = cx_v.copy()
            aa_cur = aa_init.copy()
            w_loc = w_loc_init.copy()
            site_dlam = site_dlam_init.copy()
            dlam = dlam_init
            lw, t_prev = 0.0, 0.0
            for tc, si, co, cn in jmps:
                if tc > t_prev:
                    lw -= (tc - t_prev) * dlam
                t_prev = tc
                ao, an = int(CODON_TO_AA_NP[co]), int(CODON_TO_AA_NP[cn])
                c_cur[si] = cn
                if ao == an:
                    if is_uncoupled[si]:
                        new_sd = float(static_dlam_uncoupled[si, cn])
                    else:
                        de_si = w_loc[si] - w_loc[si, ao]
                        new_sd = float(
                            ao_v[si] * np.sum(q_nsyn_aa[cn] * (phi_cap_np(de_si, m_max=m_max) - phi_dw0_all[si, ao]))
                        )
                    dlam += new_sd - float(site_dlam[si])
                    site_dlam[si] = new_sd
                else:
                    de_j = float(w_loc[si, an] - w_loc[si, ao])
                    dw0_j = float(w0_v[si, an] - w0_v[si, ao])
                    lw += _log_phi_cap_scalar(de_j, m_max) - _log_phi_cap_scalar(dw0_j, m_max)
                    aa_cur[si] = an
                    if is_uncoupled[si]:
                        new_sd = float(static_dlam_uncoupled[si, cn])
                        dlam += new_sd - float(site_dlam[si])
                        site_dlam[si] = new_sd
                    else:
                        for jj, Jm in nbr_v[si]:
                            w_loc[jj] += Jm[an, :] - Jm[ao, :]
                        t_arr = touched_arrs[si]
                        aa_t = aa_cur[t_arr]
                        du_t = w_loc[t_arr] - w_loc[t_arr, aa_t][:, None]
                        new_sds = ao_v[t_arr] * np.sum(
                            q_nsyn_aa[c_cur[t_arr]] * (phi_cap_np(du_t, m_max=m_max) - phi_dw0_all[t_arr, aa_t]),
                            axis=-1,
                        )
                        dlam += float(np.sum(new_sds - site_dlam[t_arr]))
                        site_dlam[t_arr] = new_sds

            if T > t_prev:
                lw -= (T - t_prev) * dlam
            lws[m] = lw

        lse = float(scipy_logsumexp(lws))
        d_est = float(lse - math.log(n_bridges))
        delta_pi_tot += d_est
        wn = np.exp(lws - lse)
        ess_pair = float(1.0 / np.sum(wn * wn))
        ess_list.append(ess_pair)
        # Delta-method Monte Carlo variance of log(mean(W)): sum((w_m - 1/M)^2)
        var_delta_tot += float(np.sum((wn - (1.0 / n_bridges)) ** 2))

    if n_pairs_obs == 0 or not ess_list:
        return {
            "status": "no_observations",
            "sampling_protocol": "distance_stratified_upper_triangle_tip_pairs",
            "order_dependent_selection": True,
            "conditioning_direction": "ti_to_tj_unidirectional",
            "missing_data_handling": "pairwise_site_deletion_induced_subgraph",
            "n_cherries": len(cherries),
            "n_pairs_selected": len(cherries),
            "n_pairs_contributing": 0,
            "n_unique_tips": uniq_tips,
            "n_true_sister_pairs": n_sister,
            "n_bridges": n_bridges,
            "n_cherry_codon_obs": 0,
            "n_sites_deleted_missing": n_sites_deleted,
            "r3_cherry_cond_ll_per_codon": None,
            "r4_hobolth_stone_delta_total_nats": None,
            "r4_hobolth_stone_delta_se_nats": None,
            "r4_hobolth_stone_delta_per_codon": None,
            "r4_cherry_cond_ll_per_codon": None,
            "mean_ESS": None,
            "min_ESS": None,
            "median_ESS": None,
            "n_truncated_site_caches": n_trunc_caches,
            "max_omitted_poisson_mass": max_omitted_mass,
        }

    return {
        "status": "ok",
        "sampling_protocol": "distance_stratified_upper_triangle_tip_pairs",
        "order_dependent_selection": True,
        "conditioning_direction": "ti_to_tj_unidirectional",
        "missing_data_handling": "pairwise_site_deletion_induced_subgraph",
        "n_cherries": len(cherries),
        "n_pairs_selected": len(cherries),
        "n_pairs_contributing": n_contributing,
        "n_unique_tips": uniq_tips,
        "n_true_sister_pairs": n_sister,
        "n_bridges": n_bridges,
        "n_cherry_codon_obs": n_pairs_obs,
        "n_sites_deleted_missing": n_sites_deleted,
        "r3_cherry_cond_ll_per_codon": ll_r3_cond / n_pairs_obs,
        "r4_hobolth_stone_delta_total_nats": delta_pi_tot,
        "r4_hobolth_stone_delta_se_nats": math.sqrt(max(var_delta_tot, 0.0)),
        "r4_hobolth_stone_delta_per_codon": delta_pi_tot / n_pairs_obs,
        "r4_cherry_cond_ll_per_codon": (ll_r3_cond + delta_pi_tot) / n_pairs_obs,
        "mean_ESS": float(np.mean(ess_list)),
        "min_ESS": float(np.min(ess_list)),
        "median_ESS": float(np.median(ess_list)),
        "n_truncated_site_caches": n_trunc_caches,
        "max_omitted_poisson_mass": max_omitted_mass,
    }


def evaluate_alignment_ladder(
    bundle: dict,
    land: dict,
    models: dict,
    run_fel: bool = True,
    n_bridges: int = 64,
    *,
    strict_convergence: bool = True,
) -> dict:
    """Evaluate evolutionary ladder Rung 0 -> Rung 4 Sparse-J under Report v2 diagnostic contracts."""
    if int(n_bridges) < 0:
        raise ValueError(f"n_bridges must be >= 0 (use 0 to skip bridge evaluation), got {n_bridges}.")
    n_bridges = int(n_bridges)
    t0 = time.time()
    cod = bundle["enc_codons"].astype(np.int64)
    dmat = bundle["dist_mat"].astype(np.float64)
    tspec = bundle["tree_spec"]
    L, N = cod.shape
    n_obs = int(np.sum(cod < 61))
    if n_obs < 1:
        raise ValueError("Alignment has zero observed sense codons.")
    m_max = float(models["m_max"])
    cal = models["calib"]
    dev = models["device"]

    cpu = torch.device("cpu")
    leaf_cpu64_t = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float64, cpu)
    leaf_f64_np = leaf_cpu64_t[0].numpy()

    # Preflight zero-length branch conflict check
    ll_init_chk = eval_single_q_felsenstein_f64(
        land["Q_syn"],
        land["Q_nsyn"],
        land["pi_cf"],
        max(float(cal["omega_0"]), 0.05),
        max(float(cal["c_0"]), 0.05),
        leaf_f64_np,
        tspec,
    )
    if not math.isfinite(ll_init_chk):
        raise ValueError(
            "Alignment has zero likelihood (-inf logL), indicating incompatible codon states across zero-length tree branches."
        )

    def _check_opt(res, rname: str, bounds_log: Optional[Tuple[float, float]] = None) -> Tuple[str, bool]:
        val = float(res.fun)
        if not math.isfinite(val):
            raise RuntimeError(f"{rname} optimization produced non-finite objective ({val}).")
        conv = bool(getattr(res, "success", True))
        if not conv and strict_convergence:
            msg = getattr(res, "message", "optimizer did not converge")
            raise RuntimeError(
                f"{rname} optimizer failed to converge ({msg}). Pass --allow-unconverged to record approximate output."
            )
        at_bounds = False
        if bounds_log is not None:
            xv = float(res.x)
            at_bounds = (abs(xv - bounds_log[0]) < 2e-3) or (abs(xv - bounds_log[1]) < 2e-3)
        status = "converged" if conv else "unconverged_warning"
        return status, at_bounds

    # 1. Rung 0: MG94 + Empirical F3x4-style + MultiHit (2 free tree/rate params: c_0, omega_0)
    x0_r0 = np.array([math.log(max(cal["c_0"], 0.05)), math.log(max(cal["omega_0"], 0.05))], dtype=np.float64)
    simp_r0 = np.vstack([x0_r0, x0_r0 + [0.25, 0.0], x0_r0 + [0.0, 0.25]])
    res_r0 = minimize(
        lambda th: -eval_single_q_felsenstein_f64(
            land["Q_syn"], land["Q_nsyn"], land["pi_cf"], math.exp(th[1]), math.exp(th[0]), leaf_f64_np, tspec
        ),
        x0=x0_r0,
        method="Nelder-Mead",
        options={"initial_simplex": simp_r0, "xatol": 1e-3, "fatol": 1e-2, "maxiter": 400},
    )
    r0_status, _ = _check_opt(res_r0, "Rung0_MG94_CF3x4_MultiHit")
    c_r0 = math.exp(float(res_r0.x[0]))
    om_r0 = math.exp(float(res_r0.x[1]))
    ll_r0 = -float(res_r0.fun)

    Qs_64 = torch.from_numpy(land["Q_syn"].astype(np.float64))
    Qn_64 = torch.from_numpy(land["Q_nsyn"].astype(np.float64))
    picf_64 = torch.from_numpy(land["pi_cf"].astype(np.float64))
    c2a_cpu = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)
    ones_64_t = torch.ones(L, dtype=torch.float64)

    def _precompute_eigh_f64(w_np: np.ndarray, a_np: np.ndarray, o_np: np.ndarray):
        from .primitives import _safe_eigh_cpu_f64

        with torch.no_grad():
            _, pi_b64, sq64, isq64, S64 = build_reversible_codon_q_and_sym_torch(
                Qs_64,
                Qn_64,
                picf_64,
                torch.from_numpy(w_np.astype(np.float64)),
                torch.from_numpy(a_np.astype(np.float64)),
                torch.from_numpy(o_np.astype(np.float64)),
                c2a_cpu,
                m_max=m_max,
            )
            ev64, evec64 = _safe_eigh_cpu_f64(S64)
            ev64 = torch.clamp(ev64, max=0.0)
            ut64 = evec64.transpose(1, 2).contiguous()
        return ev64, evec64, ut64, pi_b64, sq64, isq64

    def _f64_site_lls(w_np: np.ndarray, a_np: np.ndarray, o_np: np.ndarray, c_val: float) -> np.ndarray:
        eig64 = _precompute_eigh_f64(w_np, a_np, o_np)
        return _forward_felsenstein_given_eigen(*eig64, leaf_cpu64_t, ones_64_t, float(c_val), tspec).numpy()

    def _fit_c_tree_cached_eigh(w_np: np.ndarray, a_np: np.ndarray, o_np: np.ndarray, bnds: Tuple[float, float]):
        eig64 = _precompute_eigh_f64(w_np, a_np, o_np)
        res_c = minimize_scalar(
            lambda lc: -float(
                _forward_felsenstein_given_eigen(*eig64, leaf_cpu64_t, ones_64_t, math.exp(lc), tspec).sum().item()
            ),
            bounds=bnds,
            method="bounded",
            options={"xatol": 1e-3},
        )
        c_hat = math.exp(float(res_c.x))
        lls_hat = _forward_felsenstein_given_eigen(*eig64, leaf_cpu64_t, ones_64_t, c_hat, tspec).numpy()
        return res_c, c_hat, lls_hat

    # 2. Rung 2a: + K=4 Dispersed ESM-2 Prior
    # Fast forward-only float64 L-BFGS-B over (log c_tree, log beta_0, log omega_2a):
    # avoids 904,203-element Loewner dS backward tensors when fitting 3 scalars and evaluates
    # d/d(log c_tree) in one batched [B=3, L] pass from the already-cached eigensystem.
    ones_L = np.ones(L, dtype=np.float64)
    bnds_c = (math.log(0.05), math.log(20.0))
    x0_r2a = np.array(
        [math.log(max(c_r0, 0.05)), math.log(max(cal["beta_0"], 0.05)), math.log(max(om_r0, 0.05))],
        dtype=np.float64,
    )
    eps_fd = 1e-6
    exp_p = math.exp(eps_fd)
    exp_m = math.exp(-eps_fd)

    def _r2a_3d_obj_and_grad(th3_np: np.ndarray) -> Tuple[float, np.ndarray]:
        c_v = math.exp(float(th3_np[0]))
        b_v = math.exp(float(th3_np[1]))
        o_v = math.exp(float(th3_np[2]))
        eig0 = _precompute_eigh_f64(b_v * land["w_esm"], ones_L, ones_L * o_v)
        c_batch = torch.stack([ones_64_t, ones_64_t * exp_m, ones_64_t * exp_p], dim=0)  # [3, L]
        lls_c = _forward_felsenstein_given_eigen(*eig0, leaf_cpu64_t, c_batch, c_v, tspec)
        f0 = -float(lls_c[0].sum().item())
        if not math.isfinite(f0):
            return 1e30, np.zeros(3, dtype=np.float64)
        fm_c = -float(lls_c[1].sum().item())
        fp_c = -float(lls_c[2].sum().item())
        g_c = (fp_c - fm_c) / (2.0 * eps_fd)

        eig_b = _precompute_eigh_f64((b_v * exp_p) * land["w_esm"], ones_L, ones_L * o_v)
        fp_b = -float(_forward_felsenstein_given_eigen(*eig_b, leaf_cpu64_t, ones_64_t, c_v, tspec).sum().item())
        g_b = (fp_b - f0) / eps_fd

        eig_o = _precompute_eigh_f64(b_v * land["w_esm"], ones_L, ones_L * (o_v * exp_p))
        fp_o = -float(_forward_felsenstein_given_eigen(*eig_o, leaf_cpu64_t, ones_64_t, c_v, tspec).sum().item())
        g_o = (fp_o - f0) / eps_fd
        return f0, np.array([g_c, g_b, g_o], dtype=np.float64)

    res_r2a_lbfgs = minimize(
        _r2a_3d_obj_and_grad,
        x0=x0_r2a,
        jac=True,
        method="L-BFGS-B",
        bounds=[(math.log(1e-3), math.log(100.0)), (math.log(1e-4), math.log(20.0)), (math.log(1e-4), math.log(50.0))],
        options={"ftol": 1e-9, "gtol": 1e-3, "maxiter": 60},
    )

    if bool(getattr(res_r2a_lbfgs, "success", False)) and math.isfinite(float(res_r2a_lbfgs.fun)):
        c_r2a = math.exp(float(res_r2a_lbfgs.x[0]))
        beta_r2a = math.exp(float(res_r2a_lbfgs.x[1]))
        om_r2a = math.exp(float(res_r2a_lbfgs.x[2]))
        lls_r2a = _f64_site_lls(beta_r2a * land["w_esm"], ones_L, ones_L * om_r2a, c_r2a)
        ll_r2a = float(lls_r2a.sum())
        r2a_status = "converged"
        r2a_nit = int(res_r2a_lbfgs.nit)
    else:
        simp_r2a = np.vstack(
            [
                x0_r2a,
                x0_r2a + [0.25, 0.0, 0.0],
                x0_r2a + [0.0, 0.25, 0.0],
                x0_r2a + [0.0, 0.0, 0.25],
            ]
        )
        res_r2a = minimize(
            lambda th: -float(
                _f64_site_lls(math.exp(th[1]) * land["w_esm"], ones_L, ones_L * math.exp(th[2]), math.exp(th[0])).sum()
            ),
            x0=x0_r2a,
            method="Nelder-Mead",
            options={"initial_simplex": simp_r2a, "xatol": 1e-3, "fatol": 1e-2, "maxiter": 400},
        )
        r2a_status, _ = _check_opt(res_r2a, "Rung2a_Dispersed_K4_ESM2")
        c_r2a = math.exp(float(res_r2a.x[0]))
        beta_r2a = math.exp(float(res_r2a.x[1]))
        om_r2a = math.exp(float(res_r2a.x[2]))
        lls_r2a = _f64_site_lls(beta_r2a * land["w_esm"], ones_L, ones_L * om_r2a, c_r2a)
        ll_r2a = float(lls_r2a.sum())
        r2a_nit = int(res_r2a.nit)

    # 3. Rung 3: HyphAeon-Gen Site (1 scalar tree scale c_r3 from cached eigensystem)
    res_r3, c_r3, lls_r3 = _fit_c_tree_cached_eigh(land["w_r3"], land["alpha_r3"], land["omega_r3"], bnds_c)
    r3_status, r3_at_bounds = _check_opt(res_r3, "Rung3_HyphAeon_Site", bounds_log=bnds_c)
    ll_r3 = float(lls_r3.sum())

    # 4. Rung 4: Medoid-context site-independent proxy scale c_r4 (cached eigensystem) + Hobolth-Stone pair diagnostic at c_r3
    res_r4_c, c_r4, _ = _fit_c_tree_cached_eigh(land["w_eff_medoid"], land["alpha_r3"], land["omega_r3"], bnds_c)
    r4_proxy_status, r4_at_bounds = _check_opt(res_r4_c, "Rung4_MedoidProxy_c_tree", bounds_log=bnds_c)
    hs_r4 = eval_hobolth_stone_sparsej(
        land,
        cod,
        dmat,
        c_tree=c_r3,
        m_max=m_max,
        n_bridges=n_bridges,
        tree_root=bundle.get("tree_root"),
        taxa=bundle.get("taxa"),
    )

    def _pack_site_rung(
        ll_tot: float,
        k_params: int,
        fit_status: str,
        uses_amortized_fields: bool,
        extra: Optional[dict] = None,
    ) -> dict:
        valid_mle = fit_status in ("converged", "approximate_grid") and math.isfinite(ll_tot)
        d = {
            "fit_status": fit_status,
            "n_params": int(k_params),
            "uses_alignment_conditioned_neural_fields": bool(uses_amortized_fields),
            "bic_n_obs_basis": "non_gap_sense_codons",
            "bic_n_obs": int(n_obs),
            "tree_total_ll": round(float(ll_tot), 4) if math.isfinite(ll_tot) else None,
            "tree_ll_per_codon": round(float(ll_tot) / float(max(L, 1)), 5) if math.isfinite(ll_tot) else None,
            "aic": round(2.0 * k_params - 2.0 * float(ll_tot), 3) if valid_mle else None,
            "bic": round(float(k_params) * math.log(n_obs) - 2.0 * float(ll_tot), 3) if valid_mle else None,
        }
        if extra:
            d.update(extra)
        return d

    rungs_out = {
        "Rung0_MG94_CF3x4_MultiHit": _pack_site_rung(
            ll_r0,
            2,
            r0_status,
            False,
            {"c_tree": round(c_r0, 5), "omega_0": round(om_r0, 5), "optimizer_nit": int(res_r0.nit)},
        ),
    }

    fel_info = None
    efel_info = None
    if run_fel:
        a_fel, om_fel, lls_fel, p_fel = fit_batched_site_rates(
            land["Q_syn"],
            land["Q_nsyn"],
            land["pi_cf"],
            np.zeros((L, 20), dtype=np.float64),
            cod,
            c_r0,
            tspec,
            m_max=m_max,
            deduplicate_zero_w=True,
            device=dev,
        )
        ll_fel = float(lls_fel.sum())
        n_pos_fel = int(np.sum((om_fel > 1.0) & (p_fel <= 0.10)))
        n_neg_fel = int(np.sum((om_fel < 1.0) & (p_fel <= 0.10)))
        n_bound_fel = int(np.sum((a_fel <= 3.4e-4) | (a_fel >= 54.4) | (om_fel <= 3.4e-4) | (om_fel >= 54.4)))
        rungs_out["Rung1_Sitewise_FEL"] = _pack_site_rung(
            ll_fel,
            2 * L + 1,
            "approximate_grid",
            False,
            {
                "estimation_method": "coarse_f32_grid_plus_3step_refinement_f64_eval",
                "p_value_adjustment": "nominal_unadjusted_chi2_df1",
                "n_sites_at_rate_bounds": n_bound_fel,
                "n_diversifying_p010": n_pos_fel,
                "n_purifying_p010": n_neg_fel,
            },
        )
        fel_info = {"alpha": a_fel, "omega": om_fel, "lls": lls_fel, "pval": p_fel}

    rungs_out["Rung2a_Dispersed_K4_ESM2"] = _pack_site_rung(
        ll_r2a,
        3,
        r2a_status,
        False,
        {
            "c_tree": round(c_r2a, 5),
            "beta_0": round(beta_r2a, 5),
            "omega_2a": round(om_r2a, 5),
            "optimizer_nit": int(r2a_nit),
        },
    )

    if run_fel:
        a_ef, om_ef, lls_ef, p_ef = fit_batched_site_rates(
            land["Q_syn"],
            land["Q_nsyn"],
            land["pi_cf"],
            beta_r2a * land["w_esm"],
            cod,
            c_r2a,
            tspec,
            m_max=m_max,
            deduplicate_zero_w=False,
            device=dev,
        )
        ll_ef = float(lls_ef.sum())
        n_pos_ef = int(np.sum((om_ef > 1.0) & (p_ef <= 0.10)))
        n_neg_ef = int(np.sum((om_ef < 1.0) & (p_ef <= 0.10)))
        n_bound_ef = int(np.sum((a_ef <= 3.4e-4) | (a_ef >= 54.4) | (om_ef <= 3.4e-4) | (om_ef >= 54.4)))
        rungs_out["Rung2b_Sitewise_ExcessFEL"] = _pack_site_rung(
            ll_ef,
            2 * L + 2,
            "approximate_grid",
            False,
            {
                "estimation_method": "coarse_f32_grid_plus_3step_refinement_f64_eval",
                "p_value_adjustment": "nominal_unadjusted_chi2_df1",
                "n_sites_at_rate_bounds": n_bound_ef,
                "n_diversifying_excess_p010": n_pos_ef,
                "n_purifying_excess_p010": n_neg_ef,
            },
        )
        efel_info = {"alpha": a_ef, "omega": om_ef, "lls": lls_ef, "pval": p_ef}

    rungs_out["Rung3_HyphAeon_Site"] = _pack_site_rung(
        ll_r3,
        1,
        r3_status,
        True,
        {
            "c_tree": round(c_r3, 5),
            "optimizer_at_bounds": bool(r3_at_bounds),
            "n_sites_omega_e_gt_1_05": int(np.sum(land["omega_r3"] > 1.05)),
            "model_selection_note": "1 free scalar c_tree fitted on target alignment; neural site fields/rates predicted zero-shot from alignment.",
        },
    )

    hs_status = hs_r4["status"]
    delta_hs = hs_r4["r4_hobolth_stone_delta_total_nats"]
    delta_se = hs_r4["r4_hobolth_stone_delta_se_nats"]
    mean_ess = hs_r4["mean_ESS"]
    composite_diag = round(float(ll_r3 + delta_hs), 4) if (hs_status == "ok" and delta_hs is not None) else None

    rungs_out["Rung4_HyphAeon_SparseJ"] = {
        "fit_status": r4_proxy_status,
        "n_params": 1,
        "uses_alignment_conditioned_neural_fields": True,
        "tree_likelihood_status": "unsupported",
        "tree_likelihood_reason": (
            "Exact 61^L coupled Felsenstein tree marginalization is intractable; "
            "sampled tip-pair Hobolth-Stone bridge gains are reported separately as a pair diagnostic."
        ),
        "tree_total_ll": None,
        "tree_ll_per_codon": None,
        "aic": None,
        "bic": None,
        "c_tree_bridge_eval": round(c_r3, 5),
        "c_tree_medoid_proxy": round(c_r4, 5),
        "medoid_proxy_at_bounds": bool(r4_at_bounds),
        "hobolth_stone_status": hs_status,
        "hobolth_stone_delta_nats": round(float(delta_hs), 3) if delta_hs is not None else None,
        "hobolth_stone_delta_se_nats": round(float(delta_se), 3) if delta_se is not None else None,
        "hobolth_stone_mean_ESS": round(float(mean_ess), 2) if mean_ess is not None else None,
        "hobolth_stone_min_ESS": round(float(hs_r4["min_ESS"]), 2) if hs_r4.get("min_ESS") is not None else None,
        "hobolth_stone_median_ESS": round(float(hs_r4["median_ESS"]), 2) if hs_r4.get("median_ESS") is not None else None,
        "coupled_pair_diagnostic": {
            "status": hs_status,
            "sampling_protocol": hs_r4["sampling_protocol"],
            "c_tree_used": round(c_r3, 5),
            "n_bridges": int(n_bridges),
            "n_pairs_selected": hs_r4["n_pairs_selected"],
            "n_pairs_contributing": hs_r4["n_pairs_contributing"],
            "n_unique_tips": hs_r4["n_unique_tips"],
            "n_true_sister_pairs": hs_r4["n_true_sister_pairs"],
            "n_pair_codon_obs": hs_r4["n_cherry_codon_obs"],
            "n_sites_deleted_missing": hs_r4["n_sites_deleted_missing"],
            "delta_total_nats": round(float(delta_hs), 4) if delta_hs is not None else None,
            "delta_se_nats": round(float(delta_se), 4) if delta_se is not None else None,
            "composite_r3_plus_sampled_pair_delta_nats": composite_diag,
            "mean_ESS": round(float(mean_ess), 2) if mean_ess is not None else None,
            "min_ESS": round(float(hs_r4["min_ESS"]), 2) if hs_r4["min_ESS"] is not None else None,
            "n_truncated_site_caches": hs_r4["n_truncated_site_caches"],
            "max_omitted_poisson_mass": hs_r4["max_omitted_poisson_mass"],
        },
        "n_active_undir_edges": int(land["n_active_undir_edges"]),
        "n_candidate_undir_edges_post_prune": int(land["n_undir_edges"]),
        "n_initial_undir_edges_pre_prune": int(land["n_orig_undir_edges"]),
        "active_partners_per_site": round(float(land["active_partners_per_site"]), 3),
        "gated_zero_frac_of_pruned_candidates": round(float(land["sparse_zero_frac"]), 4),
        "mean_rho_coupled": round(float(land["mean_rho_coupled"]), 4),
        "db_61L_max_error": float(land["db_61L_err"]),
    }

    return {
        "schema": SUMMARY_SCHEMA,
        "gene_id": bundle["gene_id"],
        "L_codons": int(L),
        "N_taxa": int(N),
        "n_observed_codons": int(n_obs),
        "tree_source": bundle["tree_source"],
        "ladder_eval_runtime_sec": round(time.time() - t0, 2),
        "runtime_sec": round(time.time() - t0, 2),
        "rungs": rungs_out,
        "c_r3": c_r3,
        "c_r4": c_r4,
        "site_lls_r3": lls_r3,
        "fel_info": fel_info,
        "efel_info": efel_info,
        "hobolth_stone": hs_r4,
    }


def _fitch_branch_substitutions(root: TreeNode, taxa: List[str], enc_aas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Iterative child-order-invariant plurality Fitch parsimony across `root` returning:
      - branch_mut_mask [L, B]: True when branch b had an amino-acid state change at site i
      - parent_edge_idx [B]: index of parent branch (-1 if attached directly to root)
    """
    L = enc_aas.shape[0]
    taxon_to_idx = {t: i for i, t in enumerate(taxa)}

    root.parent = None
    preorder: List[TreeNode] = []
    stack = [root]
    while stack:
        u = stack.pop()
        preorder.append(u)
        for c in reversed(u.children):
            c.parent = u
            stack.append(c)
    postorder = list(reversed(preorder))

    ALL_20 = (1 << 20) - 1
    fitch_sets: Dict[int, np.ndarray] = {}
    for u in postorder:
        if not u.children:
            col = enc_aas[:, taxon_to_idx[u.name]]
            bits = np.where(col < 20, np.left_shift(1, np.minimum(col, 19)), ALL_20).astype(np.int64)
            fitch_sets[id(u)] = bits
        else:
            ch_sets = [fitch_sets[id(c)] for c in u.children]
            if len(ch_sets) == 1:
                fitch_sets[id(u)] = ch_sets[0].copy()
            elif len(ch_sets) == 2:
                both = ch_sets[0] & ch_sets[1]
                fitch_sets[id(u)] = np.where(both != 0, both, ch_sets[0] | ch_sets[1])
            else:
                # Exact unordered plurality Fitch set across multifurcating children (permutation-invariant)
                counts = np.zeros((L, 20), dtype=np.int16)
                for cs in ch_sets:
                    for a in range(20):
                        counts[:, a] += ((cs >> a) & 1).astype(np.int16)
                max_c = np.max(counts, axis=1, keepdims=True)
                plurality = np.zeros(L, dtype=np.int64)
                for a in range(20):
                    plurality |= np.where(counts[:, a] == max_c[:, 0], 1 << a, 0).astype(np.int64)
                fitch_sets[id(u)] = plurality

    assigned: Dict[int, np.ndarray] = {}
    branches: List[TreeNode] = []
    node_to_bidx: Dict[int, int] = {}
    for u in preorder:
        fset = fitch_sets[id(u)]
        if u.parent is None:
            st = np.zeros(L, dtype=np.int64)
            for a in range(19, -1, -1):
                st = np.where((fset & (1 << a)) != 0, a, st)
            assigned[id(u)] = st
        else:
            pst = assigned[id(u.parent)]
            pbit = np.left_shift(1, pst)
            keep_p = (fset & pbit) != 0
            alt = np.zeros(L, dtype=np.int64)
            for a in range(19, -1, -1):
                alt = np.where((fset & (1 << a)) != 0, a, alt)
            assigned[id(u)] = np.where(keep_p, pst, alt)
            b_idx = len(branches)
            node_to_bidx[id(u)] = b_idx
            branches.append(u)

    B = len(branches)
    if B == 0:
        return np.zeros((L, 0), dtype=bool), np.zeros(0, dtype=np.int64)

    mut_mask = np.zeros((L, B), dtype=bool)
    parent_bidx = np.full(B, -1, dtype=np.int64)
    for bi, u in enumerate(branches):
        if u.parent is None:
            raise RuntimeError("Internal branch missing parent node.")
        mut_mask[:, bi] = assigned[id(u)] != assigned[id(u.parent)]
        if id(u.parent) in node_to_bidx:
            parent_bidx[bi] = node_to_bidx[id(u.parent)]

    return mut_mask, parent_bidx


def extract_epistatic_pairs(
    bundle: dict,
    land: dict,
    *,
    called_only: bool = True,
    include_support_source: bool = False,
) -> List[dict]:
    """Rank all active Rung-4 Sparse-J (and optional Rung-4b) coupled pairs (i < j) with compensatory states & branch co-substitutions."""
    if "edge_meta_map" not in land:
        raise ValueError(
            "Landscape dictionary lacks 'edge_meta_map' (legacy v1 NPZ archive); "
            "re-run `hyphaeon-gen analyze` to produce a v2 archive for full pair table reconstruction."
        )
    pos_1b = bundle["orig_codon_pos_1based"]
    ref_aa = land["ref_complete_aa"]
    mut_mask, parent_bidx = _fitch_branch_substitutions(bundle["tree_root"], bundle["taxa"], bundle["enc_aas"])
    B = mut_mask.shape[1]
    has_p = parent_bidx >= 0
    safe_p = np.maximum(parent_bidx, 0)
    called_set = land.get("called_support_edges")
    sup_src = land.get("edge_support_source", {})

    raw_rows: List[dict] = []
    for (i, j), ef in land["edge_meta_map"].items():
        if called_only and called_set is not None and (i, j) not in called_set:
            continue
        Jm = land["pair_map"][(i, j)]
        fro = float(np.linalg.norm(Jm))
        pi_1b, pj_1b = int(pos_1b[i]), int(pos_1b[j])
        rai, raj = AA_ORDER[int(ref_aa[i])], AA_ORDER[int(ref_aa[j])]

        flat = Jm.ravel()
        top_pos = np.argsort(-flat)[:3]
        top_neg = np.argsort(flat)[:2]
        fav_str = ";".join(
            f"{AA_ORDER[idx // 20]}{AA_ORDER[idx % 20]}({flat[idx]:+.2f})" for idx in top_pos if flat[idx] > 0
        )
        clash_str = ";".join(
            f"{AA_ORDER[idx // 20]}{AA_ORDER[idx % 20]}({flat[idx]:+.2f})" for idx in top_neg if flat[idx] < 0
        )

        mi = mut_mask[i]
        mj = mut_mask[j]
        n_bi = int(mi.sum())
        n_bj = int(mj.sum())
        n_same = int(np.sum(mi & mj))
        if B > 0:
            adj_co = (mi & mj) | (has_p & mi & mj[safe_p]) | (has_p & mj & mi[safe_p])
            n_adj = int(np.sum(adj_co))
            # 2x2 one-sided Fisher exact test specifically for same-branch co-substitution (n11 = n_same), unadjusted
            n11 = n_same
            n10 = max(0, n_bi - n11)
            n01 = max(0, n_bj - n11)
            n00 = max(0, B - n11 - n10 - n01)
            _, p_fish = fisher_exact([[n11, n10], [n01, n00]], alternative="greater")
        else:
            n_adj = 0
            p_fish = 1.0

        ae_raw = float(ef[3])
        ph_raw = float(ef[4])
        is_clipped = bool(
            ae_raw <= -0.999999 or ae_raw >= 1.999999 or ph_raw <= -0.999999 or ph_raw >= 1.999999
        )
        p_fish_val = float(f"{p_fish:.4e}")

        raw_rows.append(
            {
                "idx_i_0based": int(i),
                "idx_j_0based": int(j),
                "codon_i_1based": pi_1b,
                "codon_j_1based": pj_1b,
                "ref_aa_i": rai,
                "ref_aa_j": raj,
                "seq_sep": abs(pi_1b - pj_1b),
                "idx_sep_compact": abs(int(i) - int(j)),
                "J_frobenius": round(fro, 5),
                "J_ref_pair": round(float(Jm[int(ref_aa[i]), int(ref_aa[j])]), 5),
                "esm2_contact_prob": round(float(ef[0]), 4),
                "aeon_coevo_z": round(ae_raw * 5.0, 3),
                "phylo_coevo_z": round(ph_raw * 5.0, 3),
                "coevo_z_is_clipped": is_clipped,
                "n_branches_total": int(B),
                "n_branches_mut_i": n_bi,
                "n_branches_mut_j": n_bj,
                "n_same_branch_co_mut": n_same,
                "n_parent_child_only_co_mut": max(0, n_adj - n_same),
                "n_same_or_parent_child_co_mut": n_adj,
                "same_branch_fisher_p_unadjusted": p_fish_val,
                "branch_co_mut_fisher_p": p_fish_val,
                "top_favorable_pairs": fav_str,
                "top_clash_pairs": clash_str,
            }
        )

    raw_rows.sort(key=lambda r: (-r["J_frobenius"], r["idx_i_0based"], r["idx_j_0based"]))
    rows: List[dict] = []
    for rank_idx, r in enumerate(raw_rows, 1):
        ordered = {"rank": rank_idx}
        for col in EPISTATIC_PAIR_COLUMNS[1:]:
            ordered[col] = r[col]
        if include_support_source:
            ordered["support_source"] = sup_src.get((r["idx_i_0based"], r["idx_j_0based"]), "rung4a_phylo_sparsej")
        rows.append(ordered)
    return rows


def build_site_table(bundle: dict, land: dict, ladder_res: dict) -> List[dict]:
    """Assemble comprehensive 1-based site table across Rungs 1, 2b, 3, and 4."""
    pos_1b = bundle["orig_codon_pos_1based"]
    cod = bundle["enc_codons"]
    aas = bundle["enc_aas"]
    L = cod.shape[0]
    ref_idx = int(bundle.get("ref_taxon_idx", land.get("ref_taxon_idx", 0)))
    fel = ladder_res.get("fel_info")
    efel = ladder_res.get("efel_info")

    rows: List[dict] = []
    for i in range(L):
        obs_aa = aas[i][aas[i] < 20]
        if obs_aa.size > 0:
            counts = np.bincount(obs_aa, minlength=20).astype(np.float64)
            p_obs = counts / counts.sum()
            nz = p_obs[p_obs > 0]
            h_obs = float(-np.sum(nz * np.log(nz)))
            neff_obs = float(math.exp(h_obs))
        else:
            h_obs, neff_obs = 0.0, 1.0

        ref_c = int(cod[i, ref_idx])
        ref_cod_str = SENSE_CODONS[ref_c] if ref_c < 61 else "---"
        ref_aa_str = AA_ORDER[int(land["ref_complete_aa"][i])]
        pi_s = land["pi_site"][i]
        top_aa_idx = int(np.argmax(pi_s))

        row = {
            "idx_0based": i,
            "codon_1based": int(pos_1b[i]),
            "ref_codon": ref_cod_str,
            "ref_aa": ref_aa_str,
            "ref_is_imputed": bool(ref_c >= 61),
            "obs_n_taxa": int(obs_aa.size),
            "obs_neff_aa": round(neff_obs, 3),
            "t_eff": round(float(land["t_eff"][i]), 4),
            "r3_alpha": round(float(land["alpha_r3"][i]), 4),
            "r3_omega_e": round(float(land["omega_r3"][i]), 4),
            "r3_gamma_prior_weight": round(float(land["beta_i"][i]), 4),
            "r3_eta_evidence_gate": round(float(land["eta_i"][i]), 4),
            "r4_rho_attenuation": round(float(land["rho_i"][i]), 4),
            "r4_active_partners": len(land["nbrs"][i]),
            "r3_top_eq_aa": AA_ORDER[top_aa_idx],
            "r3_top_eq_prob": round(float(pi_s[top_aa_idx]), 4),
            "r3_site_ll": round(float(ladder_res["site_lls_r3"][i]), 4),
        }
        if fel is not None:
            row["fel_alpha"] = round(float(fel["alpha"][i]), 4)
            row["fel_omega"] = round(float(fel["omega"][i]), 4)
            row["fel_lrt_pval"] = float(f"{fel['pval'][i]:.4e}")
        if efel is not None:
            row["excess_fel_alpha"] = round(float(efel["alpha"][i]), 4)
            row["excess_fel_omega"] = round(float(efel["omega"][i]), 4)
            row["excess_fel_lrt_pval"] = float(f"{efel['pval'][i]:.4e}")
        rows.append(row)
    return rows


def compute_felsenstein_root_posterior_tree(
    root: TreeNode,
    taxa: List[str],
    enc_codons_LxN: np.ndarray,
    c_scale: float,
    w_site: np.ndarray,
    alpha_vec: np.ndarray,
    omega_vec: np.ndarray,
    pi_cf: np.ndarray,
    Q_syn: np.ndarray,
    Q_nsyn: np.ndarray,
    m_max: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Iteratively compute sitewise Felsenstein root posterior P(c_root,i = c | Y_i, T) [L, 61] and pi_b [L, 61]."""
    L = enc_codons_LxN.shape[0]
    w_c_raw = w_site.astype(np.float64)[:, CODON_TO_AA_NP]
    w_c = np.maximum(w_c_raw - np.max(w_c_raw, axis=-1, keepdims=True), MIN_REL_LOG_FITNESS)
    pi_b = pi_cf.astype(np.float64)[None, :] * np.exp(w_c)
    pi_b /= np.sum(pi_b, axis=-1, keepdims=True)

    delta_c = w_c[:, None, :] - w_c[:, :, None]
    Q_b = alpha_vec.astype(np.float64)[:, None, None] * (
        Q_syn.astype(np.float64)[None, :, :]
        + omega_vec.astype(np.float64)[:, None, None]
        * Q_nsyn.astype(np.float64)[None, :, :]
        * phi_cap_np(delta_c, m_max=m_max)
    )
    idx61 = np.arange(61)
    Q_b[:, idx61, idx61] = 0.0
    Q_b[:, idx61, idx61] = -np.sum(Q_b, axis=-1)

    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S_b = 0.5 * (
        (sq_pi[:, :, None] * Q_b * isq_pi[:, None, :])
        + (sq_pi[:, :, None] * Q_b * isq_pi[:, None, :]).transpose(0, 2, 1)
    )
    evals, evecs = _safe_eigh_np_f64(S_b)
    evals = np.minimum(evals, 0.0)

    taxa_to_idx = {t: idx for idx, t in enumerate(taxa)}
    postorder: List[TreeNode] = []
    stack = [root]
    while stack:
        u = stack.pop()
        postorder.append(u)
        for c in u.children:
            stack.append(c)

    lik_map: Dict[int, np.ndarray] = {}
    for node in reversed(postorder):
        if not node.children:
            t_idx = taxa_to_idx[node.name]
            col = enc_codons_LxN[:, t_idx]
            lik = np.zeros((L, 61), dtype=np.float64)
            obs = (col >= 0) & (col < 61)
            lik[obs, col[obs]] = 1.0
            lik[~obs, :] = 1.0
            lik_map[id(node)] = lik
        else:
            lik = np.ones((L, 61), dtype=np.float64)
            for ch in node.children:
                ch_lik = lik_map[id(ch)]
                tb = float(c_scale * max(ch.length, 0.0))
                if tb <= 1e-12:
                    msg = ch_lik
                else:
                    v = sq_pi * ch_lik
                    proj = np.einsum("lca,lc->la", evecs, v) * np.exp(tb * evals)
                    msg = np.maximum(isq_pi * np.einsum("lca,la->lc", evecs, proj), 0.0)
                lik *= msg
                mx = np.max(lik, axis=1, keepdims=True)
                lik = lik / np.where(mx > 1e-300, mx, 1.0)
            lik_map[id(node)] = lik

    root_lik = lik_map[id(root)]
    unnorm = pi_b * root_lik
    Z = np.sum(unnorm, axis=1, keepdims=True)
    P_root = np.where(Z > 1e-300, unnorm / np.maximum(Z, 1e-300), pi_b)
    P_root /= np.sum(P_root, axis=1, keepdims=True)
    return P_root, pi_b


def _sample_categorical_rows(probs_LxK: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cdf = np.cumsum(probs_LxK, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((probs_LxK.shape[0], 1))
    return np.argmax(u < cdf, axis=1).astype(np.int64)


def simulate_coupled_tree(
    root: TreeNode,
    taxa: List[str],
    enc_codons_obs: np.ndarray,
    land: dict,
    c_scale: float,
    m_max: Optional[float] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, dict]:
    """Continuous-time coupled Gillespie simulation across `root` initialized from surrogate root MH."""
    eff_m_max = float(m_max if m_max is not None else land.get("m_max", 15.0))
    rng = np.random.default_rng(seed)
    L = land["L_core"]
    P_root_r3, _ = compute_felsenstein_root_posterior_tree(
        root,
        taxa,
        enc_codons_obs,
        c_scale,
        land["w_r3"],
        land["alpha_r3"],
        land["omega_r3"],
        land["pi_cf"],
        land["Q_syn"],
        land["Q_nsyn"],
        m_max=eff_m_max,
    )
    c_init = _sample_categorical_rows(P_root_r3, rng)
    c_root, mh_info = run_ancestral_posterior_coupled_mh(
        c_init, P_root_r3, land["rho_i"], land["w_r3"], land["nbrs"], n_steps=15 * L, rng=rng
    )

    Q_syn, Q_nsyn = land["Q_syn"], land["Q_nsyn"]
    alpha_vec, omega_vec = land["alpha_r3"], land["omega_r3"]
    w_unary, nbrs = land["w_r4_unary"], land["nbrs"]

    q_syn_sum = Q_syn.sum(axis=1)
    syn_nbrs = [np.nonzero(Q_syn[c] > 0.0)[0] for c in range(61)]
    syn_probs = [
        Q_syn[c, syn_nbrs[c]] / max(float(q_syn_sum[c]), 1e-30) if syn_nbrs[c].size > 0 else np.zeros(0)
        for c in range(61)
    ]
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT
    aa_cods = [np.nonzero(CODON_TO_AA_NP == b)[0] for b in range(20)]
    cond_cod_probs: List[List[Optional[np.ndarray]]] = [[None] * 20 for _ in range(61)]
    for c in range(61):
        for b in range(20):
            if float(q_nsyn_aa[c, b]) > 0.0:
                p_cb = Q_nsyn[c, aa_cods[b]].copy()
                cond_cod_probs[c][b] = p_cb / p_cb.sum()

    ao_scale = alpha_vec * omega_vec
    l_ar = np.arange(L)

    def compute_rates(c_s: np.ndarray, a_s: np.ndarray, w_l: np.ndarray):
        r_syn = alpha_vec * q_syn_sum[c_s]
        de = w_l - w_l[l_ar, a_s][:, None]
        r_nsyn_mat = ao_scale[:, None] * q_nsyn_aa[c_s] * phi_cap_np(de, m_max=eff_m_max)
        d_tot = r_syn + r_nsyn_mat.sum(axis=1)
        return d_tot, r_syn, r_nsyn_mat, de

    aa0 = CODON_TO_AA_NP[c_root].copy()
    w0 = w_unary.copy()
    for i in range(L):
        for j, J_ij in nbrs[i]:
            w0[i] += J_ij[:, int(aa0[j])]

    syn_cnt, nsyn_cnt = [0], [0]
    leaf_seqs: Dict[str, np.ndarray] = {}

    def sim_branch(c_anc: np.ndarray, a_anc: np.ndarray, w_anc: np.ndarray, tb: float):
        c_s, a_s, w_l = c_anc.copy(), a_anc.copy(), w_anc.copy()
        if tb <= 1e-9:
            return c_s, a_s, w_l
        d_tot, r_syn, r_nsyn_mat, de_mat = compute_rates(c_s, a_s, w_l)
        R_tot = float(d_tot.sum())
        tc = 0.0
        while R_tot > 1e-12:
            dt = float(rng.exponential(1.0 / R_tot))
            if tc + dt > tb:
                break
            tc += dt
            i = int(rng.choice(L, p=d_tot / R_tot))
            c_old = int(c_s[i])
            ti = float(d_tot[i])
            if ti <= 0.0:
                continue
            if float(rng.uniform()) < float(r_syn[i]) / ti and syn_nbrs[c_old].size > 0:
                c_new = int(rng.choice(syn_nbrs[c_old], p=syn_probs[c_old]))
                c_s[i] = c_new
                syn_cnt[0] += 1
                r_syn[i] = alpha_vec[i] * q_syn_sum[c_new]
                r_nsyn_mat[i] = ao_scale[i] * q_nsyn_aa[c_new] * phi_cap_np(de_mat[i], m_max=eff_m_max)
                d_tot[i] = r_syn[i] + float(r_nsyn_mat[i].sum())
                R_tot = float(d_tot.sum())
            else:
                p_b = r_nsyn_mat[i]
                s_pb = float(p_b.sum())
                if s_pb <= 0.0:
                    continue
                b_new = int(rng.choice(20, p=p_b / s_pb))
                cands_c = aa_cods[b_new]
                c_new = int(cands_c[0]) if len(cands_c) == 1 else int(rng.choice(cands_c, p=cond_cod_probs[c_old][b_new]))
                a_old = int(a_s[i])
                c_s[i] = c_new
                a_s[i] = b_new
                nsyn_cnt[0] += 1
                for j, J_ij in nbrs[i]:
                    w_l[j] += J_ij[b_new, :] - J_ij[a_old, :]
                touched = [i] + [j for j, _ in nbrs[i]]
                t_arr = np.asarray(touched, dtype=np.int64)
                r_syn[t_arr] = alpha_vec[t_arr] * q_syn_sum[c_s[t_arr]]
                de_mat[t_arr] = w_l[t_arr] - w_l[t_arr, a_s[t_arr]][:, None]
                r_nsyn_mat[t_arr] = ao_scale[t_arr, None] * q_nsyn_aa[c_s[t_arr]] * phi_cap_np(de_mat[t_arr], m_max=eff_m_max)
                d_tot[t_arr] = r_syn[t_arr] + r_nsyn_mat[t_arr].sum(axis=1)
                R_tot = float(d_tot.sum())
        return c_s, a_s, w_l

    # Iterative preorder branch simulation preserving exact left-to-right RNG draw order
    sim_stack: List[Tuple[TreeNode, np.ndarray, np.ndarray, np.ndarray]] = [(root, c_root, aa0, w0)]
    while sim_stack:
        node, c_p, a_p, w_p = sim_stack.pop()
        if not node.children:
            leaf_seqs[node.name] = c_p
            continue
        child_states = []
        for ch in node.children:
            c_n, a_n, w_n = sim_branch(c_p, a_p, w_p, c_scale * ch.length)
            child_states.append((ch, c_n, a_n, w_n))
        for item in reversed(child_states):
            sim_stack.append(item)

    sim_LxN = np.stack([leaf_seqs[t] for t in taxa], axis=1)

    sim_aa = CODON_TO_AA_NP[sim_LxN]
    eps = 1e-3
    jsds: List[float] = []
    jsds_unmatched: List[float] = []
    for i in range(L):
        obs_mask = enc_codons_obs[i] < 61
        obs = CODON_TO_AA_NP[enc_codons_obs[i, obs_mask]]
        if obs.size >= 4:
            pt = np.bincount(obs, minlength=20).astype(np.float64) + eps
            pt /= pt.sum()
            ps_mat = np.bincount(sim_aa[i, obs_mask], minlength=20).astype(np.float64) + eps
            ps_mat /= ps_mat.sum()
            m_mat = 0.5 * (pt + ps_mat)
            jsds.append(float(0.5 * np.sum(pt * np.log(pt / m_mat)) + 0.5 * np.sum(ps_mat * np.log(ps_mat / m_mat))))

            ps_all = np.bincount(sim_aa[i], minlength=20).astype(np.float64) + eps
            ps_all /= ps_all.sum()
            m_all = 0.5 * (pt + ps_all)
            jsds_unmatched.append(
                float(0.5 * np.sum(pt * np.log(pt / m_all)) + 0.5 * np.sum(ps_all * np.log(ps_all / m_all)))
            )

    has_jsd = len(jsds) > 0
    return sim_LxN, {
        "jsd_status": "ok" if has_jsd else "no_observations",
        "jsd_tip_support": "matched_non_gap_observed_taxa",
        "n_jsd_eligible_sites": len(jsds),
        "n_jsd_excluded_sparse_sites": int(L - len(jsds)),
        "mean_site_jsd": round(float(np.mean(jsds)), 5) if has_jsd else None,
        "median_site_jsd": round(float(np.median(jsds)), 5) if has_jsd else None,
        "mean_site_jsd_all_tips_unmatched": round(float(np.mean(jsds_unmatched)), 5) if has_jsd else None,
        "n_synonymous_jumps": int(syn_cnt[0]),
        "n_nonsynonymous_jumps": int(nsyn_cnt[0]),
        "nsyn_to_syn_jump_ratio": round(float(nsyn_cnt[0] / max(syn_cnt[0], 1)), 4),
        "m_max_used": eff_m_max,
        "root_sampling_regime": "rung3_felsenstein_root_reweighted_by_root_potts_surrogate",
        "root_mh": mh_info,
    }


def sample_denovo_equilibrium(
    land: dict,
    n_samples: int = 5,
    mh_steps_per_site: int = 40,
    seed: int = 101,
) -> List[dict]:
    """Sample finite-burn-in coupled Metropolis-Hastings sequences targeting pi_theta(s)."""
    if int(n_samples) < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if int(mh_steps_per_site) < 0:
        raise ValueError(f"mh_steps_per_site must be >= 0, got {mh_steps_per_site}.")
    n_samples = int(n_samples)
    mh_steps_per_site = int(mh_steps_per_site)

    rng = np.random.default_rng(seed)
    L = land["L_core"]
    w_c_raw = land["w_r4_unary"][:, CODON_TO_AA_NP]
    w_c = np.maximum(w_c_raw - np.max(w_c_raw, axis=-1, keepdims=True), MIN_REL_LOG_FITNESS)
    pi_indep = land["pi_cf"][None, :] * np.exp(w_c)
    pi_indep /= pi_indep.sum(axis=-1, keepdims=True)

    regime = (
        "finite_coupled_mh_from_unary_boltzmann_init"
        if mh_steps_per_site > 0
        else "unary_independent_init_zero_mh_steps"
    )
    out = []
    for k in range(n_samples):
        c_init = _sample_categorical_rows(pi_indep, rng)
        c_eq, stats = run_stationary_coupled_mh_sparsej(
            c_init, land["w_r4_unary"], land["nbrs"], land["pi_cf"], n_steps=mh_steps_per_site * L, rng=rng
        )
        aa_eq = CODON_TO_AA_NP[c_eq]
        nt_str = "".join(SENSE_CODONS[int(c)] for c in c_eq)
        aa_str = "".join(AA_ORDER[int(a)] for a in aa_eq)
        aa_id_vs_ref = float(np.mean(aa_eq == land["ref_complete_aa"]))
        out.append(
            {
                "sample_id": f"denovo_{k + 1}",
                "nt_seq": nt_str,
                "aa_seq": aa_str,
                "aa_identity_vs_ref": round(aa_id_vs_ref, 4),
                "sampling_regime": regime,
                "convergence_verified": False,
                **stats,
            }
        )
    return out


def score_mutation_specs(
    pos_1based: np.ndarray,
    land: dict,
    mutation_specs: List[str],
    *,
    allow_imputed_ref: bool = False,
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
) -> List[dict]:
    """Score single or multi-mutant specs (e.g. 'A45V' or 'K120E:D214N') across Rung 3, Rung 4/4b, and optional Rung 5."""
    if not mutation_specs:
        raise ValueError("mutation_specs must contain at least one mutation specification.")
    from .rung5 import enrich_variant_row_with_rung5, prepare_rung5_context

    r5_ctx = prepare_rung5_context(
        land,
        rung5=rung5,
        score_regime=score_regime,
        enc_aas=enc_aas,
        dist_mat=dist_mat,
        enc_codons=enc_codons,
        eb_prior_k=eb_prior_k,
        surface_exposure_scale=surface_exposure_scale,
        depth_unary_alpha=depth_unary_alpha,
        clique3_scale=clique3_scale,
        observation_link=observation_link,
        floor_margin_nats=floor_margin_nats,
    )
    pos_to_idx = {int(p): idx for idx, p in enumerate(pos_1based.tolist())}
    wt_aa = land["ref_complete_aa"].copy()
    ref_imp_mask = land.get("ref_imputed_mask")
    ref_name = str(land.get("ref_taxon_name", "reference taxon"))
    L = land["L_core"]

    def energy_r4(aa_seq: np.ndarray) -> float:
        e = float(np.sum(land["w_r4_unary"][np.arange(L), aa_seq]))
        for ii in range(L):
            ai = int(aa_seq[ii])
            for jj, Jm in land["nbrs"][ii]:
                e += 0.5 * float(Jm[ai, int(aa_seq[jj])])
        return e

    def energy_r3(aa_seq: np.ndarray) -> float:
        return float(np.sum(land["w_r3"][np.arange(L), aa_seq]))

    e_wt_r4 = energy_r4(wt_aa)
    e_wt_r3 = energy_r3(wt_aa)
    k3_map_lazy: Optional[dict] = land.get("k3_map") if r5_ctx["clique3_scale"] > 0.0 else None
    all_batch_sites: Optional[List[int]] = None
    if r5_ctx["clique3_scale"] > 0.0 and k3_map_lazy is None:
        raw_site_set: Set[int] = set()
        mut_re_pre = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])?(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
        for sp_pre in mutation_specs:
            if isinstance(sp_pre, str):
                for tk in re.split(r"[:+/;]", sp_pre.strip()):
                    m_pre = mut_re_pre.match(tk.strip())
                    if m_pre and int(m_pre.group(2)) in pos_to_idx:
                        raw_site_set.add(pos_to_idx[int(m_pre.group(2))])
        if 3 <= len(raw_site_set) <= 6:
            all_batch_sites = sorted(raw_site_set)

    results: List[dict] = []
    mut_re = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])?(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
    for spec in mutation_specs:
        spec_clean = spec.strip() if isinstance(spec, str) else ""
        if not spec_clean:
            raise ValueError("Empty or whitespace-only mutation specification encountered.")
        raw_parts = re.split(r"[:+/;]", spec_clean)
        if not raw_parts or any(not p.strip() for p in raw_parts):
            raise ValueError(
                f"Malformed mutation specification '{spec_clean}': empty mutation token around separator."
            )
        parts = [p.strip() for p in raw_parts]
        parsed_steps: List[Tuple[int, int, int, int]] = []
        seen_positions = set()
        any_imputed = False

        for part in parts:
            m = mut_re.match(part.upper())
            if not m:
                raise ValueError(
                    f"Invalid mutation token '{part}' in '{spec_clean}'. Expected 1-based AA format like 'A45V' or 'K120E:D214N'."
                )
            wt_ch, pos_str, alt_ch = m.group(1), m.group(2), m.group(3)
            p1 = int(pos_str)
            if p1 not in pos_to_idx:
                raise ValueError(f"1-based codon position {p1} (in '{spec_clean}') is not in alignment core positions.")
            if p1 in seen_positions:
                raise ValueError(
                    f"Duplicate codon position {p1} in multi-mutant specification '{spec_clean}'."
                )
            seen_positions.add(p1)

            idx = pos_to_idx[p1]
            if ref_imp_mask is not None and bool(ref_imp_mask[idx]):
                if not allow_imputed_ref:
                    raise ValueError(
                        f"Reference sequence '{ref_name}' is gapped/ambiguous (imputed) at codon {p1} in '{spec_clean}'. "
                        "Select an observed reference via --ref-taxon or pass --allow-imputed-ref."
                    )
                any_imputed = True

            cur_wt = int(wt_aa[idx])
            if wt_ch is not None and AA_ORDER[cur_wt] != wt_ch:
                raise ValueError(
                    f"Reference AA mismatch at codon {p1}: '{ref_name}' has '{AA_ORDER[cur_wt]}', mutation specified '{wt_ch}'."
                )
            parsed_steps.append((idx, p1, cur_wt, AA_TO_IDX[alt_ch]))

        mut_seq = wt_aa.copy()
        single_r4_sum = 0.0
        for idx, _, _, alt_i in parsed_steps:
            mut_seq[idx] = alt_i
            single_seq = wt_aa.copy()
            single_seq[idx] = alt_i
            single_r4_sum += energy_r4(single_seq) - e_wt_r4

        de_r3 = energy_r3(mut_seq) - e_wt_r3
        de_r4 = energy_r4(mut_seq) - e_wt_r4
        if r5_ctx["clique3_scale"] > 0.0 and len(parsed_steps) >= 3:
            from .rung4b import extract_wt_annihilating_3body_clique_tensors, score_3body_clique_ddE

            if k3_map_lazy is None:
                c_sites = all_batch_sites if all_batch_sites is not None else sorted(idx for idx, _, _, _ in parsed_steps)
                if 3 <= len(c_sites) <= 6:
                    dev_k3 = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                    k3_map_lazy = extract_wt_annihilating_3body_clique_tensors(wt_aa, c_sites, dev_k3)
                else:
                    k3_map_lazy = {}
            de_r4 += r5_ctx["clique3_scale"] * score_3body_clique_ddE(
                k3_map_lazy, [idx for idx, _, _, _ in parsed_steps], [alt_i for _, _, _, alt_i in parsed_steps]
            )
        dde_epi = de_r4 - single_r4_sum
        row_out = {
            "mutation": spec_clean,
            "depth": len(parsed_steps),
            "delta_E_rung3": round(float(de_r3), 5),
            "delta_E_rung4_sparsej": round(float(de_r4), 5),
            "sum_single_delta_E_rung4": round(float(single_r4_sum), 5),
            "epistatic_ddE_rung4": round(float(dde_epi), 5),
            "predicted_damage_score": round(float(-de_r4), 5),
            "ref_sites_imputed": bool(any_imputed),
        }
        results.append(
            enrich_variant_row_with_rung5(row_out, parsed_steps, wt_aa, land, energy_r4, e_wt_r4, de_r4, dde_epi, r5_ctx)
        )
    return results


def _write_landscape_files_to_dir(
    target_dir: Path,
    bundle: dict,
    k4_priors: dict,
    land: dict,
    ladder_res: dict,
    site_rows: List[dict],
    pair_rows: List[dict],
    *,
    models: Optional[dict] = None,
    provenance_extra: Optional[dict] = None,
    run_id: Optional[str] = None,
) -> dict:
    """Write summary.json, tree.nwk, sites.csv, epistatic_pairs.csv, and v2 landscape.npz into `target_dir`."""
    from . import __version__ as pkg_version

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    rid = run_id or uuid.uuid4().hex[:12]

    m_max_val = float(models["m_max"]) if (models and "m_max" in models) else float(land.get("m_max", 15.0))
    calib_dict = (
        {k: float(v) for k, v in models["calib"].items()}
        if (models and "calib" in models)
        else dict(land.get("calib", {}))
    )
    ckpt_path = models.get("checkpoint_path") if models else None

    prov = {
        "run_id": rid,
        "package_version": pkg_version,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fasta_path": bundle.get("fasta_path"),
        "fasta_sha256": _sha256_file(bundle.get("fasta_path")),
        "tree_path": bundle.get("tree_path"),
        "tree_sha256": _sha256_file(bundle.get("tree_path")),
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "ref_taxon_name": bundle.get("ref_taxon_name", land.get("ref_taxon_name")),
        "ref_taxon_idx": int(bundle.get("ref_taxon_idx", land.get("ref_taxon_idx", 0))),
        "ref_imputed_count": int(land.get("ref_imputed_count", 0)),
        "raw_fasta_taxa_count": bundle.get("raw_fasta_taxa_count"),
        "raw_tree_taxa_count": bundle.get("raw_tree_taxa_count"),
        "dropped_fasta_taxa": bundle.get("dropped_fasta_taxa", []),
        "dropped_tree_taxa": bundle.get("dropped_tree_taxa", []),
        "ambiguous_triplets_masked": bundle.get("ambiguous_triplets_masked", 0),
        "gap_triplets_count": bundle.get("gap_triplets_count", 0),
        "distance_diagnostics": bundle.get("distance_diagnostics"),
        "m_max": m_max_val,
    }
    if provenance_extra:
        prov.update(provenance_extra)

    from .rung5 import compute_provenance_contract

    prov_contract = compute_provenance_contract(
        bundle["enc_codons"],
        bundle["dist_mat"],
        {"m_max": m_max_val, "schema": SUMMARY_SCHEMA, "rung4b": bool(land.get("rung4b_meta", {}).get("rung4b_active", False))},
        model_revision=str(prov.get("checkpoint_sha256") or pkg_version),
    ).to_dict()

    summary_doc = {
        "schema": SUMMARY_SCHEMA,
        "run_id": rid,
        "gene_id": ladder_res["gene_id"],
        "L_codons": ladder_res["L_codons"],
        "N_taxa": ladder_res["N_taxa"],
        "n_observed_codons": ladder_res["n_observed_codons"],
        "tree_source": ladder_res["tree_source"],
        "stripped_terminal_stop": bundle["stripped_terminal_stop"],
        "internal_stop_triplets_masked": bundle["internal_stop_triplets_masked"],
        "ambiguous_triplets_masked": bundle.get("ambiguous_triplets_masked", 0),
        "runtime_sec": ladder_res["runtime_sec"],
        "stage_timings_sec": prov.get("stage_timings_sec", {"evaluate_ladder_sec": ladder_res["runtime_sec"]}),
        "provenance": prov,
        "provenance_contract": prov_contract,
        "rungs": ladder_res["rungs"],
        "top_10_epistatic_pairs": pair_rows[:10],
    }
    if land.get("rung4b_meta", {}).get("rung4b_active"):
        summary_doc["rung4b_conserved_contact"] = land["rung4b_meta"]
    (target_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2, allow_nan=False), encoding="utf-8")
    (target_dir / "tree.nwk").write_text(bundle["newick"] + "\n", encoding="utf-8")

    if site_rows:
        with open(target_dir / "sites.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(site_rows[0].keys()))
            writer.writeheader()
            writer.writerows(site_rows)

    with open(target_dir / "epistatic_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EPISTATIC_PAIR_COLUMNS)
        writer.writeheader()
        writer.writerows(pair_rows)

    act_pairs = sorted((i, j) for (i, j) in land["pair_map"].keys() if i < j)
    j_src = np.array([i for i, _ in act_pairs], dtype=np.int32)
    j_dst = np.array([j for _, j in act_pairs], dtype=np.int32)
    j_mats = (
        np.stack([land["pair_map"][(i, j)] for i, j in act_pairs], axis=0).astype(np.float32)
        if act_pairs
        else np.zeros((0, 20, 20), dtype=np.float32)
    )
    alpha_sym_arr = (
        np.stack([land["alpha_sym_map"][(i, j)] for i, j in act_pairs], axis=0).astype(np.float64)
        if (act_pairs and "alpha_sym_map" in land)
        else np.zeros((len(act_pairs), 4), dtype=np.float64)
    )
    edge_meta_arr = (
        np.stack([land["edge_meta_map"][(i, j)] for i, j in act_pairs], axis=0).astype(np.float32)
        if (act_pairs and "edge_meta_map" in land)
        else np.zeros((len(act_pairs), 6), dtype=np.float32)
    )
    called_set = land.get("called_support_edges")
    called_support_arr = np.array(
        [True if called_set is None else ((i, j) in called_set) for i, j in act_pairs], dtype=bool
    )
    sup_src_map = land.get("edge_support_source", {})
    support_source_arr = np.array(
        [str(sup_src_map.get((i, j), "rung4a_phylo_sparsej")) for i, j in act_pairs], dtype="<U32"
    )
    base_pm = land.get("base_pair_map", {})
    base_pairs = sorted((i, j) for (i, j) in base_pm.keys() if i < j)
    j4a_src = np.array([i for i, _ in base_pairs], dtype=np.int32)
    j4a_dst = np.array([j for _, j in base_pairs], dtype=np.int32)
    j4a_mats = (
        np.stack([base_pm[(i, j)] for i, j in base_pairs], axis=0).astype(np.float32)
        if base_pairs
        else np.zeros((0, 20, 20), dtype=np.float32)
    )

    np.savez_compressed(
        target_dir / "landscape.npz",
        artifact_schema=np.array(LANDSCAPE_NPZ_SCHEMA),
        gene_id=np.array(str(bundle["gene_id"])),
        tree_source=np.array(str(bundle.get("tree_source", "user_newick"))),
        taxa=np.array(bundle["taxa"]),
        ref_taxon_name=np.array(str(bundle.get("ref_taxon_name", bundle["taxa"][0]))),
        ref_taxon_idx=np.array(int(bundle.get("ref_taxon_idx", 0)), dtype=np.int32),
        newick=np.array(bundle["newick"]),
        enc_codons=bundle["enc_codons"].astype(np.int16),
        enc_aas=bundle["enc_aas"].astype(np.int16),
        orig_codon_pos_1based=bundle["orig_codon_pos_1based"].astype(np.int32),
        stripped_terminal_stop=np.array(bool(bundle.get("stripped_terminal_stop", False))),
        internal_stop_triplets_masked=np.array(int(bundle.get("internal_stop_triplets_masked", 0)), dtype=np.int32),
        ambiguous_triplets_masked=np.array(int(bundle.get("ambiguous_triplets_masked", 0)), dtype=np.int32),
        dist_mat=bundle["dist_mat"].astype(np.float64),
        m_max=np.array(m_max_val, dtype=np.float64),
        calib_json=np.array(json.dumps(calib_dict, sort_keys=True)),
        pi_pos=land["pi_pos"].astype(np.float64),
        pi_cf=land["pi_cf"].astype(np.float64),
        pi_aa=land["pi_aa"].astype(np.float64),
        Q_syn=land["Q_syn"].astype(np.float64),
        Q_nsyn=land["Q_nsyn"].astype(np.float64),
        f_esm=k4_priors["f_esm"].astype(np.float32),
        sigma_esm=k4_priors["sigma_esm"].astype(np.float32),
        w_esm=land["w_esm"].astype(np.float32),
        w_r3=land["w_r3"].astype(np.float64),
        t_eff=land["t_eff"].astype(np.float64),
        rho_i=land["rho_i"].astype(np.float64),
        w_r4_unary=land["w_r4_unary"].astype(np.float64),
        w_eff_medoid=land["w_eff_medoid"].astype(np.float64),
        alpha_r3=land["alpha_r3"].astype(np.float64),
        omega_r3=land["omega_r3"].astype(np.float64),
        beta_i=land["beta_i"].astype(np.float64),
        eta_i=land["eta_i"].astype(np.float64),
        pi_site=land["pi_site"].astype(np.float64),
        u_fac=land["u_fac"].astype(np.float64),
        ref_raw_aa=land["ref_raw_aa"].astype(np.int16),
        ref_imputed_mask=land["ref_imputed_mask"].astype(bool),
        ref_complete_aa=land["ref_complete_aa"].astype(np.int16),
        c_r3=np.array(ladder_res["c_r3"], dtype=np.float64),
        c_r4=np.array(ladder_res["c_r4"], dtype=np.float64),
        j_src=j_src,
        j_dst=j_dst,
        j_mats=j_mats,
        alpha_sym_arr=alpha_sym_arr,
        edge_meta_arr=edge_meta_arr,
        called_support_arr=called_support_arr,
        support_source_arr=support_source_arr,
        j4a_src=j4a_src,
        j4a_dst=j4a_dst,
        j4a_mats=j4a_mats,
    )
    return summary_doc


def _commit_staged_directory(
    staging_dir: Path,
    out_dir: Path,
    run_id: str,
    extra_staged_moves: Optional[List[Tuple[Path, Path]]] = None,
):
    """Atomically move staged files into destination(s) and publish `run_manifest.json` last."""
    moves: List[Tuple[Path, Path]] = []
    for p in sorted(staging_dir.iterdir()):
        if p.name.startswith("_external_"):
            continue
        moves.append((p, out_dir / p.name))
    if extra_staged_moves:
        moves.extend(extra_staged_moves)

    artifact_hashes: Dict[str, str] = {}
    for src_p, dst_p in moves:
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        h_val = _sha256_file(src_p)
        if h_val is None:
            raise RuntimeError(f"Missing staged artifact {src_p} before commit.")
        artifact_hashes[str(dst_p.name if dst_p.parent == out_dir else dst_p)] = h_val

    for src_p, dst_p in moves:
        os.replace(src_p, dst_p)

    manifest = {
        "schema": "hyphaeon_gen_run_manifest_v1",
        "status": "complete",
        "run_id": run_id,
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifacts_sha256": artifact_hashes,
    }
    tmp_manifest = out_dir / f".tmp_manifest_{run_id}.json"
    try:
        tmp_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp_manifest, out_dir / "run_manifest.json")
    finally:
        if tmp_manifest.exists():
            tmp_manifest.unlink(missing_ok=True)


def save_landscape_artifact(
    out_dir: Path,
    bundle: dict,
    k4_priors: dict,
    land: dict,
    ladder_res: dict,
    site_rows: List[dict],
    pair_rows: List[dict],
    *,
    models: Optional[dict] = None,
    provenance_extra: Optional[dict] = None,
):
    """Atomically stage and publish summary.json, sites.csv, epistatic_pairs.csv, tree.nwk, landscape.npz, and run_manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    staging_dir = out_dir / f".staging_{os.getpid()}_{run_id}"
    try:
        _write_landscape_files_to_dir(
            staging_dir,
            bundle,
            k4_priors,
            land,
            ladder_res,
            site_rows,
            pair_rows,
            models=models,
            provenance_extra=provenance_extra,
            run_id=run_id,
        )
        _commit_staged_directory(staging_dir, out_dir, run_id)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def export_hyphy3_landscape_json(
    out_json_path: Path,
    bundle: dict,
    land: dict,
    models: dict,
    c_r3: Optional[float] = None,
    c_r4: Optional[float] = None,
):
    """Atomically export compact C++20 `hyphy3_landscape_v1` JSON schema."""
    missing_keys = [k for k in ("u_fac", "alpha_sym_map", "edge_meta_map", "pi_pos", "w_esm", "w_eff_medoid", "beta_i", "eta_i") if k not in land]
    if missing_keys:
        raise ValueError(
            f"Cannot export hyphy3_landscape_v1 from incomplete legacy landscape dict (missing {missing_keys})."
        )
    act_pairs = sorted((i, j) for (i, j) in land["pair_map"].keys() if i < j)
    edges_payload = []
    for i, j in act_pairs:
        jm = land["pair_map"][(i, j)]
        asym = land["alpha_sym_map"][(i, j)]
        ef = land["edge_meta_map"].get((i, j), np.zeros(6, dtype=np.float32))
        edges_payload.append(
            {
                "i": int(i),
                "j": int(j),
                "codon_i_1based": int(bundle["orig_codon_pos_1based"][i]),
                "codon_j_1based": int(bundle["orig_codon_pos_1based"][j]),
                "frobenius": round(float(np.linalg.norm(jm)), 7),
                "esm2_contact": round(float(ef[0]), 5),
                "aeon_coevo_z": round(float(ef[3]) * 5.0, 4),
                "phylo_coevo_z": round(float(ef[4]) * 5.0, 4),
                "alpha_sym": [round(float(v), 8) for v in asym.tolist()],
            }
        )

    cal_src = models.get("calib", land.get("calib", {}))
    m_max_val = float(models.get("m_max", land.get("m_max", 15.0)))
    default_ct = float(cal_src.get("c_tree", 1.0))
    c3_val = float(c_r3 if c_r3 is not None else default_ct)
    c4_val = float(c_r4 if c_r4 is not None else default_ct)

    ref_aa_str = "".join(AA_ORDER[int(a)] for a in land["ref_complete_aa"])
    doc = {
        "schema": "hyphy3_landscape_v1",
        "compatible_site_priors_schema": "hyphy3_site_priors_v1",
        "model_name": "hyphaeon_gen_v4_sparsej",
        "aa_alphabet": AA_ORDER,
        "sense_codons": SENSE_CODONS,
        "gene_id": bundle.get("gene_id", "unknown_gene"),
        "num_sites": int(land["L_core"]),
        "num_taxa": int(len(bundle["taxa"])),
        "rank": int(land["u_fac"].shape[1]),
        "orig_codon_pos_1based": [int(x) for x in bundle["orig_codon_pos_1based"].tolist()],
        "reference_taxon": bundle.get("ref_taxon_name", bundle["taxa"][int(bundle.get("ref_taxon_idx", 0))]),
        "reference_sequence_aa": ref_aa_str,
        "reference_imputed_positions_1based": [
            int(bundle["orig_codon_pos_1based"][idx])
            for idx in np.nonzero(land.get("ref_imputed_mask", np.zeros(land["L_core"], dtype=bool)))[0].tolist()
        ],
        "calib": {k: float(v) for k, v in cal_src.items()},
        "m_max": m_max_val,
        "c_tree_r3": c3_val,
        "c_tree_r4": c4_val,
        "c_tree_bridge_eval": c3_val,
        "c_tree_r4_role": "medoid_context_site_independent_proxy",
        "pi_pos_3x4_TCAG": [[round(float(v), 10) for v in row] for row in land["pi_pos"].tolist()],
        "pi_cf_61": [round(float(v), 10) for v in land["pi_cf"].tolist()],
        "log_potentials": [[round(float(v), 7) for v in row] for row in land["w_r3"].tolist()],
        "w_esm": [[round(float(v), 7) for v in row] for row in land["w_esm"].tolist()],
        "w_r3": [[round(float(v), 7) for v in row] for row in land["w_r3"].tolist()],
        "rho_i": [round(float(v), 7) for v in land["rho_i"].tolist()],
        "w_r4_unary": [[round(float(v), 7) for v in row] for row in land["w_r4_unary"].tolist()],
        "w_eff_medoid": [[round(float(v), 7) for v in row] for row in land["w_eff_medoid"].tolist()],
        "alpha_r3": [round(float(v), 7) for v in land["alpha_r3"].tolist()],
        "omega_r3": [round(float(v), 7) for v in land["omega_r3"].tolist()],
        "gamma_prior_weight": [round(float(v), 7) for v in land["beta_i"].tolist()],
        "eta_evidence_gate": [round(float(v), 7) for v in land["eta_i"].tolist()],
        "pi_site_20": [[round(float(v), 7) for v in row] for row in land["pi_site"].tolist()],
        "u_fac_LxRx20": [
            [[round(float(v), 8) for v in r_vec] for r_vec in site_u]
            for site_u in land["u_fac"].tolist()
        ],
        "num_active_undir_edges": len(edges_payload),
        "active_edges": edges_payload,
    }
    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_{out_p.name}"
    try:
        tmp_p.write_text(json.dumps(doc, allow_nan=False), encoding="utf-8")
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)


def load_saved_landscape(landscape_npz_path: str) -> Tuple[dict, dict, float, float]:
    """Reload and strictly validate a saved `landscape.npz` into `(bundle, land, c_r3, c_r4)`."""
    with np.load(landscape_npz_path, allow_pickle=False) as z:
        files = set(z.files)
        req_keys = {
            "taxa",
            "newick",
            "enc_codons",
            "enc_aas",
            "orig_codon_pos_1based",
            "dist_mat",
            "pi_cf",
            "Q_syn",
            "Q_nsyn",
            "w_r3",
            "rho_i",
            "w_r4_unary",
            "alpha_r3",
            "omega_r3",
            "pi_site",
            "ref_complete_aa",
            "c_r3",
            "c_r4",
            "j_src",
            "j_dst",
            "j_mats",
        }
        missing = req_keys - files
        if missing:
            raise ValueError(f"Saved landscape archive is missing required arrays: {sorted(missing)}.")

        taxa = [str(x) for x in z["taxa"].tolist()]
        N = len(taxa)
        if N < 1 or len(set(taxa)) != N:
            raise ValueError("Saved landscape archive has empty or duplicate taxa.")

        nwk = str(z["newick"].item())
        root = parse_newick(nwk)

        w_r3 = z["w_r3"].astype(np.float64)
        if w_r3.ndim != 2 or w_r3.shape[1] != 20 or w_r3.shape[0] < 1:
            raise ValueError(f"Invalid w_r3 shape {w_r3.shape}; expected (L>=1, 20).")
        L = int(w_r3.shape[0])

        enc_codons = z["enc_codons"].astype(np.int64)
        enc_aas = z["enc_aas"].astype(np.int64)
        orig_pos = z["orig_codon_pos_1based"].astype(np.int64)
        dist_mat = z["dist_mat"].astype(np.float64)
        pi_cf = z["pi_cf"].astype(np.float64)
        Q_syn = z["Q_syn"].astype(np.float64)
        Q_nsyn = z["Q_nsyn"].astype(np.float64)
        rho_i = z["rho_i"].astype(np.float64)
        w_r4_unary = z["w_r4_unary"].astype(np.float64)
        alpha_r3 = z["alpha_r3"].astype(np.float64)
        omega_r3 = z["omega_r3"].astype(np.float64)
        pi_site = z["pi_site"].astype(np.float64)
        ref_complete_aa = z["ref_complete_aa"].astype(np.int64)

        if (
            enc_codons.shape != (L, N)
            or enc_aas.shape != (L, N)
            or orig_pos.shape != (L,)
            or dist_mat.shape != (N, N)
            or pi_cf.shape != (61,)
            or Q_syn.shape != (61, 61)
            or Q_nsyn.shape != (61, 61)
            or rho_i.shape != (L,)
            or w_r4_unary.shape != (L, 20)
            or alpha_r3.shape != (L,)
            or omega_r3.shape != (L,)
            or pi_site.shape != (L, 20)
            or ref_complete_aa.shape != (L,)
        ):
            raise ValueError("Incompatible array dimensions in saved landscape archive.")

        if np.any(orig_pos < 1) or len(set(orig_pos.tolist())) != L:
            raise ValueError("Invalid or duplicate orig_codon_pos_1based in saved landscape archive.")
        if np.any((ref_complete_aa < 0) | (ref_complete_aa >= 20)):
            raise ValueError("Out-of-range amino-acid indices in ref_complete_aa.")

        j_src = z["j_src"].astype(np.int64)
        j_dst = z["j_dst"].astype(np.int64)
        j_mats = z["j_mats"].astype(np.float64)
        if j_src.ndim != 1 or j_dst.ndim != 1 or j_src.shape != j_dst.shape:
            raise ValueError(f"Mismatched edge index shapes: j_src={j_src.shape}, j_dst={j_dst.shape}.")
        E_act = int(j_src.size)
        if j_mats.ndim != 3 or j_mats.shape != (E_act, 20, 20):
            raise ValueError(
                f"Mismatched edge matrix array shape: expected ({E_act}, 20, 20) to match j_src length {E_act}, got {j_mats.shape}."
            )

        c_r3 = float(z["c_r3"])
        c_r4 = float(z["c_r4"])
        m_max_val = float(z["m_max"]) if "m_max" in files else 15.0
        m_max_prov = "persisted" if "m_max" in files else "legacy_default_assumed"

        for arr_name, arr in (
            ("dist_mat", dist_mat),
            ("pi_cf", pi_cf),
            ("Q_syn", Q_syn),
            ("Q_nsyn", Q_nsyn),
            ("w_r3", w_r3),
            ("rho_i", rho_i),
            ("w_r4_unary", w_r4_unary),
            ("alpha_r3", alpha_r3),
            ("omega_r3", omega_r3),
            ("pi_site", pi_site),
            ("j_mats", j_mats),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in '{arr_name}' of saved landscape archive.")
        if not (math.isfinite(c_r3) and c_r3 > 0.0 and math.isfinite(c_r4) and c_r4 > 0.0 and math.isfinite(m_max_val) and m_max_val > 0.0):
            raise ValueError("Invalid non-positive or non-finite scalar scale/m_max in saved landscape archive.")

        nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
        pair_map: Dict[Tuple[int, int], np.ndarray] = {}
        seen_edges = set()
        for idx_e in range(E_act):
            i = int(j_src[idx_e])
            j = int(j_dst[idx_e])
            if not (0 <= i < j < L):
                raise ValueError(f"Invalid active edge ({i}, {j}) in saved landscape archive for L={L}.")
            if (i, j) in seen_edges:
                raise ValueError(f"Duplicate active edge ({i}, {j}) in saved landscape archive.")
            seen_edges.add((i, j))
            J_sym = j_mats[idx_e]
            nbrs[i].append((j, J_sym))
            nbrs[j].append((i, J_sym.T))
            pair_map[(i, j)] = J_sym
            pair_map[(j, i)] = J_sym.T

        ref_idx = int(z["ref_taxon_idx"]) if "ref_taxon_idx" in files else 0
        ref_name = str(z["ref_taxon_name"].item()) if "ref_taxon_name" in files else taxa[ref_idx]
        ref_raw_aa = z["ref_raw_aa"].astype(np.int64) if "ref_raw_aa" in files else enc_aas[:, ref_idx].copy()
        ref_imp_mask = (
            z["ref_imputed_mask"].astype(bool) if "ref_imputed_mask" in files else (ref_raw_aa >= 20)
        )

        tree_spec = compile_tree_node_to_level_tree(root, taxa)
        bundle = {
            "gene_id": str(z["gene_id"].item()) if "gene_id" in files else Path(landscape_npz_path).stem,
            "tree_source": str(z["tree_source"].item()) if "tree_source" in files else "saved_npz",
            "taxa": taxa,
            "ref_taxon_name": ref_name,
            "ref_taxon_idx": ref_idx,
            "newick": nwk,
            "tree_root": root,
            "tree_spec": tree_spec,
            "enc_codons": enc_codons,
            "enc_aas": enc_aas,
            "orig_codon_pos_1based": orig_pos,
            "stripped_terminal_stop": bool(z["stripped_terminal_stop"]) if "stripped_terminal_stop" in files else False,
            "internal_stop_triplets_masked": int(z["internal_stop_triplets_masked"]) if "internal_stop_triplets_masked" in files else 0,
            "ambiguous_triplets_masked": int(z["ambiguous_triplets_masked"]) if "ambiguous_triplets_masked" in files else 0,
            "dist_mat": dist_mat,
        }
        land = {
            "L_core": L,
            "m_max": m_max_val,
            "m_max_provenance": m_max_prov,
            "pi_cf": pi_cf,
            "Q_syn": Q_syn,
            "Q_nsyn": Q_nsyn,
            "w_r3": w_r3,
            "rho_i": rho_i,
            "w_r4_unary": w_r4_unary,
            "alpha_r3": alpha_r3,
            "omega_r3": omega_r3,
            "pi_site": pi_site,
            "ref_taxon_name": ref_name,
            "ref_taxon_idx": ref_idx,
            "ref_raw_aa": ref_raw_aa,
            "ref_imputed_mask": ref_imp_mask,
            "ref_imputed_count": int(np.sum(ref_imp_mask)),
            "ref_complete_aa": ref_complete_aa,
            "nbrs": nbrs,
            "pair_map": pair_map,
        }
        # Restore optional v2 fields for full table/JSON round-trip
        for opt_arr in ("pi_pos", "pi_aa", "f_esm", "sigma_esm", "w_esm", "t_eff", "w_eff_medoid", "beta_i", "eta_i", "u_fac"):
            if opt_arr in files:
                land[opt_arr] = z[opt_arr].astype(np.float64)
        if "calib_json" in files:
            land["calib"] = json.loads(str(z["calib_json"].item()))
        if "alpha_sym_arr" in files and z["alpha_sym_arr"].shape == (E_act, 4):
            asym_arr = z["alpha_sym_arr"].astype(np.float64)
            land["alpha_sym_map"] = {(int(j_src[e]), int(j_dst[e])): asym_arr[e] for e in range(E_act)}
        if "edge_meta_arr" in files and z["edge_meta_arr"].shape == (E_act, 6):
            em_arr = z["edge_meta_arr"].astype(np.float32)
            land["edge_meta_map"] = {(int(j_src[e]), int(j_dst[e])): em_arr[e] for e in range(E_act)}
        if "called_support_arr" in files and z["called_support_arr"].shape == (E_act,):
            cs_arr = z["called_support_arr"].astype(bool)
            land["called_support_edges"] = {(int(j_src[e]), int(j_dst[e])) for e in range(E_act) if bool(cs_arr[e])}
        if "support_source_arr" in files and z["support_source_arr"].shape == (E_act,):
            ss_arr = [str(x) for x in z["support_source_arr"].tolist()]
            land["edge_support_source"] = {(int(j_src[e]), int(j_dst[e])): ss_arr[e] for e in range(E_act)}
        if {"j4a_src", "j4a_dst", "j4a_mats"} <= files:
            b_src = z["j4a_src"].astype(np.int64)
            b_dst = z["j4a_dst"].astype(np.int64)
            b_mats = z["j4a_mats"].astype(np.float64)
            if b_src.ndim == 1 and b_src.shape == b_dst.shape and b_mats.shape == (int(b_src.size), 20, 20):
                bpm: Dict[Tuple[int, int], np.ndarray] = {}
                for eb_i in range(int(b_src.size)):
                    ui, vi = int(b_src[eb_i]), int(b_dst[eb_i])
                    bpm[(ui, vi)] = b_mats[eb_i]
                    bpm[(vi, ui)] = b_mats[eb_i].T
                land["base_pair_map"] = bpm
        land["enc_aas"] = enc_aas
        land["enc_codons"] = enc_codons
        land["dist_mat"] = dist_mat

    return bundle, land, c_r3, c_r4
