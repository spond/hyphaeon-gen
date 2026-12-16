"""End-to-end HyphAeon-Gen v4 (Sparse-J) inference, 6-rung evolutionary ladder, epistasis ranking,
forward coupled Gillespie simulation, de novo Boltzmann sampling, and multi-mutant Delta E scoring.
"""

import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp as scipy_logsumexp
from scipy.stats import chi2, fisher_exact

from . import aeon_backbone as aeon_model
from .esm2_priors import extract_k4_esm2_and_graph
from .primitives import (
    AA_ORDER,
    AA_TO_IDX,
    CODON_TO_AA,
    CODON_TO_AA_NP,
    CODON_TO_AA_ONEHOT,
    CODON_TO_IDX,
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

STOP_CODONS = {"TAA", "TAG", "TGA"}
GAP_CODON = 64
GAP_AA = 20


def default_checkpoint_path() -> Path:
    """Locate the bundled locked HyphAeon-Gen v4 Sparse-J checkpoint."""
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir.parent.parent / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt",
        pkg_dir / "checkpoints" / "hyphaeon_gen_v4_sparsej.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not locate hyphaeon_gen_v4_sparsej.pt; pass --checkpoint explicitly."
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
    __slots__ = ("name", "length", "children", "parent")

    def __init__(self, name: str = "", length: float = 0.0):
        self.name = name
        self.length = length
        self.children: List["TreeNode"] = []
        self.parent: Optional["TreeNode"] = None


def parse_newick(newick: str) -> TreeNode:
    """Parse binary or multifurcating Newick strings (supporting Beast/NHX [...] comments & internal supports)."""
    s = re.sub(r"\[[^\]]*\]", "", newick).strip()
    if s.endswith(";"):
        s = s[:-1].strip()
    root = TreeNode()
    stack: List[TreeNode] = []
    curr = root
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "(":
            child = TreeNode()
            child.parent = curr
            curr.children.append(child)
            stack.append(curr)
            curr = child
            i += 1
        elif ch == ",":
            parent = stack[-1]
            sib = TreeNode()
            sib.parent = parent
            parent.children.append(sib)
            curr = sib
            i += 1
        elif ch == ")":
            curr = stack.pop()
            i += 1
        elif ch == ":":
            i += 1
            j = i
            while j < n and s[j] not in ",()":
                j += 1
            tok = s[i:j].strip()
            try:
                curr.length = max(0.0, float(tok))
            except ValueError:
                curr.length = 0.0
            i = j
        elif ch in ("'", '"'):
            quote = ch
            i += 1
            j = i
            while j < n and s[j] != quote:
                j += 1
            curr.name = s[i:j]
            i = min(j + 1, n)
        elif ch in " \t\r\n":
            i += 1
        else:
            j = i
            while j < n and s[j] not in ":,()":
                j += 1
            curr.name = s[i:j].strip().strip("'\"")
            i = j
    return root


def tree_to_newick(node: TreeNode) -> str:
    def _fmt(u: TreeNode, is_root: bool = False) -> str:
        if not u.children:
            return f"{u.name}:{u.length:.6f}"
        inner = ",".join(_fmt(c, False) for c in u.children)
        if is_root:
            return f"({inner});"
        return f"({inner}):{u.length:.6f}"

    return _fmt(node, is_root=True)


def prune_tree_to_taxa(root: TreeNode, keep_set: set) -> Optional[TreeNode]:
    """Prune a Newick tree to `keep_set` leaves, collapsing degree-1 internal nodes while summing branch lengths."""
    if not root.children:
        if root.name in keep_set:
            leaf = TreeNode(name=root.name, length=root.length)
            return leaf
        return None
    kept_ch = []
    for c in root.children:
        pc = prune_tree_to_taxa(c, keep_set)
        if pc is not None:
            kept_ch.append(pc)
    if not kept_ch:
        return None
    if len(kept_ch) == 1:
        only = kept_ch[0]
        only.length += root.length
        return only
    out = TreeNode(name=root.name, length=root.length)
    for kc in kept_ch:
        kc.parent = out
        out.children.append(kc)
    return out


def compute_patristic_matrix(root: TreeNode, taxa_order: List[str]) -> np.ndarray:
    """Exact pairwise patristic tree distances D[i, j] in O(N^2) via root-ancestor paths."""
    leaves: Dict[str, TreeNode] = {}
    depths: Dict[int, float] = {}

    def _dfs(u: TreeNode, d_acc: float):
        depths[id(u)] = d_acc
        if not u.children:
            leaves[u.name] = u
        for c in u.children:
            c.parent = u
            _dfs(c, d_acc + float(c.length))

    root.parent = None
    _dfs(root, 0.0)

    anc_chains: List[Dict[int, float]] = []
    leaf_depths = np.zeros(len(taxa_order), dtype=np.float64)
    for ti, tname in enumerate(taxa_order):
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
    """Compile binary or multifurcating TreeNode into balanced binary compile_level_tree spec."""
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

    def convert(u: TreeNode) -> Tuple[int, float]:
        if not u.children:
            assert u.name in taxon_to_idx, f"Unknown leaf in tree: {u.name}"
            return taxon_to_idx[u.name], float(u.length)
        conv_ch = [convert(c) for c in u.children]
        if len(conv_ch) == 1:
            cid, clen = conv_ch[0]
            return cid, clen + float(u.length)
        uid, _ = merge_balanced(conv_ch)
        return uid, float(u.length)

    root_id, _ = convert(raw_root)
    return compile_level_tree(root_id, children_map, n_leaves, next_id[0])


def read_codon_fasta(fasta_path: str, strip_all_gap_cols: bool = True) -> dict:
    """Read an aligned coding nucleotide FASTA (DNA/RNA) into [L, N] enc_codons and enc_aas."""
    records: List[Tuple[str, str]] = []
    cur_name: Optional[str] = None
    cur_chunks: List[str] = []
    with open(fasta_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    records.append((cur_name, "".join(cur_chunks)))
                header = line[1:].strip()
                cur_name = header.split()[0]
                cur_chunks = []
            else:
                cur_chunks.append(re.sub(r"\s+", "", line))
    if cur_name is not None:
        records.append((cur_name, "".join(cur_chunks)))

    if len(records) < 4:
        raise ValueError(f"Expected at least 4 aligned coding sequences in {fasta_path}, got {len(records)}.")

    # Deduplicate identical headers if needed
    seen_names: Dict[str, int] = {}
    taxa: List[str] = []
    seqs: List[str] = []
    for name, seq in records:
        if name in seen_names:
            seen_names[name] += 1
            name = f"{name}_dup{seen_names[name]}"
        else:
            seen_names[name] = 1
        taxa.append(name)
        seqs.append(seq.upper().replace("U", "T"))

    lengths = {len(s) for s in seqs}
    if len(lengths) != 1:
        raise ValueError(f"FASTA sequences are not aligned to equal nucleotide length: {sorted(lengths)}")
    nt_len = next(iter(lengths))
    if nt_len % 3 != 0:
        raise ValueError(
            f"Aligned nucleotide length ({nt_len}) is not divisible by 3. Provide an in-frame codon alignment."
        )

    n_cod_raw = nt_len // 3
    N = len(taxa)
    enc_cod = np.full((n_cod_raw, N), GAP_CODON, dtype=np.int64)
    enc_aa = np.full((n_cod_raw, N), GAP_AA, dtype=np.int64)
    stop_counts = np.zeros(n_cod_raw, dtype=np.int64)
    internal_stops = 0

    for ti, s in enumerate(seqs):
        for c in range(n_cod_raw):
            tri = s[3 * c : 3 * c + 3]
            ci = CODON_TO_IDX.get(tri)
            if ci is not None:
                enc_cod[c, ti] = ci
                enc_aa[c, ti] = AA_TO_IDX[CODON_TO_AA[tri]]
            elif tri in STOP_CODONS:
                stop_counts[c] += 1

    # Strip terminal stop codon column if final codon is predominantly stop codons
    keep_cols = np.ones(n_cod_raw, dtype=bool)
    stripped_terminal_stop = False
    if n_cod_raw > 1 and stop_counts[-1] > 0 and enc_cod[-1].min() == GAP_CODON:
        keep_cols[-1] = False
        stripped_terminal_stop = True

    internal_stops = int(stop_counts[keep_cols].sum())
    if strip_all_gap_cols:
        has_sense = np.any(enc_cod < 61, axis=1)
        keep_cols = keep_cols & has_sense

    orig_pos_1based = (np.nonzero(keep_cols)[0] + 1).astype(np.int64)
    enc_cod = enc_cod[keep_cols]
    enc_aa = enc_aa[keep_cols]

    return {
        "taxa": taxa,
        "enc_codons": enc_cod,
        "enc_aas": enc_aa,
        "orig_codon_pos_1based": orig_pos_1based,
        "stripped_terminal_stop": stripped_terminal_stop,
        "internal_stop_triplets_masked": internal_stops,
    }


def compute_pairwise_codon_distances(enc_codons: np.ndarray) -> np.ndarray:
    """Compute symmetric pairwise nucleotide p-distance matrix (JC69-corrected) across sense codons."""
    from .primitives import CODON_NUC

    L, N = enc_codons.shape
    valid = enc_codons < 61
    safe_c = np.where(valid, enc_codons, 0)
    nucs = CODON_NUC[safe_c]  # [L, N, 3]

    D = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        vi = valid[:, i]
        ni = nucs[:, i, :]
        for j in range(i + 1, N):
            v_both = vi & valid[:, j]
            n_sites = int(v_both.sum())
            if n_sites == 0:
                d_jc = 0.5
            else:
                diffs = float(np.sum(ni[v_both] != nucs[v_both, j, :]))
                p = min(diffs / float(3 * n_sites), 0.72)
                d_jc = max(1e-5, -0.75 * math.log(max(1.0 - (4.0 / 3.0) * p, 1e-6)))
            D[i, j] = D[j, i] = d_jc
    return D


def build_tree_node_from_children_map(
    root_id: int,
    children_map: Dict[int, List[Tuple[int, float]]],
    taxa: List[str],
) -> TreeNode:
    n_leaves = len(taxa)

    def _build(uid: int, blen: float) -> TreeNode:
        if uid < n_leaves:
            return TreeNode(name=taxa[uid], length=blen)
        node = TreeNode(name="", length=blen)
        for cid, clen in children_map[uid]:
            ch = _build(cid, clen)
            ch.parent = node
            node.children.append(ch)
        return node

    return _build(root_id, 0.0)


def prepare_alignment_bundle(
    fasta_path: str,
    tree_path: Optional[str] = None,
    gene_id: Optional[str] = None,
) -> dict:
    """Load FASTA + optional Newick tree (or recover deterministic Saitou-Nei NJ tree) into a clean bundle."""
    aln = read_codon_fasta(fasta_path)
    taxa = list(aln["taxa"])
    enc_cod = aln["enc_codons"]
    enc_aa = aln["enc_aas"]
    orig_pos = aln["orig_codon_pos_1based"]
    gid = gene_id or Path(fasta_path).stem

    if tree_path is not None:
        nwk_raw = Path(tree_path).read_text(encoding="utf-8").strip()
        raw_root = parse_newick(nwk_raw)

        tree_leaves = set()

        def _collect(u: TreeNode):
            if not u.children:
                tree_leaves.add(u.name)
            for c in u.children:
                _collect(c)

        _collect(raw_root)
        shared = [t for t in taxa if t in tree_leaves]
        if len(shared) < 4:
            raise ValueError(
                f"Only {len(shared)} taxa match between FASTA ({len(taxa)}) and Newick ({len(tree_leaves)}). "
                f"Check leaf names (example FASTA: {taxa[:3]}, example Newick: {sorted(tree_leaves)[:3]})."
            )
        if len(shared) < len(taxa):
            idx_keep = np.array([taxa.index(t) for t in shared], dtype=np.int64)
            taxa = shared
            enc_cod = enc_cod[:, idx_keep]
            enc_aa = enc_aa[:, idx_keep]
        pruned_root = prune_tree_to_taxa(raw_root, set(taxa))
        assert pruned_root is not None
        pruned_root.length = 0.0
        dist_mat = compute_patristic_matrix(pruned_root, taxa)
        tree_spec = compile_tree_node_to_level_tree(pruned_root, taxa)
        newick_str = tree_to_newick(pruned_root)
        tree_source = "user_newick"
        root_node = pruned_root
    else:
        d_obs = compute_pairwise_codon_distances(enc_cod)
        root_id, children_map, n_nodes = neighbor_joining_from_dist(d_obs, enc_codons=enc_cod)
        tree_spec = compile_level_tree(root_id, children_map, len(taxa), n_nodes)
        root_node = build_tree_node_from_children_map(root_id, children_map, taxa)
        dist_mat = compute_patristic_matrix(root_node, taxa)
        newick_str = tree_to_newick(root_node)
        tree_source = "saitou_nei_nj"

    return {
        "gene_id": gid,
        "taxa": taxa,
        "enc_codons": enc_cod,
        "enc_aas": enc_aa,
        "orig_codon_pos_1based": orig_pos,
        "dist_mat": dist_mat,
        "tree_spec": tree_spec,
        "tree_root": root_node,
        "newick": newick_str,
        "tree_source": tree_source,
        "stripped_terminal_stop": aln["stripped_terminal_stop"],
        "internal_stop_triplets_masked": aln["internal_stop_triplets_masked"],
    }


@torch.no_grad()
def infer_sparsej_landscape(
    bundle: dict,
    k4_priors: dict,
    models: dict,
) -> dict:
    """Infer zero-shot Rung 2a, Rung 3, and Rung 4 Sparse-J parameters on `bundle`."""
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
    assert qmut_db < 1e-13, f"Neutral Q_mut detailed balance violation: {qmut_db}"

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
    ctx_med_bar = np.zeros((L, 20), dtype=np.float64)
    for m_idx in med_idxs:
        m_aa = aas[:, m_idx].copy()
        if np.any(m_aa >= 20):
            m_aa[m_aa >= 20] = np.argmax(pi_site_np[m_aa >= 20], axis=-1)
        for ii in range(L):
            for jj, Jm in nbrs[ii]:
                ctx_med_bar[ii] += Jm[:, int(m_aa[jj])] / float(len(med_idxs))
    w_eff_medoid = w_r4_unary + ctx_med_bar

    ref_raw_aa = aas[:, 0].copy()
    med0_aa = aas[:, med_idxs[0]].copy()
    if np.any(med0_aa >= 20):
        med0_aa[med0_aa >= 20] = np.argmax(pi_site_np[med0_aa >= 20], axis=-1)
    ref_complete_aa = np.where(ref_raw_aa < 20, ref_raw_aa, med0_aa)

    ctx_ref = np.zeros((L, 20), dtype=np.float64)
    for ii in range(L):
        for jj, Jm in nbrs[ii]:
            if ref_raw_aa[jj] < 20:
                ctx_ref[ii] += Jm[:, int(ref_raw_aa[jj])]
    w_loc_ref = w_r4_unary + ctx_ref
    e_wt_ref = float(np.sum(w_r4_unary[np.arange(L), ref_complete_aa])) + sum(
        0.5 * float(Jm[int(ref_complete_aa[ii]), int(ref_complete_aa[jj])])
        for ii in range(L)
        for jj, Jm in nbrs[ii]
    )

    land = {
        "L_core": L,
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
        "alpha_sym_map": alpha_sym_map,
        "edge_meta_map": edge_meta_map,
        "n_orig_undir_edges": n_orig_u,
        "n_undir_edges": n_cand_u,
        "n_active_undir_edges": n_active_undir,
        "active_undir_per_site": n_active_undir / float(max(L, 1)),
        "active_partners_per_site": 2.0 * n_active_undir / float(max(L, 1)),
        "sparse_zero_frac": 1.0 - (n_active_undir / float(max(n_cand_u, 1))),
        "mean_J_fro_active": float(np.mean(j_fros_act)) if j_fros_act else 0.0,
        "mean_rho_all": float(np.mean(rho_i)),
        "mean_rho_coupled": float(np.mean(rho_i[deg_act > 0])) if np.any(deg_act > 0) else 1.0,
        "max_sym_err": max_sym_err,
        "ref_raw_aa": ref_raw_aa,
        "ref_complete_aa": ref_complete_aa,
        "w_loc_ref": w_loc_ref,
        "e_wt_ref": e_wt_ref,
    }
    land["db_61L_err"] = verify_61L_detailed_balance_sparsej(land, m_max=m_max)
    return land


def verify_61L_detailed_balance_sparsej(land: dict, m_max: float = 15.0, seed: int = 2027, n_moves: int = 40) -> float:
    """Verify exact 61^L MultiHit microscopic detailed balance (<1e-12) under Rung 4 Sparse-J."""
    rng = np.random.default_rng(seed)
    L = land["L_core"]
    w_u = land["w_r4_unary"]
    a_v = land["alpha_r3"]
    o_v = land["omega_r3"]
    nbrs = land["nbrs"]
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
    assert max_err < 1e-10, f"61^L detailed balance violation: {max_err}"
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
    """Exact float64 Felsenstein Tree LogL for site-homogeneous Rung 0."""
    Q_off = Q_syn + float(omega_0) * Q_nsyn
    Q_0 = Q_off - np.diag(Q_off.sum(axis=-1))
    sq = np.sqrt(np.maximum(pi_cf, 1e-300))
    isq = 1.0 / sq
    S0 = 0.5 * ((sq[:, None] * Q_0 * isq[None, :]) + (sq[:, None] * Q_0 * isq[None, :]).T)
    evals, evecs = np.linalg.eigh(S0)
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
        msg = np.maximum(back * isq_v, 1e-300)
        acc = msg[:M_h] * msg[M_h:]
        mx = np.maximum(np.max(acc, axis=-1, keepdims=True), 1e-300)
        lik_p = acc / mx
        lsc_p = (
            np.stack([lscs[c] for c in chL], axis=0)
            + np.stack([lscs[c] for c in chR], axis=0)
            + np.log(mx[:, :, 0])
        )
        for idx_m, u in enumerate(nodes_h):
            liks[u] = lik_p[idx_m]
            lscs[u] = lsc_p[idx_m]

    rp = np.maximum(np.sum(liks[tree_spec["root_id"]] * pi_cf[None, :], axis=-1), 1e-300)
    return float(np.sum(np.log(rp) + lscs[tree_spec["root_id"]]))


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
    dev = leaf_1xNxLxK.device
    dt = leaf_1xNxLxK.dtype
    min_floor = 1e-30 if dt == torch.float32 else 1e-300
    n_leaves = tree_spec["n_leaves"]
    n_nodes = tree_spec["n_nodes"]
    root_id = tree_spec["root_id"]
    L, _ = evals.shape

    scaled_evals = evals * alpha_vec.unsqueeze(-1)
    liks = [None] * n_nodes
    lscs = [None] * n_nodes
    for u in range(n_leaves):
        liks[u] = leaf_1xNxLxK[0, u]
        lscs[u] = torch.zeros(L, dtype=dt, device=dev)

    sq_v = sq_t.unsqueeze(0)
    isq_v = isq_t.unsqueeze(0)
    for nodes_h, chL, chR, tL_np, tR_np in tree_spec["levels"]:
        M_h = len(nodes_h)
        E_h = 2 * M_h
        c_all = np.concatenate([chL, chR])
        t_all = torch.tensor(np.concatenate([tL_np, tR_np]) * float(c_tree), dtype=dt, device=dev)
        lik_ch = torch.stack([liks[c] for c in c_all], dim=0)
        V_mat = (lik_ch * sq_v).permute(1, 2, 0).contiguous()
        Vt = torch.bmm(U_T, V_mat)
        exp_tl = torch.exp(scaled_evals.unsqueeze(-1) * t_all.view(1, 1, E_h))
        back = torch.bmm(evecs, Vt * exp_tl).permute(2, 0, 1)
        msg = torch.clamp(isq_v * back, min=min_floor)
        acc = msg[:M_h] * msg[M_h:]
        mx = torch.clamp(acc.max(dim=-1, keepdim=True).values, min=min_floor)
        lik_p = acc / mx
        lsc_p = (
            torch.stack([lscs[c] for c in chL], dim=0)
            + torch.stack([lscs[c] for c in chR], dim=0)
            + torch.log(mx.squeeze(-1))
        )
        for idx_m, u in enumerate(nodes_h):
            liks[u] = lik_p[idx_m]
            lscs[u] = lsc_p[idx_m]

    rp = torch.clamp((liks[root_id] * pi_t).sum(dim=-1), min=min_floor)
    return torch.log(rp) + lscs[root_id]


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

    def eigh_at_omega(om_vec_64: torch.Tensor):
        _, pi_b64, sq64, isq64, S64 = build_reversible_codon_q_and_sym_torch(
            Qs_64, Qn_64, picf_64, w_64, ones_64, om_vec_64, c2a_cpu, m_max=m_max
        )
        if deduplicate_zero_w and float(om_vec_64.max() - om_vec_64.min()) == 0.0:
            ev1, evec1 = torch.linalg.eigh(S64[:1])
            ev64 = torch.clamp(ev1, max=0.0).expand(L, -1)
            evec64 = evec1.expand(L, -1, -1)
        else:
            ev64, evec64 = torch.linalg.eigh(S64)
            ev64 = torch.clamp(ev64, max=0.0)
        ev_d = ev64.to(device=dev, dtype=torch.float32)
        evec_d = evec64.to(device=dev, dtype=torch.float32)
        ut_d = evec_d.transpose(1, 2).contiguous()
        return (
            ev_d,
            evec_d,
            ut_d,
            pi_b64.to(device=dev, dtype=torch.float32),
            sq64.to(device=dev, dtype=torch.float32),
            isq64.to(device=dev, dtype=torch.float32),
        )

    alpha_grid = [0.001, 0.005, 0.015, 0.04, 0.10, 0.22, 0.45, 0.75, 1.0, 1.4, 2.0, 3.2, 5.5, 10.0, 22.0]
    omega_grid = [0.001, 0.005, 0.018, 0.05, 0.12, 0.25, 0.50, 0.75, 1.0, 1.4, 2.2, 4.0, 9.0, 20.0]

    best_ll_null = torch.full((L,), -1e30, dtype=torch.float32, device=dev)
    best_a_null = torch.ones(L, dtype=torch.float32, device=dev)
    best_ll_alt = torch.full((L,), -1e30, dtype=torch.float32, device=dev)
    best_a_alt = torch.ones(L, dtype=torch.float32, device=dev)
    best_om_alt = torch.full((L,), 0.25, dtype=torch.float32, device=dev)

    eig_null = None
    for om_val in omega_grid:
        eig = eigh_at_omega(torch.full((L,), float(om_val), dtype=torch.float64))
        if abs(om_val - 1.0) < 1e-12:
            eig_null = eig
        for a_val in alpha_grid:
            a_vec = torch.full((L,), float(a_val), dtype=torch.float32, device=dev)
            lls = _forward_felsenstein_given_eigen(*eig, leaf_dev, a_vec, c_tree, tree_spec)
            imp = lls > best_ll_alt
            best_ll_alt = torch.where(imp, lls, best_ll_alt)
            best_a_alt = torch.where(imp, a_vec, best_a_alt)
            best_om_alt = torch.where(imp, torch.full_like(best_om_alt, float(om_val)), best_om_alt)
            if abs(om_val - 1.0) < 1e-12:
                imp_n = lls > best_ll_null
                best_ll_null = torch.where(imp_n, lls, best_ll_null)
                best_a_null = torch.where(imp_n, a_vec, best_a_null)

    assert eig_null is not None
    for mult in (1.35, 1.15, 1.05):
        for fac in (1.0 / mult, mult):
            cand_a = torch.clamp(best_a_null * fac, 3.35e-4, 54.5)
            lls = _forward_felsenstein_given_eigen(*eig_null, leaf_dev, cand_a, c_tree, tree_spec)
            imp_n = lls > best_ll_null
            best_ll_null = torch.where(imp_n, lls, best_ll_null)
            best_a_null = torch.where(imp_n, cand_a, best_a_null)

    for mult in (1.35, 1.15, 1.06):
        eig_cur = eigh_at_omega(best_om_alt.cpu().double())
        for fac in (1.0 / mult, mult):
            cand_a = torch.clamp(best_a_alt * fac, 3.35e-4, 54.5)
            lls = _forward_felsenstein_given_eigen(*eig_cur, leaf_dev, cand_a, c_tree, tree_spec)
            imp = lls > best_ll_alt
            best_ll_alt = torch.where(imp, lls, best_ll_alt)
            best_a_alt = torch.where(imp, cand_a, best_a_alt)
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

    _, pi_n64, sq_n64, isq_n64, S_n64 = build_reversible_codon_q_and_sym_torch(
        Qs_64, Qn_64, picf_64, w_64, a_null_64, ones_64, c2a_cpu, m_max=m_max
    )
    ll_null_64 = SymTreeFelsensteinFn.apply(
        S_n64, pi_n64, sq_n64, isq_n64, leaf_cpu64, float(c_tree), tree_spec
    )[0]

    _, pi_a64, sq_a64, isq_a64, S_a64 = build_reversible_codon_q_and_sym_torch(
        Qs_64, Qn_64, picf_64, w_64, a_alt_64, om_alt_64, c2a_cpu, m_max=m_max
    )
    ll_alt_64 = SymTreeFelsensteinFn.apply(
        S_a64, pi_a64, sq_a64, isq_a64, leaf_cpu64, float(c_tree), tree_spec
    )[0]

    better_alt = ll_alt_64 >= ll_null_64
    final_ll = torch.where(better_alt, ll_alt_64, ll_null_64).numpy()
    final_a = torch.where(better_alt, a_alt_64, a_null_64).numpy()
    final_om = torch.where(better_alt, om_alt_64, ones_64).numpy()
    lrt = np.maximum(0.0, 2.0 * (final_ll - ll_null_64.numpy()))
    pvals = chi2.sf(lrt, df=1)

    if inv_idx is not None:
        return final_a[inv_idx], final_om[inv_idx], final_ll[inv_idx], pvals[inv_idx]
    return final_a, final_om, final_ll, pvals


def _hobolth_stone_site_cache(Q0: np.ndarray, p_ab: float, T: float, cx: int, cy: int) -> dict:
    diag = -np.diag(Q0)
    mu = max(float(np.max(diag)) * 1.05, 1e-6)
    R = np.maximum(np.eye(61, dtype=np.float64) + Q0 / mu, 0.0)
    R /= R.sum(axis=1, keepdims=True)
    muT = mu * float(T)
    n_steps = min(384, max(16, int(math.ceil(muT + 12.0 * math.sqrt(muT + 1.0))) + 8))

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
        lmuT = math.log(max(muT, 1e-300))
        lts = np.array(
            [(-muT if int(k) == 0 else (-muT + k * lmuT - math.lgamma(int(k) + 1))) + math.log(ua[k]) for k in nz],
            dtype=np.float64,
        )
        lts -= scipy_logsumexp(lts)
        pn = np.exp(lts)
        pn /= pn.sum()
    return {
        "T": float(T),
        "cx": int(cx),
        "cy": int(cy),
        "log_p_ab": math.log(max(p_ab, 1e-300)),
        "ns": nz,
        "pn": pn,
        "R": R,
        "u_vecs": u_vecs[: int(nz[-1]) + 1],
    }


def eval_hobolth_stone_sparsej(
    land: dict,
    enc_codons: np.ndarray,
    dist_mat: np.ndarray,
    c_tree: float,
    m_max: float = 15.0,
    n_bridges: int = 64,
) -> dict:
    """Exact 61-state MultiHit Hobolth-Stone coupled path-integral across 16 stratified cherries for Sparse-J."""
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

    w0 = land["w_r3"]
    w_att = land["w_r4_unary"]
    a0 = land["alpha_r3"]
    o0 = land["omega_r3"]
    Q_syn = land["Q_syn"]
    Q_nsyn = land["Q_nsyn"]
    q_nsyn_aa = Q_nsyn @ CODON_TO_AA_ONEHOT
    nbrs = land["nbrs"]

    w_c = w0[:, CODON_TO_AA_NP]
    pi_b = land["pi_cf"][None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_b /= pi_b.sum(axis=-1, keepdims=True)
    delta_c = w_c[:, None, :] - w_c[:, :, None]
    Q0_b = a0[:, None, None] * (
        Q_syn[None, :, :] + o0[:, None, None] * Q_nsyn[None, :, :] * phi_cap_np(delta_c, m_max=m_max)
    )
    idx61 = np.arange(61)
    Q0_b[:, idx61, idx61] = -Q0_b.sum(axis=-1)
    sq_pi = np.sqrt(np.maximum(pi_b, 1e-300))
    isq_pi = 1.0 / sq_pi
    S0_b = 0.5 * (
        (sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :])
        + (sq_pi[:, :, None] * Q0_b * isq_pi[:, None, :]).transpose(0, 2, 1)
    )
    evals0_b, evecs0_b = np.linalg.eigh(S0_b)
    evals0_b = np.minimum(evals0_b, 0.0)

    rng_hs = np.random.default_rng(2027)
    ll_r3_cond = 0.0
    ll_r3_stat = 0.0
    delta_pi_tot = 0.0
    n_pairs_obs = 0
    ess_list = []

    for T, ti, tj in cherries:
        cx_all = enc_codons[:, ti]
        cy_all = enc_codons[:, tj]
        valid = np.nonzero((cx_all < 61) & (cy_all < 61))[0]
        Lv = len(valid)
        if Lv == 0:
            continue
        n_pairs_obs += Lv
        g2v = {int(g): v for v, g in enumerate(valid.tolist())}
        nbr_v: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(Lv)]
        for vi, g_orig in enumerate(valid.tolist()):
            for nb, Jm in nbrs[g_orig]:
                if nb in g2v:
                    nbr_v[vi].append((g2v[nb], Jm))

        w0_v, watt_v, a_v, o_v = w0[valid], w_att[valid], a0[valid], o0[valid]
        ao_v = a_v * o_v
        lv_ar = np.arange(Lv)
        cx_v, cy_v = cx_all[valid].astype(np.int64), cy_all[valid].astype(np.int64)
        ll_r3_stat += float(np.sum(np.log(np.maximum(pi_b[valid, cx_v], 1e-300))))

        exp_tlam = np.exp(T * evals0_b[valid])
        u_cx = evecs0_b[valid, cx_v, :]
        u_cy = evecs0_b[valid, cy_v, :]
        p_ab_vec = isq_pi[valid, cx_v] * np.sum(u_cx * exp_tlam * u_cy, axis=-1) * sq_pi[valid, cy_v]
        caches = [
            _hobolth_stone_site_cache(Q0_b[int(valid[vi])], float(p_ab_vec[vi]), T, int(cx_v[vi]), int(cy_v[vi]))
            for vi in range(Lv)
        ]
        ll_r3_cond += sum(c["log_p_ab"] for c in caches)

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

        lws = np.zeros(n_bridges, dtype=np.float64)
        for m in range(n_bridges):
            jmps = []
            for vi, ca in enumerate(caches):
                n = int(rng_hs.choice(ca["ns"], p=ca["pn"]))
                if n == 0:
                    continue
                ts = np.sort(rng_hs.uniform(0.0, T, size=n))
                c_prev = ca["cx"]
                for sm in range(1, n):
                    wv = ca["R"][c_prev, :] * ca["u_vecs"][n - sm]
                    ws = float(wv.sum())
                    if ws <= 0.0:
                        wv = ca["R"][c_prev, :].copy()
                        ws = float(wv.sum())
                    c_nxt = int(rng_hs.choice(61, p=wv / ws))
                    if c_nxt != c_prev:
                        jmps.append((float(ts[sm - 1]), vi, c_prev, c_nxt))
                    c_prev = c_nxt
                if ca["cy"] != c_prev:
                    jmps.append((float(ts[n - 1]), vi, c_prev, ca["cy"]))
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
                    de_si = w_loc[si] - w_loc[si, ao]
                    new_sd = float(
                        ao_v[si] * np.sum(q_nsyn_aa[cn] * (phi_cap_np(de_si, m_max=m_max) - phi_dw0_all[si, ao]))
                    )
                    dlam += new_sd - float(site_dlam[si])
                    site_dlam[si] = new_sd
                else:
                    de_j = float(w_loc[si, an] - w_loc[si, ao])
                    dw0_j = float(w0_v[si, an] - w0_v[si, ao])
                    lw += float(log_phi_cap_np(de_j, m_max=m_max)) - float(log_phi_cap_np(dw0_j, m_max=m_max))
                    aa_cur[si] = an
                    for jj, Jm in nbr_v[si]:
                        w_loc[jj] += Jm[an, :] - Jm[ao, :]
                    touched = [si] + [jj for jj, _ in nbr_v[si]]
                    t_arr = np.asarray(touched, dtype=np.int64)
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

        d_est = float(scipy_logsumexp(lws) - math.log(n_bridges))
        delta_pi_tot += d_est
        wn = np.exp(lws - scipy_logsumexp(lws))
        ess_list.append(float(1.0 / np.sum(wn * wn)))

    return {
        "n_cherries": len(cherries),
        "n_bridges": n_bridges,
        "n_cherry_codon_obs": n_pairs_obs,
        "r3_cherry_cond_ll_per_codon": ll_r3_cond / max(n_pairs_obs, 1),
        "r4_hobolth_stone_delta_total_nats": delta_pi_tot,
        "r4_hobolth_stone_delta_per_codon": delta_pi_tot / max(n_pairs_obs, 1),
        "r4_cherry_cond_ll_per_codon": (ll_r3_cond + delta_pi_tot) / max(n_pairs_obs, 1),
        "mean_ESS": float(np.mean(ess_list)) if ess_list else float(n_bridges),
    }


def evaluate_alignment_ladder(
    bundle: dict,
    land: dict,
    models: dict,
    run_fel: bool = True,
    n_bridges: int = 64,
) -> dict:
    """Evaluate exact nested evolutionary ladder Rung 0 -> Rung 4 Sparse-J on `bundle`."""
    t0 = time.time()
    cod = bundle["enc_codons"].astype(np.int64)
    dmat = bundle["dist_mat"].astype(np.float64)
    tspec = bundle["tree_spec"]
    L, N = cod.shape
    n_obs = max(int(np.sum(cod < 61)), 1)
    m_max = float(models["m_max"])
    cal = models["calib"]
    dev = models["device"]

    cpu = torch.device("cpu")
    leaf_cpu64_t = build_leaf_liks(torch.from_numpy(cod), [np.ones(N, dtype=bool)], torch.float64, cpu)
    leaf_f64_np = leaf_cpu64_t[0].numpy()

    # 1. Rung 0: MG94 + Empirical CF3x4 + MultiHit (2 params: c_0, omega_0)
    res_r0 = minimize(
        lambda th: -eval_single_q_felsenstein_f64(
            land["Q_syn"], land["Q_nsyn"], land["pi_cf"], math.exp(th[1]), math.exp(th[0]), leaf_f64_np, tspec
        ),
        x0=np.array([math.log(max(cal["c_0"], 0.05)), math.log(max(cal["omega_0"], 0.05))], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-2, "maxiter": 120},
    )
    c_r0 = math.exp(float(res_r0.x[0]))
    om_r0 = math.exp(float(res_r0.x[1]))
    ll_r0 = -float(res_r0.fun)

    def _f64_site_lls(w_np: np.ndarray, a_np: np.ndarray, o_np: np.ndarray, c_val: float) -> np.ndarray:
        Qs_64 = torch.from_numpy(land["Q_syn"].astype(np.float64))
        Qn_64 = torch.from_numpy(land["Q_nsyn"].astype(np.float64))
        picf_64 = torch.from_numpy(land["pi_cf"].astype(np.float64))
        c2a_cpu = torch.tensor(CODON_TO_AA_NP, dtype=torch.long)
        with torch.no_grad():
            lls = felsenstein_tree_lls_torch(
                Qs_64,
                Qn_64,
                picf_64,
                torch.from_numpy(w_np.astype(np.float64)),
                torch.from_numpy(a_np.astype(np.float64)),
                torch.from_numpy(o_np.astype(np.float64)),
                c2a_cpu,
                leaf_cpu64_t,
                float(c_val),
                tspec,
                m_max=m_max,
            )[0]
        return lls.numpy()

    # 2. Rung 2a: + K=4 Dispersed ESM-2 Prior (2 params: c_2a, beta_0_fit; plus uniform omega_2a = 3 params or locked 2-param)
    ones_L = np.ones(L, dtype=np.float64)
    res_r2a = minimize(
        lambda th: -float(
            _f64_site_lls(math.exp(th[1]) * land["w_esm"], ones_L, ones_L * math.exp(th[2]), math.exp(th[0])).sum()
        ),
        x0=np.array(
            [math.log(max(cal["c_tree"], 0.05)), math.log(max(cal["beta_0"], 0.05)), math.log(0.30)],
            dtype=np.float64,
        ),
        method="Nelder-Mead",
        options={"xatol": 2e-3, "fatol": 5e-2, "maxiter": 90},
    )
    c_r2a = math.exp(float(res_r2a.x[0]))
    beta_r2a = math.exp(float(res_r2a.x[1]))
    om_r2a = math.exp(float(res_r2a.x[2]))
    lls_r2a = _f64_site_lls(beta_r2a * land["w_esm"], ones_L, ones_L * om_r2a, c_r2a)
    ll_r2a = float(lls_r2a.sum())

    # 3. Rung 3: HyphAeon-Gen Site (1 scalar tree scale c_r3)
    res_r3 = minimize_scalar(
        lambda lc: -float(_f64_site_lls(land["w_r3"], land["alpha_r3"], land["omega_r3"], math.exp(lc)).sum()),
        bounds=(math.log(0.05), math.log(20.0)),
        method="bounded",
        options={"xatol": 1e-3},
    )
    c_r3 = math.exp(float(res_r3.x))
    lls_r3 = _f64_site_lls(land["w_r3"], land["alpha_r3"], land["omega_r3"], c_r3)
    ll_r3 = float(lls_r3.sum())

    # 4. Rung 4: HyphAeon-Gen Sparse-J (1 scalar tree scale c_r4 + exact Hobolth-Stone coupled path integral)
    res_r4_c = minimize_scalar(
        lambda lc: -float(
            _f64_site_lls(land["w_eff_medoid"], land["alpha_r3"], land["omega_r3"], math.exp(lc)).sum()
        ),
        bounds=(math.log(0.05), math.log(20.0)),
        method="bounded",
        options={"xatol": 1e-3},
    )
    c_r4 = math.exp(float(res_r4_c.x))
    hs_r4 = eval_hobolth_stone_sparsej(land, cod, dmat, c_tree=c_r3, m_max=m_max, n_bridges=n_bridges)
    delta_hs = float(hs_r4["r4_hobolth_stone_delta_total_nats"])
    ll_r4 = ll_r3 + delta_hs

    def _pack_rung(ll_tot: float, k_params: int, extra: Optional[dict] = None) -> dict:
        d = {
            "n_params": int(k_params),
            "tree_total_ll": round(float(ll_tot), 4),
            "tree_ll_per_codon": round(float(ll_tot) / float(max(L, 1)), 5),
            "aic": round(2.0 * k_params - 2.0 * float(ll_tot), 3),
            "bic": round(float(k_params) * math.log(n_obs) - 2.0 * float(ll_tot), 3),
        }
        if extra:
            d.update(extra)
        return d

    rungs_out = {
        "Rung0_MG94_CF3x4_MultiHit": _pack_rung(ll_r0, 2, {"c_tree": round(c_r0, 5), "omega_0": round(om_r0, 5)}),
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
        rungs_out["Rung1_Sitewise_FEL"] = _pack_rung(
            ll_fel,
            2 * L + 1,
            {"n_diversifying_p010": n_pos_fel, "n_purifying_p010": n_neg_fel},
        )
        fel_info = {"alpha": a_fel, "omega": om_fel, "lls": lls_fel, "pval": p_fel}

    rungs_out["Rung2a_Dispersed_K4_ESM2"] = _pack_rung(
        ll_r2a,
        3,
        {"c_tree": round(c_r2a, 5), "beta_0": round(beta_r2a, 5), "omega_2a": round(om_r2a, 5)},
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
        rungs_out["Rung2b_Sitewise_ExcessFEL"] = _pack_rung(
            ll_ef,
            2 * L + 2,
            {"n_diversifying_excess_p010": n_pos_ef, "n_purifying_excess_p010": n_neg_ef},
        )
        efel_info = {"alpha": a_ef, "omega": om_ef, "lls": lls_ef, "pval": p_ef}

    rungs_out["Rung3_HyphAeon_Site"] = _pack_rung(
        ll_r3,
        1,
        {
            "c_tree": round(c_r3, 5),
            "n_sites_omega_e_gt_1_05": int(np.sum(land["omega_r3"] > 1.05)),
        },
    )
    rungs_out["Rung4_HyphAeon_SparseJ"] = _pack_rung(
        ll_r4,
        1,
        {
            "c_tree": round(c_r4, 5),
            "hobolth_stone_delta_nats": round(delta_hs, 3),
            "hobolth_stone_mean_ESS": round(float(hs_r4["mean_ESS"]), 2),
            "n_active_undir_edges": int(land["n_active_undir_edges"]),
            "active_partners_per_site": round(float(land["active_partners_per_site"]), 3),
            "mean_rho_coupled": round(float(land["mean_rho_coupled"]), 4),
            "db_61L_max_error": float(land["db_61L_err"]),
        },
    )

    return {
        "gene_id": bundle["gene_id"],
        "L_codons": int(L),
        "N_taxa": int(N),
        "n_observed_codons": int(n_obs),
        "tree_source": bundle["tree_source"],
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
    """Exact Fitch parsimony across `root` returning:
      - branch_mut_mask [L, B]: True when branch b had an amino-acid state change at site i
      - parent_edge_idx [B]: index of parent branch (-1 if attached directly to root)
    """
    L = enc_aas.shape[0]
    taxon_to_idx = {t: i for i, t in enumerate(taxa)}
    postorder: List[TreeNode] = []

    def _post(u: TreeNode):
        for c in u.children:
            c.parent = u
            _post(c)
        postorder.append(u)

    root.parent = None
    _post(root)

    # Bitmask Fitch sets over 20 amino acids (bits 0..19; missing/gap -> (1<<20)-1 all states allowed)
    ALL_20 = (1 << 20) - 1
    fitch_sets: Dict[int, np.ndarray] = {}
    for u in postorder:
        if not u.children:
            col = enc_aas[:, taxon_to_idx[u.name]]
            bits = np.where(col < 20, np.left_shift(1, np.minimum(col, 19)), ALL_20).astype(np.int64)
            fitch_sets[id(u)] = bits
        else:
            ch_sets = [fitch_sets[id(c)] for c in u.children]
            inter = ch_sets[0].copy()
            for cs in ch_sets[1:]:
                both = inter & cs
                union = inter | cs
                inter = np.where(both != 0, both, union)
            fitch_sets[id(u)] = inter

    # Top-down assignment picking lowest-index AA bit in parent match or node's Fitch set
    assigned: Dict[int, np.ndarray] = {}
    branches: List[TreeNode] = []
    node_to_bidx: Dict[int, int] = {}
    for u in reversed(postorder):
        fset = fitch_sets[id(u)]
        if u.parent is None:
            # Lowest set bit 0..19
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
        assert u.parent is not None
        mut_mask[:, bi] = assigned[id(u)] != assigned[id(u.parent)]
        if id(u.parent) in node_to_bidx:
            parent_bidx[bi] = node_to_bidx[id(u.parent)]

    return mut_mask, parent_bidx


def extract_epistatic_pairs(bundle: dict, land: dict) -> List[dict]:
    """Rank all active Rung-4 Sparse-J coupled pairs (i < j) with compensatory states & branch co-substitutions."""
    pos_1b = bundle["orig_codon_pos_1based"]
    ref_aa = land["ref_complete_aa"]
    mut_mask, parent_bidx = _fitch_branch_substitutions(bundle["tree_root"], bundle["taxa"], bundle["enc_aas"])
    B = mut_mask.shape[1]
    has_p = parent_bidx >= 0
    safe_p = np.maximum(parent_bidx, 0)

    rows: List[dict] = []
    for (i, j), ef in land["edge_meta_map"].items():
        Jm = land["pair_map"][(i, j)]
        fro = float(np.linalg.norm(Jm))
        pi_1b, pj_1b = int(pos_1b[i]), int(pos_1b[j])
        rai, raj = AA_ORDER[int(ref_aa[i])], AA_ORDER[int(ref_aa[j])]

        # Top 3 favorable (J > 0) and top 2 clash (J < 0) amino-acid combinations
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
            # 2x2 Fisher exact test for branch co-substitution across B tree branches
            n11 = n_same
            n10 = max(0, n_bi - n11)
            n01 = max(0, n_bj - n11)
            n00 = max(0, B - n11 - n10 - n01)
            _, p_fish = fisher_exact([[n11, n10], [n01, n00]], alternative="greater")
        else:
            n_adj = 0
            p_fish = 1.0

        rows.append(
            {
                "idx_i_0based": int(i),
                "idx_j_0based": int(j),
                "codon_i_1based": pi_1b,
                "codon_j_1based": pj_1b,
                "ref_aa_i": rai,
                "ref_aa_j": raj,
                "seq_sep": abs(pi_1b - pj_1b),
                "J_frobenius": round(fro, 5),
                "J_ref_pair": round(float(Jm[int(ref_aa[i]), int(ref_aa[j])]), 5),
                "esm2_contact_prob": round(float(ef[0]), 4),
                "aeon_coevo_z": round(float(ef[3]) * 5.0, 3),
                "phylo_coevo_z": round(float(ef[4]) * 5.0, 3),
                "n_branches_total": int(B),
                "n_branches_mut_i": n_bi,
                "n_branches_mut_j": n_bj,
                "n_same_branch_co_mut": n_same,
                "n_same_or_parent_child_co_mut": n_adj,
                "branch_co_mut_fisher_p": float(f"{p_fish:.4e}"),
                "top_favorable_pairs": fav_str,
                "top_clash_pairs": clash_str,
            }
        )

    rows.sort(key=lambda r: -r["J_frobenius"])
    for rank_idx, r in enumerate(rows, 1):
        r["rank"] = rank_idx
    return rows


def build_site_table(bundle: dict, land: dict, ladder_res: dict) -> List[dict]:
    """Assemble comprehensive 1-based site table across Rungs 1, 2b, 3, and 4."""
    pos_1b = bundle["orig_codon_pos_1based"]
    cod = bundle["enc_codons"]
    aas = bundle["enc_aas"]
    L = cod.shape[0]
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

        ref_c = int(cod[i, 0])
        ref_cod_str = SENSE_CODONS[ref_c] if ref_c < 61 else "---"
        ref_aa_str = AA_ORDER[int(land["ref_complete_aa"][i])]
        pi_s = land["pi_site"][i]
        top_aa_idx = int(np.argmax(pi_s))

        row = {
            "idx_0based": i,
            "codon_1based": int(pos_1b[i]),
            "ref_codon": ref_cod_str,
            "ref_aa": ref_aa_str,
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
    """Compute exact sitewise Felsenstein root posterior P(c_root,i = c | Y_i, T) [L, 61] and stationary pi_b [L, 61]."""
    L = enc_codons_LxN.shape[0]
    w_c = w_site.astype(np.float64)[:, CODON_TO_AA_NP]
    pi_b = pi_cf.astype(np.float64)[None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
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
    S_b = 0.5 * ((sq_pi[:, :, None] * Q_b * isq_pi[:, None, :]) + (sq_pi[:, :, None] * Q_b * isq_pi[:, None, :]).transpose(0, 2, 1))
    evals, evecs = np.linalg.eigh(S_b)
    evals = np.minimum(evals, 0.0)

    taxa_to_idx = {t: idx for idx, t in enumerate(taxa)}

    def prune(node: TreeNode) -> np.ndarray:
        if not node.children:
            t_idx = taxa_to_idx[node.name]
            col = enc_codons_LxN[:, t_idx]
            lik = np.zeros((L, 61), dtype=np.float64)
            obs = (col >= 0) & (col < 61)
            lik[obs, col[obs]] = 1.0
            lik[~obs, :] = 1.0
            return lik
        lik = np.ones((L, 61), dtype=np.float64)
        for ch in node.children:
            ch_lik = prune(ch)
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
        return lik

    root_lik = prune(root)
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
    m_max: float = 15.0,
    seed: int = 42,
) -> Tuple[np.ndarray, dict]:
    """Exact 61^L continuous-time coupled Gillespie simulation across `root` under Rung 4 Sparse-J."""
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
        m_max=m_max,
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
        r_nsyn_mat = ao_scale[:, None] * q_nsyn_aa[c_s] * phi_cap_np(de, m_max=m_max)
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
                r_nsyn_mat[i] = ao_scale[i] * q_nsyn_aa[c_new] * phi_cap_np(de_mat[i], m_max=m_max)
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
                r_nsyn_mat[t_arr] = ao_scale[t_arr, None] * q_nsyn_aa[c_s[t_arr]] * phi_cap_np(de_mat[t_arr], m_max=m_max)
                d_tot[t_arr] = r_syn[t_arr] + r_nsyn_mat[t_arr].sum(axis=1)
                R_tot = float(d_tot.sum())
        return c_s, a_s, w_l

    def dfs(node: TreeNode, c_p: np.ndarray, a_p: np.ndarray, w_p: np.ndarray):
        if not node.children:
            leaf_seqs[node.name] = c_p
            return
        for ch in node.children:
            c_n, a_n, w_n = sim_branch(c_p, a_p, w_p, c_scale * ch.length)
            dfs(ch, c_n, a_n, w_n)

    dfs(root, c_root, aa0, w0)
    sim_LxN = np.stack([leaf_seqs[t] for t in taxa], axis=1)

    # Compare sitewise AA JSD against observed alignment
    sim_aa = CODON_TO_AA_NP[sim_LxN]
    eps = 1e-3
    jsds = []
    for i in range(L):
        obs = CODON_TO_AA_NP[enc_codons_obs[i, enc_codons_obs[i] < 61]]
        if obs.size >= 4:
            pt = np.bincount(obs, minlength=20).astype(np.float64) + eps
            pt /= pt.sum()
            ps = np.bincount(sim_aa[i], minlength=20).astype(np.float64) + eps
            ps /= ps.sum()
            m = 0.5 * (pt + ps)
            jsds.append(float(0.5 * np.sum(pt * np.log(pt / m)) + 0.5 * np.sum(ps * np.log(ps / m))))

    return sim_LxN, {
        "mean_site_jsd": round(float(np.mean(jsds)) if jsds else 0.0, 5),
        "median_site_jsd": round(float(np.median(jsds)) if jsds else 0.0, 5),
        "n_synonymous_jumps": int(syn_cnt[0]),
        "n_nonsynonymous_jumps": int(nsyn_cnt[0]),
        "nsyn_to_syn_jump_ratio": round(float(nsyn_cnt[0] / max(syn_cnt[0], 1)), 4),
        "root_mh": mh_info,
    }


def sample_denovo_equilibrium(
    land: dict,
    n_samples: int = 5,
    mh_steps_per_site: int = 40,
    seed: int = 101,
) -> List[dict]:
    """Sample unconditioned de novo stationary codon/AA sequences s ~ pi_theta(s) via coupled MH."""
    rng = np.random.default_rng(seed)
    L = land["L_core"]
    w_c = land["w_r4_unary"][:, CODON_TO_AA_NP]
    pi_indep = land["pi_cf"][None, :] * np.exp(w_c - np.max(w_c, axis=-1, keepdims=True))
    pi_indep /= pi_indep.sum(axis=-1, keepdims=True)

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
                **stats,
            }
        )
    return out


def score_mutation_specs(
    pos_1based: np.ndarray,
    land: dict,
    mutation_specs: List[str],
) -> List[dict]:
    """Score single or multi-mutant specs (e.g. 'A45V' or 'K120E:D214N' / 'K120E+D214N') using 1-based codon positions.

    Reports Rung 3 additive Delta E, Rung 4 Sparse-J total Delta E, additive single-mutant sum, and pure
    pairwise epistatic interaction DeltaDelta E = Delta E_R4(multi) - sum_m Delta E_R4(single_m).
    """
    pos_to_idx = {int(p): idx for idx, p in enumerate(pos_1based.tolist())}
    wt_aa = land["ref_complete_aa"].copy()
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

    results: List[dict] = []
    mut_re = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])?(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
    for spec in mutation_specs:
        spec_clean = spec.strip()
        if not spec_clean:
            continue
        parts = [p.strip() for p in re.split(r"[:+/;]", spec_clean) if p.strip()]
        parsed_steps: List[Tuple[int, int, int, int]] = []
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
            idx = pos_to_idx[p1]
            cur_wt = int(wt_aa[idx])
            if wt_ch is not None and AA_ORDER[cur_wt] != wt_ch:
                raise ValueError(
                    f"Reference AA mismatch at codon {p1}: alignment taxon 0 has '{AA_ORDER[cur_wt]}', mutation specified '{wt_ch}'."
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
        dde_epi = de_r4 - single_r4_sum
        results.append(
            {
                "mutation": spec_clean,
                "depth": len(parsed_steps),
                "delta_E_rung3": round(float(de_r3), 5),
                "delta_E_rung4_sparsej": round(float(de_r4), 5),
                "sum_single_delta_E_rung4": round(float(single_r4_sum), 5),
                "epistatic_ddE_rung4": round(float(dde_epi), 5),
                "predicted_damage_score": round(float(-de_r4), 5),
            }
        )
    return results


def save_landscape_artifact(
    out_dir: Path,
    bundle: dict,
    k4_priors: dict,
    land: dict,
    ladder_res: dict,
    site_rows: List[dict],
    pair_rows: List[dict],
):
    """Write summary.json, sites.csv, epistatic_pairs.csv, tree.nwk, and landscape.npz to `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_doc = {
        "gene_id": ladder_res["gene_id"],
        "L_codons": ladder_res["L_codons"],
        "N_taxa": ladder_res["N_taxa"],
        "n_observed_codons": ladder_res["n_observed_codons"],
        "tree_source": ladder_res["tree_source"],
        "stripped_terminal_stop": bundle["stripped_terminal_stop"],
        "internal_stop_triplets_masked": bundle["internal_stop_triplets_masked"],
        "runtime_sec": ladder_res["runtime_sec"],
        "rungs": ladder_res["rungs"],
        "top_10_epistatic_pairs": pair_rows[:10],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    (out_dir / "tree.nwk").write_text(bundle["newick"] + "\n", encoding="utf-8")

    if site_rows:
        with open(out_dir / "sites.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(site_rows[0].keys()))
            writer.writeheader()
            writer.writerows(site_rows)

    pair_fields = (
        list(pair_rows[0].keys())
        if pair_rows
        else [
            "rank",
            "idx_i_0based",
            "idx_j_0based",
            "codon_i_1based",
            "codon_j_1based",
            "ref_aa_i",
            "ref_aa_j",
            "seq_sep",
            "J_frobenius",
            "J_ref_pair",
            "esm2_contact_prob",
            "aeon_coevo_z",
            "phylo_coevo_z",
            "n_branches_total",
            "n_branches_mut_i",
            "n_branches_mut_j",
            "n_same_branch_co_mut",
            "n_same_or_parent_child_co_mut",
            "branch_co_mut_fisher_p",
            "top_favorable_pairs",
            "top_clash_pairs",
        ]
    )
    with open(out_dir / "epistatic_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=pair_fields)
        writer.writeheader()
        writer.writerows(pair_rows)

    # Serialize active undirected J_ij tensors cleanly into landscape.npz for fast downstream simulation / variant scoring
    act_pairs = sorted((i, j) for (i, j) in land["pair_map"].keys() if i < j)
    j_src = np.array([i for i, _ in act_pairs], dtype=np.int32)
    j_dst = np.array([j for _, j in act_pairs], dtype=np.int32)
    j_mats = (
        np.stack([land["pair_map"][(i, j)] for i, j in act_pairs], axis=0).astype(np.float32)
        if act_pairs
        else np.zeros((0, 20, 20), dtype=np.float32)
    )

    np.savez_compressed(
        out_dir / "landscape.npz",
        taxa=np.array(bundle["taxa"]),
        newick=np.array(bundle["newick"]),
        enc_codons=bundle["enc_codons"].astype(np.int16),
        enc_aas=bundle["enc_aas"].astype(np.int16),
        orig_codon_pos_1based=bundle["orig_codon_pos_1based"].astype(np.int32),
        dist_mat=bundle["dist_mat"].astype(np.float32),
        pi_pos=land["pi_pos"].astype(np.float64),
        pi_cf=land["pi_cf"].astype(np.float64),
        pi_aa=land["pi_aa"].astype(np.float64),
        Q_syn=land["Q_syn"].astype(np.float64),
        Q_nsyn=land["Q_nsyn"].astype(np.float64),
        f_esm=k4_priors["f_esm"].astype(np.float32),
        sigma_esm=k4_priors["sigma_esm"].astype(np.float32),
        w_esm=land["w_esm"].astype(np.float32),
        w_r3=land["w_r3"].astype(np.float64),
        rho_i=land["rho_i"].astype(np.float64),
        w_r4_unary=land["w_r4_unary"].astype(np.float64),
        alpha_r3=land["alpha_r3"].astype(np.float64),
        omega_r3=land["omega_r3"].astype(np.float64),
        beta_i=land["beta_i"].astype(np.float64),
        eta_i=land["eta_i"].astype(np.float64),
        pi_site=land["pi_site"].astype(np.float64),
        ref_complete_aa=land["ref_complete_aa"].astype(np.int16),
        c_r3=np.array(ladder_res["c_r3"], dtype=np.float64),
        c_r4=np.array(ladder_res["c_r4"], dtype=np.float64),
        j_src=j_src,
        j_dst=j_dst,
        j_mats=j_mats,
    )


def export_hyphy3_landscape_json(
    out_json_path: Path,
    bundle: dict,
    land: dict,
    models: dict,
    c_r3: Optional[float] = None,
    c_r4: Optional[float] = None,
):
    """Export compact C++20 `nlohmann::json`-ready `hyphy3_landscape_v1` schema (superset of `hyphy3_site_priors_v1`).

    Uses the exact rank-4 factorization J_{ij}(a, b) = sum_{r=0}^3 alpha_sym[r] * u_fac[i, r, a] * u_fac[j, r, b]
    (storing 4 floats per active edge instead of 400 -> ~20x smaller JSON with <1e-7 reconstruction parity).
    """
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

    ref_aa_str = "".join(AA_ORDER[int(a)] for a in land["ref_complete_aa"])
    doc = {
        "schema": "hyphy3_landscape_v1",
        "compatible_site_priors_schema": "hyphy3_site_priors_v1",
        "model_name": "hyphaeon_gen_v4_sparsej",
        "aa_alphabet": AA_ORDER,
        "sense_codons": SENSE_CODONS,
        "gene_id": bundle["gene_id"],
        "num_sites": int(land["L_core"]),
        "num_taxa": int(len(bundle["taxa"])),
        "rank": int(land["u_fac"].shape[1]),
        "orig_codon_pos_1based": [int(x) for x in bundle["orig_codon_pos_1based"].tolist()],
        "reference_sequence_aa": ref_aa_str,
        "calib": {k: float(v) for k, v in models["calib"].items()},
        "m_max": float(models["m_max"]),
        "c_tree_r3": float(c_r3 if c_r3 is not None else models["calib"]["c_tree"]),
        "c_tree_r4": float(c_r4 if c_r4 is not None else models["calib"]["c_tree"]),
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
    out_p.write_text(json.dumps(doc), encoding="utf-8")


def load_saved_landscape(landscape_npz_path: str) -> Tuple[dict, dict, float, float]:
    """Reload a saved `landscape.npz` into `(bundle, land, c_r3, c_r4)` without needing GPU or checkpoints."""
    z = np.load(landscape_npz_path, allow_pickle=False)
    taxa = [str(x) for x in z["taxa"].tolist()]
    nwk = str(z["newick"].item())
    root = parse_newick(nwk)
    L = int(z["w_r3"].shape[0])

    nbrs: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(L)]
    pair_map: Dict[Tuple[int, int], np.ndarray] = {}
    for i, j, jm in zip(z["j_src"].tolist(), z["j_dst"].tolist(), z["j_mats"]):
        J_sym = jm.astype(np.float64)
        nbrs[int(i)].append((int(j), J_sym))
        nbrs[int(j)].append((int(i), J_sym.T))
        pair_map[(int(i), int(j))] = J_sym
        pair_map[(int(j), int(i))] = J_sym.T

    bundle = {
        "taxa": taxa,
        "newick": nwk,
        "tree_root": root,
        "enc_codons": z["enc_codons"].astype(np.int64),
        "enc_aas": z["enc_aas"].astype(np.int64),
        "orig_codon_pos_1based": z["orig_codon_pos_1based"].astype(np.int64),
        "dist_mat": z["dist_mat"].astype(np.float64),
    }
    land = {
        "L_core": L,
        "pi_cf": z["pi_cf"].astype(np.float64),
        "Q_syn": z["Q_syn"].astype(np.float64),
        "Q_nsyn": z["Q_nsyn"].astype(np.float64),
        "w_r3": z["w_r3"].astype(np.float64),
        "rho_i": z["rho_i"].astype(np.float64),
        "w_r4_unary": z["w_r4_unary"].astype(np.float64),
        "alpha_r3": z["alpha_r3"].astype(np.float64),
        "omega_r3": z["omega_r3"].astype(np.float64),
        "pi_site": z["pi_site"].astype(np.float64),
        "ref_complete_aa": z["ref_complete_aa"].astype(np.int64),
        "nbrs": nbrs,
        "pair_map": pair_map,
    }
    return bundle, land, float(z["c_r3"]), float(z["c_r4"])
