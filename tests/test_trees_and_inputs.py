"""Regression tests for Newick parsing/serialization, deep trees, FASTA hygiene, and reference identity (P03, P04)."""

import sys
from pathlib import Path
import numpy as np
import pytest

from hyphaeon_gen.inference import (
    _fitch_branch_substitutions,
    compile_tree_node_to_level_tree,
    compute_felsenstein_root_posterior_tree,
    compute_pairwise_codon_distances,
    compute_patristic_matrix,
    parse_newick,
    prepare_alignment_bundle,
    prune_tree_to_taxa,
    read_codon_fasta,
    tree_to_newick,
)


@pytest.mark.parametrize(
    "bad_nwk",
    [
        "",
        "   ",
        "(a:0.1,b:0.2",
        "a:0.1,b:0.2);",
        "(a:0.1,b:0.2));",
        "(a:0.1,b:0.2);(c:0.1,d:0.2);",
        "('unclosed:0.1,b:0.2);",
        "(a:0.1,b:[unclosed);",
        "(a:garbage,b:0.2,c:0.3,d:0.4);",
        "(a:-0.1,b:0.2,c:0.3,d:0.4);",
        "(a:nan,b:0.2,c:0.3,d:0.4);",
        "(a:inf,b:0.2,c:0.3,d:0.4);",
        "(a:,b:0.2,c:0.3,d:0.4);",
        "(,b:0.2,c:0.3,d:0.4);",
        "():0.1;",
        "(a:0.1,a:0.2,b:0.3,c:0.4);",
    ],
)
def test_b03_b07_parse_newick_rejects_invalid_or_duplicate_trees(bad_nwk):
    """B03/B07: Malformed syntax, non-finite/negative lengths, multiple roots, and duplicate tips fail."""
    with pytest.raises(ValueError):
        parse_newick(bad_nwk)


def test_b07_missing_branch_lengths_strict_vs_allowed():
    """B07: Missing non-root branch lengths fail when require_branch_lengths=True, succeed when False."""
    with pytest.raises(ValueError, match="branch length"):
        parse_newick("((a,b):0.1,(c:0.2,d:0.2):0.1);", require_branch_lengths=True)

    # Explicit zero length :0.0 is valid even when require_branch_lengths=True
    root_zero = parse_newick("((a:0.0,b:0.1):0.2,(c:0.1,d:0.2):0.3);", require_branch_lengths=True)
    assert len(root_zero.children) == 2

    # Topology-only parse allowed when require_branch_lengths=False
    topo = parse_newick("((a,b),(c,d));", require_branch_lengths=False)
    assert topo.children[0].length_missing is True


def test_b08_newick_lossless_roundtrip_quotes_internal_and_small_lengths():
    """B08: Quoted names with commas/apostrophes, internal labels, and 1e-8 lengths survive round-trip."""
    nwk = "(('a,b':1e-08,'O''Brien':0.25)95:0.00000005,('x:y':1.5,plain:2.0)clade2:0.125);"
    t1 = parse_newick(nwk, require_branch_lengths=True)
    serialized = tree_to_newick(t1)
    t2 = parse_newick(serialized, require_branch_lengths=True)

    taxa = ["a,b", "O'Brien", "x:y", "plain"]
    d1 = compute_patristic_matrix(t1, taxa)
    d2 = compute_patristic_matrix(t2, taxa)
    assert np.allclose(d1, d2, rtol=1e-12, atol=1e-15)
    assert d2[0, 1] > 0.25 + 0.5e-8
    assert t2.children[0].name == "95"
    assert t2.children[1].name == "clade2"


def test_c09_deep_caterpillar_tree_no_recursion_error():
    """C09: Tree traversals must handle depth > sys.getrecursionlimit() iteratively without RecursionError."""
    depth = sys.getrecursionlimit() + 150
    names = [f"t{i}" for i in range(depth + 1)]
    inner = "".join(f",{nm}:0.01):0.01" for nm in names[1:-1])
    nwk = "(" * depth + f"{names[0]}:0.01" + inner + f",{names[-1]}:0.01);"

    root = parse_newick(nwk, require_branch_lengths=True)
    # Topology-only variant (missing internal branch lengths) rejected by default, accepted with opt-in
    nwk_topo = "(" * depth + names[0] + "".join(f",{nm})" for nm in names[1:]) + ";"
    with pytest.raises(ValueError, match="Missing branch length"):
        parse_newick(nwk_topo, require_branch_lengths=True)
    root_topo = parse_newick(nwk_topo, require_branch_lengths=False)
    assert root_topo is not None
    kept = set(names[:10] + names[-10:])
    pruned = prune_tree_to_taxa(root, kept)
    assert pruned is not None
    kept_list = names[:10] + names[-10:]
    dmat = compute_patristic_matrix(pruned, kept_list)
    assert dmat.shape == (20, 20)
    tspec = compile_tree_node_to_level_tree(pruned, kept_list)
    assert tspec["n_leaves"] == 20
    mut_mask, _ = _fitch_branch_substitutions(pruned, kept_list, np.zeros((2, 20), dtype=np.int64))
    assert mut_mask.shape[0] == 2


def test_s15_pairwise_distances_reject_disjoint_pairs_by_default():
    """S15: Zero-overlap taxon pairs fail strictly unless allow_disjoint_pairs=True."""
    # 2 codons, 4 taxa: taxon 0 has only site 0, taxon 1 has only site 1 -> 0 shared sites
    enc = np.array(
        [
            [0, 64, 0, 0],
            [64, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    with pytest.raises(ValueError, match="zero shared"):
        compute_pairwise_codon_distances(enc)

    d_mat, meta = compute_pairwise_codon_distances(enc, allow_disjoint_pairs=True, return_meta=True)
    assert meta["n_disjoint_pairs"] == 1
    assert d_mat[0, 1] == 0.5


def test_b03_b06_g07_read_codon_fasta_strict_hygiene(tmp_path: Path):
    """B03/B06/G07: Reject preamble, blank headers, duplicates, empty/all-gap, and non-IUPAC chars."""
    p_pre = tmp_path / "preamble.fa"
    p_pre.write_text("ATGATG\n>a\nATG\n>b\nATG\n>c\nATG\n>d\nATG\n", encoding="utf-8")
    with pytest.raises(ValueError, match="before first"):
        read_codon_fasta(str(p_pre))

    p_blank_hdr = tmp_path / "blank_hdr.fa"
    p_blank_hdr.write_text(">\nATG\n>b\nATG\n>c\nATG\n>d\nATG\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty FASTA header"):
        read_codon_fasta(str(p_blank_hdr))

    p_empty_seq = tmp_path / "empty_seq.fa"
    p_empty_seq.write_text(">a\n>b\n>c\n>d\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        read_codon_fasta(str(p_empty_seq))

    p_all_gap = tmp_path / "all_gap.fa"
    p_all_gap.write_text(">a\n---\n>b\n---\n>c\n---\n>d\n---\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sense-codon"):
        read_codon_fasta(str(p_all_gap))

    p_bad_char = tmp_path / "bad_char.fa"
    p_bad_char.write_text(">a\nATG\n>b\nAXG\n>c\nATG\n>d\nATG\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid"):
        read_codon_fasta(str(p_bad_char))

    p_dup = tmp_path / "dup.fa"
    p_dup.write_text(">x\nATG\n>x\nATG\n>x_dup2\nATG\n>y\nATG\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        read_codon_fasta(str(p_dup))

    dedup = read_codon_fasta(str(p_dup), allow_duplicate_headers=True)
    assert len(set(dedup["taxa"])) == 4


def test_b04_b05_bundle_tree_intersection_recomputes_columns_and_protects_ref(tmp_path: Path):
    """B04/B05: Pruning extra FASTA taxa must not silently replace ref taxon or keep all-gap columns."""
    fa = tmp_path / "aln.fa"
    # Taxon 'dropped_wt' is first, has an internal stop at codon 2, and is the ONLY non-gap at codon 3.
    fa.write_text(
        ">dropped_wt\nATGTAAATG\n"
        ">t1\nATGTTT---\n"
        ">t2\nATGTTC---\n"
        ">t3\nATGTTA---\n"
        ">t4\nATGTTG---\n",
        encoding="utf-8",
    )
    nwk = tmp_path / "tree.nwk"
    nwk.write_text("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1);", encoding="utf-8")

    # Default ref_taxon is first FASTA taxon ('dropped_wt'), which is missing from tree -> must fail!
    with pytest.raises(ValueError, match="dropped_wt"):
        prepare_alignment_bundle(str(fa), tree_path=str(nwk))

    # Explicit --ref-taxon t1 routes cleanly and recomputes columns/stops strictly on retained taxa!
    bundle = prepare_alignment_bundle(str(fa), tree_path=str(nwk), ref_taxon="t1")
    assert bundle["taxa"] == ["t1", "t2", "t3", "t4"]
    assert bundle["ref_taxon_name"] == "t1"
    assert bundle["enc_codons"].shape == (2, 4)  # codon 3 (all-gap in t1..t4) stripped!
    assert bundle["orig_codon_pos_1based"].tolist() == [1, 2]
    assert bundle["internal_stop_triplets_masked"] == 0  # dropped_wt's stop excluded!
    assert bundle["dropped_fasta_taxa"] == ["dropped_wt"]
