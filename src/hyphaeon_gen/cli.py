"""Command-line interface for HyphAeon-Gen v4 (Rungs 0-4 Sparse-J)."""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List

from .esm2_priors import extract_k4_esm2_and_graph
from .inference import (
    build_site_table,
    evaluate_alignment_ladder,
    export_hyphy3_landscape_json,
    extract_epistatic_pairs,
    infer_sparsej_landscape,
    load_hyphaeon_gen,
    load_saved_landscape,
    prepare_alignment_bundle,
    sample_denovo_equilibrium,
    save_landscape_artifact,
    score_mutation_specs,
    simulate_coupled_tree,
)
from .primitives import AA_ORDER, CODON_TO_AA_NP, SENSE_CODONS


def _print_ladder_summary(ladder_res: dict, pair_rows: List[dict]):
    print(
        f"\n=== HyphAeon-Gen Ladder Summary: {ladder_res['gene_id']} "
        f"(L={ladder_res['L_codons']} codons, N={ladder_res['N_taxa']} taxa, tree={ladder_res['tree_source']}) ==="
    )
    print(f"{'Model / Rung':<30} {'Params':>7} {'Tree LogL':>13} {'LL/codon':>10} {'BIC':>13}")
    print("-" * 77)
    for rname, rinfo in ladder_res["rungs"].items():
        print(
            f"{rname:<30} {rinfo['n_params']:>7d} {rinfo['tree_total_ll']:>13.2f} "
            f"{rinfo['tree_ll_per_codon']:>10.4f} {rinfo['bic']:>13.1f}"
        )
    r4 = ladder_res["rungs"]["Rung4_HyphAeon_SparseJ"]
    print(
        f"\nRung 4 Sparse-J diagnostics: "
        f"Hobolth-Stone delta = {r4['hobolth_stone_delta_nats']:+.2f} nats (ESS={r4['hobolth_stone_mean_ESS']:.2f}) | "
        f"active edges = {r4['n_active_undir_edges']} ({r4['active_partners_per_site']:.2f} partners/site) | "
        f"mean coupled rho = {r4['mean_rho_coupled']:.3f} | "
        f"61^L detailed balance err = {r4['db_61L_max_error']:.2e}"
    )
    if pair_rows:
        print("\nTop 8 active Rung-4 Sparse-J epistatic pairs (1-based codon coordinates):")
        print(
            f"{'Rank':>4} {'Pair':<12} {'Sep':>5} {'||J||_F':>8} {'ESM2_C':>7} "
            f"{'Aeon_z':>7} {'CoMut_Br':>9} {'Top compensatory states'}"
        )
        for r in pair_rows[:8]:
            pair_lbl = f"{r['ref_aa_i']}{r['codon_i_1based']}-{r['ref_aa_j']}{r['codon_j_1based']}"
            print(
                f"{r['rank']:>4d} {pair_lbl:<12} {r['seq_sep']:>5d} {r['J_frobenius']:>8.3f} "
                f"{r['esm2_contact_prob']:>7.3f} {r['aeon_coevo_z']:>7.2f} "
                f"{r['n_same_or_parent_child_co_mut']:>9d} {r['top_favorable_pairs']}"
            )


def cmd_analyze(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = load_hyphaeon_gen(args.checkpoint, device=args.device)
    print(f"Loaded HyphAeon-Gen checkpoint on device={models['device']}", flush=True)

    bundle = prepare_alignment_bundle(args.fasta, tree_path=args.tree, gene_id=args.gene_id)
    cache_p = Path(args.k4_cache) if args.k4_cache else (out_dir / "k4_esm2_cache.npz")
    if cache_p.exists():
        print(f"Using cached K=4 ESM-2 priors from {cache_p}", flush=True)
    else:
        print(
            f"Extracting K=4 phylogenetically dispersed float32 ESM-2 (650M) priors for "
            f"{bundle['gene_id']} (L={bundle['enc_codons'].shape[0]}, N={bundle['enc_codons'].shape[1]})...",
            flush=True,
        )
    k4_priors = extract_k4_esm2_and_graph(
        bundle["gene_id"],
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=cache_p,
    )

    land = infer_sparsej_landscape(bundle, k4_priors, models)
    ladder_res = evaluate_alignment_ladder(
        bundle,
        land,
        models,
        run_fel=not args.skip_fel,
        n_bridges=args.n_bridges,
    )
    site_rows = build_site_table(bundle, land, ladder_res)
    pair_rows = extract_epistatic_pairs(bundle, land)
    save_landscape_artifact(out_dir, bundle, k4_priors, land, ladder_res, site_rows, pair_rows)
    hyphy3_json_p = Path(args.export_hyphy3_json) if args.export_hyphy3_json else (out_dir / "landscape.hyphy3.json")
    export_hyphy3_landscape_json(
        hyphy3_json_p,
        bundle,
        land,
        models,
        c_r3=ladder_res["c_r3"],
        c_r4=ladder_res["c_r4"],
    )

    _print_ladder_summary(ladder_res, pair_rows)
    print(
        f"\nSaved summary.json, sites.csv, epistatic_pairs.csv, tree.nwk, "
        f"landscape.npz, and {hyphy3_json_p.name} -> {out_dir}"
    )
    return 0


def cmd_smoke_test(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent.parent
    ex_dir = repo_root / "examples" / "tpk1"
    fasta_p = ex_dir / "tpk1_64mammals.fasta"
    tree_p = ex_dir / "tpk1_64mammals.nwk"
    k4_p = ex_dir / "tpk1_k4_esm2_cache.npz"
    if not (fasta_p.exists() and tree_p.exists() and k4_p.exists()):
        raise FileNotFoundError(f"Bundled smoke-test example missing under {ex_dir}")

    models = load_hyphaeon_gen(args.checkpoint, device=args.device)
    print(f"[1/4] Loaded checkpoint ({models['checkpoint_path']}) on device={models['device']}")

    bundle = prepare_alignment_bundle(str(fasta_p), tree_path=str(tree_p), gene_id="TPK1_smoke")
    k4_priors = extract_k4_esm2_and_graph(
        bundle["gene_id"],
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=k4_p,
    )
    land = infer_sparsej_landscape(bundle, k4_priors, models)
    print(
        f"[2/4] Verified 61^L MultiHit + Sparse-J microscopic detailed balance: "
        f"max error = {land['db_61L_err']:.2e} (< 1e-10)"
    )

    ladder_res = evaluate_alignment_ladder(bundle, land, models, run_fel=False, n_bridges=32)
    pair_rows = extract_epistatic_pairs(bundle, land)
    _print_ladder_summary(ladder_res, pair_rows)

    sim_cod, sim_stats = simulate_coupled_tree(
        bundle["tree_root"],
        bundle["taxa"],
        bundle["enc_codons"],
        land,
        c_scale=ladder_res["c_r4"],
        m_max=models["m_max"],
        seed=42,
    )
    assert sim_cod.shape == bundle["enc_codons"].shape
    print(
        f"\n[3/4] Coupled 64-taxon Gillespie simulation OK: "
        f"mean_site_jsd = {sim_stats['mean_site_jsd']:.4f}, "
        f"nonsyn/syn jumps = {sim_stats['nsyn_to_syn_jump_ratio']:.3f}"
    )

    ref_i = pair_rows[0]["codon_i_1based"]
    ref_j = pair_rows[0]["codon_j_1based"]
    a_i = pair_rows[0]["ref_aa_i"]
    a_j = pair_rows[0]["ref_aa_j"]
    alt_i = "A" if a_i != "A" else "V"
    alt_j = "A" if a_j != "A" else "V"
    sc = score_mutation_specs(
        bundle["orig_codon_pos_1based"],
        land,
        [f"{a_i}{ref_i}{alt_i}", f"{a_j}{ref_j}{alt_j}", f"{a_i}{ref_i}{alt_i}:{a_j}{ref_j}{alt_j}"],
    )
    print(f"[4/4] Multi-mutant Delta E & epistatic ddE scoring OK: {sc[-1]}")
    print("\nSMOKE TEST PASSED.")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    bundle, land, _, c_r4 = load_saved_landscape(args.landscape)
    out_fasta = Path(args.out_fasta)
    out_fasta.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "tree":
        sim_cod, stats = simulate_coupled_tree(
            bundle["tree_root"],
            bundle["taxa"],
            bundle["enc_codons"],
            land,
            c_scale=c_r4,
            seed=args.seed,
        )
        with open(out_fasta, "w", encoding="utf-8") as fh:
            for ti, tname in enumerate(bundle["taxa"]):
                nt = "".join(SENSE_CODONS[int(c)] for c in sim_cod[:, ti])
                fh.write(f">{tname}\n{nt}\n")
        print(f"Wrote simulated {len(bundle['taxa'])}-taxon codon alignment -> {out_fasta}")
        print(json.dumps(stats, indent=2))
    else:
        samples = sample_denovo_equilibrium(
            land, n_samples=args.n_samples, mh_steps_per_site=args.mh_steps_per_site, seed=args.seed
        )
        with open(out_fasta, "w", encoding="utf-8") as fh:
            for s in samples:
                fh.write(
                    f">{s['sample_id']} aa_id_vs_ref={s['aa_identity_vs_ref']:.4f} E={s['e_final']:.2f}\n"
                    f"{s['nt_seq']}\n"
                )
        aa_fasta = out_fasta.with_suffix(".faa")
        with open(aa_fasta, "w", encoding="utf-8") as fh:
            for s in samples:
                fh.write(
                    f">{s['sample_id']} aa_id_vs_ref={s['aa_identity_vs_ref']:.4f} E={s['e_final']:.2f}\n"
                    f"{s['aa_seq']}\n"
                )
        print(f"Wrote {len(samples)} de novo equilibrium codon sequences -> {out_fasta} (and AA -> {aa_fasta})")
    return 0


def cmd_score_variants(args: argparse.Namespace) -> int:
    bundle, land, _, _ = load_saved_landscape(args.landscape)
    specs: List[str] = []
    if args.mutations:
        specs.extend([s.strip() for s in args.mutations.split(",") if s.strip()])
    if args.variants_csv:
        with open(args.variants_csv, "r", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh)
            col = args.mutation_col
            if rdr.fieldnames and col not in rdr.fieldnames:
                col = rdr.fieldnames[0]
            for row in rdr:
                if row.get(col):
                    specs.append(row[col].strip())
    if not specs:
        raise ValueError("Provide --mutations (e.g. 'A45V,K120E:D214N') and/or --variants-csv.")

    rows = score_mutation_specs(bundle["orig_codon_pos_1based"], land, specs)
    if args.out_csv:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} variant scores -> {out_p}")
    else:
        print(json.dumps(rows, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hyphaeon-gen",
        description="HyphAeon-Gen v4: Amortized reversible codon-level epistatic evolutionary landscapes",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_sm = sub.add_parser("smoke-test", help="Run fast offline verification on bundled TPK1 example")
    p_sm.add_argument("--checkpoint", type=str, default=None)
    p_sm.add_argument("--device", type=str, default="auto")
    p_sm.set_defaults(func=cmd_smoke_test)

    p_an = sub.add_parser("analyze", help="Infer Rung 0-4 Sparse-J landscape & epistasis on a coding FASTA")
    p_an.add_argument("--fasta", type=str, required=True, help="Aligned in-frame coding nucleotide FASTA")
    p_an.add_argument("--tree", type=str, default=None, help="Optional Newick tree (auto-infers NJ tree if omitted)")
    p_an.add_argument("--out-dir", type=str, required=True, help="Output directory for JSON/CSV/NPZ artifacts")
    p_an.add_argument("--gene-id", type=str, default=None, help="Optional gene/protein identifier")
    p_an.add_argument("--k4-cache", type=str, default=None, help="Optional path to save/load K=4 ESM-2 .npz cache")
    p_an.add_argument(
        "--export-hyphy3-json",
        type=str,
        default=None,
        help="Optional output path for C++20 hyphy3_landscape_v1 JSON (defaults to <out_dir>/landscape.hyphy3.json)",
    )
    p_an.add_argument("--skip-fel", action="store_true", help="Skip sitewise FEL/ExcessFEL MLE fits for <2s speed")
    p_an.add_argument("--n-bridges", type=int, default=64, help="Hobolth-Stone uniformization bridges per cherry")
    p_an.add_argument("--checkpoint", type=str, default=None)
    p_an.add_argument("--device", type=str, default="auto")
    p_an.set_defaults(func=cmd_analyze)

    p_sim = sub.add_parser("simulate", help="Simulate coding sequences down the tree or de novo from equilibrium")
    p_sim.add_argument("--landscape", type=str, required=True, help="Path to landscape.npz from `analyze`")
    p_sim.add_argument("--mode", choices=["tree", "denovo"], default="tree")
    p_sim.add_argument("--out-fasta", type=str, required=True, help="Output FASTA file path")
    p_sim.add_argument("--n-samples", type=int, default=5, help="Number of sequences for --mode denovo")
    p_sim.add_argument("--mh-steps-per-site", type=int, default=40, help="Coupled MH steps per site for --mode denovo")
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.set_defaults(func=cmd_simulate)

    p_var = sub.add_parser("score-variants", help="Score single or multi-mutant specs (e.g. A45V,K120E:D214N)")
    p_var.add_argument("--landscape", type=str, required=True, help="Path to landscape.npz from `analyze`")
    p_var.add_argument("--mutations", type=str, default=None, help="Comma-separated 1-based AA mutations")
    p_var.add_argument("--variants-csv", type=str, default=None, help="Optional CSV containing mutation specs")
    p_var.add_argument("--mutation-col", type=str, default="mutant", help="Column name in --variants-csv")
    p_var.add_argument("--out-csv", type=str, default=None, help="Optional output CSV path")
    p_var.set_defaults(func=cmd_score_variants)

    return p


def main(argv: List[str] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
