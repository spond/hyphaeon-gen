"""Command-line interface for HyphAeon-Gen v4 (Rungs 0-4 Sparse-J)."""

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from .esm2_priors import extract_k4_esm2_and_graph, normalize_npz_path
from .inference import (
    _commit_staged_directory,
    _sha256_file,
    _write_landscape_files_to_dir,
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


def _same_path(a: Path, b: Path) -> bool:
    ra = a.expanduser().resolve(strict=False)
    rb = b.expanduser().resolve(strict=False)
    if ra == rb:
        return True
    if a.exists() and b.exists():
        try:
            return os.path.samefile(a, b)
        except OSError:
            return False
    return False


def _ensure_distinct_paths(named_paths: List[Tuple[str, Optional[Path]]]):
    active = [(lbl, Path(p)) for lbl, p in named_paths if p is not None]
    for i in range(len(active)):
        lbl_i, p_i = active[i]
        for j in range(i + 1, len(active)):
            lbl_j, p_j = active[j]
            if _same_path(p_i, p_j):
                raise ValueError(
                    f"Input/output path collision: '{lbl_i}' ({p_i}) and '{lbl_j}' ({p_j}) resolve to the same path; "
                    "specify distinct paths."
                )


def _atomic_write_text(path: Path, content: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_{path.name}"
    try:
        tmp_p.write_text(content, encoding="utf-8")
        os.replace(tmp_p, path)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)


def _nonneg_float(raw: str) -> float:
    v = float(raw)
    if not math.isfinite(v) or v < 0.0:
        raise argparse.ArgumentTypeError(f"Expected finite float >= 0.0, got {raw!r}.")
    return v


def _pos_float(raw: str) -> float:
    v = float(raw)
    if not math.isfinite(v) or v <= 0.0:
        raise argparse.ArgumentTypeError(f"Expected finite float > 0.0, got {raw!r}.")
    return v


def _unit_float(raw: str) -> float:
    v = float(raw)
    if not math.isfinite(v) or not (0.0 <= v <= 1.0):
        raise argparse.ArgumentTypeError(f"Expected float in [0.0, 1.0], got {raw!r}.")
    return v


def _fmt_opt_float(val: Optional[float], fmt: str, width: int) -> str:
    if val is None:
        return f"{'N/A':>{width}s}"
    return f"{float(val):{width}{fmt}}"


def _print_ladder_summary(ladder_res: dict, pair_rows: List[dict]):
    print(
        f"\n=== HyphAeon-Gen Ladder Summary: {ladder_res['gene_id']} "
        f"(L={ladder_res['L_codons']} codons, N={ladder_res['N_taxa']} taxa, tree={ladder_res['tree_source']}) ==="
    )
    print(f"{'Model / Rung':<30} {'Params':>7} {'Tree LogL':>13} {'LL/codon':>10} {'BIC':>13}")
    print("-" * 77)
    for rname, rinfo in ladder_res["rungs"].items():
        ll_str = _fmt_opt_float(rinfo.get("tree_total_ll"), ".2f", 13)
        ll_cod_str = _fmt_opt_float(rinfo.get("tree_ll_per_codon"), ".4f", 10)
        bic_str = _fmt_opt_float(rinfo.get("bic"), ".1f", 13)
        print(f"{rname:<30} {rinfo['n_params']:>7d} {ll_str} {ll_cod_str} {bic_str}")

    r4 = ladder_res["rungs"]["Rung4_HyphAeon_SparseJ"]
    hs_status = r4.get("hobolth_stone_status", "ok")
    if hs_status == "ok" and r4.get("hobolth_stone_delta_nats") is not None:
        se_val = r4.get("hobolth_stone_delta_se_nats")
        se_str = f"+-{se_val:.2f}" if se_val is not None else ""
        min_ess = r4.get("hobolth_stone_min_ESS")
        min_str = f", min_ESS={min_ess:.2f}" if min_ess is not None else ""
        hs_msg = f"pair-bridge delta = {r4['hobolth_stone_delta_nats']:+.2f}{se_str} nats (ESS={r4['hobolth_stone_mean_ESS']:.2f}{min_str})"
    else:
        hs_msg = f"pair-bridge delta = {hs_status}"
    print(
        f"\nRung 4 Sparse-J diagnostics: "
        f"{hs_msg} | "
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
    if int(args.n_bridges) < 0:
        raise ValueError(f"--n-bridges must be >= 0 (use 0 to skip bridge evaluation), got {args.n_bridges}.")

    out_dir = Path(args.out_dir)
    fasta_p = Path(args.fasta)
    tree_p = Path(args.tree) if args.tree else None
    ckpt_p = Path(args.checkpoint) if args.checkpoint else None
    cache_p = normalize_npz_path(args.k4_cache) if args.k4_cache else (out_dir / "k4_esm2_cache.npz")
    hyphy3_json_p = Path(args.export_hyphy3_json) if args.export_hyphy3_json else (out_dir / "landscape.hyphy3.json")

    # Preflight collision check before loading models, running ESM-2, or modifying out_dir
    fixed_outputs = [
        ("summary.json", out_dir / "summary.json"),
        ("sites.csv", out_dir / "sites.csv"),
        ("epistatic_pairs.csv", out_dir / "epistatic_pairs.csv"),
        ("tree.nwk", out_dir / "tree.nwk"),
        ("landscape.npz", out_dir / "landscape.npz"),
        ("run_manifest.json", out_dir / "run_manifest.json"),
        ("--export-hyphy3-json", hyphy3_json_p),
    ]
    _ensure_distinct_paths(
        [
            ("--fasta", fasta_p),
            ("--tree", tree_p),
            ("--checkpoint", ckpt_p),
            *fixed_outputs,
        ]
    )
    _ensure_distinct_paths([("--k4-cache", cache_p), ("--fasta", fasta_p), ("--tree", tree_p), *fixed_outputs])

    t_total0 = time.time()
    t_s = time.time()
    models = load_hyphaeon_gen(args.checkpoint, device=args.device)
    t_load = round(time.time() - t_s, 3)
    print(f"Loaded HyphAeon-Gen checkpoint on device={models['device']}", flush=True)

    t_s = time.time()
    bundle = prepare_alignment_bundle(
        args.fasta,
        tree_path=args.tree,
        gene_id=args.gene_id,
        ref_taxon=args.ref_taxon,
        allow_missing_branch_lengths=args.allow_missing_branch_lengths,
        allow_disjoint_pairs=args.allow_disjoint_pairs,
    )
    t_bundle = round(time.time() - t_s, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    if cache_p.exists() and not args.overwrite_cache:
        print(f"Using verified cached K=4 ESM-2 priors from {cache_p}", flush=True)
    else:
        print(
            f"Extracting K=4 phylogenetically dispersed float32 ESM-2 (650M) priors for "
            f"{bundle['gene_id']} (L={bundle['enc_codons'].shape[0]}, N={bundle['enc_codons'].shape[1]})...",
            flush=True,
        )
    t_s = time.time()
    k4_priors = extract_k4_esm2_and_graph(
        bundle["gene_id"],
        bundle["enc_codons"],
        bundle["enc_aas"],
        bundle["dist_mat"],
        models["r3_model"],
        models["device"],
        cache_path=cache_p,
        overwrite_cache=args.overwrite_cache,
    )
    t_k4 = round(time.time() - t_s, 3)

    t_s = time.time()
    land = infer_sparsej_landscape(
        bundle,
        k4_priors,
        models,
        rung4b=bool(getattr(args, "rung4b", False)),
        pdb_path=getattr(args, "pdb", None),
        plm_contact_scale=getattr(args, "plm_contact_scale", None),
        physicochem_contact_scale=getattr(args, "physicochem_contact_scale", None),
        anisotropic_pdb_scale=getattr(args, "anisotropic_pdb_scale", None),
        holo_pdb_scale=getattr(args, "holo_pdb_scale", None),
        branch_indep_veto_gamma=getattr(args, "branch_indep_veto_gamma", None),
    )
    t_infer = round(time.time() - t_s, 3)

    t_s = time.time()
    ladder_res = evaluate_alignment_ladder(
        bundle,
        land,
        models,
        run_fel=not args.skip_fel,
        n_bridges=args.n_bridges,
        strict_convergence=not args.allow_unconverged,
    )
    t_ladder = round(time.time() - t_s, 3)

    site_rows = build_site_table(bundle, land, ladder_res)
    pair_rows = extract_epistatic_pairs(bundle, land)

    stage_timings = {
        "load_checkpoint_sec": t_load,
        "prepare_bundle_sec": t_bundle,
        "k4_esm2_sec": t_k4,
        "infer_landscape_sec": t_infer,
        "evaluate_ladder_sec": t_ladder,
        "total_analyze_sec": round(time.time() - t_total0, 3),
    }
    prov_extra = {
        "k4_cache_path": str(cache_p.resolve()),
        "k4_cache_sha256": _sha256_file(cache_p),
        "run_fel": not args.skip_fel,
        "n_bridges": int(args.n_bridges),
        "stage_timings_sec": stage_timings,
    }

    # Stage all artifacts (including hyphy3 JSON) before committing any file into out_dir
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
            provenance_extra=prov_extra,
            run_id=run_id,
        )
        staged_hyphy = staging_dir / "_external_hyphy3.json"
        export_hyphy3_landscape_json(
            staged_hyphy,
            bundle,
            land,
            models,
            c_r3=ladder_res["c_r3"],
            c_r4=ladder_res["c_r4"],
        )
        _commit_staged_directory(
            staging_dir,
            out_dir,
            run_id,
            extra_staged_moves=[(staged_hyphy, hyphy3_json_p)],
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    _print_ladder_summary(ladder_res, pair_rows)
    print(
        f"\nSaved summary.json, sites.csv, epistatic_pairs.csv, tree.nwk, "
        f"landscape.npz, run_manifest.json, and {hyphy3_json_p.name} -> {out_dir}"
    )
    return 0


def validate_smoke_test_results(
    db_err: float,
    ladder_res: dict,
    pair_rows: List[dict],
    sim_shape: Tuple[int, int],
    obs_shape: Tuple[int, int],
    sim_stats: dict,
    scored_variants: List[dict],
    golden: Optional[dict] = None,
):
    """Enforce numerical smoke-test regression gates using explicit RuntimeError checks (active under `python -O`)."""
    if not math.isfinite(float(db_err)) or not (db_err < 1e-12):
        raise RuntimeError(f"Smoke gate failed: 61^L detailed balance error {db_err:.3e} >= 1e-12.")
    if sim_shape != obs_shape:
        raise RuntimeError(f"Smoke gate failed: simulated alignment shape {sim_shape} != {obs_shape}.")

    rungs = ladder_res.get("rungs", {})
    r0_ll = rungs.get("Rung0_MG94_CF3x4_MultiHit", {}).get("tree_total_ll")
    r2a = rungs.get("Rung2a_Dispersed_K4_ESM2", {})
    r3_ll = rungs.get("Rung3_HyphAeon_Site", {}).get("tree_total_ll")
    r4 = rungs.get("Rung4_HyphAeon_SparseJ", {})

    exp_r0 = golden["fitted_ladder"]["Rung0_MG94_CF3x4_MultiHit"]["tree_total_ll"] if golden else -14576.9929
    exp_r3 = golden["fitted_ladder"]["Rung3_HyphAeon_Site"]["tree_total_ll"] if golden else -12374.2874
    exp_edges = golden["sparsej_invariants"]["n_active_undir_edges"] if golden else 807

    if r0_ll is None or not math.isfinite(float(r0_ll)) or abs(float(r0_ll) - exp_r0) > 0.05:
        raise RuntimeError(f"Smoke gate failed: Rung 0 Tree LogL {r0_ll} != expected {exp_r0:.2f} (+-0.05).")
    if (
        r2a.get("fit_status") != "converged"
        or r2a.get("tree_total_ll") is None
        or not math.isfinite(float(r2a["tree_total_ll"]))
        or abs(float(r2a["tree_total_ll"]) - (-13013.2373)) > 0.15
    ):
        raise RuntimeError(f"Smoke gate failed: Rung 2a did not converge to expected MLE (-13013.24): {r2a}.")
    if r3_ll is None or not math.isfinite(float(r3_ll)) or abs(float(r3_ll) - exp_r3) > 0.05:
        raise RuntimeError(f"Smoke gate failed: Rung 3 Tree LogL {r3_ll} != expected {exp_r3:.2f} (+-0.05).")
    if r4.get("tree_total_ll") is not None:
        raise RuntimeError("Smoke gate failed: Rung 4 tree_total_ll must be None (unsupported) in Report v2.")
    if r4.get("n_active_undir_edges") != exp_edges:
        raise RuntimeError(f"Smoke gate failed: active edges {r4.get('n_active_undir_edges')} != {exp_edges}.")
    if r4.get("hobolth_stone_status") != "ok":
        raise RuntimeError(f"Smoke gate failed: hobolth_stone_status={r4.get('hobolth_stone_status')!r}.")
    delta_hs = r4.get("hobolth_stone_delta_nats")
    ess_hs = r4.get("hobolth_stone_mean_ESS")
    if delta_hs is None or not math.isfinite(float(delta_hs)) or not (120.0 <= float(delta_hs) <= 170.0):
        raise RuntimeError(f"Smoke gate failed: Hobolth-Stone delta {delta_hs} outside [120.0, 170.0] nats.")
    if ess_hs is None or not math.isfinite(float(ess_hs)) or float(ess_hs) < 10.0:
        raise RuntimeError(f"Smoke gate failed: Hobolth-Stone mean ESS {ess_hs} < 10.0.")

    if not pair_rows:
        raise RuntimeError("Smoke gate failed: empty epistatic_pairs list.")
    top_p = pair_rows[0]
    jf = float(top_p["J_frobenius"])
    if (top_p["codon_i_1based"], top_p["codon_j_1based"]) != (196, 204) or not math.isfinite(jf) or abs(jf - 2.28937) > 1e-3:
        raise RuntimeError(f"Smoke gate failed: unexpected top epistatic pair {top_p}.")

    jsd = sim_stats.get("mean_site_jsd")
    if jsd is None or not math.isfinite(float(jsd)) or not (0.0 < float(jsd) < 0.08):
        raise RuntimeError(f"Smoke gate failed: simulated mean_site_jsd={jsd} outside (0.0, 0.08).")

    if not scored_variants:
        raise RuntimeError("Smoke gate failed: empty scored_variants.")
    dm = scored_variants[-1]
    de4 = float(dm["delta_E_rung4_sparsej"])
    dde4 = float(dm["epistatic_ddE_rung4"])
    if not (math.isfinite(de4) and math.isfinite(dde4)) or abs(de4 - (-12.1016)) > 1e-3 or abs(dde4 - 0.19317) > 1e-3:
        raise RuntimeError(f"Smoke gate failed: double-mutant T196A:L204A parity mismatch: {dm}.")


def cmd_smoke_test(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent.parent
    env_ex = os.environ.get("HYPHAEON_GEN_EXAMPLE_DIR", "").strip()
    if args.example_dir:
        ex_dir = Path(args.example_dir).expanduser()
    elif env_ex:
        ex_dir = Path(env_ex).expanduser()
    else:
        ex_dir = repo_root / "examples" / "tpk1"
    fasta_p = ex_dir / "tpk1_64mammals.fasta"
    tree_p = ex_dir / "tpk1_64mammals.nwk"
    k4_p = ex_dir / "tpk1_k4_esm2_cache.npz"
    golden_p = ex_dir / "tpk1_hyphy3_regression_golden.json"
    if not (fasta_p.is_file() and tree_p.is_file() and k4_p.is_file()):
        raise FileNotFoundError(
            f"Bundled smoke-test example files missing under {ex_dir}. "
            "Code-only wheel/sdist installations omit `examples/` and `checkpoints/`; "
            "run from a repository checkout or set `--example-dir` / `$HYPHAEON_GEN_EXAMPLE_DIR` "
            "and `--checkpoint` / `$HYPHAEON_GEN_CHECKPOINT`."
        )
    golden = json.loads(golden_p.read_text(encoding="utf-8")) if golden_p.is_file() else None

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
        f"[2/4] Verified sampled 1H/2H/3H/syn MultiHit + Sparse-J detailed balance: "
        f"max error = {land['db_61L_err']:.2e} (< 1e-12)"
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
    validate_smoke_test_results(
        land["db_61L_err"],
        ladder_res,
        pair_rows,
        sim_cod.shape,
        bundle["enc_codons"].shape,
        sim_stats,
        sc,
        golden=golden,
    )
    print(f"[4/4] Multi-mutant Delta E & epistatic ddE scoring OK: {sc[-1]}")
    print("\nSMOKE TEST PASSED (all numerical regression gates verified).")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    land_p = Path(args.landscape)
    out_fasta = Path(args.out_fasta)

    if args.mode == "tree":
        _ensure_distinct_paths([("--landscape", land_p), ("--out-fasta", out_fasta)])
        bundle, land, _, c_r4 = load_saved_landscape(args.landscape)
        sim_cod, stats = simulate_coupled_tree(
            bundle["tree_root"],
            bundle["taxa"],
            bundle["enc_codons"],
            land,
            c_scale=c_r4,
            m_max=land.get("m_max"),
            seed=args.seed,
        )
        lines = [
            f">{tname}\n{''.join(SENSE_CODONS[int(c)] for c in sim_cod[:, ti])}\n"
            for ti, tname in enumerate(bundle["taxa"])
        ]
        _atomic_write_text(out_fasta, "".join(lines))
        print(f"Wrote simulated {len(bundle['taxa'])}-taxon codon alignment -> {out_fasta}")
        print(json.dumps(stats, indent=2, allow_nan=False))
    else:
        if int(args.n_samples) < 1:
            raise ValueError(f"--n-samples must be >= 1 for --mode denovo, got {args.n_samples}.")
        if int(args.mh_steps_per_site) < 1:
            raise ValueError(
                f"--mh-steps-per-site must be >= 1 for --mode denovo coupled MH sampling, got {args.mh_steps_per_site}."
            )
        if args.out_aa_fasta:
            aa_fasta = Path(args.out_aa_fasta)
        else:
            if out_fasta.suffix.lower() == ".faa":
                raise ValueError(
                    f"--out-fasta ({out_fasta}) ends in '.faa' and would collide with the derived companion amino-acid "
                    "FASTA. Use a nucleotide suffix (e.g. '.fasta' / '.fna') or pass --out-aa-fasta explicitly."
                )
            aa_fasta = out_fasta.with_suffix(".faa")
        _ensure_distinct_paths(
            [("--landscape", land_p), ("--out-fasta", out_fasta), ("companion AA FASTA", aa_fasta)]
        )

        _, land, _, _ = load_saved_landscape(args.landscape)
        samples = sample_denovo_equilibrium(
            land, n_samples=args.n_samples, mh_steps_per_site=args.mh_steps_per_site, seed=args.seed
        )
        nt_lines = [
            f">{s['sample_id']} aa_id_vs_ref={s['aa_identity_vs_ref']:.4f} E={s['e_final']:.2f}\n{s['nt_seq']}\n"
            for s in samples
        ]
        aa_lines = [
            f">{s['sample_id']} aa_id_vs_ref={s['aa_identity_vs_ref']:.4f} E={s['e_final']:.2f}\n{s['aa_seq']}\n"
            for s in samples
        ]
        _atomic_write_text(out_fasta, "".join(nt_lines))
        _atomic_write_text(aa_fasta, "".join(aa_lines))
        print(f"Wrote {len(samples)} de novo coupled-MH codon sequences -> {out_fasta} (and AA -> {aa_fasta})")
    return 0


def cmd_score_variants(args: argparse.Namespace) -> int:
    land_p = Path(args.landscape)
    in_csv_p = Path(args.variants_csv) if args.variants_csv else None
    out_csv_p = Path(args.out_csv) if args.out_csv else None
    _ensure_distinct_paths(
        [("--landscape", land_p), ("--variants-csv", in_csv_p), ("--out-csv", out_csv_p)]
    )

    specs: List[str] = []
    if args.mutations is not None:
        raw_muts = args.mutations.split(",")
        if not raw_muts or any(not s.strip() for s in raw_muts):
            raise ValueError(f"Malformed --mutations argument {args.mutations!r} (contains empty specification).")
        specs.extend([s.strip() for s in raw_muts])

    if in_csv_p is not None:
        with open(in_csv_p, "r", encoding="utf-8", newline="") as fh:
            first_row = next(csv.reader(fh), None)
            if not first_row:
                raise ValueError(f"CSV file {in_csv_p} is empty or lacks a header row.")
            clean_headers = [h.strip() for h in first_row]
            if any(not h for h in clean_headers):
                raise ValueError(f"CSV file {in_csv_p} contains an empty column header.")
            if len(set(clean_headers)) != len(clean_headers):
                raise ValueError(f"Duplicate column headers in CSV file {in_csv_p}: {first_row}.")
            col = args.mutation_col
            if col not in first_row:
                raise ValueError(
                    f"Column '{col}' not found in {in_csv_p}; available columns: {first_row}. "
                    "Pass --mutation-col <column_name>."
                )
            col_idx = first_row.index(col)
            for row_num, row_vals in enumerate(csv.reader(fh), 2):
                if not row_vals:
                    continue
                if col_idx >= len(row_vals):
                    raise ValueError(f"Row {row_num} in {in_csv_p} is missing column '{col}'.")
                cell = row_vals[col_idx].strip()
                if not cell:
                    raise ValueError(f"Empty/blank mutation specification in column '{col}' at row {row_num} of {in_csv_p}.")
                specs.append(cell)

    if not specs:
        raise ValueError("Provide --mutations (e.g. 'A45V,K120E:D214N') and/or --variants-csv with at least 1 row.")

    bundle, land, _, _ = load_saved_landscape(args.landscape)
    rows = score_mutation_specs(
        bundle["orig_codon_pos_1based"],
        land,
        specs,
        allow_imputed_ref=args.allow_imputed_ref,
        rung5=bool(getattr(args, "rung5", False)),
        score_regime=getattr(args, "score_regime", "evolutionary"),
        enc_aas=bundle.get("enc_aas"),
        dist_mat=bundle.get("dist_mat"),
        enc_codons=bundle.get("enc_codons"),
        surface_exposure_scale=getattr(args, "surface_exposure_scale", None),
        depth_unary_alpha=getattr(args, "depth_unary_alpha", None),
        clique3_scale=getattr(args, "clique3_scale", None),
        observation_link=getattr(args, "observation_link", "identity"),
        floor_margin_nats=float(getattr(args, "floor_margin_nats", 4.0)),
    )
    if out_csv_p is not None:
        import io

        sio = io.StringIO()
        writer = csv.DictWriter(sio, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        _atomic_write_text(out_csv_p, sio.getvalue())
        print(f"Wrote {len(rows)} variant scores -> {out_csv_p}")
    elif getattr(args, "report_depth_composition", False):
        from .rung5 import summarize_depth_composition

        print(json.dumps({"variants": rows, "depth_composition": summarize_depth_composition(rows)}, indent=2, allow_nan=False))
    else:
        print(json.dumps(rows, indent=2, allow_nan=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hyphaeon-gen",
        description="HyphAeon-Gen v4: Amortized reversible codon-level epistatic evolutionary landscapes",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_sm = sub.add_parser("smoke-test", help="Run fast offline verification on bundled TPK1 example")
    p_sm.add_argument("--checkpoint", type=str, default=None)
    p_sm.add_argument("--example-dir", type=str, default=None, help="Optional path to examples/tpk1 directory")
    p_sm.add_argument("--device", type=str, default="auto")
    p_sm.set_defaults(func=cmd_smoke_test)

    p_an = sub.add_parser("analyze", help="Infer Rung 0-4 Sparse-J landscape & epistasis on a coding FASTA")
    p_an.add_argument("--fasta", type=str, required=True, help="Aligned in-frame coding nucleotide FASTA")
    p_an.add_argument("--tree", type=str, default=None, help="Optional Newick tree (auto-infers NJ tree if omitted)")
    p_an.add_argument("--out-dir", type=str, required=True, help="Output directory for JSON/CSV/NPZ artifacts")
    p_an.add_argument("--gene-id", type=str, default=None, help="Optional gene/protein identifier")
    p_an.add_argument("--ref-taxon", type=str, default=None, help="Optional reference taxon name (defaults to first FASTA record)")
    p_an.add_argument("--k4-cache", type=str, default=None, help="Optional path to save/load K=4 ESM-2 .npz cache")
    p_an.add_argument("--rung4b", action="store_true", help="Enable Rung 4b conserved-contact completion pathway for phylogenetically sparse contacts")
    p_an.add_argument("--pdb", type=str, default=None, help="Optional monomer/oligomer/holo PDB structure for Rung 4b anisotropic, partner, and prosthetic HETATM contacts")
    p_an.add_argument("--plm-contact-scale", type=_nonneg_float, default=None, help="Override Rung 4b bidirectional ESM-2 contact scale (>=0; default 0.25 with --rung4b)")
    p_an.add_argument("--physicochem-contact-scale", type=_nonneg_float, default=None, help="Override Rung 4b burial/one-sided-steric contact scale (>=0; default 0.15 with --rung4b)")
    p_an.add_argument("--anisotropic-pdb-scale", type=_nonneg_float, default=None, help="Override Rung 4b PDB sidechain-orientation/burial scale (>=0; default 0.20 with --rung4b --pdb)")
    p_an.add_argument("--holo-pdb-scale", type=_nonneg_float, default=None, help="Override Rung 4b PDB homodimer/partner/prosthetic-HETATM scale (>=0; default 0.25 with --rung4b --pdb)")
    p_an.add_argument("--branch-indep-veto-gamma", type=_nonneg_float, default=None, help="Override Rung 4b independent-turnover veto decay (>=0; default 0.50 with --rung4b)")
    p_an.add_argument("--overwrite-cache", action="store_true", help="Recompute and overwrite an existing K=4 cache")
    p_an.add_argument(
        "--export-hyphy3-json",
        type=str,
        default=None,
        help="Optional output path for C++20 hyphy3_landscape_v1 JSON (defaults to <out_dir>/landscape.hyphy3.json)",
    )
    p_an.add_argument("--skip-fel", action="store_true", help="Skip sitewise FEL/ExcessFEL fits")
    p_an.add_argument("--n-bridges", type=int, default=64, help="Hobolth-Stone bridges per pair (0 skips bridge evaluation)")
    p_an.add_argument("--allow-missing-branch-lengths", action="store_true", help="Allow omitted branch lengths (default 0) in --tree")
    p_an.add_argument("--allow-disjoint-pairs", action="store_true", help="Allow 0.5 fallback distance when two taxa share 0 sense codons")
    p_an.add_argument("--allow-unconverged", action="store_true", help="Record unconverged optimizer warning instead of failing")
    p_an.add_argument("--checkpoint", type=str, default=None)
    p_an.add_argument("--device", type=str, default="auto")
    p_an.set_defaults(func=cmd_analyze)

    p_sim = sub.add_parser("simulate", help="Simulate coding sequences down the tree or de novo via coupled MH")
    p_sim.add_argument("--landscape", type=str, required=True, help="Path to landscape.npz from `analyze`")
    p_sim.add_argument("--mode", choices=["tree", "denovo"], default="tree")
    p_sim.add_argument("--out-fasta", type=str, required=True, help="Output nucleotide FASTA file path")
    p_sim.add_argument("--out-aa-fasta", type=str, default=None, help="Optional amino-acid FASTA path for --mode denovo")
    p_sim.add_argument("--n-samples", type=int, default=5, help="Number of sequences (>=1) for --mode denovo")
    p_sim.add_argument("--mh-steps-per-site", type=int, default=40, help="Coupled MH steps per site (>=1) for --mode denovo")
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.set_defaults(func=cmd_simulate)

    p_var = sub.add_parser("score-variants", help="Score single or multi-mutant specs (e.g. A45V,K120E:D214N)")
    p_var.add_argument("--landscape", type=str, required=True, help="Path to landscape.npz from `analyze`")
    p_var.add_argument("--mutations", type=str, default=None, help="Comma-separated 1-based AA mutations")
    p_var.add_argument("--variants-csv", type=str, default=None, help="Optional CSV containing mutation specs")
    p_var.add_argument("--mutation-col", type=str, default="mutant", help="Required column name in --variants-csv")
    p_var.add_argument("--allow-imputed-ref", action="store_true", help="Allow scoring at positions where the reference taxon was gapped")
    p_var.add_argument("--rung5", action="store_true", help="Enable Rung 5 ACL Empirical-Bayes + surface-exposure + gauge-invariant multi-mutant phenotype layer")
    p_var.add_argument(
        "--score-regime",
        choices=["evolutionary", "empirical-bayes", "plm"],
        default="evolutionary",
        help="Scoring regime ('empirical-bayes' activated automatically by --rung5)",
    )
    p_var.add_argument(
        "--observation-link",
        choices=["identity", "proteolysis-floor", "abundance-burial", "survival-cliff"],
        default="identity",
        help="Rung 5 assay observation link g(E) separating specific contact epistasis from detection/folding non-linearities",
    )
    p_var.add_argument("--floor-margin-nats", type=_pos_float, default=4.0, help="Margin in nats (>0) from WT to assay floor/cliff")
    p_var.add_argument("--surface-exposure-scale", type=_unit_float, default=None, help="Override Rung 5 surface-exposure weight in [0,1] (default 0.40 with --rung5)")
    p_var.add_argument("--depth-unary-alpha", type=_nonneg_float, default=None, help="Override Rung 5 k>=3 contact-unary damping exponent (default 1.0 with --rung5)")
    p_var.add_argument("--clique3-scale", type=_nonneg_float, default=None, help="Override Rung 5 WT-annihilating 3-body clique K_ijk scale (default 0.35 with --rung5)")
    p_var.add_argument("--report-depth-composition", action="store_true", help="Include depth-composition R_k summary in JSON output")
    p_var.add_argument("--out-csv", type=str, default=None, help="Optional output CSV path")
    p_var.set_defaults(func=cmd_score_variants)

    return p


def main(argv: List[str] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
