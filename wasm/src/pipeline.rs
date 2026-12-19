use crate::hgw::HgwModelWeights;
use crate::linalg::{
    compile_level_tree, compute_invariant_mds_coordinates, compute_site_acl_tree_weights,
    compute_site_teff_from_tree, neighbor_joining_from_dist, phylo_coevo_matrix,
    select_k_dispersed_medoids, whiten_mat, LevelTree,
};
use crate::markov::{
    aa_char, aa_idx_from_char, build_multihit_qmut, build_site_eigen_system, c3pg1_oe_and_gc3,
    compute_empirical_cf3x4, compute_equilibrium_aa_marginal, count_cherry_cosubs,
    encode_aligned_codons, evaluate_r4_cherry_bridges, extract_sister_cherries,
    felsenstein_all_sites, felsenstein_site_ll, infer_rung6_syn_cpg, is_aligned_codon_fasta,
    optimize_log_scalar, pairwise_nt_dist_mat, parse_codon_fasta, parse_newick_dist_and_tree,
    phi_cap, compute_blind_eb_site_stats, EncodedMsa, SiteEigenSystem, Xoshiro256, AA_ORDER,
    CODON_TO_AA, SENSE_CODONS,
};
use crate::neural::{
    build_tightened_candidate_graph, run_aeon_backbone, run_site_head_v4, run_sparsej_rank6_head,
    CandidateEdge, Rung3SiteOutput, Rung4Rank6Output,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RibbonParams {
    #[serde(default = "def_readout")]
    pub readout_mode: String, // "pure_de" | "blind_eb"
    #[serde(default = "def_tau_j")]
    pub tau_j: f64,
    #[serde(default)]
    pub eta_min: f64,
    #[serde(default = "def_omega_min")]
    pub omega_min: f64,
}

fn def_readout() -> String {
    "pure_de".to_string()
}
fn def_tau_j() -> f64 {
    0.50
}
fn def_omega_min() -> f64 {
    1.25
}

impl Default for RibbonParams {
    fn default() -> Self {
        Self {
            readout_mode: def_readout(),
            tau_j: def_tau_j(),
            eta_min: 0.0,
            omega_min: def_omega_min(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct K4CacheJson {
    pub f_esm: Vec<[f32; 20]>,
    pub sigma_esm: Vec<[f32; 20]>,
    #[serde(default)]
    pub medoid_idx: Vec<usize>,
    #[serde(default)]
    pub medoid_weights: Vec<f32>,
    pub edge_src: Vec<usize>,
    pub edge_dst: Vec<usize>,
    #[serde(default)]
    pub edge_rev: Vec<usize>,
    pub edge_feat: Vec<[f32; 6]>,
}

#[derive(Clone, Debug, Deserialize)]
struct BushwhackerSummary {
    binary_newick: String,
    newick: String,
}

struct PreparedCohort {
    aligned_fasta: String,
    newick: String,
    alignment_source: String,
    tree_source: String,
    msa: EncodedMsa,
    dist_mat: Vec<f64>,
    tree: LevelTree,
    cherries: Vec<(usize, usize, f64)>,
    ref_taxon_idx: usize,
    medoid_idx: Vec<usize>,
    medoid_valid_cols: Vec<Vec<usize>>,
    pi_pos: [f64; 12],
    pi_cf: [f64; 61],
    pi_aa: [f64; 20],
    q_syn: Vec<f64>,
    q_nsyn: Vec<f64>,
    r0_ll_sites: Vec<f64>,
    r0_total_ll: f64,
    r0_scale: f64,
    r1_ll_sites: Vec<f64>,
    r1_total_ll: f64,
    r1_omega_sites: Vec<f64>,
    var_aa_mask: Vec<bool>,
}

struct CachedLandscape {
    f_esm_bar: Vec<f32>,
    sigma_esm: Vec<f32>,
    c_bar: Option<Vec<f32>>,
    r2a_ll_sites: Vec<f64>,
    r2a_total_ll: f64,
    r2a_scale: f64,
    r3_out: Rung3SiteOutput,
    r3_ll_sites: Vec<f64>,
    r3_total_ll: f64,
    r3_scale: f64,
    sys_r3: Vec<SiteEigenSystem>,
    edges: Vec<CandidateEdge>,
    n_orig_undir: usize,
    r4_out: Rung4Rank6Output,
    r4_cherry_delta_nats: f64,
    r4_cherries_eval: usize,
    same_cherry_cosub: Vec<usize>,
    any_cherry_cosub: Vec<usize>,
    eff_poly: Vec<f64>,
    neff_acl: Vec<f64>,
    default_calls: Vec<String>,
}

pub struct WorkbenchState {
    weights: Option<HgwModelWeights>,
    cohort: Option<PreparedCohort>,
    landscape: Option<CachedLandscape>,
}

impl WorkbenchState {
    pub fn new() -> Self {
        Self {
            weights: None,
            cohort: None,
            landscape: None,
        }
    }

    pub fn load_weights(&mut self, _tier: &str, hgw_bytes: &[u8]) -> Result<String, String> {
        let w = HgwModelWeights::from_bytes(hgw_bytes)?;
        let out = serde_json::json!({
            "tier": w.tier,
            "n_tensors": w.tensors.len(),
            "beta_0": w.calib.beta_0,
            "kappa_0": w.calib.kappa_0,
            "rank": w.r4_cfg.rank,
        });
        self.weights = Some(w);
        Ok(out.to_string())
    }

    pub fn prepare_cohort(
        &mut self,
        fasta_text: &str,
        optional_newick: &str,
        force_squint: bool,
    ) -> Result<String, String> {
        let (raw_names, raw_seqs) = parse_codon_fasta(fasta_text)?;
        let already_aligned = is_aligned_codon_fasta(&raw_seqs);

        let (aligned_fasta, alignment_source, msa) = if already_aligned && !force_squint {
            let enc = encode_aligned_codons(&raw_names, &raw_seqs)?;
            (fasta_text.to_string(), "Aligned codon FASTA".to_string(), enc)
        } else {
            // Invoke SQUINT from veg/squint repo for codon-aware unaligned sequence homology
            let (_json_str, arch) = squint::align_cohort_with_archive(fasta_text, "codon", false)?;
            let comp = arch
                .components
                .iter()
                .max_by_key(|c| c.seq_ids.len() * c.num_columns)
                .ok_or_else(|| "SQUINT produced zero homologous components.".to_string())?;
            let rendered = squint::storage::render_component_matrix(comp, &arch.seqs, arch.mode, false);
            let mut sq_names = Vec::with_capacity(rendered.len());
            let mut sq_seqs = Vec::with_capacity(rendered.len());
            let mut fa_buf = String::new();
            for (nm, aln) in rendered {
                fa_buf.push('>');
                fa_buf.push_str(&nm);
                fa_buf.push('\n');
                fa_buf.push_str(&aln);
                fa_buf.push('\n');
                sq_names.push(nm);
                sq_seqs.push(aln);
            }
            let enc = encode_aligned_codons(&sq_names, &sq_seqs)?;
            (fa_buf, "SQUINT codon aligner".to_string(), enc)
        };

        let (newick, tree_source) = if optional_newick.trim().is_empty() {
            // Invoke BUSHWHACKER from veg/bushwhacker repo for coding-aware MDL tree induction
            let bw_json = bushwhacker::infer_any_alignment_with_options_json(
                &aligned_fasta,
                "nucleotide",
                true,
                true,
                4,
                false,
                false,
                None,
            )?;
            let bw: BushwhackerSummary = serde_json::from_str(&bw_json)
                .map_err(|e| format!("Failed parsing BUSHWHACKER tree output: {e}"))?;
            let nwk = if !bw.binary_newick.trim().is_empty() {
                bw.binary_newick
            } else {
                bw.newick
            };
            (nwk, "BUSHWHACKER MDL tree".to_string())
        } else {
            (optional_newick.trim().to_string(), "Provided Newick tree".to_string())
        };

        let dist_mat = match parse_newick_dist_and_tree(&newick, &msa.taxa) {
            Ok(dm) => dm,
            Err(_) => pairwise_nt_dist_mat(&msa.enc_codons_lxn, msa.l_sites, msa.n_taxa),
        };

        let (root_id, ch_map, n_nodes) = neighbor_joining_from_dist(
            &dist_mat,
            msa.n_taxa,
            Some(&msa.enc_codons_lxn),
            msa.l_sites,
        );
        let tree = compile_level_tree(root_id, &ch_map, msa.n_taxa, n_nodes)?;
        let cherries = extract_sister_cherries(&tree);

        let ref_taxon_idx = msa
            .taxa
            .iter()
            .position(|t| t == "hg38" || t.to_ascii_lowercase().starts_with("human"))
            .unwrap_or(0);

        let medoid_idx = select_k_dispersed_medoids(
            &dist_mat,
            msa.n_taxa,
            &msa.enc_codons_lxn,
            msa.l_sites,
            4.min(msa.n_taxa),
            None,
        );
        let mut medoid_seqs = Vec::with_capacity(medoid_idx.len());
        let mut medoid_valid_cols = Vec::with_capacity(medoid_idx.len());
        for &ti in &medoid_idx {
            let mut s = String::new();
            let mut cols = Vec::new();
            for i in 0..msa.l_sites {
                let a = msa.enc_aas_lxn[i * msa.n_taxa + ti];
                if a >= 0 && a < 20 {
                    s.push(aa_char(a as usize));
                    cols.push(i);
                }
            }
            medoid_seqs.push(s);
            medoid_valid_cols.push(cols);
        }

        let (pi_pos, pi_cf, pi_aa) = compute_empirical_cf3x4(&msa.enc_codons_lxn);
        let kappa = self.weights.as_ref().map_or(4.212237, |w| w.calib.kappa_0);
        let d2 = self.weights.as_ref().map_or(0.022014, |w| w.calib.delta_2h);
        let d3 = self.weights.as_ref().map_or(0.003823, |w| w.calib.delta_3h);
        let m_max = self.weights.as_ref().map_or(15.0, |w| w.calib.m_max);
        let omega_0 = self.weights.as_ref().map_or(0.378203, |w| w.calib.omega_0);
        let (_q_mut, q_syn, q_nsyn) = build_multihit_qmut(&pi_pos, &pi_cf, kappa, d2, d3);

        // Fast Stage-1 Rung 0 (MG94+MultiHit, 1 scalar lambda) and fast Rung 1 (+FEL site omega_i)
        let zero_w = [0.0f64; 20];
        let sys_r0 = build_site_eigen_system(&q_syn, &q_nsyn, &pi_cf, &zero_w, 1.0, omega_0, m_max);
        let r0_systems = vec![sys_r0; msa.l_sites];
        let (r0_scale, r0_total_ll) = optimize_log_scalar(
            |sc| {
                felsenstein_all_sites(&r0_systems, &tree, &msa.enc_codons_lxn, sc)
                    .into_iter()
                    .sum()
            },
            -2.0,
            2.5,
            24,
        );
        let r0_ll_sites = felsenstein_all_sites(&r0_systems, &tree, &msa.enc_codons_lxn, r0_scale);

        // Sitewise FEL screening around r0_scale (optimizing site omega_i in [0.01, 6.0] on grid)
        let om_grid = [0.02, 0.08, 0.20, 0.45, 1.0, 1.8, 3.5];
        let mut fel_systems = Vec::with_capacity(om_grid.len());
        for &om in &om_grid {
            fel_systems.push(build_site_eigen_system(&q_syn, &q_nsyn, &pi_cf, &zero_w, 1.0, om, m_max));
        }
        let mut r1_ll_sites = vec![0.0f64; msa.l_sites];
        let mut r1_omega_sites = vec![omega_0; msa.l_sites];
        for i in 0..msa.l_sites {
            let col = &msa.enc_codons_lxn[i * msa.n_taxa..(i + 1) * msa.n_taxa];
            let mut best_ll = r0_ll_sites[i];
            let mut best_om = omega_0;
            for (gi, &om) in om_grid.iter().enumerate() {
                let ll = felsenstein_site_ll(&fel_systems[gi], &tree, col, r0_scale);
                if ll > best_ll {
                    best_ll = ll;
                    best_om = om;
                }
            }
            r1_ll_sites[i] = best_ll;
            r1_omega_sites[i] = best_om;
        }
        let r1_total_ll: f64 = r1_ll_sites.iter().sum();

        let mut var_aa_mask = vec![false; msa.l_sites];
        for i in 0..msa.l_sites {
            let mut first = -1i64;
            for t in 0..msa.n_taxa {
                let a = msa.enc_aas_lxn[i * msa.n_taxa + t];
                if a >= 0 && a < 20 {
                    if first < 0 {
                        first = a;
                    } else if a != first {
                        var_aa_mask[i] = true;
                        break;
                    }
                }
            }
        }

        let wt_aa_str: String = (0..msa.l_sites)
            .map(|i| {
                let a = msa.enc_aas_lxn[i * msa.n_taxa + ref_taxon_idx];
                if a >= 0 && a < 20 {
                    aa_char(a as usize)
                } else {
                    '-'
                }
            })
            .collect();
        let wt_codons: Vec<i64> = (0..msa.l_sites)
            .map(|i| msa.enc_codons_lxn[i * msa.n_taxa + ref_taxon_idx])
            .collect();

        let payload = serde_json::json!({
            "aligned_fasta": aligned_fasta,
            "newick": newick,
            "alignment_source": alignment_source,
            "tree_source": tree_source,
            "n_taxa": msa.n_taxa,
            "n_codons": msa.l_sites,
            "n_cherries": cherries.len(),
            "taxa": msa.taxa,
            "ref_taxon_idx": ref_taxon_idx,
            "ref_taxon": msa.taxa[ref_taxon_idx],
            "ref_wt_aa": wt_aa_str,
            "ref_wt_codons": wt_codons,
            "orig_pos_1based": msa.orig_pos_1based,
            "qc": {
                "stripped_terminal_stop": msa.stripped_terminal_stop,
                "internal_stops": msa.internal_stops,
                "ambig_masked": msa.ambig_masked,
                "gap_triplets": msa.gap_triplets,
            },
            "medoid_idx": medoid_idx,
            "medoid_seqs": medoid_seqs,
            "medoid_valid_cols": medoid_valid_cols,
            "rung0": { "tree_ll": r0_total_ll, "scale": r0_scale },
            "rung1": { "tree_ll": r1_total_ll, "omega_sites": r1_omega_sites },
        });

        self.landscape = None;
        self.cohort = Some(PreparedCohort {
            aligned_fasta,
            newick,
            alignment_source,
            tree_source,
            msa,
            dist_mat,
            tree,
            cherries,
            ref_taxon_idx,
            medoid_idx,
            medoid_valid_cols,
            pi_pos,
            pi_cf,
            pi_aa,
            q_syn,
            q_nsyn,
            r0_ll_sites,
            r0_total_ll,
            r0_scale,
            r1_ll_sites,
            r1_total_ll,
            r1_omega_sites,
            var_aa_mask,
        });

        Ok(payload.to_string())
    }

    pub fn infer_landscape(
        &mut self,
        medoid_logp_f32: &[f32],
        medoid_contacts_f32: &[f32],
        medoid_lens: &[u32],
        params_json: &str,
    ) -> Result<String, String> {
        let cohort = self
            .cohort
            .as_ref()
            .ok_or_else(|| "Call prepare_cohort before infer_landscape.".to_string())?;
        let l_sites = cohort.msa.l_sites;
        let n_taxa = cohort.msa.n_taxa;
        let k_med = cohort.medoid_idx.len();
        if medoid_lens.len() != k_med {
            return Err("medoid_lens count mismatch.".to_string());
        }

        // Pool K=4 medoid logprobs and contact maps via sitewise ACL weights matching `esm2_priors.py`
        let mut med_valid = vec![false; l_sites * k_med];
        for (ki, cols) in cohort.medoid_valid_cols.iter().enumerate() {
            for &c in cols {
                med_valid[c * k_med + ki] = true;
            }
        }
        let mut dist_sub = vec![0.0f64; k_med * k_med];
        let mut cod_sub = vec![0i64; l_sites * k_med];
        for ki in 0..k_med {
            let ti = cohort.medoid_idx[ki];
            for kj in 0..k_med {
                dist_sub[ki * k_med + kj] = cohort.dist_mat[ti * n_taxa + cohort.medoid_idx[kj]];
            }
            for i in 0..l_sites {
                cod_sub[i * k_med + ki] = cohort.msa.enc_codons_lxn[i * n_taxa + ti];
            }
        }
        let w_site_med = compute_site_acl_tree_weights(
            &dist_sub,
            &med_valid,
            l_sites,
            k_med,
            0.02,
            Some(&cod_sub),
        );
        let all_true = vec![true; k_med];
        let v_med = compute_site_acl_tree_weights(&dist_sub, &all_true, 1, k_med, 0.02, Some(&cod_sub));

        let mut f_mapped = vec![0.0f64; k_med * l_sites * 20];
        let mut c_sum = vec![0.0f64; l_sites * l_sites];
        let mut w_pair = vec![0.0f64; l_sites * l_sites];

        let mut lp_off = 0usize;
        let mut c_off = 0usize;
        for (ki, cols) in cohort.medoid_valid_cols.iter().enumerate() {
            let lk = medoid_lens[ki] as usize;
            if lk != cols.len() {
                return Err(format!("Medoid {ki} length mismatch: expected {}, got {lk}.", cols.len()));
            }
            let wk = v_med[ki];
            for (pos, &col_i) in cols.iter().enumerate() {
                let dst = &mut f_mapped[(ki * l_sites + col_i) * 20..(ki * l_sites + col_i + 1) * 20];
                let src = &medoid_logp_f32[lp_off + pos * 20..lp_off + (pos + 1) * 20];
                for a in 0..20 {
                    dst[a] = src[a] as f64;
                }
                if wk > 0.0 {
                    for (pos2, &col_j) in cols.iter().enumerate() {
                        let cv = medoid_contacts_f32[c_off + pos * lk + pos2] as f64;
                        c_sum[col_i * l_sites + col_j] += wk * cv;
                        w_pair[col_i * l_sites + col_j] += wk;
                    }
                }
            }
            lp_off += lk * 20;
            c_off += lk * lk;
        }

        let mut f_esm_bar = vec![0.0f32; l_sites * 20];
        let mut sigma_esm = vec![0.0f32; l_sites * 20];
        for i in 0..l_sites {
            let has_any = (0..k_med).any(|ki| med_valid[i * k_med + ki]);
            if !has_any {
                for a in 0..20 {
                    f_esm_bar[i * 20 + a] = -(20.0f32.ln());
                }
                continue;
            }
            let mut mean = [0.0f64; 20];
            for ki in 0..k_med {
                let w = w_site_med[i * k_med + ki];
                if w == 0.0 {
                    continue;
                }
                let src = &f_mapped[(ki * l_sites + i) * 20..(ki * l_sites + i + 1) * 20];
                for a in 0..20 {
                    mean[a] += w * src[a];
                }
            }
            let mut var = [0.0f64; 20];
            for ki in 0..k_med {
                let w = w_site_med[i * k_med + ki];
                if w == 0.0 {
                    continue;
                }
                let src = &f_mapped[(ki * l_sites + i) * 20..(ki * l_sites + i + 1) * 20];
                for a in 0..20 {
                    let d = src[a] - mean[a];
                    var[a] += w * d * d;
                }
            }
            for a in 0..20 {
                f_esm_bar[i * 20 + a] = mean[a] as f32;
                sigma_esm[i * 20 + a] = var[a].max(0.0).sqrt() as f32;
            }
        }

        let mut c_bar = vec![0.0f32; l_sites * l_sites];
        for i in 0..l_sites {
            for j in (i + 1)..l_sites {
                let wi = w_pair[i * l_sites + j];
                let cij = if wi > 1e-12 { c_sum[i * l_sites + j] / wi } else { 0.0 };
                let cji = {
                    let wj = w_pair[j * l_sites + i];
                    if wj > 1e-12 { c_sum[j * l_sites + i] / wj } else { 0.0 }
                };
                let sym = (0.5 * (cij + cji)) as f32;
                c_bar[i * l_sites + j] = sym;
                c_bar[j * l_sites + i] = sym;
            }
        }

        self.run_from_pooled_esm(&f_esm_bar, &sigma_esm, Some(&c_bar), None, params_json)
    }

    pub fn infer_landscape_from_k4_cache(
        &mut self,
        k4_json: &str,
        params_json: &str,
    ) -> Result<String, String> {
        let k4: K4CacheJson = serde_json::from_str(k4_json)
            .map_err(|e| format!("Failed parsing K4 cache JSON: {e}"))?;
        let cohort = self
            .cohort
            .as_ref()
            .ok_or_else(|| "Call prepare_cohort before infer_landscape_from_k4_cache.".to_string())?;
        let l_sites = cohort.msa.l_sites;
        if k4.f_esm.len() != l_sites || k4.sigma_esm.len() != l_sites {
            return Err("K4 cache length does not match alignment codons.".to_string());
        }
        let mut f_flat = Vec::with_capacity(l_sites * 20);
        let mut s_flat = Vec::with_capacity(l_sites * 20);
        for row in &k4.f_esm {
            f_flat.extend_from_slice(row);
        }
        for row in &k4.sigma_esm {
            s_flat.extend_from_slice(row);
        }

        let weights = self
            .weights
            .as_ref()
            .ok_or_else(|| "Load HGW weights before infer_landscape.".to_string())?;
        let mut pre_edges = Vec::new();
        for (idx, (&a, &b)) in k4.edge_src.iter().zip(k4.edge_dst.iter()).enumerate() {
            if a < b {
                pre_edges.push(CandidateEdge {
                    a,
                    b,
                    feat: k4.edge_feat[idx],
                });
            }
        }
        // Re-tighten candidate edges cleanly
        let mut lr_by_site: Vec<Vec<usize>> = vec![Vec::new(); l_sites];
        let mut keep = vec![false; pre_edges.len()];
        for (ei, e) in pre_edges.iter().enumerate() {
            let sep = (e.feat[2] as f64).exp_m1().round() as usize;
            if sep <= 2 || e.a.abs_diff(e.b) <= 2 {
                keep[ei] = true;
            } else if sep >= 5 {
                lr_by_site[e.a].push(ei);
                lr_by_site[e.b].push(ei);
            }
        }
        for i in 0..l_sites {
            let cands = &lr_by_site[i];
            let mut esm_c: Vec<usize> = cands.iter().copied().filter(|&x| pre_edges[x].feat[0] > 0.0).collect();
            esm_c.sort_by(|&x, &y| pre_edges[y].feat[0].total_cmp(&pre_edges[x].feat[0]));
            for &x in esm_c.iter().take(weights.r4_cfg.k_esm_lr) {
                keep[x] = true;
            }
            let mut co_c: Vec<usize> = cands
                .iter()
                .copied()
                .filter(|&x| pre_edges[x].feat[3].max(pre_edges[x].feat[4]) * 5.0 >= weights.r4_cfg.coevo_z_min)
                .collect();
            co_c.sort_by(|&x, &y| {
                let zy = pre_edges[y].feat[3].max(pre_edges[y].feat[4]);
                let zx = pre_edges[x].feat[3].max(pre_edges[x].feat[4]);
                zy.total_cmp(&zx)
            });
            for &x in co_c.iter().take(weights.r4_cfg.k_coevo_lr) {
                keep[x] = true;
            }
        }
        let n_orig = pre_edges.len();
        let tightened: Vec<CandidateEdge> = pre_edges
            .into_iter()
            .enumerate()
            .filter_map(|(i, e)| if keep[i] { Some(e) } else { None })
            .collect();

        self.run_from_pooled_esm(&f_flat, &s_flat, None, Some((tightened, n_orig)), params_json)
    }

    fn run_from_pooled_esm(
        &mut self,
        f_esm_bar: &[f32],
        sigma_esm: &[f32],
        c_bar: Option<&[f32]>,
        precomputed_edges: Option<(Vec<CandidateEdge>, usize)>,
        params_json: &str,
    ) -> Result<String, String> {
        let weights = self
            .weights
            .as_ref()
            .ok_or_else(|| "Load HGW weights before inference.".to_string())?;
        let cohort = self
            .cohort
            .as_ref()
            .ok_or_else(|| "Call prepare_cohort before inference.".to_string())?;
        let l_sites = cohort.msa.l_sites;
        let n_taxa = cohort.msa.n_taxa;

        let mut valid_lxn = vec![false; l_sites * n_taxa];
        for i in 0..(l_sites * n_taxa) {
            valid_lxn[i] = cohort.msa.enc_codons_lxn[i] >= 0 && cohort.msa.enc_codons_lxn[i] < 61;
        }
        let acl_lxn = compute_site_acl_tree_weights(
            &cohort.dist_mat,
            &valid_lxn,
            l_sites,
            n_taxa,
            0.02,
            Some(&cohort.msa.enc_codons_lxn),
        );
        let mds_nx4 = compute_invariant_mds_coordinates(
            &cohort.dist_mat,
            n_taxa,
            Some(&cohort.msa.enc_codons_lxn),
            l_sites,
            4,
        );
        let teff = compute_site_teff_from_tree(&valid_lxn, l_sites, n_taxa, &cohort.tree);
        let w_white = whiten_mat(&cohort.dist_mat, n_taxa, 0.05);

        let aeon_out = run_aeon_backbone(
            weights,
            &cohort.msa.enc_codons_lxn,
            &cohort.msa.enc_aas_lxn,
            &cohort.dist_mat,
            &mds_nx4,
            &acl_lxn,
            &w_white,
            l_sites,
            n_taxa,
        )?;

        let log_pi_aa_g: Vec<f32> = cohort.pi_aa.iter().map(|&p| p.max(1e-12).ln() as f32).collect();
        let r3_out = run_site_head_v4(
            weights,
            &aeon_out.mu_sigma_acl,
            f_esm_bar,
            sigma_esm,
            &log_pi_aa_g,
            &teff,
            l_sites,
        )?;

        let (edges, n_orig_undir) = if let Some((pe, n_o)) = precomputed_edges {
            (pe, n_o)
        } else {
            let s_phylo_z = phylo_coevo_matrix(&cohort.msa.enc_aas_lxn, l_sites, n_taxa, &w_white);
            let c_slice = c_bar.unwrap();
            build_tightened_candidate_graph(
                l_sites,
                c_slice,
                &aeon_out.s_aeon_z,
                &s_phylo_z,
                sigma_esm,
                16,
                8,
                1.5,
                weights.r4_cfg.k_esm_lr,
                weights.r4_cfg.k_coevo_lr,
                weights.r4_cfg.coevo_z_min,
            )
        };

        let pi_site = compute_equilibrium_aa_marginal(&r3_out.w_site, &cohort.pi_cf, l_sites);
        let r4_out = run_sparsej_rank6_head(
            weights,
            &r3_out.site_feat,
            &r3_out.w_site,
            &pi_site,
            &edges,
            l_sites,
        )?;

        // Compute Rung 2a & Rung 3 Felsenstein tree likelihoods & optimize single scalar c_tree
        let m_max = weights.calib.m_max;
        let beta_0 = weights.calib.beta_0;
        let omega_0 = weights.calib.omega_0;

        let mut sys_r2a = Vec::with_capacity(l_sites);
        let mut sys_r3 = Vec::with_capacity(l_sites);
        for i in 0..l_sites {
            let mut w2a = [0.0f64; 20];
            let mut wr3 = [0.0f64; 20];
            for a in 0..20 {
                w2a[a] = beta_0 * (r3_out.w_esm[i * 20 + a] as f64);
                wr3[a] = r3_out.w_site[i * 20 + a] as f64;
            }
            sys_r2a.push(build_site_eigen_system(&cohort.q_syn, &cohort.q_nsyn, &cohort.pi_cf, &w2a, 1.0, omega_0, m_max));
            sys_r3.push(build_site_eigen_system(
                &cohort.q_syn,
                &cohort.q_nsyn,
                &cohort.pi_cf,
                &wr3,
                r3_out.alpha_site[i] as f64,
                r3_out.omega_e[i] as f64,
                m_max,
            ));
        }

        let (r2a_scale, r2a_total_ll) = optimize_log_scalar(
            |sc| felsenstein_all_sites(&sys_r2a, &cohort.tree, &cohort.msa.enc_codons_lxn, sc).into_iter().sum(),
            -2.0,
            2.5,
            22,
        );
        let r2a_ll_sites = felsenstein_all_sites(&sys_r2a, &cohort.tree, &cohort.msa.enc_codons_lxn, r2a_scale);

        let (r3_scale, r3_total_ll) = optimize_log_scalar(
            |sc| felsenstein_all_sites(&sys_r3, &cohort.tree, &cohort.msa.enc_codons_lxn, sc).into_iter().sum(),
            -2.0,
            2.5,
            24,
        );
        let r3_ll_sites = felsenstein_all_sites(&sys_r3, &cohort.tree, &cohort.msa.enc_codons_lxn, r3_scale);

        // Rung 4 16-bridge fast sister-cherry coupling check + branch co-substitutions
        let (r4_cherry_delta_nats, r4_cherries_eval) = evaluate_r4_cherry_bridges(
            &cohort.q_syn,
            &cohort.q_nsyn,
            &cohort.pi_cf,
            &r3_out.w_site,
            &r4_out.w_r4_unary,
            &r3_out.alpha_site,
            &r3_out.omega_e,
            &edges,
            &r4_out.gate_e,
            &r4_out.j_tables,
            &sys_r3,
            &cohort.cherries,
            &cohort.msa.enc_codons_lxn,
            l_sites,
            n_taxa,
            r3_scale,
            m_max,
            16,
        );
        let (same_cherry_cosub, any_cherry_cosub) = count_cherry_cosubs(
            &edges,
            &cohort.cherries,
            &cohort.msa.enc_aas_lxn,
            n_taxa,
        );

        let (eff_poly, neff_acl) = compute_blind_eb_site_stats(
            &cohort.msa.enc_aas_lxn,
            &cohort.dist_mat,
            &edges,
            l_sites,
            n_taxa,
            &weights.blind_eb,
        );

        let def_params = RibbonParams::default();
        let default_calls = Self::classify_sites(
            cohort,
            &r2a_ll_sites,
            &r3_out,
            &r3_ll_sites,
            &edges,
            &r4_out,
            &def_params,
        );

        self.landscape = Some(CachedLandscape {
            f_esm_bar: f_esm_bar.to_vec(),
            sigma_esm: sigma_esm.to_vec(),
            c_bar: c_bar.map(|v| v.to_vec()),
            r2a_ll_sites,
            r2a_total_ll,
            r2a_scale,
            r3_out,
            r3_ll_sites,
            r3_total_ll,
            r3_scale,
            sys_r3,
            edges,
            n_orig_undir,
            r4_out,
            r4_cherry_delta_nats,
            r4_cherries_eval,
            same_cherry_cosub,
            any_cherry_cosub,
            eff_poly,
            neff_acl,
            default_calls,
        });

        self.recompute_ribbon(params_json)
    }

    fn classify_sites(
        cohort: &PreparedCohort,
        r2a_ll: &[f64],
        r3_out: &Rung3SiteOutput,
        r3_ll: &[f64],
        edges: &[CandidateEdge],
        r4_out: &Rung4Rank6Output,
        params: &RibbonParams,
    ) -> Vec<String> {
        let l = cohort.msa.l_sites;
        let mut coupled_load = vec![0.0f64; l];
        let mut active_deg = vec![0usize; l];
        for (ei, e) in edges.iter().enumerate() {
            let f = r4_out.fro_e[ei] as f64;
            if f >= params.tau_j && r4_out.gate_e[ei] > 0.0 {
                coupled_load[e.a] += f;
                coupled_load[e.b] += f;
                active_deg[e.a] += 1;
                active_deg[e.b] += 1;
            }
        }
        let mut calls = Vec::with_capacity(l);
        for i in 0..l {
            let om = r3_out.omega_e[i] as f64;
            let eta = r3_out.eta_i[i] as f64;
            let dll = r3_ll[i] - r2a_ll[i];
            if om >= params.omega_min {
                calls.push("DIVERSIFYING".to_string());
            } else if active_deg[i] > 0 && coupled_load[i] >= params.tau_j {
                if eta >= params.eta_min && dll >= 0.50 {
                    calls.push("COUPLED_MOTIF".to_string());
                } else {
                    calls.push("COUPLED_CORE".to_string());
                }
            } else if eta >= params.eta_min && dll >= 0.75 {
                calls.push("MOTIF_SHIFT".to_string());
            } else if !cohort.var_aa_mask[i] {
                calls.push("CONSERVED".to_string());
            } else {
                calls.push("NEUTRAL".to_string());
            }
        }
        calls
    }

    pub fn recompute_ribbon(&self, params_json: &str) -> Result<String, String> {
        let params: RibbonParams = if params_json.trim().is_empty() {
            RibbonParams::default()
        } else {
            serde_json::from_str(params_json).map_err(|e| format!("Invalid RibbonParams JSON: {e}"))?
        };
        let weights = self.weights.as_ref().ok_or("Missing HGW weights.")?;
        let cohort = self.cohort.as_ref().ok_or("Missing prepared cohort.")?;
        let land = self.landscape.as_ref().ok_or("Missing inferred landscape.")?;

        let l = cohort.msa.l_sites;
        let ref_t = cohort.ref_taxon_idx;
        let calls = Self::classify_sites(
            cohort,
            &land.r2a_ll_sites,
            &land.r3_out,
            &land.r3_ll_sites,
            &land.edges,
            &land.r4_out,
            &params,
        );

        let mut changed_mask = vec![false; l];
        let mut n_changed = 0usize;
        for i in 0..l {
            if calls[i] != land.default_calls[i] {
                changed_mask[i] = true;
                n_changed += 1;
            }
        }

        // Compute per-site coupling load, active edges passing tau_j, and top partner
        let mut site_sum_fro = vec![0.0f64; l];
        let mut site_deg = vec![0usize; l];
        let mut top_partner: Vec<Option<(usize, f64, usize)>> = vec![None; l];
        let mut active_contacts = Vec::new();
        for (ei, e) in land.edges.iter().enumerate() {
            let fro = land.r4_out.fro_e[ei] as f64;
            if land.r4_out.gate_e[ei] > 0.0 && fro >= params.tau_j {
                site_sum_fro[e.a] += fro;
                site_sum_fro[e.b] += fro;
                site_deg[e.a] += 1;
                site_deg[e.b] += 1;
                if top_partner[e.a].map_or(true, |x| fro > x.1) {
                    top_partner[e.a] = Some((e.b, fro, ei));
                }
                if top_partner[e.b].map_or(true, |x| fro > x.1) {
                    top_partner[e.b] = Some((e.a, fro, ei));
                }
                let aa_a = cohort.msa.enc_aas_lxn[e.a * cohort.msa.n_taxa + ref_t];
                let aa_b = cohort.msa.enc_aas_lxn[e.b * cohort.msa.n_taxa + ref_t];
                active_contacts.push(serde_json::json!({
                    "edge_idx": ei,
                    "i": e.a,
                    "j": e.b,
                    "pos_i_1": cohort.msa.orig_pos_1based[e.a],
                    "pos_j_1": cohort.msa.orig_pos_1based[e.b],
                    "wt_i": if aa_a < 20 { aa_char(aa_a as usize).to_string() } else { "-".to_string() },
                    "wt_j": if aa_b < 20 { aa_char(aa_b as usize).to_string() } else { "-".to_string() },
                    "sep": e.b - e.a,
                    "fro": fro,
                    "esm2_c": e.feat[0],
                    "aeon_z": e.feat[3] * 5.0,
                    "phylo_z": e.feat[4] * 5.0,
                    "same_cherry_cosubs": land.same_cherry_cosub[ei],
                    "any_cherry_cosubs": land.any_cherry_cosub[ei],
                }));
            }
        }
        active_contacts.sort_by(|x, y| {
            y["fro"].as_f64().unwrap_or(0.0).total_cmp(&x["fro"].as_f64().unwrap_or(0.0))
        });

        // Build compact site matrix rows & parallel aligned track arrays
        let mut wt_aas_vec: Vec<i64> = vec![20; l];
        for i in 0..l {
            wt_aas_vec[i] = cohort.msa.enc_aas_lxn[i * cohort.msa.n_taxa + ref_t];
        }

        let mut sites_json = Vec::with_capacity(l);
        let mut n_div = 0usize;
        let mut n_shift = 0usize;
        let mut n_coupled = 0usize;
        for i in 0..l {
            let wt_a = wt_aas_vec[i];
            let wt_ch = if wt_a < 20 { aa_char(wt_a as usize).to_string() } else { "-".to_string() };
            let dh_norm: f64 = (0..20)
                .map(|a| {
                    let v = (land.r3_out.eta_i[i] * land.r3_out.dh[i * 20 + a]) as f64;
                    v * v
                })
                .sum::<f64>()
                .sqrt();
            // Compute mean missense delta E relative to ref WT
            let mut mean_de = 0.0f64;
            let mut min_de = 0.0f64;
            if wt_a >= 0 && wt_a < 20 {
                let wta = wt_a as usize;
                let mut sum_m = 0.0f64;
                let mut min_v = f64::INFINITY;
                let zeta_1 = weights.blind_eb.alpha_floor
                    + weights.blind_eb.alpha_span
                        * (land.eff_poly[i] / (land.eff_poly[i] + weights.blind_eb.kappa_eb));
                for a in 0..20 {
                    if a == wta {
                        continue;
                    }
                    let d_r4 = Self::single_mut_delta_e_raw(
                        i,
                        wta,
                        a,
                        &wt_aas_vec,
                        &land.r4_out.w_r4_unary,
                        &land.edges,
                        &land.r4_out.gate_e,
                        &land.r4_out.j_tables,
                    );
                    let score = if params.readout_mode == "blind_eb" {
                        let d_2a = weights.calib.beta_0 * ((land.r3_out.w_esm[i * 20 + a] - land.r3_out.w_esm[i * 20 + wta]) as f64);
                        d_r4 + (1.0 - zeta_1) * (d_2a - d_r4)
                    } else {
                        d_r4
                    };
                    sum_m += score;
                    if score < min_v {
                        min_v = score;
                    }
                }
                mean_de = sum_m / 19.0;
                min_de = min_v;
            }
            let dll_r3_r2a = land.r3_ll_sites[i] - land.r2a_ll_sites[i];
            let dll_r3_r0 = land.r3_ll_sites[i] - cohort.r0_ll_sites[i];
            let call = &calls[i];
            if call == "DIVERSIFYING" {
                n_div += 1;
            } else if call == "MOTIF_SHIFT" || call == "COUPLED_MOTIF" {
                n_shift += 1;
            }
            if site_deg[i] > 0 {
                n_coupled += 1;
            }

            let tp = top_partner[i];
            sites_json.push(serde_json::json!({
                "idx": i,
                "pos_1": cohort.msa.orig_pos_1based[i],
                "wt": wt_ch,
                "call": call,
                "changed": changed_mask[i],
                "gates": [
                    cohort.var_aa_mask[i],
                    land.r3_out.eta_i[i] >= params.eta_min as f32,
                    dll_r3_r2a >= 0.50,
                    site_deg[i] > 0,
                ],
                "omega": land.r3_out.omega_e[i],
                "alpha": land.r3_out.alpha_site[i],
                "beta": land.r3_out.beta_i[i],
                "eta": land.r3_out.eta_i[i],
                "rho": land.r4_out.rho[i],
                "teff": cohort.r1_omega_sites[i],
                "dh_norm": dh_norm,
                "h_esm": land.r3_out.h_esm[i],
                "dll_r3_r2a": dll_r3_r2a,
                "dll_r3_r0": dll_r3_r0,
                "sum_fro": site_sum_fro[i],
                "deg": site_deg[i],
                "top_partner_pos_1": tp.map(|x| cohort.msa.orig_pos_1based[x.0]),
                "top_partner_fro": tp.map(|x| x.1).unwrap_or(0.0),
                "top_edge_idx": tp.map(|x| x.2),
                "mean_de": mean_de,
                "min_de": min_de,
            }));
        }

        let summary = serde_json::json!({
            "params": params,
            "n_changed": n_changed,
            "tier": weights.tier,
            "ladder": {
                "r0_ll": cohort.r0_total_ll,
                "r1_ll": cohort.r1_total_ll,
                "r2a_ll": land.r2a_total_ll,
                "r3_ll": land.r3_total_ll,
                "r2a_scale": land.r2a_scale,
                "r3_scale": land.r3_scale,
                "r4_cherry_delta_nats": land.r4_cherry_delta_nats,
                "r4_cherries_eval": land.r4_cherries_eval,
                "n_orig_undir": land.n_orig_undir,
                "n_active_contacts": active_contacts.len(),
                "n_diversifying": n_div,
                "n_motif_shift": n_shift,
                "n_coupled_sites": n_coupled,
            },
            "sites": sites_json,
            "contacts": active_contacts,
        });

        Ok(summary.to_string())
    }

    fn single_mut_delta_e_raw(
        site: usize,
        wt_a: usize,
        mut_a: usize,
        wt_aas: &[i64],
        w_r4_unary: &[f32],
        edges: &[CandidateEdge],
        gate_e: &[f32],
        j_tables: &[[f32; 400]],
    ) -> f64 {
        let mut de = (w_r4_unary[site * 20 + mut_a] - w_r4_unary[site * 20 + wt_a]) as f64;
        for (ei, e) in edges.iter().enumerate() {
            if gate_e[ei] <= 0.0 {
                continue;
            }
            if e.a == site {
                let b_aa = wt_aas[e.b];
                if b_aa >= 0 && b_aa < 20 {
                    let jt = &j_tables[ei];
                    de += (jt[mut_a * 20 + b_aa as usize] - jt[wt_a * 20 + b_aa as usize]) as f64;
                }
            } else if e.b == site {
                let a_aa = wt_aas[e.a];
                if a_aa >= 0 && a_aa < 20 {
                    let jt = &j_tables[ei];
                    de += (jt[a_aa as usize * 20 + mut_a] - jt[a_aa as usize * 20 + wt_a]) as f64;
                }
            }
        }
        de
    }

    pub fn inspect_site(&self, site_idx: usize, readout_mode: &str) -> Result<String, String> {
        let weights = self.weights.as_ref().ok_or("Missing HGW weights.")?;
        let cohort = self.cohort.as_ref().ok_or("Missing prepared cohort.")?;
        let land = self.landscape.as_ref().ok_or("Missing inferred landscape.")?;
        let l = cohort.msa.l_sites;
        if site_idx >= l {
            return Err(format!("site_idx {site_idx} out of range [0, {l})."));
        }

        let wt_aas: Vec<i64> = (0..l)
            .map(|i| cohort.msa.enc_aas_lxn[i * cohort.msa.n_taxa + cohort.ref_taxon_idx])
            .collect();
        let wt_a = wt_aas[site_idx];
        let beta_0 = weights.calib.beta_0;

        let mut aa_obs_counts = [0usize; 20];
        for t in 0..cohort.msa.n_taxa {
            let a = cohort.msa.enc_aas_lxn[site_idx * cohort.msa.n_taxa + t];
            if a >= 0 && a < 20 {
                aa_obs_counts[a as usize] += 1;
            }
        }

        let zeta_1 = weights.blind_eb.alpha_floor
            + weights.blind_eb.alpha_span
                * (land.eff_poly[site_idx] / (land.eff_poly[site_idx] + weights.blind_eb.kappa_eb));

        let mut rows = Vec::with_capacity(20);
        for a in 0..20 {
            let w_esm = land.r3_out.w_esm[site_idx * 20 + a] as f64;
            let w_r3 = land.r3_out.w_site[site_idx * 20 + a] as f64;
            let w_r4 = land.r4_out.w_r4_unary[site_idx * 20 + a] as f64;
            let pi_eq = land.r4_out.pi_site[site_idx * 20 + a] as f64;
            let (de_raw, de_eb, phi_val) = if wt_a >= 0 && wt_a < 20 {
                let wta = wt_a as usize;
                let dr4 = Self::single_mut_delta_e_raw(
                    site_idx,
                    wta,
                    a,
                    &wt_aas,
                    &land.r4_out.w_r4_unary,
                    &land.edges,
                    &land.r4_out.gate_e,
                    &land.r4_out.j_tables,
                );
                let d2a = beta_0 * ((land.r3_out.w_esm[site_idx * 20 + a] - land.r3_out.w_esm[site_idx * 20 + wta]) as f64);
                let eb_v = dr4 + (1.0 - zeta_1) * (d2a - dr4);
                (dr4, eb_v, phi_cap(dr4, weights.calib.m_max))
            } else {
                (0.0, 0.0, 1.0)
            };
            rows.push(serde_json::json!({
                "aa": aa_char(a).to_string(),
                "is_wt": (wt_a == a as i64),
                "obs_count": aa_obs_counts[a],
                "w_esm_scaled": beta_0 * w_esm,
                "w_r3": w_r3,
                "w_r4_unary": w_r4,
                "pi_r3": pi_eq,
                "delta_e": if readout_mode == "blind_eb" { de_eb } else { de_raw },
                "delta_e_pure": de_raw,
                "delta_e_blind_eb": de_eb,
                "phi_mult": phi_val,
            }));
        }

        let mut site_contacts = Vec::new();
        for (ei, e) in land.edges.iter().enumerate() {
            if land.r4_out.gate_e[ei] > 0.0 && (e.a == site_idx || e.b == site_idx) {
                let partner = if e.a == site_idx { e.b } else { e.a };
                let pa = wt_aas[partner];
                site_contacts.push(serde_json::json!({
                    "edge_idx": ei,
                    "partner_idx": partner,
                    "partner_pos_1": cohort.msa.orig_pos_1based[partner],
                    "partner_wt": if pa >= 0 && pa < 20 { aa_char(pa as usize).to_string() } else { "-".to_string() },
                    "fro": land.r4_out.fro_e[ei],
                    "esm2_c": e.feat[0],
                    "same_cherry_cosubs": land.same_cherry_cosub[ei],
                }));
            }
        }
        site_contacts.sort_by(|x, y| y["fro"].as_f64().unwrap_or(0.0).total_cmp(&x["fro"].as_f64().unwrap_or(0.0)));

        let out = serde_json::json!({
            "site_idx": site_idx,
            "pos_1": cohort.msa.orig_pos_1based[site_idx],
            "wt": if wt_a >= 0 && wt_a < 20 { aa_char(wt_a as usize).to_string() } else { "-".to_string() },
            "ll_r0": cohort.r0_ll_sites[site_idx],
            "ll_r2a": land.r2a_ll_sites[site_idx],
            "ll_r3": land.r3_ll_sites[site_idx],
            "alpha": land.r3_out.alpha_site[site_idx],
            "omega": land.r3_out.omega_e[site_idx],
            "beta": land.r3_out.beta_i[site_idx],
            "eta": land.r3_out.eta_i[site_idx],
            "rho": land.r4_out.rho[site_idx],
            "zeta_k1": zeta_1,
            "neff_acl": land.neff_acl[site_idx],
            "aa_profiles": rows,
            "contacts": site_contacts,
        });
        Ok(out.to_string())
    }

    pub fn inspect_contact(&self, edge_idx: usize) -> Result<String, String> {
        let weights = self.weights.as_ref().ok_or("Missing HGW weights.")?;
        let cohort = self.cohort.as_ref().ok_or("Missing prepared cohort.")?;
        let land = self.landscape.as_ref().ok_or("Missing inferred landscape.")?;
        if edge_idx >= land.edges.len() {
            return Err(format!("edge_idx {edge_idx} out of range."));
        }
        let e = &land.edges[edge_idx];
        let rank = weights.r4_cfg.rank;
        let jt = &land.r4_out.j_tables[edge_idx];

        let aa_i = cohort.msa.enc_aas_lxn[e.a * cohort.msa.n_taxa + cohort.ref_taxon_idx];
        let aa_j = cohort.msa.enc_aas_lxn[e.b * cohort.msa.n_taxa + cohort.ref_taxon_idx];

        let mut j_mat = Vec::with_capacity(20);
        for a in 0..20 {
            let mut r = Vec::with_capacity(20);
            for b in 0..20 {
                r.push(jt[a * 20 + b]);
            }
            j_mat.push(r);
        }

        // Per-channel energy contributions at active edge
        let u_a = &land.r4_out.u_fac[e.a * rank * 20..(e.a + 1) * rank * 20];
        let u_b = &land.r4_out.u_fac[e.b * rank * 20..(e.b + 1) * rank * 20];
        let mut channel_fro = Vec::with_capacity(rank);
        for r in 0..rank {
            let m_r = land.r4_out.alpha_e[edge_idx * rank + r];
            let mut sq = 0.0f32;
            for a in 0..20 {
                let va = m_r * u_a[r * 20 + a];
                for b in 0..20 {
                    let c = va * u_b[r * 20 + b];
                    sq += c * c;
                }
            }
            channel_fro.push(serde_json::json!({
                "mode": r + 1,
                "m_ij": m_r,
                "fro_norm": sq.sqrt(),
            }));
        }

        let mut cherry_events = Vec::new();
        for &(la, lb, _t) in &cohort.cherries {
            let a1 = cohort.msa.enc_aas_lxn[e.a * cohort.msa.n_taxa + la];
            let b1 = cohort.msa.enc_aas_lxn[e.a * cohort.msa.n_taxa + lb];
            let a2 = cohort.msa.enc_aas_lxn[e.b * cohort.msa.n_taxa + la];
            let b2 = cohort.msa.enc_aas_lxn[e.b * cohort.msa.n_taxa + lb];
            if a1 < 20 && b1 < 20 && a2 < 20 && b2 < 20 && a1 != b1 && a2 != b2 {
                cherry_events.push(serde_json::json!({
                    "taxon_a": cohort.msa.taxa[la],
                    "taxon_b": cohort.msa.taxa[lb],
                    "pair_a": format!("{}{}", aa_char(a1 as usize), aa_char(a2 as usize)),
                    "pair_b": format!("{}{}", aa_char(b1 as usize), aa_char(b2 as usize)),
                }));
            }
        }

        let out = serde_json::json!({
            "edge_idx": edge_idx,
            "i": e.a,
            "j": e.b,
            "pos_i_1": cohort.msa.orig_pos_1based[e.a],
            "pos_j_1": cohort.msa.orig_pos_1based[e.b],
            "wt_i": if aa_i < 20 { aa_char(aa_i as usize).to_string() } else { "-".to_string() },
            "wt_j": if aa_j < 20 { aa_char(aa_j as usize).to_string() } else { "-".to_string() },
            "fro": land.r4_out.fro_e[edge_idx],
            "gate_e": land.r4_out.gate_e[edge_idx],
            "esm2_c": e.feat[0],
            "aeon_z": e.feat[3] * 5.0,
            "phylo_z": e.feat[4] * 5.0,
            "same_cherry_cosubs": land.same_cherry_cosub[edge_idx],
            "any_cherry_cosubs": land.any_cherry_cosub[edge_idx],
            "channels": channel_fro,
            "j_matrix": j_mat,
            "aa_order": std::str::from_utf8(AA_ORDER).unwrap(),
            "cherry_events": cherry_events,
        });
        Ok(out.to_string())
    }

    /// Score single or multi-mutant combinations AND optional cross-species CPD contrast.
    pub fn score_variants(
        &self,
        mutations_csv: &str,
        focal_taxon: &str,
        carrier_taxon: &str,
        readout_mode: &str,
    ) -> Result<String, String> {
        let weights = self.weights.as_ref().ok_or("Missing HGW weights.")?;
        let cohort = self.cohort.as_ref().ok_or("Missing prepared cohort.")?;
        let land = self.landscape.as_ref().ok_or("Missing inferred landscape.")?;
        let l = cohort.msa.l_sites;

        let focal_idx = if focal_taxon.trim().is_empty() {
            cohort.ref_taxon_idx
        } else {
            cohort
                .msa
                .taxa
                .iter()
                .position(|t| t == focal_taxon.trim())
                .ok_or_else(|| format!("Unknown focal taxon '{}'", focal_taxon))?
        };
        let carrier_idx = if carrier_taxon.trim().is_empty() {
            None
        } else {
            Some(
                cohort
                    .msa
                    .taxa
                    .iter()
                    .position(|t| t == carrier_taxon.trim())
                    .ok_or_else(|| format!("Unknown carrier taxon '{}'", carrier_taxon))?,
            )
        };

        let mut pos_map: HashMap<usize, usize> = HashMap::new();
        for (idx, &p1) in cohort.msa.orig_pos_1based.iter().enumerate() {
            pos_map.insert(p1, idx);
        }

        // Parse strings like "D54R, R76E" or "54R:76E"
        let mut muts: Vec<(usize, usize)> = Vec::new();
        for raw_tok in mutations_csv.split(|c: char| c == ',' || c == ':' || c == '+' || c == ';' || c.is_whitespace()) {
            let tok = raw_tok.trim();
            if tok.is_empty() {
                continue;
            }
            let bytes = tok.as_bytes();
            let mut_char = bytes[bytes.len() - 1] as char;
            let mut_aa = aa_idx_from_char(mut_char)
                .ok_or_else(|| format!("Invalid destination amino acid in '{tok}'."))?;
            let mid = if bytes[0].is_ascii_alphabetic() { &tok[1..tok.len() - 1] } else { &tok[..tok.len() - 1] };
            let pos1: usize = mid
                .parse()
                .map_err(|_| format!("Cannot parse codon index from mutation token '{tok}'."))?;
            let site_idx = pos_map
                .get(&pos1)
                .copied()
                .unwrap_or_else(|| pos1.saturating_sub(1));
            if site_idx >= l {
                return Err(format!("Mutation site {pos1} out of alignment range."));
            }
            muts.push((site_idx, mut_aa));
        }
        if muts.is_empty() {
            return Err("Enter at least one mutation (e.g., D54R, R76E).".to_string());
        }

        let eval_seq = |seq_idx: usize, mut_list: &[(usize, usize)]| -> (f64, f64, f64, f64, f64, Vec<serde_json::Value>) {
            let mut wt_seq = vec![20i64; l];
            for i in 0..l {
                wt_seq[i] = cohort.msa.enc_aas_lxn[i * cohort.msa.n_taxa + seq_idx];
            }
            let mut mut_seq = wt_seq.clone();
            let k_depth = mut_list.len();
            let dp = (((k_depth.saturating_sub(2)) as f64).powi(2)) * weights.blind_eb.depth_weight;
            let mut de_2a_sum = 0.0f64;
            let mut de_r3_sum = 0.0f64;
            let mut de_r4_add_sum = 0.0f64;
            let mut de_eb_unary = 0.0f64;

            for &(si, ma) in mut_list {
                mut_seq[si] = ma as i64;
                let wta = if wt_seq[si] < 20 { wt_seq[si] as usize } else { ma };
                let d2a = weights.calib.beta_0 * ((land.r3_out.w_esm[si * 20 + ma] - land.r3_out.w_esm[si * 20 + wta]) as f64);
                let dr3 = (land.r3_out.w_site[si * 20 + ma] - land.r3_out.w_site[si * 20 + wta]) as f64;
                let dr4_1 = Self::single_mut_delta_e_raw(
                    si,
                    wta,
                    ma,
                    &wt_seq,
                    &land.r4_out.w_r4_unary,
                    &land.edges,
                    &land.r4_out.gate_e,
                    &land.r4_out.j_tables,
                );
                let zeta_k = weights.blind_eb.alpha_floor
                    + weights.blind_eb.alpha_span
                        * ((land.eff_poly[si] + dp) / (land.eff_poly[si] + dp + weights.blind_eb.kappa_eb));
                de_2a_sum += d2a;
                de_r3_sum += dr3;
                de_r4_add_sum += dr4_1;
                de_eb_unary += dr4_1 + (1.0 - zeta_k) * (d2a - dr4_1);
            }

            // Compute exact pairwise coupling interaction sum DeltaDeltaE_ij across edges touching mutated sites
            let mut dde_ij_sum = 0.0f64;
            let mut pair_terms = Vec::new();
            for (ei, e) in land.edges.iter().enumerate() {
                if land.r4_out.gate_e[ei] <= 0.0 {
                    continue;
                }
                let ma_hit = mut_list.iter().any(|&(s, _)| s == e.a);
                let mb_hit = mut_list.iter().any(|&(s, _)| s == e.b);
                if ma_hit && mb_hit {
                    let wt_a = wt_seq[e.a];
                    let wt_b = wt_seq[e.b];
                    let mu_a = mut_seq[e.a];
                    let mu_b = mut_seq[e.b];
                    if wt_a < 20 && wt_b < 20 && mu_a < 20 && mu_b < 20 {
                        let jt = &land.r4_out.j_tables[ei];
                        let j_mm = jt[mu_a as usize * 20 + mu_b as usize] as f64;
                        let j_mw = jt[mu_a as usize * 20 + wt_b as usize] as f64;
                        let j_wm = jt[wt_a as usize * 20 + mu_b as usize] as f64;
                        let j_ww = jt[wt_a as usize * 20 + wt_b as usize] as f64;
                        let dde = j_mm - j_mw - j_wm + j_ww;
                        dde_ij_sum += dde;
                        pair_terms.push(serde_json::json!({
                            "edge_idx": ei,
                            "pos_i_1": cohort.msa.orig_pos_1based[e.a],
                            "pos_j_1": cohort.msa.orig_pos_1based[e.b],
                            "delta_delta_e": dde,
                        }));
                    }
                }
            }

            let tot_r4 = de_r4_add_sum + dde_ij_sum;
            let tot_eb = de_eb_unary + dde_ij_sum;
            (de_2a_sum, de_r3_sum, de_r4_add_sum, tot_r4, tot_eb, pair_terms)
        };

        let (f_2a, f_r3, f_add, f_r4, f_eb, pairs) = eval_seq(focal_idx, &muts);

        let cpd_contrast = carrier_idx.map(|ci| {
            // Compute background contrast on carrier vs focal for mutation 0 (or full list)
            let (_c2a, _cr3, _cadd, c_r4, _ceb, _) = eval_seq(ci, &muts);
            let mut partner_breakdown = Vec::new();
            let (s0, m0) = muts[0];
            let wf0 = cohort.msa.enc_aas_lxn[s0 * cohort.msa.n_taxa + focal_idx];
            if wf0 >= 0 && wf0 < 20 {
                for (ei, e) in land.edges.iter().enumerate() {
                    if land.r4_out.gate_e[ei] <= 0.0 {
                        continue;
                    }
                    let nb_opt = if e.a == s0 { Some((e.b, true)) } else if e.b == s0 { Some((e.a, false)) } else { None };
                    if let Some((nb, s0_is_a)) = nb_opt {
                        let af = cohort.msa.enc_aas_lxn[nb * cohort.msa.n_taxa + focal_idx];
                        let ac = cohort.msa.enc_aas_lxn[nb * cohort.msa.n_taxa + ci];
                        if af < 20 && ac < 20 && af != ac {
                            let jt = &land.r4_out.j_tables[ei];
                            let term = |res_s0: usize, res_nb: usize| -> f64 {
                                if s0_is_a { jt[res_s0 * 20 + res_nb] as f64 } else { jt[res_nb * 20 + res_s0] as f64 }
                            };
                            let d_focal = term(m0, af as usize) - term(wf0 as usize, af as usize);
                            let d_carr = term(m0, ac as usize) - term(wf0 as usize, ac as usize);
                            partner_breakdown.push(serde_json::json!({
                                "partner_pos_1": cohort.msa.orig_pos_1based[nb],
                                "focal_aa": aa_char(af as usize).to_string(),
                                "carrier_aa": aa_char(ac as usize).to_string(),
                                "delta_rescue": d_carr - d_focal,
                            }));
                        }
                    }
                }
            }
            serde_json::json!({
                "carrier_taxon": cohort.msa.taxa[ci],
                "carrier_delta_e": c_r4,
                "focal_delta_e": f_r4,
                "background_contrast": c_r4 - f_r4,
                "partner_shifts": partner_breakdown,
            })
        });

        let out = serde_json::json!({
            "readout_mode": readout_mode,
            "focal_taxon": cohort.msa.taxa[focal_idx],
            "k_depth": muts.len(),
            "delta_e_r2a": f_2a,
            "delta_e_r3": f_r3,
            "delta_e_r4_additive": f_add,
            "delta_delta_e_epistasis": f_r4 - f_add,
            "delta_e_r4_total": f_r4,
            "score_blind_eb": f_eb,
            "active_score": if readout_mode == "blind_eb" { f_eb } else { f_r4 },
            "epistatic_pairs": pairs,
            "cpd_contrast": cpd_contrast,
        });
        Ok(out.to_string())
    }

    pub fn generate_homologs(
        &self,
        n_seqs: usize,
        branch_t: f64,
        use_equilibrium: bool,
        enable_rung6: bool,
        seed: u64,
    ) -> Result<String, String> {
        let weights = self.weights.as_ref().ok_or("Missing HGW weights.")?;
        let cohort = self.cohort.as_ref().ok_or("Missing prepared cohort.")?;
        let land = self.landscape.as_ref().ok_or("Missing inferred landscape.")?;

        let l = cohort.msa.l_sites;
        let n_taxa = cohort.msa.n_taxa;
        let n_gen = n_seqs.clamp(1, 24);
        let m_max = weights.calib.m_max;

        let mut nbrs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); l];
        for (ei, e) in land.edges.iter().enumerate() {
            if land.r4_out.gate_e[ei] > 0.0 {
                nbrs[e.a].push((e.b, ei));
                nbrs[e.b].push((e.a, ei));
            }
        }

        let r6_opt = if enable_rung6 {
            Some(infer_rung6_syn_cpg(&cohort.msa.enc_codons_lxn, l, n_taxa))
        } else {
            None
        };

        // Reference seed codons (replace gaps with most frequent sense codon in column)
        let mut wt_cod = vec![0usize; l];
        let mut wt_aa = vec![0usize; l];
        for i in 0..l {
            let c0 = cohort.msa.enc_codons_lxn[i * n_taxa + cohort.ref_taxon_idx];
            if c0 >= 0 && c0 < 61 {
                wt_cod[i] = c0 as usize;
            } else {
                let mut found = 0usize;
                for t in 0..n_taxa {
                    let ct = cohort.msa.enc_codons_lxn[i * n_taxa + t];
                    if ct >= 0 && ct < 61 {
                        found = ct as usize;
                        break;
                    }
                }
                wt_cod[i] = found;
            }
            wt_aa[i] = CODON_TO_AA[wt_cod[i]];
        }

        let site_energy_at = |site: usize, cod: usize, cur_codons: &[usize]| -> f64 {
            let a = CODON_TO_AA[cod];
            let mut e = cohort.pi_cf[cod].max(1e-15).ln() + (land.r4_out.w_r4_unary[site * 20 + a] as f64);
            for &(nb, ei) in &nbrs[site] {
                let anb = CODON_TO_AA[cur_codons[nb]];
                let jt = &land.r4_out.j_tables[ei];
                e += if site < nb { jt[a * 20 + anb] } else { jt[anb * 20 + a] } as f64;
            }
            if let Some(ref r6) = r6_opt {
                e += r6.h_syn[site][cod];
                if site > 0 {
                    let n3_prev = crate::markov::codon_nuc(cur_codons[site - 1], 2);
                    let n1_cur = crate::markov::codon_nuc(cod, 0);
                    if n3_prev == 1 && n1_cur == 3 {
                        e += r6.j_c3pg1;
                    }
                }
                if site + 1 < l {
                    let n3_cur = crate::markov::codon_nuc(cod, 2);
                    let n1_next = crate::markov::codon_nuc(cur_codons[site + 1], 0);
                    if n3_cur == 1 && n1_next == 3 {
                        e += r6.j_c3pg1;
                    }
                }
            }
            e
        };

        let mut rng = Xoshiro256::new(seed ^ 0xA5A5_1234_CAFE_BABE);
        let mut results = Vec::with_capacity(n_gen);
        let mut fasta_out = String::new();

        for rep in 0..n_gen {
            let seq = if use_equilibrium {
                // Random start + 8 full systematic Gibbs sweeps over 61 codons!
                let mut init: Vec<usize> = (0..l).map(|_| (rng.next_u64() % 61) as usize).collect();
                for _sweep in 0..8 {
                    for i in 0..l {
                        let mut logits = [0.0f64; 61];
                        let mut max_l = f64::NEG_INFINITY;
                        for c in 0..61 {
                            let val = site_energy_at(i, c, &init);
                            logits[c] = val;
                            if val > max_l {
                                max_l = val;
                            }
                        }
                        let mut probs = [0.0f64; 61];
                        let mut sum_p = 0.0f64;
                        for c in 0..61 {
                            let p = (logits[c] - max_l).exp();
                            probs[c] = p;
                            sum_p += p;
                        }
                        let mut u = rng.next_f64() * sum_p;
                        let mut pick = 60usize;
                        for c in 0..61 {
                            u -= probs[c];
                            if u <= 0.0 {
                                pick = c;
                                break;
                            }
                        }
                        init[i] = pick;
                    }
                }
                init
            } else {
                // Exact continuous-time coupled Gillespie simulation from wild-type over branch_t
                let mut cur = wt_cod.clone();
                let t_end = (branch_t * land.r3_scale).max(0.0);
                let mut t_now = 0.0f64;

                let site_total_rate = |site: usize, cur_st: &[usize]| -> (f64, [f64; 61]) {
                    let c0 = cur_st[site];
                    let _a0 = CODON_TO_AA[c0];
                    let e0 = site_energy_at(site, c0, cur_st);
                    let mut rates = [0.0f64; 61];
                    let mut tot = 0.0f64;
                    for c1 in 0..61 {
                        if c1 == c0 {
                            continue;
                        }
                        let syn = cohort.q_syn[c0 * 61 + c1];
                        let nsyn = cohort.q_nsyn[c0 * 61 + c1];
                        let e1 = site_energy_at(site, c1, cur_st);
                        let rate = if nsyn > 0.0 || (r6_opt.is_some() && syn > 0.0) {
                            let de = e1 - e0 - (cohort.pi_cf[c1].max(1e-15).ln() - cohort.pi_cf[c0].max(1e-15).ln());
                            let mult = phi_cap(de, m_max);
                            if nsyn > 0.0 {
                                (land.r3_out.alpha_site[site] as f64) * (land.r3_out.omega_e[site] as f64) * nsyn * mult
                            } else {
                                (land.r3_out.alpha_site[site] as f64) * syn * mult
                            }
                        } else {
                            (land.r3_out.alpha_site[site] as f64) * syn
                        };
                        rates[c1] = rate;
                        tot += rate;
                    }
                    (tot, rates)
                };

                let mut site_rates: Vec<(f64, [f64; 61])> = (0..l).map(|i| site_total_rate(i, &cur)).collect();
                let mut total_rate: f64 = site_rates.iter().map(|x| x.0).sum();
                let mut steps = 0usize;
                while t_now < t_end && total_rate > 1e-12 && steps < 50_000 {
                    steps += 1;
                    let dt = -(1.0 - rng.next_f64() * 0.999999999).ln() / total_rate;
                    t_now += dt;
                    if t_now >= t_end {
                        break;
                    }
                    let mut u = rng.next_f64() * total_rate;
                    let mut chosen_site = l - 1;
                    for i in 0..l {
                        u -= site_rates[i].0;
                        if u <= 0.0 {
                            chosen_site = i;
                            break;
                        }
                    }
                    let mut u2 = rng.next_f64() * site_rates[chosen_site].0.max(1e-30);
                    let mut next_c = cur[chosen_site];
                    for c1 in 0..61 {
                        u2 -= site_rates[chosen_site].1[c1];
                        if u2 <= 0.0 {
                            next_c = c1;
                            break;
                        }
                    }
                    if next_c != cur[chosen_site] {
                        cur[chosen_site] = next_c;
                        let new_sr = site_total_rate(chosen_site, &cur);
                        total_rate += new_sr.0 - site_rates[chosen_site].0;
                        site_rates[chosen_site] = new_sr;
                        for &(nb, _) in &nbrs[chosen_site] {
                            let nsr = site_total_rate(nb, &cur);
                            total_rate += nsr.0 - site_rates[nb].0;
                            site_rates[nb] = nsr;
                        }
                        if r6_opt.is_some() {
                            if chosen_site > 0 {
                                let nsr = site_total_rate(chosen_site - 1, &cur);
                                total_rate += nsr.0 - site_rates[chosen_site - 1].0;
                                site_rates[chosen_site - 1] = nsr;
                            }
                            if chosen_site + 1 < l {
                                let nsr = site_total_rate(chosen_site + 1, &cur);
                                total_rate += nsr.0 - site_rates[chosen_site + 1].0;
                                site_rates[chosen_site + 1] = nsr;
                            }
                        }
                    }
                }
                cur
            };

            let mut dna = String::with_capacity(l * 3);
            let mut aa = String::with_capacity(l);
            let mut n_same_aa = 0usize;
            for (i, &c) in seq.iter().enumerate() {
                dna.push_str(SENSE_CODONS[c]);
                let a = CODON_TO_AA[c];
                aa.push(aa_char(a));
                if a == wt_aa[i] {
                    n_same_aa += 1;
                }
            }
            let aa_id = (n_same_aa as f64) / (l.max(1) as f64);
            let (c3pg1_oe, gc3) = c3pg1_oe_and_gc3(&seq);
            let sid = if use_equilibrium {
                format!("hyphaeon_eq_draw_{}", rep + 1)
            } else {
                format!("hyphaeon_sim_t{branch_t:.2}_{}", rep + 1)
            };
            fasta_out.push('>');
            fasta_out.push_str(&sid);
            fasta_out.push('\n');
            fasta_out.push_str(&dna);
            fasta_out.push('\n');

            results.push(serde_json::json!({
                "id": sid,
                "aa": aa,
                "dna": dna,
                "aa_identity": aa_id,
                "aa_divergence": 1.0 - aa_id,
                "c3pg1_oe": c3pg1_oe,
                "gc3": gc3,
            }));
        }

        let out = serde_json::json!({
            "mode": if use_equilibrium { "equilibrium_pi" } else { "gillespie_branch" },
            "branch_t": branch_t,
            "enable_rung6": enable_rung6,
            "n_seqs": n_gen,
            "fasta": fasta_out,
            "sequences": results,
        });
        Ok(out.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_live_squint_bushwhacker_and_tpk1_parity() {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let tpk1_fa = std::fs::read_to_string(repo_root.join("examples/tpk1/tpk1_64mammals.fasta")).unwrap();
        let tpk1_nwk = std::fs::read_to_string(repo_root.join("examples/tpk1/tpk1_64mammals.nwk")).unwrap();

        // 1. Test live SQUINT + BUSHWHACKER on 6 unaligned gap-stripped sequences from TPK1
        let (names, seqs) = parse_codon_fasta(&tpk1_fa).unwrap();
        let mut raw_sub = String::new();
        for idx in [0usize, 8, 16, 32, 48, 60] {
            raw_sub.push('>');
            raw_sub.push_str(&names[idx]);
            raw_sub.push('\n');
            let clean: String = seqs[idx].chars().filter(|&c| "ACGT".contains(c)).collect();
            let rem = clean.len() % 3;
            raw_sub.push_str(&clean[..clean.len() - rem]);
            raw_sub.push('\n');
        }
        let mut ws_raw = WorkbenchState::new();
        let prep_raw_json = ws_raw.prepare_cohort(&raw_sub, "", true).unwrap();
        let prep_raw: serde_json::Value = serde_json::from_str(&prep_raw_json).unwrap();
        assert_eq!(prep_raw["alignment_source"].as_str().unwrap(), "SQUINT codon aligner");
        assert_eq!(prep_raw["tree_source"].as_str().unwrap(), "BUSHWHACKER MDL tree");
        assert!(prep_raw["n_codons"].as_u64().unwrap() >= 200);

        // 2. Test full TPK1 parity if browser weights have already been exported to docs/weights/
        let hgw_p = repo_root.join("docs/weights/hyphaeon_r3r4_650m.hgw");
        let pack_p = repo_root.join("docs/packs/tpk1_64mammals.pack.json");
        if hgw_p.exists() && pack_p.exists() {
            let hgw_bytes = std::fs::read(&hgw_p).unwrap();
            let pack: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&pack_p).unwrap()).unwrap();
            let mut ws = WorkbenchState::new();
            ws.load_weights("650m", &hgw_bytes).unwrap();
            ws.prepare_cohort(&tpk1_fa, &tpk1_nwk, false).unwrap();
            let k4_str = serde_json::to_string(&pack["k4_cache"]).unwrap();
            let view_json = ws.infer_landscape_from_k4_cache(&k4_str, "").unwrap();
            let view: serde_json::Value = serde_json::from_str(&view_json).unwrap();
            let r3_ll = view["ladder"]["r3_ll"].as_f64().unwrap();
            // Compare against published TPK1 Rung 3 Tree LogL in paper/main.tex Table 2 (-12,374.3)
            assert!(
                (r3_ll - (-12374.3)).abs() < 8.0,
                "TPK1 Rung 3 Tree LogL mismatch: got {r3_ll}, expected ~-12374.3"
            );
            let hom_json = ws.generate_homologs(2, 0.25, false, true, 42).unwrap();
            let hom: serde_json::Value = serde_json::from_str(&hom_json).unwrap();
            assert_eq!(hom["sequences"].as_array().unwrap().len(), 2);
        }
    }
}
