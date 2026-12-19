use crate::hgw::HgwModelWeights;
use crate::linalg::{apc_correct, zscore_long_range};

const INV_SQRT2_F32: f32 = std::f32::consts::FRAC_1_SQRT_2;
const EPS0_F32: f32 = 0.05;

const RAW_CHARGE_20: [f64; 20] = [
    0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];
const RAW_HYDRO_20: [f64; 20] = [
    1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3,
];
const RAW_AROM_20: [f64; 20] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0,
];
const RAW_VOL_20: [f64; 20] = [
    88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6,
];

fn zscore_20(raw: &[f64; 20]) -> [f32; 20] {
    let mean = raw.iter().sum::<f64>() / 20.0;
    let var = raw.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 20.0;
    let sd = var.sqrt().max(1e-12);
    let mut out = [0.0f32; 20];
    for i in 0..20 {
        out[i] = ((raw[i] - mean) / sd) as f32;
    }
    out
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    sign * (y as f32)
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * INV_SQRT2_F32))
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn linear_vec(x: &[f32], w: &[f32], b: Option<&[f32]>, in_d: usize, out_d: usize, out: &mut [f32]) {
    for o in 0..out_d {
        let row = &w[o * in_d..(o + 1) * in_d];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let chunks = in_d / 4;
        for c in 0..chunks {
            let k = c * 4;
            s0 += x[k] * row[k];
            s1 += x[k + 1] * row[k + 1];
            s2 += x[k + 2] * row[k + 2];
            s3 += x[k + 3] * row[k + 3];
        }
        let mut s = (s0 + s1) + (s2 + s3);
        for k in (chunks * 4)..in_d {
            s += x[k] * row[k];
        }
        if let Some(bias) = b {
            s += bias[o];
        }
        out[o] = s;
    }
}

fn block_linear_batch(
    x: &[f32], // [M, 384]
    m_rows: usize,
    w_cod: &[f32], // [192, 192]
    b_cod: &[f32], // [192]
    w_aa: &[f32],  // [192, 192]
    b_aa: &[f32],  // [192]
    out: &mut [f32],
) {
    for r in 0..m_rows {
        let xr = &x[r * 384..(r + 1) * 384];
        let or = &mut out[r * 384..(r + 1) * 384];
        linear_vec(&xr[..192], w_cod, Some(b_cod), 192, 192, &mut or[..192]);
        linear_vec(&xr[192..], w_aa, Some(b_aa), 192, 192, &mut or[192..]);
    }
}

fn layer_norm_vec(x: &mut [f32], w: &[f32], b: &[f32], d: usize) {
    let mut mean = 0.0f64;
    for i in 0..d {
        mean += x[i] as f64;
    }
    mean /= d as f64;
    let mut var = 0.0f64;
    for i in 0..d {
        let dv = (x[i] as f64) - mean;
        var += dv * dv;
    }
    var /= d as f64;
    let inv = 1.0f64 / (var + 1e-5).sqrt();
    for i in 0..d {
        let xn = (((x[i] as f64) - mean) * inv) as f32;
        x[i] = xn * w[i] + b[i];
    }
}

pub struct AeonOutput {
    pub mu_sigma_acl: Vec<f32>, // [L, 768]
    pub s_aeon_z: Vec<f32>,     // [L, L]
}

/// Exact f32 forward pass of HyphAeon 6-layer PhyloAxialTransformer (window_size=1),
/// returning both `mu_sigma_acl` [L, 768] and tree-whitened `s_aeon_z` [L, L].
pub fn run_aeon_backbone(
    weights: &HgwModelWeights,
    enc_codons_lxn: &[i64],
    enc_aas_lxn: &[i64],
    dist_mat: &[f64],
    mds_coords_nx4: &[f32],
    acl_lxn: &[f64],
    w_white_nxn: &[f32],
    l_sites: usize,
    n_taxa: usize,
) -> Result<AeonOutput, String> {
    let embed_dim = 384usize;
    let half_emb = 192usize;
    let num_heads = 12usize;
    let head_dim = 32usize;
    let half_hd = 16usize;
    let num_layers = 6usize;
    let num_nodes = n_taxa + 1;

    let cod_emb_w = &weights.get("r3.aeon.codon_embedding.weight")?.data;
    let aa_emb_w = &weights.get("r3.aeon.aa_embedding.weight")?.data;
    let pos_emb = &weights.get("r3.aeon.pos_embedding")?.data;
    let root_tok = &weights.get("r3.aeon.root_token")?.data;
    let mds_w = &weights.get("r3.aeon.mds_proj.weight")?.data;
    let mds_b = &weights.get("r3.aeon.mds_proj.bias")?.data;

    // Static tree mds_pos [N, 384]
    let mut mds_pos = vec![0.0f32; n_taxa * embed_dim];
    for t in 0..n_taxa {
        linear_vec(
            &mds_coords_nx4[t * 4..(t + 1) * 4],
            mds_w,
            Some(mds_b),
            4,
            embed_dim,
            &mut mds_pos[t * embed_dim..(t + 1) * embed_dim],
        );
    }

    // Augmented MDS [N+1, 4] and distance matrix [N+1, N+1] for Tree-RoPE + Markov log-bias
    let mut mds_full = vec![0.0f32; num_nodes * 4];
    mds_full[4..].copy_from_slice(mds_coords_nx4);
    let mut root_dist = vec![0.0f32; n_taxa];
    for t in 0..n_taxa {
        let mut s = 0.0f32;
        for c in 0..4 {
            let v = mds_coords_nx4[t * 4 + c];
            s += v * v;
        }
        root_dist[t] = s.sqrt();
    }
    let mut dist_full = vec![0.0f32; num_nodes * num_nodes];
    for t in 0..n_taxa {
        dist_full[t + 1] = root_dist[t];
        dist_full[(t + 1) * num_nodes] = root_dist[t];
        for u in 0..n_taxa {
            dist_full[(t + 1) * num_nodes + (u + 1)] = dist_mat[t * n_taxa + u] as f32;
        }
    }

    // Precompute per-layer static phylo_bias [12, N+1, N+1] and RoPE cos/sin [12, N+1, 16]
    let mut layer_biases = Vec::with_capacity(num_layers);
    let mut layer_coss = Vec::with_capacity(num_layers);
    let mut layer_sins = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        let pw1 = &weights.get(&format!("r3.aeon.row_layers.{layer_idx}.phylo_w1"))?.data;
        let rope_f = &weights.get(&format!("r3.aeon.row_layers.{layer_idx}.rope_freqs"))?.data;

        let mut bias = vec![0.0f32; num_heads * num_nodes * num_nodes];
        for h in 0..num_heads {
            let decay = softplus(pw1[h]);
            let b_slice = &mut bias[h * num_nodes * num_nodes..(h + 1) * num_nodes * num_nodes];
            for r in 0..num_nodes {
                for c in 0..num_nodes {
                    let k = EPS0_F32 + (1.0 - EPS0_F32) * (-decay * dist_full[r * num_nodes + c]).exp();
                    b_slice[r * num_nodes + c] = k.max(1e-5).ln();
                }
            }
        }
        layer_biases.push(bias);

        let mut coss = vec![0.0f32; num_heads * num_nodes * half_hd];
        let mut sins = vec![0.0f32; num_heads * num_nodes * half_hd];
        for h in 0..num_heads {
            for r in 0..num_nodes {
                let m = &mds_full[r * 4..(r + 1) * 4];
                for d in 0..half_hd {
                    let f = &rope_f[(h * half_hd + d) * 4..(h * half_hd + d + 1) * 4];
                    let ang = m[0] * f[0] + m[1] * f[1] + m[2] * f[2] + m[3] * f[3];
                    let idx = (h * num_nodes + r) * half_hd + d;
                    coss[idx] = ang.cos();
                    sins[idx] = ang.sin();
                }
            }
        }
        layer_coss.push(coss);
        layer_sins.push(sins);
    }

    // Build initial site representations x [L, N+1, 384]
    let total_elems = l_sites * num_nodes * embed_dim;
    let mut x = vec![0.0f32; total_elems];
    let mut pad_full = vec![false; l_sites * num_nodes];
    for l in 0..l_sites {
        let base_l = l * num_nodes * embed_dim;
        x[base_l..base_l + embed_dim].copy_from_slice(&root_tok[..embed_dim]);
        for t in 0..n_taxa {
            let cod = enc_codons_lxn[l * n_taxa + t];
            let aa = enc_aas_lxn[l * n_taxa + t];
            if cod >= 61 {
                pad_full[l * num_nodes + (t + 1)] = true;
            }
            let c_idx = (cod.clamp(0, 65)) as usize;
            let a_idx = (aa.clamp(0, 22)) as usize;
            let ce = &cod_emb_w[c_idx * half_emb..(c_idx + 1) * half_emb];
            let ae = &aa_emb_w[a_idx * half_emb..(a_idx + 1) * half_emb];
            let mp = &mds_pos[t * embed_dim..(t + 1) * embed_dim];
            let dst = &mut x[base_l + (t + 1) * embed_dim..base_l + (t + 2) * embed_dim];
            for d in 0..half_emb {
                dst[d] = ce[d] + pos_emb[d] + mp[d];
                dst[half_emb + d] = ae[d] + pos_emb[half_emb + d] + mp[half_emb + d];
            }
        }
    }
    let x0 = x.clone();

    // Scratch buffers reused across sites & layers
    let mut q_buf = vec![0.0f32; num_nodes * embed_dim];
    let mut k_buf = vec![0.0f32; num_nodes * embed_dim];
    let mut v_buf = vec![0.0f32; num_nodes * embed_dim];
    let mut q_heads = vec![0.0f32; num_heads * num_nodes * head_dim];
    let mut k_heads = vec![0.0f32; num_heads * num_nodes * head_dim];
    let mut attn_row = vec![0.0f32; num_nodes];
    let mut attn_out_seq = vec![0.0f32; num_nodes * embed_dim];
    let mut proj_out = vec![0.0f32; num_nodes * embed_dim];
    let scale_attn = 1.0f32 / (head_dim as f32).sqrt();

    for layer_idx in 0..num_layers {
        let pfx = format!("r3.aeon.row_layers.{layer_idx}");
        let qw_c = &weights.get(&format!("{pfx}.q_proj.block_codon.weight"))?.data;
        let qb_c = &weights.get(&format!("{pfx}.q_proj.block_codon.bias"))?.data;
        let qw_a = &weights.get(&format!("{pfx}.q_proj.block_aa.weight"))?.data;
        let qb_a = &weights.get(&format!("{pfx}.q_proj.block_aa.bias"))?.data;
        let kw_c = &weights.get(&format!("{pfx}.k_proj.block_codon.weight"))?.data;
        let kb_c = &weights.get(&format!("{pfx}.k_proj.block_codon.bias"))?.data;
        let kw_a = &weights.get(&format!("{pfx}.k_proj.block_aa.weight"))?.data;
        let kb_a = &weights.get(&format!("{pfx}.k_proj.block_aa.bias"))?.data;
        let vw_c = &weights.get(&format!("{pfx}.v_proj.block_codon.weight"))?.data;
        let vb_c = &weights.get(&format!("{pfx}.v_proj.block_codon.bias"))?.data;
        let vw_a = &weights.get(&format!("{pfx}.v_proj.block_aa.weight"))?.data;
        let vb_a = &weights.get(&format!("{pfx}.v_proj.block_aa.bias"))?.data;
        let ow_c = &weights.get(&format!("{pfx}.out_proj.block_codon.weight"))?.data;
        let ob_c = &weights.get(&format!("{pfx}.out_proj.block_codon.bias"))?.data;
        let ow_a = &weights.get(&format!("{pfx}.out_proj.block_aa.weight"))?.data;
        let ob_a = &weights.get(&format!("{pfx}.out_proj.block_aa.bias"))?.data;
        let alpha_skip = weights.get(&format!("{pfx}.alpha_skip"))?.data[0];

        let norm_w = &weights.get(&format!("r3.aeon.row_norms.{layer_idx}.weight"))?.data;
        let norm_b = &weights.get(&format!("r3.aeon.row_norms.{layer_idx}.bias"))?.data;

        let bias_l = &layer_biases[layer_idx];
        let cos_l = &layer_coss[layer_idx];
        let sin_l = &layer_sins[layer_idx];

        for l in 0..l_sites {
            let x_l = &x[l * num_nodes * embed_dim..(l + 1) * num_nodes * embed_dim];
            let x0_l = &x0[l * num_nodes * embed_dim..(l + 1) * num_nodes * embed_dim];
            let pmask = &pad_full[l * num_nodes..(l + 1) * num_nodes];

            block_linear_batch(x_l, num_nodes, qw_c, qb_c, qw_a, qb_a, &mut q_buf);
            block_linear_batch(x_l, num_nodes, kw_c, kb_c, kw_a, kb_a, &mut k_buf);
            block_linear_batch(x_l, num_nodes, vw_c, vb_c, vw_a, vb_a, &mut v_buf);

            // Apply Tree-RoPE into q_heads and k_heads [12, N+1, 32]
            for h in 0..num_heads {
                for r in 0..num_nodes {
                    let q_src = &q_buf[r * embed_dim + h * head_dim..r * embed_dim + (h + 1) * head_dim];
                    let k_src = &k_buf[r * embed_dim + h * head_dim..r * embed_dim + (h + 1) * head_dim];
                    let c_s = &cos_l[(h * num_nodes + r) * half_hd..(h * num_nodes + r + 1) * half_hd];
                    let s_s = &sin_l[(h * num_nodes + r) * half_hd..(h * num_nodes + r + 1) * half_hd];
                    let q_dst = &mut q_heads[(h * num_nodes + r) * head_dim..(h * num_nodes + r + 1) * head_dim];
                    let k_dst = &mut k_heads[(h * num_nodes + r) * head_dim..(h * num_nodes + r + 1) * head_dim];
                    for d in 0..half_hd {
                        let q1 = q_src[d];
                        let q2 = q_src[half_hd + d];
                        q_dst[d] = q1 * c_s[d] - q2 * s_s[d];
                        q_dst[half_hd + d] = q1 * s_s[d] + q2 * c_s[d];
                        let k1 = k_src[d];
                        let k2 = k_src[half_hd + d];
                        k_dst[d] = k1 * c_s[d] - k2 * s_s[d];
                        k_dst[half_hd + d] = k1 * s_s[d] + k2 * c_s[d];
                    }
                }
            }

            attn_out_seq.fill(0.0);
            for h in 0..num_heads {
                let bh = &bias_l[h * num_nodes * num_nodes..(h + 1) * num_nodes * num_nodes];
                let qh = &q_heads[h * num_nodes * head_dim..(h + 1) * num_nodes * head_dim];
                let kh = &k_heads[h * num_nodes * head_dim..(h + 1) * num_nodes * head_dim];
                for r in 0..num_nodes {
                    let qr = &qh[r * head_dim..(r + 1) * head_dim];
                    let b_row = &bh[r * num_nodes..(r + 1) * num_nodes];
                    let mut max_s = f32::NEG_INFINITY;
                    for c in 0..num_nodes {
                        let s_val = if pmask[c] {
                            -1e4f32
                        } else {
                            let kc = &kh[c * head_dim..(c + 1) * head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += qr[d] * kc[d];
                            }
                            dot * scale_attn + b_row[c]
                        };
                        attn_row[c] = s_val;
                        if s_val > max_s {
                            max_s = s_val;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for c in 0..num_nodes {
                        let ev = if pmask[c] { 0.0 } else { (attn_row[c] - max_s).exp() };
                        attn_row[c] = ev;
                        sum_exp += ev;
                    }
                    let inv_s = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    let out_r = &mut attn_out_seq[r * embed_dim + h * head_dim..r * embed_dim + (h + 1) * head_dim];
                    for c in 0..num_nodes {
                        let w_rc = attn_row[c] * inv_s;
                        if w_rc == 0.0 {
                            continue;
                        }
                        let vc = &v_buf[c * embed_dim + h * head_dim..c * embed_dim + (h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_r[d] += w_rc * vc[d];
                        }
                    }
                }
            }

            block_linear_batch(&attn_out_seq, num_nodes, ow_c, ob_c, ow_a, ob_a, &mut proj_out);
            let x_mut = &mut x[l * num_nodes * embed_dim..(l + 1) * num_nodes * embed_dim];
            for idx in 0..(num_nodes * embed_dim) {
                x_mut[idx] = x_mut[idx] + proj_out[idx] + alpha_skip * x0_l[idx];
            }
            for r in 0..num_nodes {
                layer_norm_vec(&mut x_mut[r * embed_dim..(r + 1) * embed_dim], norm_w, norm_b, embed_dim);
            }
        }
    }

    // 1. Site ACL summary [L, 768] from h_taxa = x[:, 1:, :]
    let mut mu_sigma_acl = vec![0.0f32; l_sites * 768];
    for l in 0..l_sites {
        let base_l = l * num_nodes * embed_dim;
        let acl_row = &acl_lxn[l * n_taxa..(l + 1) * n_taxa];
        let out_row = &mut mu_sigma_acl[l * 768..(l + 1) * 768];
        for t in 0..n_taxa {
            let wt = acl_row[t] as f32;
            if wt == 0.0 {
                continue;
            }
            let ht = &x[base_l + (t + 1) * embed_dim..base_l + (t + 2) * embed_dim];
            for d in 0..embed_dim {
                out_row[d] += wt * ht[d];
            }
        }
        for t in 0..n_taxa {
            let wt = acl_row[t] as f32;
            if wt == 0.0 {
                continue;
            }
            let ht = &x[base_l + (t + 1) * embed_dim..base_l + (t + 2) * embed_dim];
            for d in 0..embed_dim {
                let diff = ht[d] - out_row[d];
                out_row[embed_dim + d] += wt * diff * diff;
            }
        }
        for d in 0..embed_dim {
            out_row[embed_dim + d] = (out_row[embed_dim + d].max(0.0) + 1e-8).sqrt() - 1e-4;
        }
    }

    // 2. Tree-whitened aeon co-evolution Z-scores s_aeon_z [L, L] from h_aa = x[:, 1:, 192..]
    let s_aeon_z = if n_taxa >= 3 && l_sites >= 2 {
        let dim_aa = n_taxa * half_emb;
        let mut gram = vec![0.0f32; l_sites * half_emb * half_emb];
        let mut h_aa = vec![0.0f32; dim_aa];
        let mut hw = vec![0.0f32; dim_aa];
        for l in 0..l_sites {
            h_aa.fill(0.0);
            let mut mean = [0.0f32; 192];
            let mut v_cnt = 0.0f32;
            for t in 0..n_taxa {
                let valid = !pad_full[l * num_nodes + (t + 1)];
                if valid {
                    v_cnt += 1.0;
                    let src = &x[l * num_nodes * embed_dim + (t + 1) * embed_dim + half_emb
                        ..l * num_nodes * embed_dim + (t + 2) * embed_dim];
                    h_aa[t * half_emb..(t + 1) * half_emb].copy_from_slice(src);
                    for d in 0..half_emb {
                        mean[d] += src[d];
                    }
                }
            }
            let inv_v = 1.0 / v_cnt.max(1.0);
            for d in 0..half_emb {
                mean[d] *= inv_v;
            }
            for t in 0..n_taxa {
                if !pad_full[l * num_nodes + (t + 1)] {
                    for d in 0..half_emb {
                        h_aa[t * half_emb + d] -= mean[d];
                    }
                }
            }
            hw.fill(0.0);
            let mut nrm_sq = 0.0f32;
            for t in 0..n_taxa {
                for u in 0..n_taxa {
                    let wt = w_white_nxn[t * n_taxa + u];
                    if wt == 0.0 {
                        continue;
                    }
                    for d in 0..half_emb {
                        hw[t * half_emb + d] += wt * h_aa[u * half_emb + d];
                    }
                }
                for d in 0..half_emb {
                    let v = hw[t * half_emb + d];
                    nrm_sq += v * v;
                }
            }
            let inv_nrm = 1.0 / nrm_sq.sqrt().max(1e-6);
            for v in hw.iter_mut() {
                *v *= inv_nrm;
            }
            let gl = &mut gram[l * half_emb * half_emb..(l + 1) * half_emb * half_emb];
            for t in 0..n_taxa {
                let row = &hw[t * half_emb..(t + 1) * half_emb];
                for a in 0..half_emb {
                    let va = row[a];
                    for b in 0..half_emb {
                        gl[a * half_emb + b] += va * row[b];
                    }
                }
            }
        }
        let mut s_ae = vec![0.0f32; l_sites * l_sites];
        let g_sz = half_emb * half_emb;
        for i in 0..l_sites {
            let gi = &gram[i * g_sz..(i + 1) * g_sz];
            for j in (i + 1)..l_sites {
                let gj = &gram[j * g_sz..(j + 1) * g_sz];
                let mut dot = 0.0f32;
                let chunks = g_sz / 4;
                for c in 0..chunks {
                    let k = c * 4;
                    dot += gi[k] * gj[k] + gi[k + 1] * gj[k + 1] + gi[k + 2] * gj[k + 2] + gi[k + 3] * gj[k + 3];
                }
                let val = (dot.max(0.0) + 1e-12).sqrt();
                s_ae[i * l_sites + j] = val;
                s_ae[j * l_sites + i] = val;
            }
        }
        let apc = apc_correct(&s_ae, l_sites);
        zscore_long_range(&apc, l_sites)
    } else {
        vec![0.0f32; l_sites * l_sites]
    };

    Ok(AeonOutput {
        mu_sigma_acl,
        s_aeon_z,
    })
}

pub struct Rung3SiteOutput {
    pub site_feat: Vec<f32>,  // [L, 810]
    pub w_esm: Vec<f32>,      // [L, 20]
    pub h_esm: Vec<f32>,      // [L]
    pub w_site: Vec<f32>,     // [L, 20]
    pub alpha_site: Vec<f32>, // [L]
    pub omega_e: Vec<f32>,    // [L]
    pub beta_i: Vec<f32>,     // [L]
    pub eta_i: Vec<f32>,      // [L]
    pub dh: Vec<f32>,         // [L, 20]
}

pub fn run_site_head_v4(
    weights: &HgwModelWeights,
    mu_sigma_acl: &[f32],
    f_esm_bar: &[f32],
    sigma_esm: &[f32],
    log_pi_aa_g: &[f32],
    teff: &[f32],
    l_sites: usize,
) -> Result<Rung3SiteOutput, String> {
    let beta_0 = weights.calib.beta_0 as f32;
    let ln_w1 = &weights.get("r3.site_head.net.0.weight")?.data;
    let ln_b1 = &weights.get("r3.site_head.net.0.bias")?.data;
    let l1_w = &weights.get("r3.site_head.net.1.weight")?.data;
    let l1_b = &weights.get("r3.site_head.net.1.bias")?.data;
    let l2_w = &weights.get("r3.site_head.net.3.weight")?.data;
    let l2_b = &weights.get("r3.site_head.net.3.bias")?.data;

    let dh_w = &weights.get("r3.site_head.delta_h_out.weight")?.data;
    let dh_b = &weights.get("r3.site_head.delta_h_out.bias")?.data;
    let bt_w = &weights.get("r3.site_head.beta_out.weight")?.data;
    let bt_b = &weights.get("r3.site_head.beta_out.bias")?.data;
    let tu_w = &weights.get("r3.site_head.tau_out.weight")?.data;
    let tu_b = &weights.get("r3.site_head.tau_out.bias")?.data;
    let la_w = &weights.get("r3.site_head.log_alpha_out.weight")?.data;
    let la_b = &weights.get("r3.site_head.log_alpha_out.bias")?.data;
    let oo_w = &weights.get("r3.site_head.o_out.weight")?.data;
    let oo_b = &weights.get("r3.site_head.o_out.bias")?.data;
    let tau0 = softplus(weights.get("r3.site_head.raw_tau0")?.data[0]) + 0.05;

    let mut site_feat = vec![0.0f32; l_sites * 810];
    let mut w_esm = vec![0.0f32; l_sites * 20];
    let mut h_esm = vec![0.0f32; l_sites];
    let mut w_site = vec![0.0f32; l_sites * 20];
    let mut a_raw = vec![0.0f32; l_sites];
    let mut omega_e = vec![0.0f32; l_sites];
    let mut beta_i = vec![0.0f32; l_sites];
    let mut eta_i = vec![0.0f32; l_sites];
    let mut dh = vec![0.0f32; l_sites * 20];

    let mut sf_norm = vec![0.0f32; 810];
    let mut h1 = vec![0.0f32; 256];
    let mut h2 = vec![0.0f32; 192];
    let mut sc = [0.0f32; 1];

    for i in 0..l_sites {
        let fb = &f_esm_bar[i * 20..(i + 1) * 20];
        let se = &sigma_esm[i * 20..(i + 1) * 20];
        let mut raw_w = [0.0f32; 20];
        let mut m_w = 0.0f32;
        let mut max_f = f32::NEG_INFINITY;
        for a in 0..20 {
            let v = fb[a] - log_pi_aa_g[a];
            raw_w[a] = v;
            m_w += v;
            if fb[a] > max_f {
                max_f = fb[a];
            }
        }
        m_w /= 20.0;
        let mut sum_exp = 0.0f32;
        for a in 0..20 {
            w_esm[i * 20 + a] = raw_w[a] - m_w;
            sum_exp += (fb[a] - max_f).exp();
        }
        let log_z = max_f + sum_exp.ln();
        let mut ent = 0.0f32;
        for a in 0..20 {
            let lp = fb[a] - log_z;
            ent -= lp.exp() * lp;
        }
        h_esm[i] = ent;

        let sf = &mut site_feat[i * 810..(i + 1) * 810];
        sf[..768].copy_from_slice(&mu_sigma_acl[i * 768..(i + 1) * 768]);
        sf[768..788].copy_from_slice(&w_esm[i * 20..(i + 1) * 20]);
        sf[788..808].copy_from_slice(se);
        sf[808] = ent;
        sf[809] = teff[i].max(0.0).ln_1p();

        sf_norm.copy_from_slice(sf);
        layer_norm_vec(&mut sf_norm, ln_w1, ln_b1, 810);
        linear_vec(&sf_norm, l1_w, Some(l1_b), 810, 256, &mut h1);
        for v in &mut h1 {
            *v = gelu_exact(*v);
        }
        linear_vec(&h1, l2_w, Some(l2_b), 256, 192, &mut h2);
        for v in &mut h2 {
            *v = gelu_exact(*v);
        }

        let dh_row = &mut dh[i * 20..(i + 1) * 20];
        linear_vec(&h2, dh_w, Some(dh_b), 192, 20, dh_row);
        let dm = dh_row.iter().sum::<f32>() / 20.0;
        for v in dh_row.iter_mut() {
            *v -= dm;
        }

        linear_vec(&h2, bt_w, Some(bt_b), 192, 1, &mut sc);
        let bi = beta_0 * (1.5 * sc[0].tanh()).exp();
        beta_i[i] = bi;

        linear_vec(&h2, tu_w, Some(tu_b), 192, 1, &mut sc);
        let ti = tau0 * (1.5 * sc[0].tanh()).exp();
        let tpos = teff[i].max(0.0);
        let ei = tpos / (tpos + ti);
        eta_i[i] = ei;

        for a in 0..20 {
            w_site[i * 20 + a] = bi * w_esm[i * 20 + a] + ei * dh_row[a];
        }

        linear_vec(&h2, la_w, Some(la_b), 192, 1, &mut sc);
        a_raw[i] = (2.5 * sc[0].tanh()).exp();

        linear_vec(&h2, oo_w, Some(oo_b), 192, 1, &mut sc);
        let oi = 4.0 * (sc[0] / 4.0).tanh();
        omega_e[i] = 1.0 + oi.max(0.0);
    }

    let mean_a = (a_raw.iter().sum::<f32>() / (l_sites.max(1) as f32)).max(1e-12);
    for v in &mut a_raw {
        *v /= mean_a;
    }

    Ok(Rung3SiteOutput {
        site_feat,
        w_esm,
        h_esm,
        w_site,
        alpha_site: a_raw,
        omega_e,
        beta_i,
        eta_i,
        dh,
    })
}

#[derive(Clone, Debug)]
pub struct CandidateEdge {
    pub a: usize, // a < b
    pub b: usize,
    pub feat: [f32; 6],
}

pub fn build_tightened_candidate_graph(
    l_sites: usize,
    c_bar: &[f32],
    s_aeon_z: &[f32],
    s_phylo_z: &[f32],
    sigma_esm: &[f32],
    k_long_init: usize,
    k_coevo_init: usize,
    z_thresh_init: f32,
    k_esm_lr: usize,
    k_coevo_lr: usize,
    coevo_z_min: f32,
) -> (Vec<CandidateEdge>, usize) {
    if l_sites <= 1 {
        return (Vec::new(), 0);
    }
    let mut pairs: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();
    for i in 0..l_sites {
        let mut long_cands: Vec<(f32, usize)> = Vec::new();
        let mut ae_cands: Vec<(f32, usize)> = Vec::new();
        for j in 0..l_sites {
            if i == j {
                continue;
            }
            let sep = i.abs_diff(j);
            if sep <= 4 {
                pairs.insert(if i < j { (i, j) } else { (j, i) });
            } else {
                long_cands.push((c_bar[i * l_sites + j], j));
                let zv = s_aeon_z[i * l_sites + j];
                if zv >= z_thresh_init {
                    ae_cands.push((zv, j));
                }
            }
        }
        long_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
        for &(_, j) in long_cands.iter().take(k_long_init) {
            pairs.insert(if i < j { (i, j) } else { (j, i) });
        }
        ae_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
        for &(_, j) in ae_cands.iter().take(k_coevo_init) {
            pairs.insert(if i < j { (i, j) } else { (j, i) });
        }
    }

    let mut sig_mean = vec![0.0f32; l_sites];
    for i in 0..l_sites {
        sig_mean[i] = sigma_esm[i * 20..(i + 1) * 20].iter().sum::<f32>() / 20.0;
    }

    let orig_edges: Vec<CandidateEdge> = pairs
        .into_iter()
        .map(|(a, b)| {
            let sep = b - a;
            let feat = [
                c_bar[a * l_sites + b],
                if sep <= 4 { 1.0 } else { 0.0 },
                (sep as f32).ln_1p(),
                (s_aeon_z[a * l_sites + b].clamp(-5.0, 10.0)) / 5.0,
                (s_phylo_z[a * l_sites + b].clamp(-5.0, 10.0)) / 5.0,
                0.5 * (sig_mean[a] + sig_mean[b]),
            ];
            CandidateEdge { a, b, feat }
        })
        .collect();
    let n_orig = orig_edges.len();
    if n_orig == 0 {
        return (orig_edges, 0);
    }

    // Tighten candidate graph matching `tighten_candidate_graph`
    let mut keep_mask = vec![false; n_orig];
    let mut lr_by_site: Vec<Vec<usize>> = vec![Vec::new(); l_sites];
    for (idx, e) in orig_edges.iter().enumerate() {
        let sep = e.b - e.a;
        if sep <= 2 {
            keep_mask[idx] = true;
        } else if sep >= 5 {
            lr_by_site[e.a].push(idx);
            lr_by_site[e.b].push(idx);
        }
    }
    for i in 0..l_sites {
        let cands = &lr_by_site[i];
        if cands.is_empty() {
            continue;
        }
        let mut esm_c: Vec<usize> = cands.iter().copied().filter(|&idx| orig_edges[idx].feat[0] > 0.0).collect();
        esm_c.sort_by(|&x, &y| orig_edges[y].feat[0].total_cmp(&orig_edges[x].feat[0]));
        for &idx in esm_c.iter().take(k_esm_lr) {
            keep_mask[idx] = true;
        }
        let mut co_c: Vec<usize> = cands
            .iter()
            .copied()
            .filter(|&idx| orig_edges[idx].feat[3].max(orig_edges[idx].feat[4]) * 5.0 >= coevo_z_min)
            .collect();
        co_c.sort_by(|&x, &y| {
            let zy = orig_edges[y].feat[3].max(orig_edges[y].feat[4]);
            let zx = orig_edges[x].feat[3].max(orig_edges[x].feat[4]);
            zy.total_cmp(&zx)
        });
        for &idx in co_c.iter().take(k_coevo_lr) {
            keep_mask[idx] = true;
        }
    }

    let kept: Vec<CandidateEdge> = orig_edges
        .into_iter()
        .enumerate()
        .filter_map(|(i, e)| if keep_mask[i] { Some(e) } else { None })
        .collect();
    (kept, n_orig)
}

#[derive(Clone, Debug)]
pub struct Rung4Rank6Output {
    pub u_fac: Vec<f32>,         // [L, 6, 20]
    pub alpha_e: Vec<f32>,       // [E_undir, 6]
    pub gate_e: Vec<f32>,        // [E_undir]
    pub fro_e: Vec<f32>,         // [E_undir]
    pub fro_eq_e: Vec<f32>,      // [E_undir]
    pub rho: Vec<f32>,           // [L]
    pub w_r4_unary: Vec<f32>,    // [L, 20] = rho_i * w_site
    pub j_tables: Vec<[f32; 400]>, // [E_undir, 20, 20]
    pub pi_site: Vec<f32>,       // [L, 20] Rung 3 AA eq marginal
}

pub fn run_sparsej_rank6_head(
    weights: &HgwModelWeights,
    site_feat: &[f32],
    w_site: &[f32],
    pi_site: &[f32],
    edges: &[CandidateEdge],
    l_sites: usize,
) -> Result<Rung4Rank6Output, String> {
    let rank = weights.r4_cfg.rank;
    let node_dim = weights.r4_cfg.node_dim;
    let inv_sqrt2 = (1.0f64 / 2.0f64.sqrt()) as f32;

    let z_chg = zscore_20(&RAW_CHARGE_20);
    let z_hyd = zscore_20(&RAW_HYDRO_20);
    let z_aro = zscore_20(&RAW_AROM_20);
    let z_vol = zscore_20(&RAW_VOL_20);

    let nw_w = &weights.get("r4.epi_head.norm.weight")?.data;
    let nw_b = &weights.get("r4.epi_head.norm.bias")?.data;
    let zp_w = &weights.get("r4.epi_head.z_proj.0.weight")?.data;
    let zp_b = &weights.get("r4.epi_head.z_proj.0.bias")?.data;
    let up_w = &weights.get("r4.epi_head.u_proj.weight")?.data;
    let up_b = &weights.get("r4.epi_head.u_proj.bias")?.data;
    let pmix = &weights.get("r4.epi_head.phys_mix")?.data; // [rank, 6]

    let em1_w = &weights.get("r4.epi_head.edge_mlp.0.weight")?.data;
    let em1_b = &weights.get("r4.epi_head.edge_mlp.0.bias")?.data;
    let em2_w = &weights.get("r4.epi_head.edge_mlp.2.weight")?.data;
    let em2_b = &weights.get("r4.epi_head.edge_mlp.2.bias")?.data;
    let al_w = &weights.get("r4.epi_head.alpha_out.weight")?.data;
    let al_b = &weights.get("r4.epi_head.alpha_out.bias")?.data;
    let gt_w = &weights.get("r4.epi_head.gate_out.weight")?.data;
    let gt_b = &weights.get("r4.epi_head.gate_out.bias")?.data;

    let rho_w1 = &weights.get("r4.rho_head.mlp.0.weight")?.data;
    let rho_b1 = &weights.get("r4.rho_head.mlp.0.bias")?.data;
    let rho_w2 = &weights.get("r4.rho_head.rho_out.weight")?.data;
    let rho_b2 = &weights.get("r4.rho_head.rho_out.bias")?.data;

    let mut nf = vec![0.0f32; l_sites * 810];
    let mut z = vec![0.0f32; l_sites * node_dim];
    let mut u_fac = vec![0.0f32; l_sites * rank * 20];
    let mut q_bar = vec![0.0f32; l_sites];
    let mut h_bar = vec![0.0f32; l_sites];
    let mut r_bar = vec![0.0f32; l_sites];
    let mut v_bar = vec![0.0f32; l_sites];
    let mut purity = vec![0.0f32; l_sites];
    let mut pi_clean = vec![0.0f32; l_sites * 20];

    let mut node_x = vec![0.0f32; 852];
    let mut u_raw = vec![0.0f32; rank * 20];
    let ln20 = 20.0f32.ln();

    for i in 0..l_sites {
        let nf_i = &mut nf[i * 810..(i + 1) * 810];
        nf_i.copy_from_slice(&site_feat[i * 810..(i + 1) * 810]);
        layer_norm_vec(nf_i, nw_w, nw_b, 810);

        let pi_row = &pi_site[i * 20..(i + 1) * 20];
        let s_pi = pi_row.iter().sum::<f32>().max(1e-12);
        let pic = &mut pi_clean[i * 20..(i + 1) * 20];
        let mut pur = 0.0f32;
        let mut ent = 0.0f32;
        let mut qb = 0.0f32;
        let mut hb = 0.0f32;
        let mut rb = 0.0f32;
        let mut vb = 0.0f32;
        for a in 0..20 {
            let p = pi_row[a] / s_pi;
            pic[a] = p;
            pur += p * p;
            ent -= p * p.max(1e-12).ln() / ln20;
            qb += p * z_chg[a];
            hb += p * z_hyd[a];
            rb += p * z_aro[a];
            vb += p * z_vol[a];
        }
        purity[i] = pur;
        q_bar[i] = qb;
        h_bar[i] = hb;
        r_bar[i] = rb;
        v_bar[i] = vb;

        let wi = &w_site[i * 20..(i + 1) * 20];
        let wm = wi.iter().sum::<f32>() / 20.0;
        node_x[..810].copy_from_slice(nf_i);
        node_x[810..830].copy_from_slice(pic);
        for a in 0..20 {
            node_x[830 + a] = (0.25 * (wi[a] - wm)).tanh();
        }
        node_x[850] = pur;
        node_x[851] = ent;

        let zi = &mut z[i * node_dim..(i + 1) * node_dim];
        linear_vec(&node_x, zp_w, Some(zp_b), 852, node_dim, zi);
        for v in zi.iter_mut() {
            *v = gelu_exact(*v);
        }

        linear_vec(&node_x, up_w, Some(up_b), 852, rank * 20, &mut u_raw);
        let mut phi6 = [[0.0f32; 20]; 6];
        for a in 0..20 {
            let dv = z_vol[a] - vb;
            let vp = dv.max(0.0);
            let vn = (-dv).max(0.0);
            phi6[0][a] = z_chg[a];
            phi6[1][a] = z_hyd[a];
            phi6[2][a] = z_aro[a];
            phi6[3][a] = vp;
            phi6[4][a] = inv_sqrt2 * (vp + vn);
            phi6[5][a] = inv_sqrt2 * (vp - vn);
        }

        let ui = &mut u_fac[i * rank * 20..(i + 1) * rank * 20];
        for r in 0..rank {
            let mut mean_pi = 0.0f32;
            for a in 0..20 {
                let mut uph = 0.0f32;
                for c in 0..6 {
                    uph += pmix[r * 6 + c] * phi6[c][a];
                }
                let val = u_raw[r * 20 + a] + uph;
                ui[r * 20 + a] = val;
                mean_pi += val * pic[a];
            }
            for a in 0..20 {
                ui[r * 20 + a] -= mean_pi;
            }
        }
    }

    // Precompute G_full [L, rank, rank] and G_eq [L, rank, rank]
    let mut g_full = vec![0.0f32; l_sites * rank * rank];
    let mut g_eq = vec![0.0f32; l_sites * rank * rank];
    for i in 0..l_sites {
        let ui = &u_fac[i * rank * 20..(i + 1) * rank * 20];
        let pic = &pi_clean[i * 20..(i + 1) * 20];
        let gf = &mut g_full[i * rank * rank..(i + 1) * rank * rank];
        let ge = &mut g_eq[i * rank * rank..(i + 1) * rank * rank];
        for r in 0..rank {
            for q in 0..=r {
                let mut sf = 0.0f32;
                let mut se = 0.0f32;
                for a in 0..20 {
                    let ur = ui[r * 20 + a];
                    let uq = ui[q * 20 + a];
                    sf += ur * uq;
                    se += ur * uq * pic[a];
                }
                gf[r * rank + q] = sf;
                gf[q * rank + r] = sf;
                ge[r * rank + q] = se;
                ge[q * rank + r] = se;
            }
        }
    }

    let n_edges = edges.len();
    let mut alpha_e = vec![0.0f32; n_edges * rank];
    let mut gate_e = vec![0.0f32; n_edges];
    let mut fro_e = vec![0.0f32; n_edges];
    let mut fro_eq_e = vec![0.0f32; n_edges];
    let mut j_tables = vec![[0.0f32; 400]; n_edges];

    let mut sum_fro = vec![0.0f32; l_sites];
    let mut sum_fro_eq = vec![0.0f32; l_sites];
    let mut deg_soft_eq = vec![0.0f32; l_sites];

    let mut ef = vec![0.0f32; 160];
    let mut eh1 = vec![0.0f32; 96];
    let mut eh2 = vec![0.0f32; 64];
    let mut g1 = [0.0f32; 1];
    let mut al_raw = vec![0.0f32; rank];

    for (e_idx, edge) in edges.iter().enumerate() {
        let a = edge.a;
        let b = edge.b;
        let za = &z[a * node_dim..(a + 1) * node_dim];
        let zb = &z[b * node_dim..(b + 1) * node_dim];
        for d in 0..node_dim {
            ef[d] = 0.5 * (za[d] + zb[d]);
            ef[node_dim + d] = (za[d] - zb[d]).abs();
        }
        let pa = &pi_clean[a * 20..(a + 1) * 20];
        let pb = &pi_clean[b * 20..(b + 1) * 20];
        for c in 0..20 {
            ef[128 + c] = pa[c] * pb[c];
        }
        ef[148] = q_bar[a] * q_bar[b];
        ef[149] = h_bar[a] * h_bar[b];
        ef[150] = r_bar[a] * r_bar[b];
        ef[151] = 0.5 * (v_bar[a] + v_bar[b]);
        ef[152] = (v_bar[a] - v_bar[b]).abs();
        ef[153] = purity[a] * purity[b];
        ef[154..160].copy_from_slice(&edge.feat);

        linear_vec(&ef, em1_w, Some(em1_b), 160, 96, &mut eh1);
        for v in &mut eh1 {
            *v = gelu_exact(*v);
        }
        linear_vec(&eh1, em2_w, Some(em2_b), 96, 64, &mut eh2);
        for v in &mut eh2 {
            *v = gelu_exact(*v);
        }
        linear_vec(&eh2, gt_w, Some(gt_b), 64, 1, &mut g1);
        let ge = g1[0].max(0.0);
        gate_e[e_idx] = ge;

        linear_vec(&eh2, al_w, Some(al_b), 64, rank, &mut al_raw);
        for r in 0..rank {
            alpha_e[e_idx * rank + r] = al_raw[r] * ge;
        }

        let gfa = &g_full[a * rank * rank..(a + 1) * rank * rank];
        let gfb = &g_full[b * rank * rank..(b + 1) * rank * rank];
        let gea = &g_eq[a * rank * rank..(a + 1) * rank * rank];
        let geb = &g_eq[b * rank * rank..(b + 1) * rank * rank];
        let mut r_fsq = 0.0f32;
        let mut r_esq = 0.0f32;
        for r in 0..rank {
            for q in 0..rank {
                let aa = al_raw[r] * al_raw[q];
                r_fsq += aa * gfa[r * rank + q] * gfb[r * rank + q];
                r_esq += aa * gea[r * rank + q] * geb[r * rank + q];
            }
        }
        let fe = ge * ((r_fsq.max(0.0) + 1e-12).sqrt() - 1e-6).max(0.0);
        let fee = ge * ((r_esq.max(0.0) + 1e-12).sqrt() - 1e-6).max(0.0);
        fro_e[e_idx] = fe;
        fro_eq_e[e_idx] = fee;

        // Add edge contributions to both endpoints a and b (symmetric graph)
        let soft = fee / (fee + 0.05);
        sum_fro[a] += fe;
        sum_fro[b] += fe;
        sum_fro_eq[a] += fee;
        sum_fro_eq[b] += fee;
        deg_soft_eq[a] += soft;
        deg_soft_eq[b] += soft;

        if ge > 0.0 {
            let ua = &u_fac[a * rank * 20..(a + 1) * rank * 20];
            let ub = &u_fac[b * rank * 20..(b + 1) * rank * 20];
            let jt = &mut j_tables[e_idx];
            for r in 0..rank {
                let wr = alpha_e[e_idx * rank + r];
                if wr == 0.0 {
                    continue;
                }
                for aa in 0..20 {
                    let uaa = wr * ua[r * 20 + aa];
                    for bb in 0..20 {
                        jt[aa * 20 + bb] += uaa * ub[r * 20 + bb];
                    }
                }
            }
        }
    }

    // Site field attenuation head rho_i in [rho_min, rho_max]
    let span = weights.r4_cfg.rho_max - weights.r4_cfg.rho_min;
    let low_delta = weights.r4_cfg.rho_min - 1.0;
    let target_sig = ((-0.10 - low_delta) / span).clamp(0.02, 0.98);
    let logit_offset = (target_sig / (1.0 - target_sig)).ln();
    let rho_hidden = weights.r4_cfg.rho_hidden;

    let mut rho = vec![1.0f32; l_sites];
    let mut w_r4_unary = vec![0.0f32; l_sites * 20];
    let mut rx = vec![0.0f32; 813];
    let mut rh = vec![0.0f32; rho_hidden];
    let mut ro = [0.0f32; 1];

    for i in 0..l_sites {
        rx[..810].copy_from_slice(&nf[i * 810..(i + 1) * 810]);
        rx[810] = deg_soft_eq[i] / 8.0;
        rx[811] = sum_fro_eq[i] / 2.0;
        rx[812] = sum_fro[i] / 4.0;
        linear_vec(&rx, rho_w1, Some(rho_b1), 813, rho_hidden, &mut rh);
        for v in &mut rh {
            *v = gelu_exact(*v);
        }
        linear_vec(&rh, rho_w2, Some(rho_b2), rho_hidden, 1, &mut ro);
        let delta_rho = low_delta + span * sigmoid(ro[0] + logit_offset);
        let couple_gate = (1.5 * sum_fro_eq[i]).tanh();
        let ri = 1.0 + couple_gate * delta_rho;
        rho[i] = ri;
        for a in 0..20 {
            w_r4_unary[i * 20 + a] = ri * w_site[i * 20 + a];
        }
    }

    Ok(Rung4Rank6Output {
        u_fac,
        alpha_e,
        gate_e,
        fro_e,
        fro_eq_e,
        rho,
        w_r4_unary,
        j_tables,
        pi_site: pi_clean,
    })
}
