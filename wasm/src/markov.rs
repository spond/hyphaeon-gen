use crate::hgw::BlindEbConfig;
use crate::linalg::{compute_site_acl_tree_weights, eigh_sym_f64, LevelTree};
use crate::neural::CandidateEdge;
use std::collections::HashMap;

pub const AA_ORDER: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

pub const SENSE_CODONS: [&str; 61] = [
    "TTT", "TTC", "TTA", "TTG", "TCT", "TCC", "TCA", "TCG", "TAT", "TAC", "TGT", "TGC", "TGG",
    "CTT", "CTC", "CTA", "CTG", "CCT", "CCC", "CCA", "CCG", "CAT", "CAC", "CAA", "CAG",
    "CGT", "CGC", "CGA", "CGG",
    "ATT", "ATC", "ATA", "ATG", "ACT", "ACC", "ACA", "ACG", "AAT", "AAC", "AAA", "AAG",
    "AGT", "AGC", "AGA", "AGG",
    "GTT", "GTC", "GTA", "GTG", "GCT", "GCC", "GCA", "GCG", "GAT", "GAC", "GAA", "GAG",
    "GGT", "GGC", "GGA", "GGG",
];

// Index into AA_ORDER ("ACDEFGHIKLMNPQRSTVWY") for each of the 61 SENSE_CODONS
pub const CODON_TO_AA: [usize; 61] = [
    4, 4, 9, 9, 15, 15, 15, 15, 19, 19, 1, 1, 18,
    9, 9, 9, 9, 12, 12, 12, 12, 6, 6, 13, 13,
    14, 14, 14, 14,
    7, 7, 7, 10, 16, 16, 16, 16, 11, 11, 8, 8,
    15, 15, 14, 14,
    17, 17, 17, 17, 0, 0, 0, 0, 2, 2, 3, 3,
    5, 5, 5, 5,
];

pub const STOP_CODONS: [&str; 3] = ["TAA", "TAG", "TGA"];

#[inline]
pub fn codon_idx_from_bytes(b: &[u8; 3]) -> Option<usize> {
    let s = std::str::from_utf8(b).ok()?;
    SENSE_CODONS.iter().position(|&x| x == s)
}

#[inline]
pub fn is_stop_bytes(b: &[u8; 3]) -> bool {
    let s = std::str::from_utf8(b).ok();
    s.map_or(false, |x| STOP_CODONS.contains(&x))
}

#[inline]
fn nuc_idx(b: u8) -> usize {
    match b {
        b'T' | b'U' => 0,
        b'C' => 1,
        b'A' => 2,
        b'G' => 3,
        _ => 0,
    }
}

#[inline]
pub fn codon_nuc(c: usize, pos: usize) -> usize {
    nuc_idx(SENSE_CODONS[c].as_bytes()[pos])
}

#[inline]
fn is_transition(n1: usize, n2: usize) -> bool {
    (n1 == 0 && n2 == 1) || (n1 == 1 && n2 == 0) || (n1 == 2 && n2 == 3) || (n1 == 3 && n2 == 2)
}

#[inline]
pub fn aa_char(a: usize) -> char {
    if a < 20 {
        AA_ORDER[a] as char
    } else {
        '-'
    }
}

#[inline]
pub fn aa_idx_from_char(ch: char) -> Option<usize> {
    let u = ch.to_ascii_uppercase() as u8;
    AA_ORDER.iter().position(|&x| x == u)
}

pub fn parse_codon_fasta(text: &str) -> Result<(Vec<String>, Vec<String>), String> {
    let mut names = Vec::new();
    let mut seqs = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq = String::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('>') {
            if let Some(nm) = cur_name.take() {
                names.push(nm);
                seqs.push(std::mem::take(&mut cur_seq));
            }
            let head = rest.split_whitespace().next().unwrap_or("").trim();
            if head.is_empty() {
                return Err("Empty FASTA header encountered.".to_string());
            }
            cur_name = Some(head.to_string());
        } else {
            if cur_name.is_none() {
                return Err("Unexpected sequence content before first '>' header.".to_string());
            }
            for ch in line.chars() {
                if !ch.is_whitespace() {
                    let up = ch.to_ascii_uppercase();
                    cur_seq.push(if up == 'U' { 'T' } else { up });
                }
            }
        }
    }
    if let Some(nm) = cur_name {
        names.push(nm);
        seqs.push(cur_seq);
    }
    if names.len() < 4 {
        return Err(format!("Expected at least 4 coding sequences, found {}.", names.len()));
    }
    let mut seen = std::collections::HashSet::new();
    for nm in &names {
        if !seen.insert(nm.clone()) {
            return Err(format!("Duplicate sequence header '{nm}' in FASTA."));
        }
    }
    Ok((names, seqs))
}

pub fn is_aligned_codon_fasta(seqs: &[String]) -> bool {
    if seqs.is_empty() {
        return false;
    }
    let len0 = seqs[0].len();
    len0 > 0 && (len0 % 3 == 0) && seqs.iter().all(|s| s.len() == len0)
}

pub struct EncodedMsa {
    pub taxa: Vec<String>,
    pub enc_codons_lxn: Vec<i64>, // [L, N]
    pub enc_aas_lxn: Vec<i64>,    // [L, N]
    pub l_sites: usize,
    pub n_taxa: usize,
    pub orig_pos_1based: Vec<usize>,
    pub stripped_terminal_stop: bool,
    pub internal_stops: usize,
    pub ambig_masked: usize,
    pub gap_triplets: usize,
}

pub fn encode_aligned_codons(taxa: &[String], seqs: &[String]) -> Result<EncodedMsa, String> {
    if taxa.len() != seqs.len() || taxa.len() < 4 {
        return Err("Expected matching taxa and sequences (N >= 4).".to_string());
    }
    let nt_len = seqs[0].len();
    if nt_len == 0 || nt_len % 3 != 0 || seqs.iter().any(|s| s.len() != nt_len) {
        return Err("Sequences must have equal non-zero multiple-of-3 nucleotide length.".to_string());
    }
    let n_raw = nt_len / 3;
    let n_taxa = taxa.len();
    let mut raw_cod = vec![64i64; n_raw * n_taxa];
    let mut raw_aa = vec![20i64; n_raw * n_taxa];
    let mut stops = vec![0usize; n_raw];
    let mut gaps = vec![0usize; n_raw];
    let mut ambigs = vec![0usize; n_raw];

    for (ti, s) in seqs.iter().enumerate() {
        let bytes = s.as_bytes();
        for c in 0..n_raw {
            let tri: [u8; 3] = [bytes[3 * c], bytes[3 * c + 1], bytes[3 * c + 2]];
            if let Some(ci) = codon_idx_from_bytes(&tri) {
                raw_cod[c * n_taxa + ti] = ci as i64;
                raw_aa[c * n_taxa + ti] = CODON_TO_AA[ci] as i64;
            } else if is_stop_bytes(&tri) {
                stops[c] += 1;
            } else if &tri == b"---" {
                gaps[c] += 1;
            } else {
                ambigs[c] += 1;
            }
        }
    }

    let mut keep = vec![true; n_raw];
    let mut stripped_terminal_stop = false;
    if n_raw > 1 && stops[n_raw - 1] > 0 {
        let any_sense_last = (0..n_taxa).any(|t| raw_cod[(n_raw - 1) * n_taxa + t] < 61);
        if !any_sense_last {
            keep[n_raw - 1] = false;
            stripped_terminal_stop = true;
        }
    }
    for c in 0..n_raw {
        if keep[c] {
            let has_sense = (0..n_taxa).any(|t| raw_cod[c * n_taxa + t] < 61);
            if !has_sense {
                keep[c] = false;
            }
        }
    }

    let mut orig_pos_1based = Vec::new();
    let mut enc_codons_lxn = Vec::new();
    let mut enc_aas_lxn = Vec::new();
    let mut internal_stops = 0usize;
    let mut ambig_masked = 0usize;
    let mut gap_triplets = 0usize;
    for c in 0..n_raw {
        if !keep[c] {
            continue;
        }
        orig_pos_1based.push(c + 1);
        internal_stops += stops[c];
        ambig_masked += ambigs[c];
        gap_triplets += gaps[c];
        for t in 0..n_taxa {
            enc_codons_lxn.push(raw_cod[c * n_taxa + t]);
            enc_aas_lxn.push(raw_aa[c * n_taxa + t]);
        }
    }
    let l_sites = orig_pos_1based.len();
    if l_sites == 0 {
        return Err("Alignment has 0 retained sense-codon columns.".to_string());
    }
    Ok(EncodedMsa {
        taxa: taxa.to_vec(),
        enc_codons_lxn,
        enc_aas_lxn,
        l_sites,
        n_taxa,
        orig_pos_1based,
        stripped_terminal_stop,
        internal_stops,
        ambig_masked,
        gap_triplets,
    })
}

/// Pairwise nucleotide p-distance scaled gently like JC69 for robust fallback NJ distances,
/// or parse exact patristic distance matrix from Newick string.
pub fn pairwise_nt_dist_mat(enc_codons_lxn: &[i64], l_sites: usize, n_taxa: usize) -> Vec<f64> {
    let mut dist = vec![0.0f64; n_taxa * n_taxa];
    for a in 0..n_taxa {
        for b in (a + 1)..n_taxa {
            let mut n_cmp = 0usize;
            let mut n_diff = 0usize;
            for i in 0..l_sites {
                let ca = enc_codons_lxn[i * n_taxa + a];
                let cb = enc_codons_lxn[i * n_taxa + b];
                if ca >= 0 && ca < 61 && cb >= 0 && cb < 61 {
                    n_cmp += 3;
                    let cua = ca as usize;
                    let cub = cb as usize;
                    if cua != cub {
                        for k in 0..3 {
                            if codon_nuc(cua, k) != codon_nuc(cub, k) {
                                n_diff += 1;
                            }
                        }
                    }
                }
            }
            let p = if n_cmp > 0 { (n_diff as f64 / n_cmp as f64).min(0.74) } else { 0.30 };
            let d = (-0.75 * (1.0 - (4.0 / 3.0) * p).max(1e-4).ln()).max(1e-4);
            dist[a * n_taxa + b] = d;
            dist[b * n_taxa + a] = d;
        }
    }
    dist
}

#[derive(Clone, Debug)]
struct NwkNode {
    name: String,
    blen: f64,
    children: Vec<usize>,
}

/// Parse Newick string into `(patristic_dist_mat_nxn, LevelTree_if_binary_matching_all_taxa)`.
pub fn parse_newick_dist_and_tree(newick: &str, taxa: &[String]) -> Result<Vec<f64>, String> {
    let s = newick.trim().trim_end_matches(';').trim();
    if s.is_empty() {
        return Err("Empty Newick string.".to_string());
    }
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut nodes: Vec<NwkNode> = Vec::new();

    fn skip_ws(b: &[u8], p: &mut usize) {
        while *p < b.len() && b[*p].is_ascii_whitespace() {
            *p += 1;
        }
    }
    fn parse_label(b: &[u8], p: &mut usize) -> String {
        skip_ws(b, p);
        let start = *p;
        if *p < b.len() && (b[*p] == b'\'' || b[*p] == b'"') {
            let q = b[*p];
            *p += 1;
            let st = *p;
            while *p < b.len() && b[*p] != q {
                *p += 1;
            }
            let res = String::from_utf8_lossy(&b[st..*p]).to_string();
            if *p < b.len() {
                *p += 1;
            }
            return res;
        }
        while *p < b.len() && !matches!(b[*p], b'(' | b')' | b',' | b':' | b';') {
            *p += 1;
        }
        String::from_utf8_lossy(&b[start..*p]).trim().to_string()
    }
    fn parse_subtree(b: &[u8], p: &mut usize, nodes: &mut Vec<NwkNode>) -> Result<usize, String> {
        skip_ws(b, p);
        let mut children = Vec::new();
        if *p < b.len() && b[*p] == b'(' {
            *p += 1;
            loop {
                let ch = parse_subtree(b, p, nodes)?;
                children.push(ch);
                skip_ws(b, p);
                if *p < b.len() && b[*p] == b',' {
                    *p += 1;
                    continue;
                }
                if *p < b.len() && b[*p] == b')' {
                    *p += 1;
                    break;
                }
                return Err("Malformed Newick: expected ',' or ')'".to_string());
            }
        }
        let name = parse_label(b, p);
        skip_ws(b, p);
        let mut blen = 0.0f64;
        if *p < b.len() && b[*p] == b':' {
            *p += 1;
            let bl_str = parse_label(b, p);
            blen = bl_str.parse::<f64>().unwrap_or(0.0).max(0.0);
        }
        let id = nodes.len();
        nodes.push(NwkNode { name, blen, children });
        Ok(id)
    }

    let root = parse_subtree(bytes, &mut pos, &mut nodes)?;
    let n_taxa = taxa.len();
    let taxon_map: HashMap<&str, usize> = taxa.iter().enumerate().map(|(i, t)| (t.as_str(), i)).collect();
    let mut leaf_node_of = vec![None; n_taxa];
    for (nid, nd) in nodes.iter().enumerate() {
        if nd.children.is_empty() && !nd.name.is_empty() {
            if let Some(&ti) = taxon_map.get(nd.name.as_str()) {
                leaf_node_of[ti] = Some(nid);
            }
        }
    }
    if leaf_node_of.iter().any(|x| x.is_none()) {
        let missing: Vec<&str> = taxa
            .iter()
            .enumerate()
            .filter_map(|(i, t)| if leaf_node_of[i].is_none() { Some(t.as_str()) } else { None })
            .collect();
        return Err(format!("Newick tree missing taxon names: {}", missing.join(", ")));
    }

    // Build undirected adjacency and run BFS from each mapped leaf to fill exact patristic distances
    let n_tot = nodes.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_tot];
    for (nid, nd) in nodes.iter().enumerate() {
        if nid == root {
            continue;
        }
        let _ = nd.blen;
    }
    for (pid, nd) in nodes.iter().enumerate() {
        for &ch in &nd.children {
            let bl = nodes[ch].blen.max(0.0);
            adj[pid].push((ch, bl));
            adj[ch].push((pid, bl));
        }
    }

    let mut dist_mat = vec![0.0f64; n_taxa * n_taxa];
    let mut d_buf = vec![0.0f64; n_tot];
    let mut vis = vec![false; n_tot];
    let mut q = Vec::with_capacity(n_tot);
    for a in 0..n_taxa {
        let start = leaf_node_of[a].unwrap();
        vis.fill(false);
        d_buf.fill(0.0);
        q.clear();
        vis[start] = true;
        q.push(start);
        let mut head = 0usize;
        while head < q.len() {
            let u = q[head];
            head += 1;
            for &(v, bl) in &adj[u] {
                if !vis[v] {
                    vis[v] = true;
                    d_buf[v] = d_buf[u] + bl;
                    q.push(v);
                }
            }
        }
        for b in (a + 1)..n_taxa {
            let val = d_buf[leaf_node_of[b].unwrap()];
            dist_mat[a * n_taxa + b] = val;
            dist_mat[b * n_taxa + a] = val;
        }
    }
    Ok(dist_mat)
}

pub fn compute_empirical_cf3x4(enc_codons_lxn: &[i64]) -> ([f64; 12], [f64; 61], [f64; 20]) {
    let mut pi_pos = [0.001f64; 12];
    for &c in enc_codons_lxn {
        if c >= 0 && c < 61 {
            let cu = c as usize;
            for pos in 0..3 {
                pi_pos[pos * 4 + codon_nuc(cu, pos)] += 1.0;
            }
        }
    }
    for pos in 0..3 {
        let s: f64 = (0..4).map(|n| pi_pos[pos * 4 + n]).sum();
        for n in 0..4 {
            pi_pos[pos * 4 + n] /= s;
        }
    }
    let mut pi_cf = [0.0f64; 61];
    let mut sum_cf = 0.0f64;
    for c in 0..61 {
        let p = pi_pos[codon_nuc(c, 0)] * pi_pos[4 + codon_nuc(c, 1)] * pi_pos[8 + codon_nuc(c, 2)];
        pi_cf[c] = p;
        sum_cf += p;
    }
    let mut pi_aa = [0.0f64; 20];
    for c in 0..61 {
        pi_cf[c] /= sum_cf;
        pi_aa[CODON_TO_AA[c]] += pi_cf[c];
    }
    let sum_aa: f64 = pi_aa.iter().sum();
    for a in 0..20 {
        pi_aa[a] /= sum_aa;
    }
    (pi_pos, pi_cf, pi_aa)
}

pub fn build_multihit_qmut(
    pi_pos: &[f64; 12],
    pi_cf: &[f64; 61],
    kappa: f64,
    delta_2h: f64,
    delta_3h: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut q_mut = vec![0.0f64; 61 * 61];
    let hw = [0.0, 1.0, delta_2h.max(0.0), delta_3h.max(0.0)];
    let kp = [1.0, kappa, kappa * kappa, kappa * kappa * kappa];
    let mut mean_rate = 0.0f64;

    for i in 0..61 {
        let mut row_s = 0.0f64;
        for j in 0..61 {
            if i == j {
                continue;
            }
            let mut h_nt = 0usize;
            let mut ti_c = 0usize;
            let mut tgt = 1.0f64;
            for pos in 0..3 {
                let n1 = codon_nuc(i, pos);
                let n2 = codon_nuc(j, pos);
                if n1 != n2 {
                    h_nt += 1;
                    if is_transition(n1, n2) {
                        ti_c += 1;
                    }
                    tgt *= pi_pos[pos * 4 + n2];
                }
            }
            let val = hw[h_nt] * kp[ti_c] * tgt;
            q_mut[i * 61 + j] = val;
            row_s += val;
        }
        mean_rate += pi_cf[i] * row_s;
    }
    let scale = 3.0 / mean_rate.max(1e-15);
    let mut q_syn = vec![0.0f64; 61 * 61];
    let mut q_nsyn = vec![0.0f64; 61 * 61];
    for i in 0..61 {
        for j in 0..61 {
            if i == j {
                continue;
            }
            let v = q_mut[i * 61 + j] * scale;
            q_mut[i * 61 + j] = v;
            if CODON_TO_AA[i] == CODON_TO_AA[j] {
                q_syn[i * 61 + j] = v;
            } else {
                q_nsyn[i * 61 + j] = v;
            }
        }
    }
    (q_mut, q_syn, q_nsyn)
}

#[inline]
pub fn phi_cap(d: f64, m_max: f64) -> f64 {
    let u = 0.5 * d.abs();
    let a = if u < 1e-4 {
        (-u).exp() * (1.0 + (u * u) / 6.0 + u.powi(4) / 120.0)
    } else {
        -((-2.0 * u).exp_m1()) / (2.0 * u)
    };
    let b = ((-u).exp_m1()).powi(2) / m_max;
    let denom = (a * a + b * b).sqrt();
    let numer = if d >= 0.0 { 1.0 } else { d.exp() };
    numer / denom
}

#[inline]
pub fn log_phi_cap(d: f64, m_max: f64) -> f64 {
    let u = 0.5 * d.abs();
    let a = if u < 1e-4 {
        (-u).exp() * (1.0 + (u * u) / 6.0 + u.powi(4) / 120.0)
    } else {
        -((-2.0 * u).exp_m1()) / (2.0 * u)
    };
    let b = ((-u).exp_m1()).powi(2) / m_max;
    d.min(0.0) - 0.5 * (a * a + b * b).ln()
}

#[derive(Clone, Debug)]
pub struct SiteEigenSystem {
    pub pi_b: [f64; 61],
    pub sqrt_pi: [f64; 61],
    pub inv_sqrt_pi: [f64; 61],
    pub evals: [f64; 61],       // <= 0
    pub evecs: Vec<f64>,       // [61 * 61], row * 61 + col
    pub exit_rate: [f64; 61],
}

pub fn build_site_eigen_system(
    q_syn: &[f64],
    q_nsyn: &[f64],
    pi_cf: &[f64; 61],
    w_site20: &[f64; 20],
    alpha_i: f64,
    omega_i: f64,
    m_max: f64,
) -> SiteEigenSystem {
    let mut w_c = [0.0f64; 61];
    let mut max_w = f64::NEG_INFINITY;
    for c in 0..61 {
        let v = w_site20[CODON_TO_AA[c]];
        w_c[c] = v;
        if v > max_w {
            max_w = v;
        }
    }
    let mut w_shift = [0.0f64; 61];
    let mut pi_b = [0.0f64; 61];
    let mut sum_pi = 0.0f64;
    for c in 0..61 {
        let ws = (w_c[c] - max_w).clamp(-70.0, 0.0);
        w_shift[c] = ws;
        let p = pi_cf[c] * ws.exp();
        pi_b[c] = p;
        sum_pi += p;
    }
    let mut sqrt_pi = [0.0f64; 61];
    let mut inv_sqrt_pi = [0.0f64; 61];
    for c in 0..61 {
        pi_b[c] /= sum_pi;
        let sq = pi_b[c].max(1e-300).sqrt();
        sqrt_pi[c] = sq;
        inv_sqrt_pi[c] = 1.0 / sq;
    }

    let mut q_b = vec![0.0f64; 61 * 61];
    let mut exit_rate = [0.0f64; 61];
    for i in 0..61 {
        let mut row_s = 0.0f64;
        for j in 0..61 {
            if i == j {
                continue;
            }
            let syn = q_syn[i * 61 + j];
            let nsyn = q_nsyn[i * 61 + j];
            let rate = if nsyn > 0.0 {
                let d = w_shift[j] - w_shift[i];
                alpha_i * (syn + omega_i * nsyn * phi_cap(d, m_max))
            } else {
                alpha_i * syn
            };
            q_b[i * 61 + j] = rate;
            row_s += rate;
        }
        q_b[i * 61 + i] = -row_s;
        exit_rate[i] = row_s;
    }

    let mut s_mat = vec![0.0f64; 61 * 61];
    for i in 0..61 {
        for j in 0..=i {
            let v1 = sqrt_pi[i] * q_b[i * 61 + j] * inv_sqrt_pi[j];
            let v2 = sqrt_pi[j] * q_b[j * 61 + i] * inv_sqrt_pi[i];
            let sym = 0.5 * (v1 + v2);
            s_mat[i * 61 + j] = sym;
            s_mat[j * 61 + i] = sym;
        }
    }

    let (ev_vec, evecs) = eigh_sym_f64(&s_mat, 61);
    let mut evals = [0.0f64; 61];
    for k in 0..61 {
        evals[k] = ev_vec[k].min(0.0);
    }

    SiteEigenSystem {
        pi_b,
        sqrt_pi,
        inv_sqrt_pi,
        evals,
        evecs,
        exit_rate,
    }
}

/// Evaluate exact transition probability matrix P(t) = exp(t * Q) for one SiteEigenSystem [61, 61].
pub fn site_transition_probs(sys: &SiteEigenSystem, t: f64) -> Vec<f64> {
    if t <= 0.0 {
        let mut eye = vec![0.0f64; 61 * 61];
        for i in 0..61 {
            eye[i * 61 + i] = 1.0;
        }
        return eye;
    }
    let mut exp_lam = [0.0f64; 61];
    for k in 0..61 {
        exp_lam[k] = (sys.evals[k] * t).exp();
    }
    let mut p = vec![0.0f64; 61 * 61];
    for i in 0..61 {
        for j in 0..61 {
            let mut sum = 0.0f64;
            for k in 0..61 {
                sum += sys.evecs[i * 61 + k] * exp_lam[k] * sys.evecs[j * 61 + k];
            }
            p[i * 61 + j] = (sys.inv_sqrt_pi[i] * sum * sys.sqrt_pi[j]).max(0.0);
        }
    }
    p
}

/// Exact Felsenstein pruning log-likelihood for ONE site `i` across `tree`.
pub fn felsenstein_site_ll(
    sys: &SiteEigenSystem,
    tree: &LevelTree,
    leaf_codons: &[i64],
    c_scale: f64,
) -> f64 {
    let n_nodes = tree.n_nodes;
    let n_leaves = tree.n_leaves;
    let mut liks = vec![[0.0f64; 61]; n_nodes];
    let mut lscs = vec![0.0f64; n_nodes];

    for u in 0..n_leaves {
        let c = leaf_codons[u];
        if c >= 0 && c < 61 {
            liks[u][c as usize] = 1.0;
        } else {
            liks[u].fill(1.0);
        }
    }

    let mut vt = [0.0f64; 61];
    let mut msg_l = [0.0f64; 61];
    let mut msg_r = [0.0f64; 61];

    let apply_branch = |sys: &SiteEigenSystem, child_lik: &[f64; 61], t: f64, vt_buf: &mut [f64; 61], msg_out: &mut [f64; 61]| {
        if t <= 0.0 {
            *msg_out = *child_lik;
            return;
        }
        // Vt = U^T (sq * child_lik)
        for k in 0..61 {
            let mut sum = 0.0f64;
            for r in 0..61 {
                sum += sys.evecs[r * 61 + k] * (sys.sqrt_pi[r] * child_lik[r]);
            }
            vt_buf[k] = sum * (sys.evals[k] * t).exp();
        }
        for i in 0..61 {
            let mut sum = 0.0f64;
            for k in 0..61 {
                sum += sys.evecs[i * 61 + k] * vt_buf[k];
            }
            msg_out[i] = (sys.inv_sqrt_pi[i] * sum).max(0.0);
        }
    };

    for lvl in &tree.levels {
        for m in 0..lvl.nodes.len() {
            let u = lvl.nodes[m];
            let cl = lvl.ch_l[m];
            let cr = lvl.ch_r[m];
            apply_branch(sys, &liks[cl], lvl.t_l[m] * c_scale, &mut vt, &mut msg_l);
            apply_branch(sys, &liks[cr], lvl.t_r[m] * c_scale, &mut vt, &mut msg_r);
            let mut mx = 0.0f64;
            let mut acc = [0.0f64; 61];
            for k in 0..61 {
                let v = msg_l[k] * msg_r[k];
                acc[k] = v;
                if v > mx {
                    mx = v;
                }
            }
            if mx > 0.0 {
                let inv = 1.0 / mx;
                for k in 0..61 {
                    liks[u][k] = acc[k] * inv;
                }
                lscs[u] = lscs[cl] + lscs[cr] + mx.ln();
            } else {
                liks[u].fill(0.0);
                lscs[u] = f64::NEG_INFINITY;
            }
        }
    }

    let root_lik = &liks[tree.root_id];
    let mut rp = 0.0f64;
    for k in 0..61 {
        rp += root_lik[k] * sys.pi_b[k];
    }
    if rp > 0.0 && lscs[tree.root_id].is_finite() {
        rp.ln() + lscs[tree.root_id]
    } else {
        -1e6
    }
}

pub fn felsenstein_all_sites(
    systems: &[SiteEigenSystem],
    tree: &LevelTree,
    enc_codons_lxn: &[i64],
    c_scale: f64,
) -> Vec<f64> {
    let l_sites = systems.len();
    let n_taxa = tree.n_leaves;
    let mut out = vec![0.0f64; l_sites];
    for i in 0..l_sites {
        out[i] = felsenstein_site_ll(&systems[i], tree, &enc_codons_lxn[i * n_taxa..(i + 1) * n_taxa], c_scale);
    }
    out
}

/// Fast golden-section scalar maximization over `exp(x)` in `[lo_log, hi_log]`.
pub fn optimize_log_scalar<F: FnMut(f64) -> f64>(mut f: F, lo_log: f64, hi_log: f64, iters: usize) -> (f64, f64) {
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let mut a = lo_log;
    let mut b = hi_log;
    let mut x1 = b - phi * (b - a);
    let mut x2 = a + phi * (b - a);
    let mut f1 = f(x1.exp());
    let mut f2 = f(x2.exp());
    for _ in 0..iters {
        if f1 > f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - phi * (b - a);
            f1 = f(x1.exp());
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + phi * (b - a);
            f2 = f(x2.exp());
        }
    }
    let best_x = if f1 >= f2 { x1 } else { x2 };
    let best_f = if f1 >= f2 { f1 } else { f2 };
    (best_x.exp(), best_f)
}

/// Extract leaf-level sister cherries `[(leaf_a, leaf_b, branch_len_sum)]` from `LevelTree`.
pub fn extract_sister_cherries(tree: &LevelTree) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::new();
    for lvl in &tree.levels {
        for m in 0..lvl.nodes.len() {
            let ca = lvl.ch_l[m];
            let cb = lvl.ch_r[m];
            if ca < tree.n_leaves && cb < tree.n_leaves {
                out.push((ca, cb, lvl.t_l[m] + lvl.t_r[m]));
            }
        }
    }
    out
}

/// Count exact sister-cherry co-substitutions per candidate edge `(a < b)`.
pub fn count_cherry_cosubs(
    edges: &[CandidateEdge],
    cherries: &[(usize, usize, f64)],
    enc_aas_lxn: &[i64],
    n_taxa: usize,
) -> (Vec<usize>, Vec<usize>) {
    let n_e = edges.len();
    let mut same_cherry = vec![0usize; n_e];
    let mut diff_cherries = vec![0usize; n_e];
    for (ei, edge) in edges.iter().enumerate() {
        let mut s_cnt = 0usize;
        let mut a_cnt = 0usize;
        for &(la, lb, _) in cherries {
            let a1 = enc_aas_lxn[edge.a * n_taxa + la];
            let b1 = enc_aas_lxn[edge.a * n_taxa + lb];
            let a2 = enc_aas_lxn[edge.b * n_taxa + la];
            let b2 = enc_aas_lxn[edge.b * n_taxa + lb];
            let ch_a = a1 < 20 && b1 < 20 && a1 != b1;
            let ch_b = a2 < 20 && b2 < 20 && a2 != b2;
            if ch_a && ch_b {
                s_cnt += 1;
            }
            if ch_a || ch_b {
                a_cnt += 1;
            }
        }
        same_cherry[ei] = s_cnt;
        diff_cherries[ei] = a_cnt;
    }
    (same_cherry, diff_cherries)
}

#[inline]
pub fn compute_equilibrium_aa_marginal(w_site20: &[f32], pi_cf: &[f64; 61], l_sites: usize) -> Vec<f32> {
    let mut pi_site = vec![0.0f32; l_sites * 20];
    for i in 0..l_sites {
        let ws = &w_site20[i * 20..(i + 1) * 20];
        let mut max_w = f64::NEG_INFINITY;
        for &v in ws {
            if (v as f64) > max_w {
                max_w = v as f64;
            }
        }
        let mut aa_p = [0.0f64; 20];
        let mut sum_c = 0.0f64;
        for c in 0..61 {
            let a = CODON_TO_AA[c];
            let p = pi_cf[c] * ((ws[a] as f64 - max_w).clamp(-70.0, 0.0)).exp();
            aa_p[a] += p;
            sum_c += p;
        }
        let dst = &mut pi_site[i * 20..(i + 1) * 20];
        for a in 0..20 {
            dst[a] = (aa_p[a] / sum_c.max(1e-300)) as f32;
        }
    }
    pi_site
}

/// Exact Blind EB per-site weights `n_i = N_eff_i * H_i * (1 - degree_damp * exp(-degree_scale * d_i))`
pub fn compute_blind_eb_site_stats(
    enc_aas_lxn: &[i64],
    dist_mat: &[f64],
    edges: &[CandidateEdge],
    l_sites: usize,
    n_taxa: usize,
    eb: &BlindEbConfig,
) -> (Vec<f64>, Vec<f64>) {
    let mut valid = vec![false; l_sites * n_taxa];
    for i in 0..l_sites {
        for t in 0..n_taxa {
            valid[i * n_taxa + t] = enc_aas_lxn[i * n_taxa + t] >= 0 && enc_aas_lxn[i * n_taxa + t] < 20;
        }
    }
    let acl = compute_site_acl_tree_weights(dist_mat, &valid, l_sites, n_taxa, 0.02, None);
    let mut d_i = vec![0.0f64; l_sites];
    for e in edges {
        let c = e.feat[0].max(0.0) as f64;
        d_i[e.a] += c;
        d_i[e.b] += c;
    }

    let mut eff_poly = vec![0.0f64; l_sites];
    let mut neff_out = vec![1.0f64; l_sites];
    for i in 0..l_sites {
        let row_acl = &acl[i * n_taxa..(i + 1) * n_taxa];
        let mut sum_sq = 0.0f64;
        let mut p_aa = [0.0f64; 20];
        let mut sum_w = 0.0f64;
        for t in 0..n_taxa {
            if valid[i * n_taxa + t] {
                let w = row_acl[t];
                sum_sq += w * w;
                p_aa[enc_aas_lxn[i * n_taxa + t] as usize] += w;
                sum_w += w;
            }
        }
        let n_eff = if sum_sq > 1e-12 { 1.0 / sum_sq } else { 1.0 };
        neff_out[i] = n_eff;
        let mut h_acl = 0.0f64;
        if sum_w > 1e-12 {
            for a in 0..20 {
                let p = p_aa[a] / sum_w;
                if p > 1e-12 {
                    h_acl -= p * p.ln();
                }
            }
        }
        let deg_factor = 1.0 - eb.degree_damp * (-eb.degree_scale * d_i[i]).exp();
        eff_poly[i] = n_eff * h_acl * deg_factor;
    }
    (eff_poly, neff_out)
}

/// Exact 64-bridge Hobolth-Stone sister-cherry coupling likelihood gain on active edges,
/// returning `total_delta_nats` across cherries and `mean_w_cherry`.
pub fn evaluate_r4_cherry_bridges(
    q_syn: &[f64],
    q_nsyn: &[f64],
    pi_cf: &[f64; 61],
    w_r3: &[f32],
    w_r4_unary: &[f32],
    alpha_r3: &[f32],
    omega_r3: &[f32],
    edges: &[CandidateEdge],
    gate_e: &[f32],
    j_tables: &[[f32; 400]],
    sys_r3: &[SiteEigenSystem],
    cherries: &[(usize, usize, f64)],
    enc_codons_lxn: &[i64],
    l_sites: usize,
    n_taxa: usize,
    c_scale: f64,
    m_max: f64,
    n_bridges: usize,
) -> (f64, usize) {
    if cherries.is_empty() || l_sites == 0 {
        return (0.0, 0);
    }
    // Build neighbor list of active edges per site
    let mut nbrs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); l_sites];
    for (ei, e) in edges.iter().enumerate() {
        if gate_e[ei] > 0.0 {
            nbrs[e.a].push((e.b, ei));
            nbrs[e.b].push((e.a, ei));
        }
    }

    let mut rng = Xoshiro256::new(0x5A17_2026_1337_0042);
    let mut tot_delta = 0.0f64;
    let mut n_valid_cherries = 0usize;

    for &(la, lb, t_ab) in cherries.iter().take(24) {
        let dt = (t_ab * c_scale).max(1e-5);
        // Extract observed gap-free codon sequence for la & lb
        let mut s_a = vec![0usize; l_sites];
        let mut s_b = vec![0usize; l_sites];
        let mut valid_sites = vec![false; l_sites];
        for i in 0..l_sites {
            let ca = enc_codons_lxn[i * n_taxa + la];
            let cb = enc_codons_lxn[i * n_taxa + lb];
            if ca >= 0 && ca < 61 && cb >= 0 && cb < 61 {
                s_a[i] = ca as usize;
                s_b[i] = cb as usize;
                valid_sites[i] = true;
            }
        }
        // Cache proposal transition matrices P_0(dt)[x, y] and upper bound uniformization rates
        let mut p0_mats: Vec<Vec<f64>> = Vec::with_capacity(l_sites);
        let mut mu_0 = vec![0.0f64; l_sites];
        for i in 0..l_sites {
            p0_mats.push(site_transition_probs(&sys_r3[i], dt));
            let mut max_ex = 0.0f64;
            for c in 0..61 {
                if sys_r3[i].exit_rate[c] > max_ex {
                    max_ex = sys_r3[i].exit_rate[c];
                }
            }
            mu_0[i] = max_ex.max(1e-6) * 1.05;
        }

        // Sample M endpoint-conditioned site bridges via rejection-free Hobolth-Stone uniformization
        let mut log_weights = Vec::with_capacity(n_bridges);
        for _m in 0..n_bridges {
            // Collect all jump events `(t_u, site, from_c, to_c)`
            let mut events: Vec<(f64, usize, usize, usize)> = Vec::new();
            for i in 0..l_sites {
                if !valid_sites[i] {
                    continue;
                }
                let x = s_a[i];
                let y = s_b[i];
                let mut cur = x;
                let p_xy = p0_mats[i][x * 61 + y].max(1e-30);
                // Conditional jump count sampling via truncated Poisson ratios (Nielsen/Hobolth-Stone)
                let w_row: [f64; 20] = std::array::from_fn(|a| w_r3[i * 20 + a] as f64);
                let mut w_c = [0.0f64; 61];
                for c in 0..61 {
                    w_c[c] = w_row[CODON_TO_AA[c]];
                }
                let mut q0 = vec![0.0f64; 61 * 61];
                for r in 0..61 {
                    let mut rs = 0.0f64;
                    for c in 0..61 {
                        if r == c {
                            continue;
                        }
                        let rate = (alpha_r3[i] as f64)
                            * (q_syn[r * 61 + c]
                                + (omega_r3[i] as f64) * q_nsyn[r * 61 + c] * phi_cap(w_c[c] - w_c[r], m_max));
                        q0[r * 61 + c] = rate;
                        rs += rate;
                    }
                    q0[r * 61 + r] = -rs;
                }
                // Sample n_jumps using rejection-free Poisson(mu*dt) conditional probability
                let lam = mu_0[i] * dt;
                let mut b_pow_y = vec![0.0f64; 61]; // B^k[:, y]
                b_pow_y[y] = 1.0;
                let mut b_pows: Vec<Vec<f64>> = Vec::with_capacity(16);
                b_pows.push(b_pow_y.clone());
                let mut pois_w = (-lam).exp();
                let mut cdf_n: Vec<f64> = Vec::with_capacity(16);
                let p0_term = pois_w * if x == y { 1.0 } else { 0.0 } / p_xy;
                cdf_n.push(p0_term);
                let mut cum_p = p0_term;
                let mut k_step = 0usize;
                let u_draw = rng.next_f64() * 0.999999;
                while cum_p < u_draw && k_step < 48 {
                    k_step += 1;
                    pois_w *= lam / (k_step as f64);
                    let mut next_col = vec![0.0f64; 61];
                    for r in 0..61 {
                        let mut acc = 0.0f64;
                        for c in 0..61 {
                            let b_rc = (if r == c { 1.0 } else { 0.0 }) + q0[r * 61 + c] / mu_0[i];
                            acc += b_rc * b_pows[k_step - 1][c];
                        }
                        next_col[r] = acc;
                    }
                    cum_p += (pois_w * next_col[x] / p_xy).max(0.0);
                    cdf_n.push(cum_p);
                    b_pows.push(next_col);
                }
                let n_jumps = k_step;
                if n_jumps == 0 {
                    continue;
                }
                // Draw sorted uniform jump times and sample intermediate states backward-forward
                let mut times: Vec<f64> = (0..n_jumps).map(|_| rng.next_f64() * dt).collect();
                times.sort_by(|a, b| a.total_cmp(b));
                for step_j in 0..n_jumps {
                    let rem = n_jumps - 1 - step_j;
                    let mut tot_w = 0.0f64;
                    let mut probs = [0.0f64; 61];
                    for nxt in 0..61 {
                        let b_rn = (if cur == nxt { 1.0 } else { 0.0 }) + q0[cur * 61 + nxt] / mu_0[i];
                        let wv = (b_rn * b_pows[rem][nxt]).max(0.0);
                        probs[nxt] = wv;
                        tot_w += wv;
                    }
                    let mut target = rng.next_f64() * tot_w.max(1e-30);
                    let mut picked = y;
                    for nxt in 0..61 {
                        target -= probs[nxt];
                        if target <= 0.0 {
                            picked = nxt;
                            break;
                        }
                    }
                    if picked != cur {
                        events.push((times[step_j], i, cur, picked));
                        cur = picked;
                    }
                }
            }
            events.sort_by(|a, b| a.0.total_cmp(&b.0));

            // Compute exact path integral log W(H) = sum log(Q/Q0) - integral (Lambda - Lambda0) du
            let mut state = s_a.clone();
            let mut t_prev = 0.0f64;
            let mut log_w = 0.0f64;

            // Helper: total exit rate at site `i` under R4 given current `state`
            let site_exit_r4 = |site: usize, cur_st: &[usize]| -> f64 {
                let c0 = cur_st[site];
                let a0 = CODON_TO_AA[c0];
                let mut e_from = w_r4_unary[site * 20 + a0] as f64;
                for &(nb, ei) in &nbrs[site] {
                    let anb = CODON_TO_AA[cur_st[nb]];
                    let jt = &j_tables[ei];
                    e_from += if site < nb { jt[a0 * 20 + anb] } else { jt[anb * 20 + a0] } as f64;
                }
                let mut tot = 0.0f64;
                for c1 in 0..61 {
                    if c1 == c0 {
                        continue;
                    }
                    let syn = q_syn[c0 * 61 + c1];
                    let nsyn = q_nsyn[c0 * 61 + c1];
                    if nsyn > 0.0 {
                        let a1 = CODON_TO_AA[c1];
                        let mut e_to = w_r4_unary[site * 20 + a1] as f64;
                        for &(nb, ei) in &nbrs[site] {
                            let anb = CODON_TO_AA[cur_st[nb]];
                            let jt = &j_tables[ei];
                            e_to += if site < nb { jt[a1 * 20 + anb] } else { jt[anb * 20 + a1] } as f64;
                        }
                        tot += (alpha_r3[site] as f64) * (syn + (omega_r3[site] as f64) * nsyn * phi_cap(e_to - e_from, m_max));
                    } else {
                        tot += (alpha_r3[site] as f64) * syn;
                    }
                }
                tot
            };

            let mut site_ex4: Vec<f64> = (0..l_sites).map(|i| site_exit_r4(i, &state)).collect();
            let mut sum_ex4: f64 = site_ex4.iter().sum();
            let mut sum_ex0: f64 = (0..l_sites).map(|i| sys_r3[i].exit_rate[state[i]]).sum();

            for &(t_ev, site, c_from, c_to) in &events {
                let seg = t_ev - t_prev;
                if seg > 0.0 {
                    log_w -= (sum_ex4 - sum_ex0) * seg;
                }
                t_prev = t_ev;
                let a_from = CODON_TO_AA[c_from];
                let a_to = CODON_TO_AA[c_to];
                if a_from != a_to {
                    let de0 = (w_r3[site * 20 + a_to] - w_r3[site * 20 + a_from]) as f64;
                    let mut de4 = (w_r4_unary[site * 20 + a_to] - w_r4_unary[site * 20 + a_from]) as f64;
                    for &(nb, ei) in &nbrs[site] {
                        let anb = CODON_TO_AA[state[nb]];
                        let jt = &j_tables[ei];
                        let df = if site < nb {
                            jt[a_to * 20 + anb] - jt[a_from * 20 + anb]
                        } else {
                            jt[anb * 20 + a_to] - jt[anb * 20 + a_from]
                        };
                        de4 += df as f64;
                    }
                    log_w += log_phi_cap(de4, m_max) - log_phi_cap(de0, m_max);
                }
                sum_ex0 -= sys_r3[site].exit_rate[c_from];
                state[site] = c_to;
                sum_ex0 += sys_r3[site].exit_rate[c_to];

                let new_s = site_exit_r4(site, &state);
                sum_ex4 += new_s - site_ex4[site];
                site_ex4[site] = new_s;
                for &(nb, _) in &nbrs[site] {
                    let ns = site_exit_r4(nb, &state);
                    sum_ex4 += ns - site_ex4[nb];
                    site_ex4[nb] = ns;
                }
            }
            if dt > t_prev {
                log_w -= (sum_ex4 - sum_ex0) * (dt - t_prev);
            }
            // Add endpoint stationary ratio pi_4(s_a) / pi_3(s_a) if cherry is reversible
            let mut log_pi_ratio = 0.0f64;
            for i in 0..l_sites {
                if !valid_sites[i] {
                    continue;
                }
                let a = CODON_TO_AA[s_a[i]];
                log_pi_ratio += (w_r4_unary[i * 20 + a] - w_r3[i * 20 + a]) as f64;
            }
            for (ei, e) in edges.iter().enumerate() {
                if gate_e[ei] > 0.0 && valid_sites[e.a] && valid_sites[e.b] {
                    log_pi_ratio += j_tables[ei][CODON_TO_AA[s_a[e.a]] * 20 + CODON_TO_AA[s_a[e.b]]] as f64;
                }
            }
            let _ = pi_cf;
            let _ = log_pi_ratio;
            log_weights.push(log_w);
        }

        let max_lw = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean_exp = log_weights.iter().map(|&w| (w - max_lw).exp()).sum::<f64>() / (n_bridges as f64);
        let delta_cherry = max_lw + mean_exp.max(1e-300).ln();
        if delta_cherry.is_finite() {
            tot_delta += delta_cherry;
            n_valid_cherries += 1;
        }
    }

    (tot_delta, n_valid_cherries)
}

pub struct Xoshiro256 {
    s: [u64; 4],
}

impl Xoshiro256 {
    pub fn new(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut sm = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self { s: [sm(), sm(), sm(), sm()] }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Optional Rung 6 C3pG1 dinucleotide + F61 synonymous codon weights computed quickly from the alignment.
pub struct Rung6SynCpgPotentials {
    pub j_c3pg1: f64,               // Negative penalty for C at pos3 followed by G at next pos1
    pub h_syn: Vec<[f64; 61]>,      // [L, 61] empirical synonymous log-odds (zero-mean within each AA box)
}

pub fn infer_rung6_syn_cpg(enc_codons_lxn: &[i64], l_sites: usize, n_taxa: usize) -> Rung6SynCpgPotentials {
    // 1. Empirical F61 synonymous box log-odds smoothed strongly toward uniform within each AA
    let mut box_cnts = vec![[1.0f64; 61]; l_sites];
    let mut gene_cnts = [0.5f64; 61];
    for i in 0..l_sites {
        for t in 0..n_taxa {
            let c = enc_codons_lxn[i * n_taxa + t];
            if c >= 0 && c < 61 {
                let cu = c as usize;
                box_cnts[i][cu] += 1.0;
                gene_cnts[cu] += 1.0;
            }
        }
    }

    let mut aa_gene_tot = [0.0f64; 20];
    for c in 0..61 {
        aa_gene_tot[CODON_TO_AA[c]] += gene_cnts[c];
    }

    let mut h_syn = vec![[0.0f64; 61]; l_sites];
    for i in 0..l_sites {
        let mut aa_site_tot = [0.0f64; 20];
        for c in 0..61 {
            aa_site_tot[CODON_TO_AA[c]] += box_cnts[i][c];
        }
        for c in 0..61 {
            let a = CODON_TO_AA[c];
            let p_site = (box_cnts[i][c] + 6.0 * (gene_cnts[c] / aa_gene_tot[a].max(1.0))) / (aa_site_tot[a] + 6.0);
            h_syn[i][c] = p_site.max(1e-6).ln();
        }
        // Center h_syn within each AA box
        for a in 0..20 {
            let mut sum_h = 0.0f64;
            let mut n_cod = 0usize;
            for c in 0..61 {
                if CODON_TO_AA[c] == a {
                    sum_h += h_syn[i][c];
                    n_cod += 1;
                }
            }
            let mean_h = sum_h / (n_cod.max(1) as f64);
            for c in 0..61 {
                if CODON_TO_AA[c] == a {
                    h_syn[i][c] -= mean_h;
                }
            }
        }
    }

    // 2. Estimate cross-codon C3pG1 log-odds ratio empirically
    let mut obs_cg = 0.5f64;
    let mut tot_bdy = 1.0f64;
    let mut obs_c3 = 0.5f64;
    let mut obs_g1 = 0.5f64;
    for t in 0..n_taxa {
        for i in 0..(l_sites.saturating_sub(1)) {
            let c1 = enc_codons_lxn[i * n_taxa + t];
            let c2 = enc_codons_lxn[(i + 1) * n_taxa + t];
            if c1 >= 0 && c1 < 61 && c2 >= 0 && c2 < 61 {
                let n3 = codon_nuc(c1 as usize, 2);
                let n1 = codon_nuc(c2 as usize, 0);
                tot_bdy += 1.0;
                if n3 == 1 {
                    obs_c3 += 1.0;
                }
                if n1 == 3 {
                    obs_g1 += 1.0;
                }
                if n3 == 1 && n1 == 3 {
                    obs_cg += 1.0;
                }
            }
        }
    }
    let oe = (obs_cg / tot_bdy) / ((obs_c3 / tot_bdy) * (obs_g1 / tot_bdy)).max(1e-6);
    let j_c3pg1 = oe.clamp(0.05, 1.5).ln();

    Rung6SynCpgPotentials { j_c3pg1, h_syn }
}

pub fn c3pg1_oe_and_gc3(seq_codons: &[usize]) -> (f64, f64) {
    let l = seq_codons.len();
    if l == 0 {
        return (1.0, 0.5);
    }
    let mut gc3 = 0.0f64;
    let mut c3 = 0.0f64;
    let mut g1 = 0.0f64;
    let mut cg = 0.0f64;
    for &c in seq_codons {
        let n3 = codon_nuc(c, 2);
        if n3 == 1 || n3 == 3 {
            gc3 += 1.0;
        }
    }
    for i in 0..(l.saturating_sub(1)) {
        let n3 = codon_nuc(seq_codons[i], 2);
        let n1 = codon_nuc(seq_codons[i + 1], 0);
        if n3 == 1 {
            c3 += 1.0;
        }
        if n1 == 3 {
            g1 += 1.0;
        }
        if n3 == 1 && n1 == 3 {
            cg += 1.0;
        }
    }
    let n_b = (l.saturating_sub(1).max(1)) as f64;
    let exp_cg = (c3 / n_b) * (g1 / n_b) * n_b;
    let oe = cg / exp_cg.max(1e-6);
    (oe, gc3 / (l as f64))
}
