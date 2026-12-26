/// Numerical linear algebra & phylogenetic tree geometry primitives in pure Rust (f64 / f32).

#[inline]
pub fn det_seq_key(col_codons: &[i64]) -> u64 {
    // 64-bit FNV-1a mix for permutation-invariant tie breaking
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in col_codons {
        let bytes = v.to_le_bytes();
        for b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[inline]
pub fn round8(v: f64) -> i64 {
    (v * 1e8).round() as i64
}

/// Cyclic Jacobi symmetric eigendecomposition for moderate N (e.g. N <= 256 or K=61).
/// Returns `(evals_asc, evecs_col_major_flat)` where `evecs[row * n + col]` is row `row` of eigenvector `col`.
pub fn eigh_sym_f64(mat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![mat[0]], vec![1.0]);
    }
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        a[i * n + i] = mat[i * n + i];
        for j in (i + 1)..n {
            let sym = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            a[i * n + j] = sym;
            a[j * n + i] = sym;
        }
    }
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64;
    let mut scale_diag = 0.0f64;
    for i in 0..n {
        scale_diag += a[i * n + i].abs();
    }
    let tol = 1e-13 * (scale_diag / (n as f64)).max(1.0);

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..(n - 1) {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol * 1e-2 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..p {
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let np = c * arp - s * arq;
                    let nq = s * arp + c * arq;
                    a[r * n + p] = np;
                    a[p * n + r] = np;
                    a[r * n + q] = nq;
                    a[q * n + r] = nq;
                }
                for r in (p + 1)..q {
                    let apr = a[p * n + r];
                    let arq = a[r * n + q];
                    let np = c * apr - s * arq;
                    let nq = s * apr + c * arq;
                    a[p * n + r] = np;
                    a[r * n + p] = np;
                    a[r * n + q] = nq;
                    a[q * n + r] = nq;
                }
                for r in (q + 1)..n {
                    let apr = a[p * n + r];
                    let aqr = a[q * n + r];
                    let np = c * apr - s * aqr;
                    let nq = s * apr + c * aqr;
                    a[p * n + r] = np;
                    a[r * n + p] = np;
                    a[q * n + r] = nq;
                    a[r * n + q] = nq;
                }

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let evals: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let mut evecs = vec![0.0f64; n * n];
    for (new_col, &(_, old_col)) in pairs.iter().enumerate() {
        for r in 0..n {
            evecs[r * n + new_col] = v[r * n + old_col];
        }
    }
    (evals, evecs)
}

/// Cholesky symmetric positive-definite linear solver A x = b (returns None if singular).
pub fn solve_spd_f64(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-14 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0f64; n];
    for ii in 0..n {
        let i = n - 1 - ii;
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Some(x)
}

/// Deterministic K=4 dispersed phylogenetic medoid selection matching `select_k_dispersed_medoids`.
/// `enc_codons_lxn` is row-major [L, N].
pub fn select_k_dispersed_medoids(
    dist_mat: &[f64],
    n_taxa: usize,
    enc_codons_lxn: &[i64],
    n_sites: usize,
    k: usize,
    exclude_mask: Option<&[bool]>,
) -> Vec<usize> {
    if n_taxa == 0 || k == 0 {
        return Vec::new();
    }
    let mut allowed: Vec<usize> = (0..n_taxa)
        .filter(|&i| exclude_mask.map_or(true, |m| !m[i]))
        .collect();
    if allowed.is_empty() {
        allowed = (0..n_taxa).collect();
    }

    let mut gap_frac = vec![0.0f64; n_taxa];
    let mut col_buf = vec![0i64; n_sites];
    let mut seq_hashes = vec![0u64; n_taxa];
    for t in 0..n_taxa {
        let mut gaps = 0usize;
        for i in 0..n_sites {
            let c = enc_codons_lxn[i * n_taxa + t];
            col_buf[i] = c;
            if c >= 61 {
                gaps += 1;
            }
        }
        gap_frac[t] = (gaps as f64) / (n_sites.max(1) as f64);
        seq_hashes[t] = det_seq_key(&col_buf);
    }

    let mut eligible: Vec<usize> = allowed
        .iter()
        .copied()
        .filter(|&t| gap_frac[t] <= 0.15)
        .collect();
    if eligible.len() < k.min(allowed.len()) {
        eligible = allowed;
    }

    let tot_d: Vec<f64> = eligible
        .iter()
        .map(|&t| (0..n_taxa).map(|j| dist_mat[t * n_taxa + j]).sum::<f64>())
        .collect();

    let mut best_idx = 0usize;
    for idx in 1..eligible.len() {
        let key_cur = (round8(tot_d[idx]), seq_hashes[eligible[idx]]);
        let key_best = (round8(tot_d[best_idx]), seq_hashes[eligible[best_idx]]);
        if key_cur < key_best {
            best_idx = idx;
        }
    }
    let target_k = k.min(eligible.len());
    let mut chosen = vec![eligible[best_idx]];

    while chosen.len() < target_k {
        let mut pick_idx = 0usize;
        let mut best_key = (-1_000_000_000_000i64, u64::MIN);
        for (idx, &cand) in eligible.iter().enumerate() {
            if chosen.contains(&cand) {
                continue;
            }
            let min_d = chosen
                .iter()
                .map(|&c| dist_mat[cand * n_taxa + c])
                .fold(f64::INFINITY, f64::min);
            let kcur = (round8(min_d), seq_hashes[cand]);
            if kcur > best_key {
                best_key = kcur;
                pick_idx = idx;
            }
        }
        chosen.push(eligible[pick_idx]);
    }
    chosen
}

#[derive(Clone, Debug)]
pub struct TreeLevel {
    pub nodes: Vec<usize>,
    pub ch_l: Vec<usize>,
    pub ch_r: Vec<usize>,
    pub t_l: Vec<f64>,
    pub t_r: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct LevelTree {
    pub n_leaves: usize,
    pub n_nodes: usize,
    pub root_id: usize,
    pub levels: Vec<TreeLevel>,
    pub edge_leaf_masks: Vec<Vec<f32>>,
    pub edge_blens: Vec<f32>,
    pub parent_of: Vec<Option<(usize, f64)>>,
    pub children_of: Vec<Vec<(usize, f64)>>,
}

/// Canonical Saitou-Nei Neighbor-Joining matching `neighbor_joining_from_dist`.
pub fn neighbor_joining_from_dist(
    dist_mat: &[f64],
    n_leaves: usize,
    enc_codons_lxn: Option<&[i64]>,
    n_sites: usize,
) -> (usize, Vec<Vec<(usize, f64)>>, usize) {
    if n_leaves <= 1 {
        return (0, vec![Vec::new(); n_leaves.max(1)], n_leaves.max(1));
    }
    if n_leaves == 2 {
        let d01 = dist_mat[1].max(0.0);
        let ch = vec![Vec::new(), Vec::new(), vec![(0, 0.5 * d01), (1, 0.5 * d01)]];
        return (2, ch, 3);
    }

    let mut keys: Vec<(i64, u64, usize)> = Vec::with_capacity(n_leaves);
    let mut col_buf = vec![0i64; n_sites];
    for i in 0..n_leaves {
        let tot: f64 = (0..n_leaves).map(|j| dist_mat[i * n_leaves + j]).sum();
        let h = if let Some(ec) = enc_codons_lxn {
            for s in 0..n_sites {
                col_buf[s] = ec[s * n_leaves + i];
            }
            det_seq_key(&col_buf)
        } else {
            let mut row: Vec<i64> = (0..n_leaves).map(|j| round8(dist_mat[i * n_leaves + j])).collect();
            row.sort_unstable();
            det_seq_key(&row)
        };
        keys.push((round8(tot), h, i));
    }
    keys.sort_unstable();
    let order: Vec<usize> = keys.into_iter().map(|x| x.2).collect();

    let max_nodes = 2 * n_leaves;
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); max_nodes];
    let mut active: Vec<usize> = order.clone();
    let mut m = n_leaves;
    let mut d = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..m {
            d[i * m + j] = dist_mat[order[i] * n_leaves + order[j]];
        }
    }
    let mut next_id = n_leaves;

    while m > 2 {
        let mut r = vec![0.0f64; m];
        for i in 0..m {
            r[i] = (0..m).map(|j| d[i * m + j]).sum();
        }
        let mut best_q = f64::INFINITY;
        let mut ia = 0usize;
        let mut ib = 1usize;
        let mf = (m - 2) as f64;
        for i in 0..m {
            for j in (i + 1)..m {
                let q = mf * d[i * m + j] - r[i] - r[j];
                if q < best_q {
                    best_q = q;
                    ia = i;
                    ib = j;
                }
            }
        }
        let ua = active[ia];
        let ub = active[ib];
        let dab = d[ia * m + ib];
        let la = (0.5 * dab + (r[ia] - r[ib]) / (2.0 * mf)).max(0.0);
        let lb = (dab - la).max(0.0);

        let u_new = next_id;
        next_id += 1;
        adj[u_new].push((ua, la));
        adj[u_new].push((ub, lb));
        adj[ua].push((u_new, la));
        adj[ub].push((u_new, lb));

        let keep: Vec<usize> = (0..m).filter(|&k| k != ia && k != ib).collect();
        let m_next = m - 1;
        let mut d_next = vec![0.0f64; m_next * m_next];
        for (ni, &oi) in keep.iter().enumerate() {
            for (nj, &oj) in keep.iter().enumerate() {
                d_next[ni * m_next + nj] = d[oi * m + oj];
            }
            let dk = (0.5 * (d[ia * m + oi] + d[ib * m + oi] - dab)).max(0.0);
            d_next[(m_next - 1) * m_next + ni] = dk;
            d_next[ni * m_next + (m_next - 1)] = dk;
        }
        let mut active_next: Vec<usize> = keep.into_iter().map(|k| active[k]).collect();
        active_next.push(u_new);
        d = d_next;
        active = active_next;
        m = m_next;
    }

    let u0 = active[0];
    let u1 = active[1];
    let d01 = d[1].max(0.0);
    let root_id = next_id;
    next_id += 1;
    adj[root_id].push((u0, 0.5 * d01));
    adj[root_id].push((u1, 0.5 * d01));
    adj[u0].push((root_id, 0.5 * d01));
    adj[u1].push((root_id, 0.5 * d01));

    let mut children_map = vec![Vec::new(); next_id];
    let mut visited = vec![false; next_id];
    visited[root_id] = true;
    let mut stack = vec![root_id];
    while let Some(u) = stack.pop() {
        for &(v, bl) in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                children_map[u].push((v, bl));
                stack.push(v);
            }
        }
    }
    (root_id, children_map, next_id)
}

pub fn compile_level_tree(
    root_id: usize,
    children_map: &[Vec<(usize, f64)>],
    n_leaves: usize,
    n_nodes: usize,
) -> Result<LevelTree, String> {
    let mut postorder = Vec::with_capacity(n_nodes);
    let mut stack = vec![root_id];
    while let Some(u) = stack.pop() {
        postorder.push(u);
        for &(c, _) in &children_map[u] {
            stack.push(c);
        }
    }

    let mut height = vec![0usize; n_nodes];
    let mut sub_leaves: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut parent_of: Vec<Option<(usize, f64)>> = vec![None; n_nodes];

    for &u in postorder.iter().rev() {
        let chs = &children_map[u];
        if chs.is_empty() {
            height[u] = 0;
            sub_leaves[u] = vec![u];
        } else {
            let mut h = 0usize;
            let mut lv = Vec::new();
            for &(c, bl) in chs {
                h = h.max(1 + height[c]);
                lv.extend_from_slice(&sub_leaves[c]);
                parent_of[c] = Some((u, bl));
            }
            lv.sort_unstable();
            height[u] = h;
            sub_leaves[u] = lv;
        }
    }

    let max_h = height[root_id];
    let mut levels = Vec::with_capacity(max_h);
    let mut edge_leaf_masks = Vec::new();
    let mut edge_blens = Vec::new();
    for h in 1..=max_h {
        let mut nodes_h = Vec::new();
        for u in 0..n_nodes {
            if height[u] == h {
                nodes_h.push(u);
            }
        }
        let mut ch_l = Vec::with_capacity(nodes_h.len());
        let mut ch_r = Vec::with_capacity(nodes_h.len());
        let mut t_l = Vec::with_capacity(nodes_h.len());
        let mut t_r = Vec::with_capacity(nodes_h.len());
        for &u in &nodes_h {
            let chs = &children_map[u];
            if chs.len() != 2 {
                return Err(format!("Expected binary node at {u}, got {} children.", chs.len()));
            }
            ch_l.push(chs[0].0);
            t_l.push(chs[0].1.max(0.0));
            ch_r.push(chs[1].0);
            t_r.push(chs[1].1.max(0.0));
            for &(c, bl) in chs {
                let mut m_c = vec![0.0f32; n_leaves];
                for &leaf in &sub_leaves[c] {
                    if leaf < n_leaves {
                        m_c[leaf] = 1.0;
                    }
                }
                edge_leaf_masks.push(m_c);
                edge_blens.push(bl.max(0.0) as f32);
            }
        }
        levels.push(TreeLevel {
            nodes: nodes_h,
            ch_l,
            ch_r,
            t_l,
            t_r,
        });
    }

    Ok(LevelTree {
        n_leaves,
        n_nodes,
        root_id,
        levels,
        edge_leaf_masks,
        edge_blens,
        parent_of,
        children_of: children_map.to_vec(),
    })
}

pub fn compute_site_teff_from_tree(valid_lxn: &[bool], l_sites: usize, n_taxa: usize, tree: &LevelTree) -> Vec<f32> {
    if n_taxa <= 1 || tree.edge_blens.is_empty() {
        return vec![0.0f32; l_sites];
    }
    let n_edges = tree.edge_blens.len();
    let mut out = vec![0.0f32; l_sites];
    for i in 0..l_sites {
        let row = &valid_lxn[i * n_taxa..(i + 1) * n_taxa];
        let n_tot: usize = row.iter().filter(|&&v| v).count();
        if n_tot <= 1 {
            continue;
        }
        let mut teff = 0.0f32;
        for e in 0..n_edges {
            let mask = &tree.edge_leaf_masks[e];
            let mut cnt = 0usize;
            for t in 0..n_taxa {
                if row[t] && mask[t] > 0.5 {
                    cnt += 1;
                }
            }
            if cnt >= 1 && (n_tot - cnt) >= 1 {
                teff += tree.edge_blens[e];
            }
        }
        out[i] = teff;
    }
    out
}

pub fn build_midpoint_nj_covariance(
    dist_mat: &[f64],
    n_taxa: usize,
    enc_codons_lxn: Option<&[i64]>,
    l_sites: usize,
) -> Vec<f64> {
    if n_taxa == 0 {
        return Vec::new();
    }
    if n_taxa == 1 {
        return vec![1.0];
    }
    if n_taxa == 2 {
        let h = (0.5 * dist_mat[1]).max(1e-4);
        return vec![h, 0.0, 0.0, h];
    }

    let mut keys: Vec<(i64, u64, usize)> = Vec::with_capacity(n_taxa);
    let mut col_buf = vec![0i64; l_sites];
    for t in 0..n_taxa {
        let tot: f64 = (0..n_taxa).map(|j| dist_mat[t * n_taxa + j]).sum();
        let h = if let Some(ec) = enc_codons_lxn {
            for i in 0..l_sites {
                col_buf[i] = ec[i * n_taxa + t];
            }
            det_seq_key(&col_buf)
        } else {
            let mut row: Vec<i64> = (0..n_taxa).map(|j| round8(dist_mat[t * n_taxa + j])).collect();
            row.sort_unstable();
            det_seq_key(&row)
        };
        keys.push((round8(tot), h, t));
    }
    keys.sort_unstable();
    let order: Vec<usize> = keys.into_iter().map(|x| x.2).collect();
    let mut canon_rank = vec![0usize; n_taxa];
    for (rk, &lf) in order.iter().enumerate() {
        canon_rank[lf] = rk;
    }

    let (root_id, ch_map, n_nodes) = neighbor_joining_from_dist(dist_mat, n_taxa, enc_codons_lxn, l_sites);
    let mut u_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes + 1];
    let mut stack: Vec<usize> = Vec::new();
    if ch_map[root_id].len() == 2 {
        let (c0, b0) = ch_map[root_id][0];
        let (c1, b1) = ch_map[root_id][1];
        let b01 = (b0 + b1).max(0.0);
        u_adj[c0].push((c1, b01));
        u_adj[c1].push((c0, b01));
        stack.push(c0);
        stack.push(c1);
    } else {
        stack.push(root_id);
    }
    while let Some(u) = stack.pop() {
        for &(c, bl) in &ch_map[u] {
            let w_bl = bl.max(0.0);
            u_adj[u].push((c, w_bl));
            u_adj[c].push((u, w_bl));
            stack.push(c);
        }
    }

    let farthest_leaf = |start_u: usize, u_adj_ref: &[Vec<(usize, f64)>]| -> (usize, f64, Vec<Option<(usize, f64)>>) {
        let mut parent: Vec<Option<(usize, f64)>> = vec![None; n_nodes + 1];
        let mut dist_u: Vec<Option<f64>> = vec![None; n_nodes + 1];
        dist_u[start_u] = Some(0.0);
        let mut stk = vec![start_u];
        while let Some(cur) = stk.pop() {
            let cur_d = dist_u[cur].unwrap_or(0.0);
            for &(nb, bl) in &u_adj_ref[cur] {
                if dist_u[nb].is_none() {
                    dist_u[nb] = Some(cur_d + bl);
                    parent[nb] = Some((cur, bl));
                    stk.push(nb);
                }
            }
        }
        let mut best_leaf = 0usize;
        let mut best_key = (i64::MIN, i64::MIN);
        let mut best_dist = 0.0f64;
        for lf in 0..n_taxa {
            let d_val = dist_u[lf].unwrap_or(-1.0);
            let kcur = ((d_val * 1e10).round() as i64, -(canon_rank[lf] as i64));
            if kcur > best_key {
                best_key = kcur;
                best_leaf = lf;
                best_dist = d_val;
            }
        }
        (best_leaf, best_dist, parent)
    };

    let (leaf_a, _, _) = farthest_leaf(order[0], &u_adj);
    let (leaf_b, diam, par_from_a) = farthest_leaf(leaf_a, &u_adj);
    if diam <= 1e-12 {
        let mut eye = vec![0.0f64; n_taxa * n_taxa];
        for i in 0..n_taxa {
            eye[i * n_taxa + i] = 1e-4;
        }
        return eye;
    }

    let mut path_edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut cur = leaf_b;
    while cur != leaf_a {
        let (p_node, bl) = par_from_a[cur].expect("Tree path to leaf_a must exist");
        path_edges.push((p_node, cur, bl));
        cur = p_node;
    }
    path_edges.reverse();

    let half_d = 0.5 * diam;
    let mut acc_d = 0.0f64;
    let mid_root = n_nodes;
    let (mut split_u, mut split_v, mut split_bu, mut split_bv) =
        (path_edges[0].0, path_edges[0].1, 0.0f64, path_edges[0].2);
    for &(u_e, v_e, bl_e) in &path_edges {
        if acc_d + bl_e >= half_d - 1e-15 {
            let rem = (half_d - acc_d).max(0.0);
            split_u = u_e;
            split_v = v_e;
            split_bu = rem.min(bl_e);
            split_bv = (bl_e - split_bu).max(0.0);
            break;
        }
        acc_d += bl_e;
    }

    u_adj[split_u].retain(|&(nb, _)| nb != split_v);
    u_adj[split_v].retain(|&(nb, _)| nb != split_u);
    u_adj[mid_root].push((split_u, split_bu));
    u_adj[mid_root].push((split_v, split_bv));
    u_adj[split_u].push((mid_root, split_bu));
    u_adj[split_v].push((mid_root, split_bv));

    let mut dir_ch: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes + 1];
    let mut vis = vec![false; n_nodes + 1];
    vis[mid_root] = true;
    let mut post: Vec<usize> = Vec::with_capacity(n_nodes + 1);
    let mut stk2 = vec![mid_root];
    while let Some(u) = stk2.pop() {
        post.push(u);
        for &(nb, bl) in &u_adj[u] {
            if !vis[nb] {
                vis[nb] = true;
                dir_ch[u].push((nb, bl));
                stk2.push(nb);
            }
        }
    }

    let mut sub_lvs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes + 1];
    let mut sigma = vec![0.0f64; n_taxa * n_taxa];
    let mut any_edge = false;
    for &u in post.iter().rev() {
        if dir_ch[u].is_empty() {
            if u < n_taxa {
                sub_lvs[u].push(u);
            }
        } else {
            let mut lvs = Vec::new();
            for &(c, bl) in &dir_ch[u] {
                let cl = &sub_lvs[c];
                if !cl.is_empty() && bl > 0.0 {
                    any_edge = true;
                    for &la in cl {
                        for &lb in cl {
                            sigma[la * n_taxa + lb] += bl;
                        }
                    }
                }
                lvs.extend_from_slice(cl);
            }
            sub_lvs[u] = lvs;
        }
    }

    if !any_edge {
        let mut eye = vec![0.0f64; n_taxa * n_taxa];
        for i in 0..n_taxa {
            eye[i * n_taxa + i] = 1e-4;
        }
        return eye;
    }
    for i in 0..n_taxa {
        for j in (i + 1)..n_taxa {
            let sym = 0.5 * (sigma[i * n_taxa + j] + sigma[j * n_taxa + i]);
            sigma[i * n_taxa + j] = sym;
            sigma[j * n_taxa + i] = sym;
        }
    }
    sigma
}

pub fn compute_site_acl_tree_weights(
    dist_mat: &[f64],
    valid_lxn: &[bool],
    l_sites: usize,
    n_taxa: usize,
    eps_rel: f64,
    enc_codons_lxn: Option<&[i64]>,
) -> Vec<f64> {
    if n_taxa == 0 {
        return Vec::new();
    }
    if n_taxa == 1 {
        return valid_lxn.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect();
    }

    let mut v_reg = build_midpoint_nj_covariance(dist_mat, n_taxa, enc_codons_lxn, l_sites);
    let diag_sum: f64 = (0..n_taxa).map(|a| v_reg[a * n_taxa + a]).sum();
    let diag_mean = (diag_sum / (n_taxa as f64)).max(1e-4);
    let reg = eps_rel * diag_mean;
    for a in 0..n_taxa {
        v_reg[a * n_taxa + a] += reg;
    }

    let mut out = vec![0.0f64; l_sites * n_taxa];
    let mut cache: std::collections::HashMap<Vec<u8>, Vec<f64>> = std::collections::HashMap::new();
    for i in 0..l_sites {
        let row = &valid_lxn[i * n_taxa..(i + 1) * n_taxa];
        let key: Vec<u8> = row.iter().map(|&b| u8::from(b)).collect();
        if let Some(cached) = cache.get(&key) {
            out[i * n_taxa..(i + 1) * n_taxa].copy_from_slice(cached);
            continue;
        }
        let idx: Vec<usize> = (0..n_taxa).filter(|&t| row[t]).collect();
        let mut w_full = vec![0.0f64; n_taxa];
        if idx.is_empty() {
            w_full.fill(1.0 / (n_taxa as f64));
        } else if idx.len() == 1 {
            w_full[idx[0]] = 1.0;
        } else {
            let m = idx.len();
            let mut v_sub = vec![0.0f64; m * m];
            for (r, &tr) in idx.iter().enumerate() {
                for (c, &tc) in idx.iter().enumerate() {
                    v_sub[r * m + c] = v_reg[tr * n_taxa + tc];
                }
            }
            let ones = vec![1.0f64; m];
            let mut raw = solve_spd_f64(&v_sub, &ones, m).unwrap_or_else(|| vec![1.0; m]);
            let mut s = 0.0f64;
            for v in &mut raw {
                if *v < 0.0 {
                    *v = 0.0;
                }
                s += *v;
            }
            if s <= 1e-15 {
                let u = 1.0 / (m as f64);
                for &ti in &idx {
                    w_full[ti] = u;
                }
            } else {
                for (r, &ti) in idx.iter().enumerate() {
                    w_full[ti] = raw[r] / s;
                }
            }
        }
        out[i * n_taxa..(i + 1) * n_taxa].copy_from_slice(&w_full);
        cache.insert(key, w_full);
    }
    out
}

pub fn compute_invariant_mds_coordinates(
    dist_mat: &[f64],
    n_taxa: usize,
    enc_codons_lxn: Option<&[i64]>,
    n_sites: usize,
    n_components: usize,
) -> Vec<f32> {
    if n_taxa <= 1 {
        return vec![0.0f32; n_taxa * n_components];
    }
    let mut keys: Vec<(i64, u64, usize)> = Vec::with_capacity(n_taxa);
    let mut col_buf = vec![0i64; n_sites];
    for i in 0..n_taxa {
        let tot: f64 = (0..n_taxa).map(|j| dist_mat[i * n_taxa + j]).sum();
        let h = if let Some(ec) = enc_codons_lxn {
            for s in 0..n_sites {
                col_buf[s] = ec[s * n_taxa + i];
            }
            det_seq_key(&col_buf)
        } else {
            let mut row: Vec<i64> = (0..n_taxa).map(|j| round8(dist_mat[i * n_taxa + j])).collect();
            row.sort_unstable();
            det_seq_key(&row)
        };
        keys.push((round8(tot), h, i));
    }
    keys.sort_unstable();
    let order: Vec<usize> = keys.iter().map(|x| x.2).collect();
    let mut inv_order = vec![0usize; n_taxa];
    for (ci, &oi) in order.iter().enumerate() {
        inv_order[oi] = ci;
    }

    // Center -0.5 * H * (Dc^2) * H
    let mut d2 = vec![0.0f64; n_taxa * n_taxa];
    let mut row_mean = vec![0.0f64; n_taxa];
    let mut grand_sum = 0.0f64;
    for i in 0..n_taxa {
        for j in 0..n_taxa {
            let v = dist_mat[order[i] * n_taxa + order[j]];
            let vv = v * v;
            d2[i * n_taxa + j] = vv;
            row_mean[i] += vv;
            grand_sum += vv;
        }
        row_mean[i] /= n_taxa as f64;
    }
    let grand_mean = grand_sum / ((n_taxa * n_taxa) as f64);
    let mut b_mat = vec![0.0f64; n_taxa * n_taxa];
    for i in 0..n_taxa {
        for j in 0..=i {
            let val = -0.5 * (d2[i * n_taxa + j] - row_mean[i] - row_mean[j] + grand_mean);
            b_mat[i * n_taxa + j] = val;
            b_mat[j * n_taxa + i] = val;
        }
    }

    let (evals_asc, evecs_asc) = eigh_sym_f64(&b_mat, n_taxa);
    let k_take = n_components.min(n_taxa);
    let mut coords_c = vec![0.0f64; n_taxa * n_components];
    for j in 0..k_take {
        let eig_col = n_taxa - 1 - j;
        let lam = evals_asc[eig_col].max(0.0).sqrt();
        let mut skew = 0.0f64;
        let mut max_abs = -1.0f64;
        let mut max_val = 0.0f64;
        for i in 0..n_taxa {
            let cval = evecs_asc[i * n_taxa + eig_col] * lam;
            coords_c[i * n_components + j] = cval;
            skew += cval * cval * cval;
            if cval.abs() > max_abs {
                max_abs = cval.abs();
                max_val = cval;
            }
        }
        let flip = if skew.abs() > 1e-10 { skew < 0.0 } else { max_val < 0.0 };
        if flip {
            for i in 0..n_taxa {
                coords_c[i * n_components + j] = -coords_c[i * n_components + j];
            }
        }
    }

    let mut out = vec![0.0f32; n_taxa * n_components];
    for orig in 0..n_taxa {
        let ci = inv_order[orig];
        for j in 0..n_components {
            out[orig * n_components + j] = coords_c[ci * n_components + j] as f32;
        }
    }
    out
}

pub fn whiten_mat(dist_mat: &[f64], n_taxa: usize, eps_rel: f64) -> Vec<f32> {
    if n_taxa == 0 {
        return Vec::new();
    }
    let mut row_mean = vec![0.0f64; n_taxa];
    let mut grand_sum = 0.0f64;
    for i in 0..n_taxa {
        for j in 0..n_taxa {
            let d = dist_mat[i * n_taxa + j];
            row_mean[i] += d;
            grand_sum += d;
        }
        row_mean[i] /= n_taxa as f64;
    }
    let grand_mean = grand_sum / ((n_taxa * n_taxa) as f64);
    let mut v = vec![0.0f64; n_taxa * n_taxa];
    for i in 0..n_taxa {
        for j in 0..=i {
            let val = -0.5 * (dist_mat[i * n_taxa + j] - row_mean[i] - row_mean[j] + grand_mean);
            v[i * n_taxa + j] = val;
            v[j * n_taxa + i] = val;
        }
    }
    let (evals, evecs) = eigh_sym_f64(&v, n_taxa);
    let mut mean_ev = 0.0f64;
    for &ev in &evals {
        mean_ev += ev.max(0.0);
    }
    mean_ev /= n_taxa as f64;
    let eps = eps_rel * mean_ev.max(1e-4);
    let inv_sqrt: Vec<f64> = evals.iter().map(|&ev| 1.0 / (ev.max(0.0) + eps).sqrt()).collect();

    let mut w = vec![0.0f32; n_taxa * n_taxa];
    for i in 0..n_taxa {
        for j in 0..=i {
            let mut sum = 0.0f64;
            for k in 0..n_taxa {
                sum += evecs[i * n_taxa + k] * inv_sqrt[k] * evecs[j * n_taxa + k];
            }
            let f = sum as f32;
            w[i * n_taxa + j] = f;
            w[j * n_taxa + i] = f;
        }
    }
    w
}

pub fn apc_correct(s: &[f32], l_sites: usize) -> Vec<f32> {
    if l_sites == 0 {
        return Vec::new();
    }
    let mut out = s.to_vec();
    for i in 0..l_sites {
        out[i * l_sites + i] = 0.0;
    }
    let mut row_m = vec![0.0f64; l_sites];
    let mut tot = 0.0f64;
    for i in 0..l_sites {
        let mut r = 0.0f64;
        for j in 0..l_sites {
            r += out[i * l_sites + j] as f64;
        }
        row_m[i] = r / (l_sites as f64);
        tot += r;
    }
    let tot_m = (tot / ((l_sites * l_sites) as f64)).max(1e-8);
    for i in 0..l_sites {
        for j in 0..l_sites {
            if i == j {
                out[i * l_sites + j] = 0.0;
            } else {
                out[i * l_sites + j] = (out[i * l_sites + j] as f64 - (row_m[i] * row_m[j]) / tot_m) as f32;
            }
        }
    }
    out
}

pub fn zscore_long_range(s: &[f32], l_sites: usize) -> Vec<f32> {
    if l_sites < 2 {
        return vec![0.0f32; l_sites * l_sites];
    }
    let mut vals = Vec::new();
    let use_sep5 = l_sites >= 6;
    for i in 0..l_sites {
        for j in (i + 1)..l_sites {
            if !use_sep5 || (j - i) >= 5 {
                vals.push(s[i * l_sites + j] as f64);
            }
        }
    }
    if vals.is_empty() {
        for i in 0..l_sites {
            for j in (i + 1)..l_sites {
                vals.push(s[i * l_sites + j] as f64);
            }
        }
    }
    let n = vals.len().max(1) as f64;
    let mu = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - mu) * (v - mu)).sum::<f64>() / n;
    let sd = var.sqrt().max(1e-6);

    let mut z = vec![0.0f32; l_sites * l_sites];
    for i in 0..l_sites {
        for j in (i + 1)..l_sites {
            let sym = 0.5 * ((s[i * l_sites + j] as f64) + (s[j * l_sites + i] as f64));
            let zv = ((sym - mu) / sd) as f32;
            z[i * l_sites + j] = zv;
            z[j * n_or_l(l_sites) + i] = zv;
        }
    }
    z
}

#[inline]
fn n_or_l(l: usize) -> usize {
    l
}

pub fn phylo_coevo_matrix(enc_aas_lxn: &[i64], l_sites: usize, n_taxa: usize, w_mat: &[f32]) -> Vec<f32> {
    if l_sites < 2 || n_taxa == 0 {
        return vec![0.0f32; l_sites * l_sites];
    }
    // xw_n has shape [L, N*20] normalized per site
    let dim_n = n_taxa * 20;
    let mut xw_n = vec![0.0f32; l_sites * dim_n];
    let mut x = vec![0.0f32; dim_n];
    for l in 0..l_sites {
        x.fill(0.0);
        let mut mean = [0.0f32; 20];
        let mut cnt = 0usize;
        for t in 0..n_taxa {
            let a = enc_aas_lxn[l * n_taxa + t];
            if a >= 0 && a < 20 {
                let au = a as usize;
                x[t * 20 + au] = 1.0;
                mean[au] += 1.0;
                cnt += 1;
            }
        }
        let inv_cnt = 1.0f32 / (cnt.max(1) as f32);
        for a in 0..20 {
            mean[a] *= inv_cnt;
        }
        for t in 0..n_taxa {
            let valid = enc_aas_lxn[l * n_taxa + t] >= 0 && enc_aas_lxn[l * n_taxa + t] < 20;
            for a in 0..20 {
                x[t * 20 + a] = if valid { x[t * 20 + a] - mean[a] } else { 0.0 };
            }
        }
        let mut nrm_sq = 0.0f32;
        let out_slice = &mut xw_n[l * dim_n..(l + 1) * dim_n];
        for t in 0..n_taxa {
            for u in 0..n_taxa {
                let wt = w_mat[t * n_taxa + u];
                if wt == 0.0 {
                    continue;
                }
                for a in 0..20 {
                    out_slice[t * 20 + a] += wt * x[u * 20 + a];
                }
            }
        }
        for &v in out_slice.iter() {
            nrm_sq += v * v;
        }
        let nrm = nrm_sq.sqrt();
        if nrm > 1e-3 {
            let inv = 1.0 / nrm;
            for v in out_slice.iter_mut() {
                *v *= inv;
            }
        } else {
            out_slice.fill(0.0);
        }
    }

    // s[l1, l2] = Frobenius norm of sum_a xw[l1, t, a] * xw[l2, u, a]
    // Using identity: ||X_l1^T X_l2||_F^2 = Tr((X_l1 X_l1^T)(X_l2 X_l2^T)) where G_l = [20, 20] symmetric matrix!
    // Wait: X_l is [N, 20], so sum_{t,u} (sum_a X_l1[t,a] X_l2[u,a])^2 = sum_{a,b} (X_l1^T X_l1)[a,b] * (X_l2^T X_l2)[a,b]!
    // That reduces O(L^2 * N^2) to O(L * N * 400 + L^2 * 400) — instant even at huge N!
    let mut gram = vec![0.0f32; l_sites * 400];
    for l in 0..l_sites {
        let xl = &xw_n[l * dim_n..(l + 1) * dim_n];
        let gl = &mut gram[l * 400..(l + 1) * 400];
        for t in 0..n_taxa {
            let row = &xl[t * 20..(t + 1) * 20];
            for a in 0..20 {
                let va = row[a];
                if va == 0.0 {
                    continue;
                }
                for b in 0..20 {
                    gl[a * 20 + b] += va * row[b];
                }
            }
        }
    }

    let mut s = vec![0.0f32; l_sites * l_sites];
    for i in 0..l_sites {
        let gi = &gram[i * 400..(i + 1) * 400];
        for j in (i + 1)..l_sites {
            let gj = &gram[j * 400..(j + 1) * 400];
            let mut dot = 0.0f32;
            for k in 0..400 {
                dot += gi[k] * gj[k];
            }
            let val = (dot.max(0.0) + 1e-12).sqrt();
            s[i * l_sites + j] = val;
            s[j * l_sites + i] = val;
        }
    }
    let apc = apc_correct(&s, l_sites);
    zscore_long_range(&apc, l_sites)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midpoint_nj_acl_is_psd_equivariant_and_well_conditioned() {
        // Asymmetric 4-taxon tree + duplicate-taxon edge case
        let d4 = [
            0.0, 0.1, 0.4, 0.5,
            0.1, 0.0, 0.42, 0.52,
            0.4, 0.42, 0.0, 0.2,
            0.5, 0.52, 0.2, 0.0,
        ];
        let cod = [0i64, 1, 2, 3, 4, 5, 6, 7];
        let valid = [true, true, true, true, true, false, true, true];
        let sigma = build_midpoint_nj_covariance(&d4, 4, Some(&cod), 2);
        for i in 0..4 {
            assert!(sigma[i * 4 + i] > 0.0, "diagonal entry {} must be positive", i);
            for j in 0..4 {
                assert!((sigma[i * 4 + j] - sigma[j * 4 + i]).abs() < 1e-13);
            }
        }
        let w = compute_site_acl_tree_weights(&d4, &valid, 2, 4, 0.02, Some(&cod));
        let neff0: f64 = 1.0 / (0..4).map(|k| w[k] * w[k]).sum::<f64>();
        assert!(neff0 > 2.5, "K=4 N_eff should be > 2.5, got {}", neff0);

        // Permutation equivariance with perm = [2, 0, 3, 1]
        let perm = [2usize, 0, 3, 1];
        let mut d_p = [0.0f64; 16];
        let mut cod_p = [0i64; 8];
        let mut val_p = [false; 8];
        for i in 0..4 {
            for j in 0..4 {
                d_p[i * 4 + j] = d4[perm[i] * 4 + perm[j]];
            }
        }
        for s in 0..2 {
            for t in 0..4 {
                cod_p[s * 4 + t] = cod[s * 4 + perm[t]];
                val_p[s * 4 + t] = valid[s * 4 + perm[t]];
            }
        }
        let wp = compute_site_acl_tree_weights(&d_p, &val_p, 2, 4, 0.02, Some(&cod_p));
        for s in 0..2 {
            for t in 0..4 {
                assert!((wp[s * 4 + t] - w[s * 4 + perm[t]]).abs() < 1e-12);
            }
        }

        // Exact cross-language parity with Python primitives.py on TPK1 K=4 medoids
        let tpk1_d = [
            0.0, 0.360148, 0.294942, 0.293426,
            0.360148, 0.0, 0.573204, 0.571688,
            0.294942, 0.573204, 0.0, 0.391234,
            0.293426, 0.571688, 0.391234, 0.0,
        ];
        let tpk1_expected = [0.62896201764766, 0.18923068041032, 0.09055960123211, 0.0912477007099];
        let tpk1_w = compute_site_acl_tree_weights(&tpk1_d, &[true; 4], 1, 4, 0.02, None);
        for k in 0..4 {
            assert!((tpk1_w[k] - tpk1_expected[k]).abs() < 1e-12, "TPK1 K=4 parity mismatch at {}: {} vs {}", k, tpk1_w[k], tpk1_expected[k]);
        }
    }
}
