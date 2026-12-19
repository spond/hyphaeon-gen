use serde::Deserialize;
use std::collections::HashMap;

const HGW_MAGIC: &[u8; 8] = b"HGW1\x00\x00\x00\x00";

#[derive(Clone, Debug, Deserialize)]
pub struct CalibParams {
    pub kappa_0: f64,
    pub delta_2h: f64,
    pub delta_3h: f64,
    pub beta_0: f64,
    pub c_tree: f64,
    pub c_0: f64,
    pub omega_0: f64,
    pub m_max: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct R4Config {
    pub in_dim: usize,
    pub node_dim: usize,
    pub edge_feat_dim: usize,
    pub rank: usize,
    pub rho_hidden: usize,
    pub rho_min: f32,
    pub rho_max: f32,
    pub k_esm_lr: usize,
    pub k_coevo_lr: usize,
    pub coevo_z_min: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BlindEbConfig {
    pub alpha_floor: f64,
    pub alpha_span: f64,
    pub kappa_eb: f64,
    pub degree_damp: f64,
    pub degree_scale: f64,
    pub depth_weight: f64,
    pub depth_offset: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct TensorManifestEntry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

#[derive(Clone, Debug, Deserialize)]
struct HgwHeader {
    format: String,
    tier: String,
    calib: CalibParams,
    r4_cfg: R4Config,
    blind_eb: BlindEbConfig,
    tensors: Vec<TensorManifestEntry>,
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct HgwModelWeights {
    pub tier: String,
    pub calib: CalibParams,
    pub r4_cfg: R4Config,
    pub blind_eb: BlindEbConfig,
    pub tensors: HashMap<String, Tensor>,
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal IEEE 754 binary16
        let mut e = 127 - 14;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        let mant = (f & 0x03FF) << 13;
        return f32::from_bits(sign | (e << 23) | mant);
    }
    if exp == 0x1F {
        let nan_inf = 0x7F80_0000 | (frac << 13);
        return f32::from_bits(sign | nan_inf);
    }
    let e32 = (exp + 127 - 15) << 23;
    let m32 = frac << 13;
    f32::from_bits(sign | e32 | m32)
}

impl HgwModelWeights {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err("HGW file too short.".to_string());
        }
        if &bytes[..8] != HGW_MAGIC {
            return Err("Invalid HGW magic header (expected HGW1).".to_string());
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if bytes.len() < 12 + header_len {
            return Err("Truncated HGW header JSON.".to_string());
        }
        let header: HgwHeader = serde_json::from_slice(&bytes[12..12 + header_len])
            .map_err(|e| format!("Failed parsing HGW header JSON: {e}"))?;
        if header.format != "HYPHAEON_WASM_V1" {
            return Err(format!("Unsupported HGW format: {}", header.format));
        }
        let payload = &bytes[12 + header_len..];
        let mut tensors = HashMap::with_capacity(header.tensors.len());
        for entry in header.tensors {
            let end = entry
                .offset
                .checked_add(entry.nbytes)
                .ok_or_else(|| format!("Tensor offset overflow for {}", entry.name))?;
            if end > payload.len() {
                return Err(format!("Tensor {} extends past EOF", entry.name));
            }
            let slice = &payload[entry.offset..end];
            let numel: usize = entry.shape.iter().copied().product::<usize>().max(1);
            let data = match entry.dtype.as_str() {
                "f32" => {
                    if slice.len() != numel * 4 {
                        return Err(format!("Byte size mismatch for f32 tensor {}", entry.name));
                    }
                    let mut out = Vec::with_capacity(numel);
                    for c in slice.chunks_exact(4) {
                        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    out
                }
                "f16" => {
                    if slice.len() != numel * 2 {
                        return Err(format!("Byte size mismatch for f16 tensor {}", entry.name));
                    }
                    let mut out = Vec::with_capacity(numel);
                    for c in slice.chunks_exact(2) {
                        out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                    }
                    out
                }
                other => return Err(format!("Unsupported tensor dtype '{other}' in {}", entry.name)),
            };
            tensors.insert(
                entry.name,
                Tensor {
                    shape: entry.shape,
                    data,
                },
            );
        }
        Ok(Self {
            tier: header.tier,
            calib: header.calib,
            r4_cfg: header.r4_cfg,
            blind_eb: header.blind_eb,
            tensors,
        })
    }

    pub fn get(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{}' in HGW weights", name))
    }
}
