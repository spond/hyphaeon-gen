pub mod hgw;
pub mod linalg;
pub mod markov;
pub mod neural;
pub mod pipeline;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

pub use pipeline::WorkbenchState;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct WasmHyphAeonWorkbench {
    state: WorkbenchState,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl WasmHyphAeonWorkbench {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            state: WorkbenchState::new(),
        }
    }

    pub fn load_weights(&mut self, tier: &str, hgw_bytes: &[u8]) -> Result<String, JsValue> {
        self.state
            .load_weights(tier, hgw_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn prepare_cohort(
        &mut self,
        fasta_text: &str,
        optional_newick: &str,
        force_squint: bool,
    ) -> Result<String, JsValue> {
        self.state
            .prepare_cohort(fasta_text, optional_newick, force_squint)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn infer_landscape(
        &mut self,
        medoid_logp_f32: &[f32],
        medoid_contacts_f32: &[f32],
        medoid_lens: &[u32],
        params_json: &str,
    ) -> Result<String, JsValue> {
        self.state
            .infer_landscape(medoid_logp_f32, medoid_contacts_f32, medoid_lens, params_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn infer_landscape_from_k4_cache(
        &mut self,
        k4_json: &str,
        params_json: &str,
    ) -> Result<String, JsValue> {
        self.state
            .infer_landscape_from_k4_cache(k4_json, params_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn recompute_ribbon(&mut self, params_json: &str) -> Result<String, JsValue> {
        self.state
            .recompute_ribbon(params_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn inspect_site(&self, site_idx: usize, readout_mode: &str) -> Result<String, JsValue> {
        self.state
            .inspect_site(site_idx, readout_mode)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn inspect_contact(&self, edge_idx: usize) -> Result<String, JsValue> {
        self.state
            .inspect_contact(edge_idx)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn score_variants(
        &self,
        mutations_csv: &str,
        focal_taxon: &str,
        carrier_taxon: &str,
        readout_mode: &str,
    ) -> Result<String, JsValue> {
        self.state
            .score_variants(mutations_csv, focal_taxon, carrier_taxon, readout_mode)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn generate_homologs(
        &self,
        n_seqs: usize,
        branch_t: f64,
        use_equilibrium: bool,
        enable_rung6: bool,
        seed: u64,
    ) -> Result<String, JsValue> {
        self.state
            .generate_homologs(n_seqs, branch_t, use_equilibrium, enable_rung6, seed)
            .map_err(|e| JsValue::from_str(&e))
    }
}
