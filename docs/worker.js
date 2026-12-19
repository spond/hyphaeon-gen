import initWasm, { WasmHyphAeonWorkbench } from './pkg/hyphaeon_wasm.js';

const CACHE_NAME = 'hyphaeon-gen-v1';
const ORT_VERSION = '1.20.1';
const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

const TIER_SPECS = {
  '35m': {
    label: 'ESM-2 35M INT8',
    hgwUrl: './weights/hyphaeon_r3r4_35m.hgw',
    onnxUrl: 'https://huggingface.co/sergeilkp/hyphaeon-gen/resolve/main/onnx/esm2_t12_35m_int8.onnx',
    approxMb: 36,
  },
  '150m': {
    label: 'ESM-2 150M INT8',
    hgwUrl: './weights/hyphaeon_r3r4_150m.hgw',
    onnxUrl: 'https://huggingface.co/sergeilkp/hyphaeon-gen/resolve/main/onnx/esm2_t30_150m_int8.onnx',
    approxMb: 155,
  },
  '650m': {
    label: 'ESM-2 650M INT8',
    hgwUrl: './weights/hyphaeon_r3r4_650m.hgw',
    onnxUrl: 'https://huggingface.co/sergeilkp/hyphaeon-gen/resolve/main/onnx/esm2_t33_650m_int8.onnx',
    approxMb: 660,
  },
};

// Exact fair-esm Alphabet.from_architecture("ESM-1b") token indices
const ESM2_TOK_TO_IDX = {
  '<cls>': 0,
  '<pad>': 1,
  '<eos>': 2,
  '<unk>': 3,
  L: 4,
  A: 5,
  G: 6,
  V: 7,
  S: 8,
  E: 9,
  R: 10,
  T: 11,
  I: 12,
  D: 13,
  P: 14,
  K: 15,
  Q: 16,
  N: 17,
  F: 18,
  Y: 19,
  M: 20,
  H: 21,
  W: 22,
  C: 23,
  X: 24,
  B: 25,
  U: 26,
  Z: 27,
  O: 28,
  '.': 29,
  '-': 30,
  '<null_1>': 31,
  '<mask>': 32,
};

let wasmReady = false;
let wb = null;
let loadedHgwTier = null;
const hgwBytesCache = new Map();
const ortSessions = new Map();
let ortModule = null;
let activeBackend = 'pending';
let webgpuAvailable = false;

function emitProgress(requestId, phase, pct, detail) {
  self.postMessage({
    type: 'progress',
    id: requestId,
    phase,
    pct: Math.max(0, Math.min(100, Math.round(pct))),
    detail,
  });
}

async function detectWebGPU() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return !!adapter;
  } catch {
    return false;
  }
}

async function fetchWithCache(url, kind, tier, requestId) {
  let cache = null;
  try {
    if ('caches' in self) {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        return { bytes: buf, fromCache: true };
      }
    }
  } catch {
    cache = null;
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  const totalHeader = resp.headers.get('content-length');
  const total = totalHeader ? parseInt(totalHeader, 10) : 0;

  if (!resp.body || !resp.body.getReader) {
    const ab = await resp.arrayBuffer();
    const bytes = new Uint8Array(ab);
    if (cache) {
      try {
        await cache.put(url, new Response(bytes.slice().buffer));
      } catch {}
    }
    return { bytes, fromCache: false };
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastEmit = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit > 80 || (total > 0 && loaded >= total)) {
      const pct = total > 0 ? (loaded / total) * 100 : 50;
      const mbLoaded = (loaded / 1048576).toFixed(1);
      const mbTotal = total > 0 ? ` / ${(total / 1048576).toFixed(1)} MB` : ' MB';
      emitProgress(requestId, `Downloading ${kind} (${tier.toUpperCase()})`, pct, `${mbLoaded}${mbTotal}`);
      lastEmit = now;
    }
  }

  const bytes = new Uint8Array(loaded);
  let off = 0;
  for (const ch of chunks) {
    bytes.set(ch, off);
    off += ch.byteLength;
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(bytes.buffer.slice(0), {
          headers: { 'content-type': 'application/octet-stream', 'content-length': String(bytes.byteLength) },
        }),
      );
    } catch {}
  }

  return { bytes, fromCache: false };
}

async function ensureWasmInit() {
  if (wasmReady && wb) return;
  await initWasm();
  wb = new WasmHyphAeonWorkbench();
  webgpuAvailable = await detectWebGPU();
  wasmReady = true;
}

async function ensureHgwLoaded(tier, requestId) {
  await ensureWasmInit();
  const spec = TIER_SPECS[tier] || TIER_SPECS['150m'];
  if (loadedHgwTier === tier) {
    return { tier, fromCache: true };
  }
  let bytes = hgwBytesCache.get(tier);
  let fromCache = true;
  if (!bytes) {
    emitProgress(requestId, 'Weights', 10, `Loading ${spec.hgwUrl}`);
    const fetched = await fetchWithCache(spec.hgwUrl, 'Rung 3+4 head', tier, requestId);
    bytes = fetched.bytes;
    fromCache = fetched.fromCache;
    hgwBytesCache.set(tier, bytes);
  }
  const resJson = wb.load_weights(tier, bytes);
  loadedHgwTier = tier;
  return { ...JSON.parse(resJson), fromCache };
}

async function ensureOrtModule() {
  if (ortModule) return ortModule;
  try {
    ortModule = await import(`${ORT_CDN_BASE}ort.webgpu.min.mjs`);
  } catch {
    ortModule = await import(`${ORT_CDN_BASE}ort.min.mjs`);
  }
  if (ortModule.env && ortModule.env.wasm) {
    ortModule.env.wasm.wasmPaths = ORT_CDN_BASE;
    ortModule.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 2)
      : 1;
    ortModule.env.wasm.proxy = false;
  }
  return ortModule;
}

async function ensureOrtSession(tier, requestId) {
  if (ortSessions.has(tier)) {
    return ortSessions.get(tier);
  }
  const spec = TIER_SPECS[tier] || TIER_SPECS['150m'];
  const ort = await ensureOrtModule();
  emitProgress(requestId, `Fetching ${spec.label}`, 15, `Checking cache (~${spec.approxMb} MB)...`);
  const { bytes, fromCache } = await fetchWithCache(spec.onnxUrl, 'ESM-2 ONNX', tier, requestId);

  emitProgress(requestId, `Compiling ${spec.label}`, 92, 'Initializing ONNX Runtime execution provider...');
  const providers = webgpuAvailable ? ['webgpu', 'wasm'] : ['wasm'];
  let session = null;
  let usedEp = 'wasm';
  for (const ep of providers) {
    try {
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: [ep],
        graphOptimizationLevel: 'all',
      });
      usedEp = ep;
      break;
    } catch {
      session = null;
    }
  }
  if (!session) {
    session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    usedEp = 'wasm';
  }
  activeBackend = usedEp;
  const entry = { session, ort, backend: usedEp, fromCache };
  ortSessions.set(tier, entry);
  return entry;
}

function encodeEsmTokens(aaSeq, maskOffset = -1, maskStride = 9) {
  const tokens = new BigInt64Array(aaSeq.length + 2);
  tokens[0] = BigInt(ESM2_TOK_TO_IDX['<cls>']);
  for (let i = 0; i < aaSeq.length; i++) {
    if (maskOffset >= 0 && i % maskStride === maskOffset) {
      tokens[i + 1] = BigInt(ESM2_TOK_TO_IDX['<mask>']);
    } else {
      const ch = aaSeq[i].toUpperCase();
      tokens[i + 1] = BigInt(ESM2_TOK_TO_IDX[ch] ?? ESM2_TOK_TO_IDX['X']);
    }
  }
  tokens[aaSeq.length + 1] = BigInt(ESM2_TOK_TO_IDX['<eos>']);
  return tokens;
}

async function runEsm2OnMedoids(medoidSeqs, tier, passMode, requestId) {
  const { session, ort, backend, fromCache } = await ensureOrtSession(tier, requestId);
  const kMed = medoidSeqs.length;
  const totalPasses = passMode === '10pass' ? kMed * 10 : kMed;
  let donePasses = 0;

  let totalLogpLen = 0;
  let totalContactsLen = 0;
  const medLens = new Uint32Array(kMed);
  for (let k = 0; k < kMed; k++) {
    const lk = medoidSeqs[k].length;
    medLens[k] = lk;
    totalLogpLen += lk * 20;
    totalContactsLen += lk * lk;
  }

  const allLogp = new Float32Array(totalLogpLen);
  const allContacts = new Float32Array(totalContactsLen);
  let lpOff = 0;
  let cOff = 0;

  for (let k = 0; k < kMed; k++) {
    const seq = medoidSeqs[k];
    const lk = seq.length;
    const seqLen = lk + 2;

    // Unmasked pass (provides both direct logprobs in 4-pass mode and full L x L contacts)
    emitProgress(
      requestId,
      `ESM-2 (${tier.toUpperCase()})`,
      (donePasses / Math.max(1, totalPasses)) * 100,
      `Medoid ${k + 1}/${kMed} (${lk} residues, ${backend.toUpperCase()})`,
    );
    const ids = encodeEsmTokens(seq, -1, 9);
    const inputTensor = new ort.Tensor('int64', ids, [1, seqLen]);
    const outputs = await session.run({ input_ids: inputTensor });
    const lpData = outputs.aa_logprobs.data; // [1, lk+2, 20]
    const cData = outputs.contacts.data; // [1, lk, lk]

    // Copy residues 1..lk into allLogp
    const lpView = new Float32Array(lk * 20);
    lpView.set(lpData.subarray(20, (lk + 1) * 20));
    allContacts.set(cData.subarray(0, lk * lk), cOff);
    donePasses += 1;

    if (passMode === '10pass') {
      const stride = 9;
      for (let off = 0; off < stride; off++) {
        emitProgress(
          requestId,
          `ESM-2 10-pass (${tier.toUpperCase()})`,
          (donePasses / totalPasses) * 100,
          `Medoid ${k + 1}/${kMed} strided mask ${off + 1}/${stride}`,
        );
        const mIds = encodeEsmTokens(seq, off, stride);
        const mTensor = new ort.Tensor('int64', mIds, [1, seqLen]);
        const mOut = await session.run({ input_ids: mTensor });
        const mLp = mOut.aa_logprobs.data;
        for (let pos = off; pos < lk; pos += stride) {
          const srcBase = (pos + 1) * 20;
          const dstBase = pos * 20;
          for (let a = 0; a < 20; a++) {
            lpView[dstBase + a] = mLp[srcBase + a];
          }
        }
        donePasses += 1;
      }
    }

    allLogp.set(lpView, lpOff);
    lpOff += lk * 20;
    cOff += lk * lk;
  }

  return {
    medoidLogpF32: allLogp,
    medoidContactsF32: allContacts,
    medoidLens: medLens,
    backend,
    onnxFromCache: fromCache,
  };
}

async function handleRequest(msg) {
  const { id, action, payload = {} } = msg;
  const t0 = performance.now();

  if (action === 'init') {
    await ensureWasmInit();
    return {
      ready: true,
      webgpuAvailable,
      activeBackend,
      tiers: TIER_SPECS,
    };
  }

  if (action === 'cache_status') {
    const entries = [];
    if ('caches' in self) {
      try {
        const cache = await caches.open(CACHE_NAME);
        const reqs = await cache.keys();
        for (const r of reqs) {
          const resp = await cache.match(r);
          const cl = resp ? resp.headers.get('content-length') : null;
          entries.push({ url: r.url, bytes: cl ? parseInt(cl, 10) : 0 });
        }
      } catch {}
    }
    return { entries, loadedHgwTier, activeBackend, webgpuAvailable };
  }

  if (action === 'clear_cache') {
    if ('caches' in self) {
      await caches.delete(CACHE_NAME);
    }
    hgwBytesCache.clear();
    ortSessions.clear();
    loadedHgwTier = null;
    return { cleared: true };
  }

  if (action === 'load_pack') {
    const tier = payload.tier || '150m';
    const passMode = payload.passMode || '4pass';
    const paramsJson = JSON.stringify(payload.params || {});
    emitProgress(id, 'Cohort Pack', 5, `Loading ${payload.packUrl}`);
    const resp = await fetch(payload.packUrl);
    if (!resp.ok) throw new Error(`Failed loading pack ${payload.packUrl}: HTTP ${resp.status}`);
    const pack = await resp.json();

    const useCacheK4 = !payload.forceLiveOnnx && !!pack.k4_cache;
    const effectiveTier = useCacheK4 ? '650m' : tier;
    await ensureHgwLoaded(effectiveTier, id);

    emitProgress(id, 'Phylogeny & Codon Model', 30, 'Fitting Rung 0 (CF3x4) & Rung 1 (FEL)...');
    const fastaText = pack.fasta || pack.aligned_fasta || pack.raw_fasta || '';
    const forceSquint = !!(pack.force_squint || (pack.meta && pack.meta.unaligned));
    const cohort = JSON.parse(wb.prepare_cohort(fastaText, pack.newick || '', forceSquint));

    let landscape;
    let sourceTag;
    if (useCacheK4) {
      emitProgress(id, 'HyphAeon-Gen Rung 3+4', 75, 'Evaluating Felsenstein tree updating + Sparse-J...');
      landscape = JSON.parse(wb.infer_landscape_from_k4_cache(JSON.stringify(pack.k4_cache), paramsJson));
      sourceTag = 'precomputed_650m_k4';
      activeBackend = 'wasm (cached 650M K4)';
    } else {
      const esmRes = await runEsm2OnMedoids(cohort.medoid_seqs, effectiveTier, passMode, id);
      emitProgress(id, 'HyphAeon-Gen Rung 3+4', 92, 'Running Felsenstein tree updating + Sparse-J...');
      landscape = JSON.parse(
        wb.infer_landscape(esmRes.medoidLogpF32, esmRes.medoidContactsF32, esmRes.medoidLens, paramsJson),
      );
      sourceTag = `live_${effectiveTier}_${esmRes.backend}_${passMode}`;
      activeBackend = `${esmRes.backend} (${effectiveTier.toUpperCase()})`;
    }

    return {
      packMeta: {
        name: pack.title || pack.name || 'Dataset',
        description: pack.subtitle || pack.description || '',
        highlights: pack.highlights || [],
        hasPrecomputedK4: !!pack.k4_cache,
      },
      cohort,
      landscape,
      sourceTag,
      activeBackend,
      latencyMs: Math.round(performance.now() - t0),
    };
  }

  if (action === 'run_custom') {
    const tier = payload.tier || '150m';
    const passMode = payload.passMode || '4pass';
    const paramsJson = JSON.stringify(payload.params || {});
    await ensureHgwLoaded(tier, id);

    emitProgress(
      id,
      payload.forceSquint ? 'SQUINT + BUSHWHACKER' : 'Cohort Preparation',
      15,
      'Running coding alignment QC, tree induction & Rung 0/1...',
    );
    const cohort = JSON.parse(
      wb.prepare_cohort(payload.fastaText, payload.newickText || '', !!payload.forceSquint),
    );

    const esmRes = await runEsm2OnMedoids(cohort.medoid_seqs, tier, passMode, id);
    emitProgress(id, 'HyphAeon-Gen Rung 3+4', 95, 'Running Felsenstein tree updating + Sparse-J...');
    const landscape = JSON.parse(
      wb.infer_landscape(esmRes.medoidLogpF32, esmRes.medoidContactsF32, esmRes.medoidLens, paramsJson),
    );
    activeBackend = `${esmRes.backend} (${tier.toUpperCase()})`;

    return {
      packMeta: {
        name: payload.name || 'Custom Coding Cohort',
        description: `${cohort.n_taxa} taxa · ${cohort.n_codons} codons · ${cohort.alignment_source} + ${cohort.tree_source}`,
        highlights: [],
        hasPrecomputedK4: false,
      },
      cohort,
      landscape,
      sourceTag: `live_${tier}_${esmRes.backend}_${passMode}`,
      activeBackend,
      latencyMs: Math.round(performance.now() - t0),
    };
  }

  if (action === 'recompute_ribbon') {
    await ensureWasmInit();
    return {
      landscape: JSON.parse(wb.recompute_ribbon(JSON.stringify(payload.params || {}))),
      latencyMs: Math.round((performance.now() - t0) * 10) / 10,
    };
  }

  if (action === 'inspect_site') {
    await ensureWasmInit();
    return JSON.parse(wb.inspect_site(payload.siteIdx, payload.readoutMode || 'pure_de'));
  }

  if (action === 'inspect_contact') {
    await ensureWasmInit();
    return JSON.parse(wb.inspect_contact(payload.edgeIdx));
  }

  if (action === 'score_variants') {
    await ensureWasmInit();
    return JSON.parse(
      wb.score_variants(
        payload.mutationsCsv || '',
        payload.focalTaxon || '',
        payload.carrierTaxon || '',
        payload.readoutMode || 'pure_de',
      ),
    );
  }

  if (action === 'generate_homologs') {
    await ensureWasmInit();
    return JSON.parse(
      wb.generate_homologs(
        payload.nSeqs ?? 5,
        payload.branchT ?? 0.5,
        !!payload.useEquilibrium,
        !!payload.enableRung6,
        BigInt(payload.seed ?? 42),
      ),
    );
  }

  throw new Error(`Unknown worker action: ${action}`);
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    const result = await handleRequest(msg);
    self.postMessage({ type: 'result', id: msg.id, result });
  } catch (err) {
    self.postMessage({
      type: 'error',
      id: msg.id,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
