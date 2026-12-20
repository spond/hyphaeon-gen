const DEFAULT_PARAMS = {
  readout_mode: 'pure_de',
  tau_j: 0.5,
  eta_min: 0.0,
  omega_min: 1.25,
};

const PRESETS = {
  balanced: { readout_mode: 'pure_de', tau_j: 0.5, eta_min: 0.0, omega_min: 1.25 },
  blind_eb: { readout_mode: 'blind_eb', tau_j: 0.5, eta_min: 0.0, omega_min: 1.25 },
  strict_epi: { readout_mode: 'pure_de', tau_j: 0.85, eta_min: 0.25, omega_min: 1.5 },
  adaptive: { readout_mode: 'pure_de', tau_j: 0.35, eta_min: 0.1, omega_min: 1.0 },
};

const COLORS = {
  bg: '#F8FAFC',
  surface: '#FFFFFF',
  border: '#E2E8F0',
  ink: '#0F172A',
  inkSec: '#475569',
  inkMuted: '#64748B',
  teal: '#0F766E',
  amber: '#B45309',
  crimson: '#B91C1C',
  blue: '#1D4ED8',
  slateBar: '#94A3B8',
};

const state = {
  mode: 'workbench', // 'guided' | 'workbench'
  params: { ...DEFAULT_PARAMS },
  filter: 'all', // 'all' | 'diversifying' | 'coupled' | 'shift' | 'changed'
  sort: 'pos',
  search: '',
  activeTab: 'site',
  selectedSiteIdx: 0,
  selectedEdgeIdx: null,
  zoomRange: null, // [startIdx, endIdx] inclusive or null for full
  hoverSiteIdx: null,
  tier: '150m',
  passMode: '4pass',
  packMeta: null,
  cohort: null,
  landscape: null,
  siteDetail: null,
  contactDetail: null,
  sourceTag: '',
  activeBackend: 'wasm',
  latencyMs: 0,
  lastPackUrl: './packs/tpk1_64mammals.pack.json',
  lastGeneratedFasta: '',
};

const worker = new Worker('./worker.js', { type: 'module' });
let nextRpcId = 1;
const pendingRpc = new Map();

worker.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'progress') {
    showProgress(msg.phase, msg.pct, msg.detail);
    return;
  }
  const entry = pendingRpc.get(msg.id);
  if (!entry) return;
  pendingRpc.delete(msg.id);
  if (pendingRpc.size === 0) {
    hideProgress();
  }
  if (msg.type === 'error') {
    entry.reject(new Error(msg.error));
  } else {
    entry.resolve(msg.result);
  }
};

function callWorker(action, payload = {}) {
  const id = nextRpcId++;
  return new Promise((resolve, reject) => {
    pendingRpc.set(id, { resolve, reject });
    worker.postMessage({ id, action, payload });
  });
}

function showProgress(phase, pct, detail) {
  const strip = document.getElementById('progressStrip');
  strip.classList.add('visible');
  document.getElementById('progressPhase').textContent = phase || 'Running...';
  document.getElementById('progressFill').style.width = `${Math.max(0, Math.min(100, pct || 0))}%`;
  document.getElementById('progressDetail').textContent = detail || '';
}

function hideProgress() {
  document.getElementById('progressStrip').classList.remove('visible');
}

function escapeHtml(s) {
  return String(s)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function fmt(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return Number(v).toFixed(digits);
}

function resolveInitialMode() {
  const qp = new URLSearchParams(window.location.search).get('mode');
  if (qp === 'guided') return 'guided';
  if (qp === 'pro' || qp === 'workbench') return 'workbench';
  const saved = localStorage.getItem('hyphaeon_ui_mode');
  if (saved === 'guided' || saved === 'workbench') return saved;
  return 'workbench';
}

function setMode(mode) {
  state.mode = mode === 'guided' ? 'guided' : 'workbench';
  localStorage.setItem('hyphaeon_ui_mode', state.mode);
  document.getElementById('modeGuidedBtn').classList.toggle('active', state.mode === 'guided');
  document.getElementById('modeWorkbenchBtn').classList.toggle('active', state.mode === 'workbench');

  const hasData = !!state.landscape;
  document.getElementById('emptyLandingView').classList.toggle('hidden', hasData);
  document.getElementById('cohortSummary').classList.toggle('hidden', !hasData);
  document.getElementById('guidedView').classList.toggle('hidden', !hasData || state.mode !== 'guided');
  document.getElementById('workbenchView').classList.toggle('hidden', !hasData || state.mode !== 'workbench');
  if (hasData) {
    renderCurrentModeGraphics();
  }
}

function callBadgeHtml(call) {
  const c = String(call || '').toUpperCase();
  if (c === 'DIVERSIFYING') {
    return '<span class="badge badge-div">Diversifying</span>';
  }
  if (c === 'COUPLED_MOTIF') {
    return '<span class="badge badge-epi">Coupled+Motif</span>';
  }
  if (c === 'COUPLED_CORE') {
    return '<span class="badge badge-epi">Coupled</span>';
  }
  if (c === 'MOTIF_SHIFT') {
    return '<span class="badge badge-shift">Motif Shift</span>';
  }
  if (c === 'CONSERVED') {
    return '<span class="badge badge-neutral">Conserved</span>';
  }
  return '<span class="badge badge-neutral">Neutral</span>';
}

function updateSummaryStrip() {
  if (!state.cohort || !state.landscape) return;
  const c = state.cohort;
  const l = state.landscape.ladder;
  document.getElementById('sumName').textContent = state.packMeta ? state.packMeta.name : 'Coding Cohort';
  document.getElementById('sumDims').textContent = `${c.n_taxa} × ${c.n_codons}`;
  const compactAlign = c.alignment_source.toLowerCase().includes('squint') ? 'SQUINT' : 'Aligned';
  const compactTree = c.tree_source.toLowerCase().includes('bushwhacker') ? 'BUSHWHACKER' : 'Newick';
  document.getElementById('sumSources').textContent = `${compactAlign} / ${compactTree}`;
  document.getElementById('sumSources').title = `${c.alignment_source} / ${c.tree_source}`;
  document.getElementById('sumLadder').textContent = `${fmt(l.r0_ll, 1)} → ${fmt(l.r1_ll, 1)} → ${fmt(l.r2a_ll, 1)} → ${fmt(l.r3_ll, 1)}`;
  const sign = l.r4_cherry_delta_nats >= 0 ? '+' : '';
  document.getElementById('sumBridge').textContent = `${sign}${fmt(l.r4_cherry_delta_nats, 1)} nats (${l.r4_cherries_eval} cherries)`;
  document.getElementById('sumContacts').textContent = `${l.n_active_contacts} active / ${l.n_orig_undir}`;

  document.getElementById('statusBackend').textContent = `${state.activeBackend || 'wasm'} · ready`;
  document.getElementById('statusTier').textContent = `tier: ${state.landscape.tier || state.tier}`;
  document.getElementById('statusAlignTree').textContent = `align: ${c.alignment_source} · tree: ${c.tree_source}`;
  document.getElementById('statusLatency').textContent = `latency: ${state.latencyMs} ms`;
}

function syncRibbonControls() {
  document.getElementById('readoutSelect').value = state.params.readout_mode;
  document.getElementById('tauJSlider').value = state.params.tau_j.toFixed(2);
  document.getElementById('tauJVal').textContent = state.params.tau_j.toFixed(2);
  document.getElementById('etaMinSlider').value = state.params.eta_min.toFixed(2);
  document.getElementById('etaMinVal').textContent = state.params.eta_min.toFixed(2);
  document.getElementById('omegaMinSlider').value = state.params.omega_min.toFixed(2);
  document.getElementById('omegaMinVal').textContent = state.params.omega_min.toFixed(2);

  const nChg = state.landscape ? state.landscape.n_changed : 0;
  const pill = document.getElementById('deltaPill');
  pill.textContent = `${nChg} changed`;
  pill.classList.toggle('active', nChg > 0);
}

async function applyRibbonParams() {
  syncRibbonControls();
  if (!state.landscape) return;
  try {
    const res = await callWorker('recompute_ribbon', { params: state.params });
    state.landscape = res.landscape;
    state.latencyMs = res.latencyMs;
    syncRibbonControls();
    updateSummaryStrip();
    renderSiteMatrix();
    renderContactsTable();
    await selectSite(state.selectedSiteIdx, false);
    renderCurrentModeGraphics();
  } catch (err) {
    console.error(err);
  }
}

function siteGates(s, params = state.params) {
  return {
    div: s.omega >= params.omega_min,
    shift: s.eta >= params.eta_min && s.dll_r3_r2a >= 0.5,
    epi: s.deg > 0 && s.sum_fro >= params.tau_j,
    ll: s.dll_r3_r2a > 0,
  };
}

function getFilteredSites() {
  if (!state.landscape) return [];
  let rows = state.landscape.sites.slice();
  if (state.filter === 'diversifying') {
    rows = rows.filter((s) => siteGates(s).div);
  } else if (state.filter === 'coupled') {
    rows = rows.filter((s) => siteGates(s).epi);
  } else if (state.filter === 'shift') {
    rows = rows.filter((s) => siteGates(s).shift);
  } else if (state.filter === 'changed') {
    rows = rows.filter((s) => s.changed);
  }

  const q = state.search.trim();
  if (q.length > 0) {
    if (q.startsWith('>')) {
      const thresh = parseFloat(q.slice(1));
      if (!Number.isNaN(thresh)) {
        rows = rows.filter((s) => s.omega >= thresh || s.sum_fro >= thresh);
      }
    } else if (/^\d+$/.test(q)) {
      rows = rows.filter((s) => String(s.pos_1).includes(q));
    } else {
      const qu = q.toUpperCase();
      rows = rows.filter((s) => `${s.wt}${s.pos_1}`.includes(qu) || s.call.toUpperCase().includes(qu));
    }
  }

  if (state.sort === 'omega') rows.sort((a, b) => b.omega - a.omega);
  else if (state.sort === 'fro') rows.sort((a, b) => b.sum_fro - a.sum_fro);
  else if (state.sort === 'dll') rows.sort((a, b) => b.dll_r3_r2a - a.dll_r3_r2a);
  else if (state.sort === 'eta') rows.sort((a, b) => b.eta - a.eta);
  else rows.sort((a, b) => a.pos_1 - b.pos_1);

  return rows;
}

function renderSiteMatrix() {
  if (!state.landscape) return;
  const all = state.landscape.sites;
  document.getElementById('cntAll').textContent = String(all.length);
  document.getElementById('cntDiv').textContent = String(all.filter((s) => siteGates(s).div).length);
  document.getElementById('cntCoupled').textContent = String(all.filter((s) => siteGates(s).epi).length);
  document.getElementById('cntShift').textContent = String(all.filter((s) => siteGates(s).shift).length);
  document.getElementById('cntChanged').textContent = String(all.filter((s) => s.changed).length);

  const maxDll = Math.max(1.0, ...all.map((s) => Math.max(0, s.dll_r3_r2a)));
  const rows = getFilteredSites();
  const tbody = document.getElementById('siteTableBody');
  const html = rows
    .map((s) => {
      const sel = s.idx === state.selectedSiteIdx ? 'selected' : '';
      const chgMark = s.changed ? '<span style="color:var(--amber);font-weight:700;" title="Changed from default">*</span>' : '';
      const dllPct = Math.max(0, Math.min(100, (Math.max(0, s.dll_r3_r2a) / maxDll) * 100));
      const g = siteGates(s);
      const gatesHtml = `
        <span class="gate-barcode" title="Div / Shift / Coupled / LL+">
          <span class="gate-pip ${g.div ? 'pass-div' : ''}"></span>
          <span class="gate-pip ${g.shift ? 'pass-shift' : ''}"></span>
          <span class="gate-pip ${g.epi ? 'pass-epi' : ''}"></span>
          <span class="gate-pip ${g.ll ? 'pass-ll' : ''}"></span>
        </span>`;
      return `
        <tr class="${sel}" data-site-idx="${s.idx}">
          <td class="num mono">${s.pos_1}${chgMark}</td>
          <td class="mono" style="font-weight:700;">${escapeHtml(s.wt)}</td>
          <td>${callBadgeHtml(s.call)}</td>
          <td class="num mono">${fmt(s.omega, 2)}</td>
          <td class="num mono">${fmt(s.eta, 2)}</td>
          <td class="num mono">${fmt(s.sum_fro, 2)}</td>
          <td class="num mono"><span class="micro-bar-wrap"><span class="micro-bar-fill" style="width:${dllPct.toFixed(0)}%;background:${s.dll_r3_r2a >= 0 ? COLORS.teal : COLORS.crimson};"></span></span> ${fmt(s.dll_r3_r2a, 1)}</td>
          <td>${gatesHtml}</td>
        </tr>`;
    })
    .join('');
  tbody.innerHTML = html;
}

function setupHiDpiCanvas(canvas, logicalHeight) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(320, Math.floor(canvas.clientWidth || canvas.parentElement.clientWidth || 720));
  const h = logicalHeight;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function renderTracksCanvas(canvasId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !state.landscape || canvas.offsetParent === null) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 270);
  const sites = state.landscape.sites;
  const nTotal = sites.length;
  if (nTotal === 0) return;

  const [zStart, zEnd] = state.zoomRange ? state.zoomRange : [0, nTotal - 1];
  const sliceCount = Math.max(1, zEnd - zStart + 1);
  const padL = 86;
  const padR = 14;
  const plotW = Math.max(40, w - padL - padR);
  const xOf = (idx) => padL + ((idx - zStart + 0.5) / sliceCount) * plotW;

  ctx.fillStyle = COLORS.surface;
  ctx.fillRect(0, 0, w, h);

  // Track geometry: 4 stacked aligned bands
  const bands = [
    { name: 'ΔLL (R3−R2a)', top: 10, height: 56 },
    { name: 'ω_i & η_i', top: 76, height: 58 },
    { name: 'Σ‖J‖_F + Arcs', top: 144, height: 68 },
    { name: 'WT & T_eff', top: 222, height: 30 },
  ];

  ctx.font = '10px Inter, sans-serif';
  ctx.textBaseline = 'middle';

  // Grid & Track labels
  for (const b of bands) {
    ctx.strokeStyle = COLORS.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, b.top, plotW, b.height);
    ctx.fillStyle = COLORS.inkSec;
    ctx.textAlign = 'left';
    ctx.fillText(b.name, 4, b.top + 10);
  }

  // Selected focal highlight column
  if (state.selectedSiteIdx >= zStart && state.selectedSiteIdx <= zEnd) {
    const sx = xOf(state.selectedSiteIdx);
    const barW = Math.max(2, plotW / sliceCount);
    ctx.fillStyle = 'rgba(29, 78, 216, 0.10)';
    ctx.fillRect(sx - barW / 2, 10, barW, 242);
    ctx.strokeStyle = COLORS.blue;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sx, 10);
    ctx.lineTo(sx, 252);
    ctx.stroke();
  }

  // Hover crosshair
  if (state.hoverSiteIdx !== null && state.hoverSiteIdx >= zStart && state.hoverSiteIdx <= zEnd) {
    const hx = xOf(state.hoverSiteIdx);
    ctx.strokeStyle = '#64748B';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, 10);
    ctx.lineTo(hx, 252);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const barW = Math.max(1.2, (plotW / sliceCount) * 0.72);

  // Track 1: dLL (R3 - R2a)
  const b0 = bands[0];
  let maxAbsDll = 1.5;
  for (let i = zStart; i <= zEnd; i++) {
    maxAbsDll = Math.max(maxAbsDll, Math.abs(sites[i].dll_r3_r2a));
  }
  const zeroY0 = b0.top + b0.height * 0.65;
  ctx.strokeStyle = COLORS.border;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY0);
  ctx.lineTo(padL + plotW, zeroY0);
  ctx.stroke();

  for (let i = zStart; i <= zEnd; i++) {
    const v = sites[i].dll_r3_r2a;
    const x = xOf(i);
    const scale = v >= 0 ? (b0.height * 0.60) / maxAbsDll : (b0.height * 0.30) / maxAbsDll;
    const bh = Math.min(b0.height * 0.62, Math.abs(v) * scale);
    ctx.fillStyle = v >= 0 ? COLORS.teal : COLORS.crimson;
    if (v >= 0) ctx.fillRect(x - barW / 2, zeroY0 - bh, barW, bh);
    else ctx.fillRect(x - barW / 2, zeroY0, barW, bh);
  }

  // Track 2: omega_i & eta_i
  const b1 = bands[1];
  let maxOmega = Math.max(2.5, state.params.omega_min * 1.4);
  for (let i = zStart; i <= zEnd; i++) {
    maxOmega = Math.max(maxOmega, sites[i].omega, sites[i].eta);
  }
  const yOmegaThresh = b1.top + b1.height - (state.params.omega_min / maxOmega) * (b1.height - 6);
  ctx.strokeStyle = COLORS.teal;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, yOmegaThresh);
  ctx.lineTo(padL + plotW, yOmegaThresh);
  ctx.stroke();
  ctx.setLineDash([]);

  for (let i = zStart; i <= zEnd; i++) {
    const s = sites[i];
    const x = xOf(i);
    const oh = (s.omega / maxOmega) * (b1.height - 6);
    ctx.fillStyle = siteGates(s).div ? COLORS.teal : '#CBD5E1';
    ctx.fillRect(x - barW / 2, b1.top + b1.height - oh, barW, oh);
  }
  ctx.strokeStyle = COLORS.blue;
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  for (let i = zStart; i <= zEnd; i++) {
    const x = xOf(i);
    const y = b1.top + b1.height - (sites[i].eta / maxOmega) * (b1.height - 6);
    if (i === zStart) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.lineWidth = 1;

  // Track 3: Sum ||J||_F + Contact arcs from selected/focal site
  const b2 = bands[2];
  let maxFro = Math.max(1.0, state.params.tau_j * 1.5);
  for (let i = zStart; i <= zEnd; i++) {
    maxFro = Math.max(maxFro, sites[i].sum_fro);
  }
  const yTauThresh = b2.top + b2.height - (state.params.tau_j / maxFro) * (b2.height * 0.65);
  ctx.strokeStyle = COLORS.amber;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, yTauThresh);
  ctx.lineTo(padL + plotW, yTauThresh);
  ctx.stroke();
  ctx.setLineDash([]);

  for (let i = zStart; i <= zEnd; i++) {
    const s = sites[i];
    const x = xOf(i);
    const fh = (s.sum_fro / maxFro) * (b2.height * 0.68);
    ctx.fillStyle = siteGates(s).epi ? COLORS.amber : '#CBD5E1';
    ctx.fillRect(x - barW / 2, b2.top + b2.height - fh, barW, fh);
  }

  // Draw top contact arcs linked to selectedSiteIdx (or strongest global arcs)
  const edges = state.landscape.contacts || [];
  const focalEdges = edges.filter((e) => e.i === state.selectedSiteIdx || e.j === state.selectedSiteIdx);
  const drawEdges = focalEdges.length > 0 ? focalEdges.slice(0, 12) : edges.slice(0, 12);
  for (const e of drawEdges) {
    if (e.i < zStart || e.i > zEnd || e.j < zStart || e.j > zEnd) continue;
    const x1 = xOf(e.i);
    const x2 = xOf(e.j);
    const mid = 0.5 * (x1 + x2);
    const arcH = Math.min(b2.height - 6, Math.max(10, Math.abs(x2 - x1) * 0.28));
    ctx.strokeStyle = e.i === state.selectedSiteIdx || e.j === state.selectedSiteIdx ? COLORS.amber : 'rgba(180,83,9,0.35)';
    ctx.lineWidth = e.i === state.selectedSiteIdx || e.j === state.selectedSiteIdx ? 1.5 : 1;
    ctx.beginPath();
    ctx.moveTo(x1, b2.top + b2.height);
    ctx.quadraticCurveTo(mid, b2.top + b2.height - arcH, x2, b2.top + b2.height);
    ctx.stroke();
  }
  ctx.lineWidth = 1;

  // Track 4: T_eff strip + coordinate axis ticks
  const b3 = bands[3];
  const maxTeff = Math.max(1.0, ...sites.map((s) => s.teff));
  for (let i = zStart; i <= zEnd; i++) {
    const x = xOf(i);
    const ratio = Math.min(1.0, sites[i].teff / maxTeff);
    ctx.fillStyle = `rgba(15, 23, 42, ${(0.08 + 0.72 * ratio).toFixed(2)})`;
    ctx.fillRect(x - barW / 2, b3.top + 3, barW, 10);
    if (sliceCount <= 70) {
      ctx.fillStyle = COLORS.ink;
      ctx.textAlign = 'center';
      ctx.font = '9px JetBrains Mono, monospace';
      ctx.fillText(sites[i].wt, x, b3.top + 22);
    }
  }

  // Axis coordinate ticks below Track 4
  ctx.fillStyle = COLORS.inkMuted;
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.textAlign = 'center';
  const stepTick = Math.max(1, Math.ceil(sliceCount / 10 / 5) * 5);
  for (let i = zStart; i <= zEnd; i += stepTick) {
    ctx.fillText(String(sites[i].pos_1), xOf(i), h - 6);
  }
}

function attachTracksInteraction(canvasId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const tooltip = document.getElementById('tracksTooltip');

  const hitIdx = (clientX) => {
    if (!state.landscape) return null;
    const rect = canvas.getBoundingClientRect();
    const padL = 86;
    const padR = 14;
    const plotW = Math.max(40, rect.width - padL - padR);
    const rx = clientX - rect.left - padL;
    if (rx < 0 || rx > plotW) return null;
    const sites = state.landscape.sites;
    const [zStart, zEnd] = state.zoomRange ? state.zoomRange : [0, sites.length - 1];
    const idx = Math.floor(zStart + (rx / plotW) * (zEnd - zStart + 1));
    return Math.max(zStart, Math.min(zEnd, idx));
  };

  canvas.addEventListener('mousemove', (ev) => {
    const idx = hitIdx(ev.clientX);
    if (idx === null || !state.landscape) {
      state.hoverSiteIdx = null;
      tooltip.style.display = 'none';
      renderTracksCanvas(canvasId);
      return;
    }
    state.hoverSiteIdx = idx;
    const s = state.landscape.sites[idx];
    tooltip.innerHTML = `${s.wt}${s.pos_1} · ${s.call} · ω=${fmt(s.omega)} · η=${fmt(s.eta)} · Σ‖J‖=${fmt(s.sum_fro)} · ΔLL=${fmt(s.dll_r3_r2a, 1)}`;
    tooltip.style.left = `${Math.min(window.innerWidth - 260, ev.clientX + 12)}px`;
    tooltip.style.top = `${Math.max(12, ev.clientY - 28)}px`;
    tooltip.style.display = 'block';
    renderTracksCanvas(canvasId);
  });

  canvas.addEventListener('mouseleave', () => {
    state.hoverSiteIdx = null;
    tooltip.style.display = 'none';
    renderTracksCanvas(canvasId);
  });

  canvas.addEventListener('click', (ev) => {
    const idx = hitIdx(ev.clientX);
    if (idx !== null) {
      selectSite(idx, true);
    }
  });
}

function renderGateScorecard(containerId, siteSummary, siteDetail) {
  const el = document.getElementById(containerId);
  if (!el || !siteSummary) return;
  const p = state.params;
  const g = siteGates(siteSummary, p);
  const cards = [
    {
      title: 'G1 · Diversifying',
      pass: g.div,
      val: `ω = ${fmt(siteSummary.omega, 2)}`,
      thresh: `≥ ${fmt(p.omega_min, 2)}`,
      cls: 'var(--teal)',
    },
    {
      title: 'G2 · Motif Shift',
      pass: g.shift,
      val: `η = ${fmt(siteSummary.eta, 2)}`,
      thresh: `≥ ${fmt(p.eta_min, 2)}`,
      cls: 'var(--blue)',
    },
    {
      title: 'G3 · Epistasis Σ‖J‖',
      pass: g.epi,
      val: `${fmt(siteSummary.sum_fro, 2)} (${siteSummary.deg}e)`,
      thresh: `≥ ${fmt(p.tau_j, 2)}`,
      cls: 'var(--amber)',
    },
    {
      title: 'G4 · Tree ΔLL',
      pass: g.ll,
      val: `${siteSummary.dll_r3_r2a >= 0 ? '+' : ''}${fmt(siteSummary.dll_r3_r2a, 2)}`,
      thresh: `vs R2a > 0`,
      cls: 'var(--ink)',
    },
  ];
  el.innerHTML = cards
    .map(
      (c) => `
      <div class="gate-card ${c.pass ? 'pass' : ''}">
        <div class="gate-head">
          <span>${c.title}</span>
          <span class="badge ${c.pass ? 'badge-div' : 'badge-neutral'}">${c.pass ? 'PASS' : 'MISS'}</span>
        </div>
        <div class="gate-metric num" style="color:${c.pass ? c.cls : 'var(--ink-muted)'};">${c.val}</div>
        <div class="gate-thresh num">Threshold: ${c.thresh}${siteDetail && c.title.includes('ΔLL') ? ` · N_eff=${fmt(siteDetail.neff_acl, 1)}` : ''}</div>
      </div>`,
    )
    .join('');
}

function renderAaComparisonCanvas(canvasId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !state.siteDetail || canvas.offsetParent === null) return;
  const logicalH = canvasId === 'guidedAaCanvas' ? 220 : 280;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, logicalH);
  const profiles = state.siteDetail.aa_profiles.slice().sort((a, b) => b.pi_r3 - a.pi_r3);

  ctx.fillStyle = COLORS.surface;
  ctx.fillRect(0, 0, w, h);

  const padL = 26;
  const padR = 54;
  const padT = 18;
  const padB = 10;
  const plotW = Math.max(40, w - padL - padR);
  const rowH = (h - padT - padB) / profiles.length;

  // Legend
  ctx.font = '10px Inter, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = COLORS.slateBar;
  ctx.fillRect(padL, 4, 8, 8);
  ctx.fillStyle = COLORS.inkSec;
  ctx.fillText('ESM-2 (R2a)', padL + 12, 8);
  ctx.fillStyle = COLORS.teal;
  ctx.fillRect(padL + 90, 4, 8, 8);
  ctx.fillStyle = COLORS.inkSec;
  ctx.fillText('Felsenstein R3 π', padL + 102, 8);

  // Compute softmax of w_esm_scaled for fair probability comparison alongside pi_r3
  const maxW = Math.max(...profiles.map((p) => p.w_esm_scaled));
  let zEsm = 0;
  const pEsm = profiles.map((p) => {
    const v = Math.exp(p.w_esm_scaled - maxW);
    zEsm += v;
    return v;
  });
  const maxProb = Math.max(0.15, ...profiles.map((p, idx) => Math.max(p.pi_r3, pEsm[idx] / zEsm)));

  profiles.forEach((p, idx) => {
    const y = padT + idx * rowH;
    const probEsm = pEsm[idx] / zEsm;
    const barEsm = (probEsm / maxProb) * plotW;
    const barR3 = (p.pi_r3 / maxProb) * plotW;

    ctx.font = `${p.is_wt ? '700' : '500'} 10px JetBrains Mono, monospace`;
    ctx.fillStyle = p.is_wt ? COLORS.blue : COLORS.ink;
    ctx.textAlign = 'left';
    ctx.fillText(p.is_wt ? `${p.aa}*` : p.aa, 4, y + rowH * 0.5);

    const bh = Math.max(2.5, rowH * 0.34);
    ctx.fillStyle = COLORS.slateBar;
    ctx.fillRect(padL, y + 1, barEsm, bh);
    ctx.fillStyle = p.is_wt ? COLORS.blue : COLORS.teal;
    ctx.fillRect(padL, y + bh + 2, barR3, bh);

    ctx.fillStyle = COLORS.inkMuted;
    ctx.textAlign = 'right';
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillText(`${(p.pi_r3 * 100).toFixed(1)}%`, w - 4, y + rowH * 0.5);
  });
}

function renderSiteAaTable() {
  const tbody = document.getElementById('siteAaTableBody');
  if (!tbody || !state.siteDetail) return;
  const rows = state.siteDetail.aa_profiles.slice().sort((a, b) => a.delta_e - b.delta_e);
  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr class="${r.is_wt ? 'selected' : ''}">
        <td class="mono" style="font-weight:${r.is_wt ? '700' : '500'};">${escapeHtml(r.aa)}${r.is_wt ? ' (WT)' : ''}</td>
        <td class="num mono">${r.obs_count}</td>
        <td class="num mono">${fmt(r.w_esm_scaled, 2)}</td>
        <td class="num mono">${fmt(r.pi_r3, 3)}</td>
        <td class="num mono" style="color:${r.delta_e_pure > 1.5 ? COLORS.crimson : r.delta_e_pure < -0.2 ? COLORS.teal : COLORS.ink};">${fmt(r.delta_e_pure, 2)}</td>
        <td class="num mono">${fmt(r.delta_e_blind_eb, 2)}</td>
      </tr>`,
    )
    .join('');
}

function renderContactsTable() {
  const tbody = document.getElementById('contactsTableBody');
  if (!tbody || !state.landscape) return;
  const contacts = state.landscape.contacts || [];
  if (contacts.length === 0) {
    tbody.innerHTML = '<tr><td colspan="6" style="color:var(--ink-muted);text-align:center;padding:12px;">No contacts pass τ_J / candidate gate thresholds.</td></tr>';
    return;
  }
  tbody.innerHTML = contacts
    .slice(0, 120)
    .map((c) => {
      const sel = c.edge_idx === state.selectedEdgeIdx ? 'selected' : '';
      return `
        <tr class="clickable ${sel}" data-edge-idx="${c.edge_idx}">
          <td class="mono"><strong>${escapeHtml(c.wt_i)}${c.pos_i_1}</strong> ↔ <strong>${escapeHtml(c.wt_j)}${c.pos_j_1}</strong></td>
          <td class="num mono">${c.sep}</td>
          <td class="num mono" style="color:var(--amber);font-weight:600;">${fmt(c.fro, 3)}</td>
          <td class="num mono">${fmt(c.esm2_c, 2)}</td>
          <td class="num mono">${fmt(c.aeon_z, 2)}</td>
          <td class="num mono">${c.same_cherry_cosubs}/${c.any_cherry_cosubs}</td>
        </tr>`;
    })
    .join('');
}

function renderContactDetail() {
  const d = state.contactDetail;
  const titleEl = document.getElementById('contactDetailTitle');
  const metaEl = document.getElementById('contactDetailMeta');
  const canvas = document.getElementById('jHeatmapCanvas');
  const chBox = document.getElementById('contactChannelsBox');
  const evBox = document.getElementById('cherryEventsBox');
  if (!d) {
    titleEl.textContent = 'Select a contact edge';
    metaEl.textContent = '—';
    chBox.innerHTML = '';
    evBox.innerHTML = '';
    return;
  }
  titleEl.textContent = `${d.wt_i}${d.pos_i_1} ↔ ${d.wt_j}${d.pos_j_1}`;
  metaEl.textContent = `‖J‖_F=${fmt(d.fro, 3)} · gate=${fmt(d.gate_e, 2)} · ESM2 c=${fmt(d.esm2_c, 2)} · Aeon z=${fmt(d.aeon_z, 2)}`;

  if (canvas && canvas.offsetParent !== null) {
    const { ctx, w, h } = setupHiDpiCanvas(canvas, 280);
    ctx.fillStyle = COLORS.surface;
    ctx.fillRect(0, 0, w, h);
    const pad = 22;
    const cell = (w - pad - 4) / 20;
    const mat = d.j_matrix;
    let maxAbs = 0.05;
    for (let r = 0; r < 20; r++) {
      for (let c = 0; c < 20; c++) {
        maxAbs = Math.max(maxAbs, Math.abs(mat[r][c]));
      }
    }
    const aa = d.aa_order || 'ACDEFGHIKLMNPQRSTVWY';
    ctx.font = '9px JetBrains Mono, monospace';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    for (let r = 0; r < 20; r++) {
      ctx.fillStyle = COLORS.inkMuted;
      ctx.fillText(aa[r], 10, pad + r * cell + cell / 2);
      ctx.fillText(aa[r], pad + r * cell + cell / 2, 11);
      for (let c = 0; c < 20; c++) {
        const val = mat[r][c];
        const intensity = Math.min(1.0, Math.abs(val) / maxAbs);
        if (val >= 0) {
          ctx.fillStyle = `rgba(15, 118, 110, ${(0.06 + 0.85 * intensity).toFixed(2)})`;
        } else {
          ctx.fillStyle = `rgba(185, 28, 28, ${(0.06 + 0.85 * intensity).toFixed(2)})`;
        }
        ctx.fillRect(pad + c * cell, pad + r * cell, cell - 0.5, cell - 0.5);
      }
    }
  }

  chBox.innerHTML = `
    <div class="card-sub" style="font-weight:600;color:var(--ink);margin-bottom:4px;">Rank-6 Basis Channels</div>
    ${d.channels
      .map(
        (ch) => `
      <div style="display:flex;align-items:center;gap:6px;margin-bottom:3px;font-size:11px;">
        <span class="mono" style="width:84px;">${escapeHtml(ch.mode)}</span>
        <div style="flex:1;height:6px;background:var(--surface-muted);border-radius:2px;overflow:hidden;">
          <div style="height:100%;width:${Math.min(100, Math.abs(ch.m_ij) * 60).toFixed(0)}%;background:${ch.m_ij >= 0 ? COLORS.teal : COLORS.amber};"></div>
        </div>
        <span class="num mono" style="width:48px;text-align:right;">${fmt(ch.m_ij, 2)}</span>
      </div>`,
      )
      .join('')}`;

  if (d.cherry_events && d.cherry_events.length > 0) {
    evBox.innerHTML = `<strong>Phylogenetic Cherry Co-substitutions (${d.same_cherry_cosubs}/${d.any_cherry_cosubs}):</strong> ` +
      d.cherry_events
        .slice(0, 5)
        .map((ev) => `${escapeHtml(ev.taxon_a)} (${escapeHtml(ev.pair_a)}) vs ${escapeHtml(ev.taxon_b)} (${escapeHtml(ev.pair_b)})`)
        .join(' · ');
  } else {
    evBox.textContent = 'No same-cherry double substitutions observed at this edge.';
  }
}

async function selectEdge(edgeIdx) {
  if (edgeIdx === null || edgeIdx === undefined) return;
  state.selectedEdgeIdx = edgeIdx;
  renderContactsTable();
  try {
    state.contactDetail = await callWorker('inspect_contact', { edgeIdx });
    renderContactDetail();
  } catch (err) {
    console.error(err);
  }
}

async function selectSite(siteIdx, scrollIntoView = false) {
  if (!state.landscape || siteIdx < 0 || siteIdx >= state.landscape.sites.length) return;
  state.selectedSiteIdx = siteIdx;
  const siteSummary = state.landscape.sites[siteIdx];
  try {
    state.siteDetail = await callWorker('inspect_site', {
      siteIdx,
      readoutMode: state.params.readout_mode,
    });
  } catch (err) {
    console.error(err);
    return;
  }

  renderSiteMatrix();
  if (scrollIntoView) {
    const tr = document.querySelector(`tr[data-site-idx="${siteIdx}"]`);
    if (tr) tr.scrollIntoView({ block: 'nearest' });
  }

  document.getElementById('siteDetailTitle').textContent = `Site ${siteSummary.pos_1} · WT ${siteSummary.wt} (${siteSummary.call})`;
  document.getElementById('siteDetailMeta').textContent = `ω=${fmt(siteSummary.omega, 2)} · η=${fmt(siteSummary.eta, 2)} · Σ‖J‖_F=${fmt(siteSummary.sum_fro, 2)} · T_eff=${fmt(siteSummary.teff, 2)} · ΔLL=${fmt(siteSummary.dll_r3_r2a, 2)}`;
  renderGateScorecard('wbGateStrip', siteSummary, state.siteDetail);
  renderSiteAaTable();

  document.getElementById('guidedSiteTitle').innerHTML = `<span class="step-badge">3</span>Residue ${siteSummary.wt}${siteSummary.pos_1} Landscape`;
  document.getElementById('guidedSiteSub').textContent = `Call: ${siteSummary.call} · ω=${fmt(siteSummary.omega, 2)} · Σ‖J‖=${fmt(siteSummary.sum_fro, 2)} · Top partner: ${siteSummary.top_partner_pos_1 ? `pos ${siteSummary.top_partner_pos_1}` : 'none'}`;
  renderGateScorecard('guidedGateStrip', siteSummary, state.siteDetail);

  // Sync top edge if site has one
  if (siteSummary.top_edge_idx !== null && siteSummary.top_edge_idx !== undefined) {
    if (state.selectedEdgeIdx === null) {
      await selectEdge(siteSummary.top_edge_idx);
    }
  } else if (state.landscape.contacts.length > 0 && state.selectedEdgeIdx === null) {
    await selectEdge(state.landscape.contacts[0].edge_idx);
  }

  renderCurrentModeGraphics();
}

function populateGuidedSection() {
  if (!state.cohort || !state.landscape) return;
  const c = state.cohort;
  const l = state.landscape.ladder;
  document.getElementById('guidedCohortDesc').textContent = state.packMeta ? state.packMeta.description : `${c.n_taxa} taxa · ${c.n_codons} codons · ${c.alignment_source} + ${c.tree_source}`;

  const kpis = [
    { label: 'Rung 0 (CF3x4)', val: fmt(l.r0_ll, 1) },
    { label: 'Rung 1 (FEL ω)', val: fmt(l.r1_ll, 1) },
    { label: 'Rung 2a (ESM-2)', val: fmt(l.r2a_ll, 1) },
    { label: 'Rung 3 (Updated)', val: fmt(l.r3_ll, 1), color: COLORS.teal },
    { label: 'Rung 4 Bridge', val: `${l.r4_cherry_delta_nats >= 0 ? '+' : ''}${fmt(l.r4_cherry_delta_nats, 1)}`, color: COLORS.amber },
    { label: 'Div / Coupled', val: `${l.n_diversifying} / ${l.n_coupled_sites}`, color: COLORS.blue },
  ];
  document.getElementById('guidedKpiCards').innerHTML = kpis
    .map(
      (k) => `
      <div class="mini-stat">
        <div class="mini-stat-label">${k.label}</div>
        <div class="mini-stat-val num" style="${k.color ? `color:${k.color};` : ''}">${k.val}</div>
      </div>`,
    )
    .join('');

  // Top findings pills (diversifying & top coupled)
  const sortedByDiv = state.landscape.sites.slice().sort((a, b) => b.omega - a.omega).slice(0, 3);
  const sortedByEpi = state.landscape.sites.slice().sort((a, b) => b.sum_fro - a.sum_fro).slice(0, 3);
  const pills = [...sortedByDiv, ...sortedByEpi];
  const seen = new Set();
  const uniquePills = pills.filter((s) => {
    if (seen.has(s.idx)) return false;
    seen.add(s.idx);
    return true;
  });

  document.getElementById('guidedFindingPills').innerHTML = uniquePills
    .map(
      (s) => `
      <button class="finding-chip" type="button" data-finding-idx="${s.idx}">
        <strong class="mono">${escapeHtml(s.wt)}${s.pos_1}</strong>
        <span class="num" style="color:var(--ink-muted);">ω=${fmt(s.omega, 2)} · Σ‖J‖=${fmt(s.sum_fro, 2)}</span>
      </button>`,
    )
    .join('');

  // Prefill variant mut input with top site's strongest deleterious AA if empty
  const topEpi = sortedByEpi[0] || state.landscape.sites[0];
  const topPartner = sortedByEpi[1] || state.landscape.sites[Math.min(1, state.landscape.sites.length - 1)];
  if (topEpi && topPartner && !document.getElementById('guidedMutInput').value.trim()) {
    const pickAlt = (wt) => (wt === 'R' ? 'E' : 'R');
    const ex = `${topEpi.wt}${topEpi.pos_1}${pickAlt(topEpi.wt)}, ${topPartner.wt}${topPartner.pos_1}${pickAlt(topPartner.wt)}`;
    document.getElementById('guidedMutInput').value = ex;
    document.getElementById('wbMutInput').value = ex;
  }
}

function populateTaxonSelectors() {
  if (!state.cohort) return;
  const taxa = state.cohort.taxa || [];
  const focalSel = document.getElementById('focalTaxonSelect');
  const carrierSel = document.getElementById('carrierTaxonSelect');
  focalSel.innerHTML = taxa
    .map((t, i) => `<option value="${escapeHtml(t)}" ${i === state.cohort.ref_taxon_idx ? 'selected' : ''}>${escapeHtml(t)}</option>`)
    .join('');
  carrierSel.innerHTML = '<option value="">None (single focal sequence)</option>' +
    taxa
      .map((t, i) => `<option value="${escapeHtml(t)}" ${i !== state.cohort.ref_taxon_idx && i === 1 ? '' : ''}>${escapeHtml(t)}</option>`)
      .join('');
}

async function runVariantScoring(mutCsv, outTargetId, focalTaxon = '', carrierTaxon = '') {
  const res = await callWorker('score_variants', {
    mutationsCsv: mutCsv,
    focalTaxon,
    carrierTaxon,
    readoutMode: state.params.readout_mode,
  });
  const el = document.getElementById(outTargetId);
  if (!el) return;

  const epiHtml = res.epistatic_pairs.length > 0
    ? res.epistatic_pairs
        .map((p) => `<span class="badge badge-epi mono">pos ${p.pos_i_1} ↔ ${p.pos_j_1}: ΔΔE=${fmt(p.delta_delta_e, 3)}</span>`)
        .join(' ')
    : '<span style="color:var(--ink-muted);">No coupled contact pairs among queried mutations.</span>';

  const cpdHtml = res.cpd_contrast
    ? `<div class="card" style="margin-top:8px;background:var(--bg);padding:8px 10px;">
        <strong>CPD Contrast (${escapeHtml(res.focal_taxon)} vs ${escapeHtml(res.cpd_contrast.carrier_taxon)}):</strong>
        <span class="mono">ΔE_focal=${fmt(res.cpd_contrast.focal_delta_e, 3)} · ΔE_carrier=${fmt(res.cpd_contrast.carrier_delta_e, 3)} · contrast=${fmt(res.cpd_contrast.background_contrast, 3)}</span>
        ${res.cpd_contrast.partner_shifts.length > 0
          ? `<div style="margin-top:4px;font-size:11px;">` +
            res.cpd_contrast.partner_shifts
              .map((ps) => `pos ${ps.partner_pos_1} (${ps.focal_aa}→${ps.carrier_aa}): Δ_rescue=${fmt(ps.delta_rescue, 3)}`)
              .join(' · ') +
            `</div>`
          : ''}
      </div>`
    : '';

  el.innerHTML = `
    <div class="score-cards-row">
      <div class="mini-stat"><div class="mini-stat-label">Depth k</div><div class="mini-stat-val num">${res.k_depth}</div></div>
      <div class="mini-stat"><div class="mini-stat-label">R2a (ESM-2)</div><div class="mini-stat-val num">${fmt(res.delta_e_r2a, 2)}</div></div>
      <div class="mini-stat"><div class="mini-stat-label">R3 (Tree)</div><div class="mini-stat-val num">${fmt(res.delta_e_r3, 2)}</div></div>
      <div class="mini-stat"><div class="mini-stat-label">R4 Additive</div><div class="mini-stat-val num">${fmt(res.delta_e_r4_additive, 2)}</div></div>
      <div class="mini-stat"><div class="mini-stat-label">Epistasis ΔΔE</div><div class="mini-stat-val num" style="color:var(--amber);">${fmt(res.delta_delta_e_epistasis, 2)}</div></div>
      <div class="mini-stat"><div class="mini-stat-label">R4 Total</div><div class="mini-stat-val num" style="color:${res.delta_e_r4_total > 1 ? COLORS.crimson : COLORS.teal};">${fmt(res.delta_e_r4_total, 2)}</div></div>
    </div>
    <div style="font-size:12px;">${epiHtml}</div>
    ${cpdHtml}`;
}

function renderCurrentModeGraphics() {
  if (state.mode === 'guided') {
    renderTracksCanvas('guidedTracksCanvas');
    renderAaComparisonCanvas('guidedAaCanvas');
  } else {
    renderTracksCanvas('wbTracksCanvas');
    renderAaComparisonCanvas('wbAaCanvas');
    renderContactDetail();
  }
}

async function applyWorkerCohortResult(res, preferredPackUrl = null) {
  state.packMeta = res.packMeta;
  state.cohort = res.cohort;
  state.landscape = res.landscape;
  state.sourceTag = res.sourceTag;
  state.activeBackend = res.activeBackend;
  state.latencyMs = res.latencyMs;
  state.selectedEdgeIdx = null;
  state.zoomRange = null;
  if (preferredPackUrl) {
    state.lastPackUrl = preferredPackUrl;
    document.getElementById('sampleSelect').value = preferredPackUrl;
  }
  document.getElementById('exportMenuBtn').disabled = false;
  setMode(state.mode);

  syncRibbonControls();
  updateSummaryStrip();
  populateTaxonSelectors();
  populateGuidedSection();
  renderSiteMatrix();
  renderContactsTable();

  const bestSite = state.landscape.sites.slice().sort((a, b) => (b.omega + b.sum_fro) - (a.omega + a.sum_fro))[0];
  await selectSite(bestSite ? bestSite.idx : 0, false);
  if (state.landscape.contacts.length > 0 && state.selectedEdgeIdx === null) {
    await selectEdge(state.landscape.contacts[0].edge_idx);
  }
  renderCurrentModeGraphics();
}

async function loadShowcasePack(packUrl, forceLiveOnnx = false) {
  const runBtn = document.getElementById('runSampleBtn');
  if (runBtn) runBtn.disabled = true;
  try {
    const res = await callWorker('load_pack', {
      packUrl,
      forceLiveOnnx,
      tier: state.tier,
      passMode: state.passMode,
      params: state.params,
    });
    await applyWorkerCohortResult(res, packUrl);
  } catch (err) {
    console.error(err);
    alert(`Failed loading dataset: ${err.message}`);
  } finally {
    if (runBtn) runBtn.disabled = false;
  }
}

function validateCodonFastaClient(text) {
  const lines = text.trim().split(/\r?\n/);
  let nSeqs = 0;
  let curLen = 0;
  const lens = [];
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    if (line.startsWith('>')) {
      if (nSeqs > 0) lens.push(curLen);
      nSeqs++;
      curLen = 0;
    } else {
      curLen += line.replace(/\s+/g, '').length;
    }
  }
  if (nSeqs > 0) lens.push(curLen);
  if (nSeqs < 3) return 'Provide at least 3 coding DNA sequences in FASTA format.';
  for (let i = 0; i < lens.length; i++) {
    const nNt = lens[i];
    if (nNt < 9) return `Sequence #${i + 1} is shorter than 3 codons.`;
  }
  return null;
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function buildTracksSvgExport() {
  if (!state.landscape) return '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="100"></svg>';
  const sites = state.landscape.sites;
  const w = 960;
  const h = 220;
  const padL = 44;
  const plotW = w - padL - 12;
  const barW = Math.max(1.5, (plotW / sites.length) * 0.72);
  const maxOmega = Math.max(2.5, ...sites.map((s) => s.omega));
  const maxFro = Math.max(1.0, ...sites.map((s) => s.sum_fro));
  const rects = sites
    .map((s, idx) => {
      const x = padL + ((idx + 0.5) / sites.length) * plotW - barW / 2;
      const oh = (s.omega / maxOmega) * 76;
      const fh = (s.sum_fro / maxFro) * 76;
      const g = siteGates(s);
      return `<rect x="${x.toFixed(1)}" y="${(96 - oh).toFixed(1)}" width="${barW.toFixed(1)}" height="${oh.toFixed(1)}" fill="${g.div ? COLORS.teal : '#CBD5E1'}"/>` +
        `<rect x="${x.toFixed(1)}" y="${(196 - fh).toFixed(1)}" width="${barW.toFixed(1)}" height="${fh.toFixed(1)}" fill="${g.epi ? COLORS.amber : '#CBD5E1'}"/>`;
    })
    .join('\n');
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
  <rect width="${w}" height="${h}" fill="#FFFFFF"/>
  <text x="8" y="20" font-family="Inter,sans-serif" font-size="11" fill="#0F172A">ω_i</text>
  <text x="8" y="128" font-family="Inter,sans-serif" font-size="11" fill="#0F172A">Σ‖J‖</text>
  ${rects}
</svg>`;
}

function handleExport(kind) {
  if (!state.landscape || !state.cohort) return;
  const name = (state.packMeta?.name || 'hyphaeon').toLowerCase().replace(/[^a-z0-9]+/g, '_');
  const sites = state.landscape.sites;
  if (kind === 'tsv' || kind === 'csv') {
    const sep = kind === 'tsv' ? '\t' : ',';
    const header = ['pos_1', 'wt', 'call', 'omega', 'alpha', 'beta', 'eta', 'rho', 'sum_fro', 'deg', 'dll_r3_r2a', 'dll_r3_r0', 'teff'].join(sep);
    const body = sites
      .map((s) => [s.pos_1, s.wt, s.call, s.omega, s.alpha, s.beta, s.eta, s.rho, s.sum_fro, s.deg, s.dll_r3_r2a, s.dll_r3_r0, s.teff].join(sep))
      .join('\n');
    downloadBlob(`${name}_sites.${kind}`, `${header}\n${body}\n`, 'text/plain');
  } else if (kind === 'json') {
    downloadBlob(`${name}_results.json`, JSON.stringify({ cohort: state.cohort, landscape: state.landscape }, null, 2), 'application/json');
  } else if (kind === 'fasta') {
    downloadBlob(`${name}_aligned.fasta`, state.cohort.aligned_fasta, 'text/plain');
  } else if (kind === 'newick') {
    downloadBlob(`${name}_tree.nwk`, state.cohort.newick + '\n', 'text/plain');
  } else if (kind === 'svg') {
    downloadBlob(`${name}_tracks.svg`, buildTracksSvgExport(), 'image/svg+xml');
  } else if (kind === 'cli') {
    const cmd = `hyphaeon-gen analyze --fasta ${name}.fasta --model-tier ${state.tier} --tau-j ${state.params.tau_j.toFixed(2)} --omega-min ${state.params.omega_min.toFixed(2)} --readout ${state.params.readout_mode}`;
    navigator.clipboard?.writeText(cmd).catch(() => {});
  }
}

function wireEvents() {
  document.getElementById('modeGuidedBtn').addEventListener('click', () => setMode('guided'));
  document.getElementById('modeWorkbenchBtn').addEventListener('click', () => setMode('workbench'));
  document.getElementById('guidedToWorkbenchBtn').addEventListener('click', () => setMode('workbench'));

  document.getElementById('sampleSelect').addEventListener('change', (e) => {
    state.lastPackUrl = e.target.value;
  });
  document.getElementById('runSampleBtn').addEventListener('click', () => {
    const packUrl = document.getElementById('sampleSelect').value;
    loadShowcasePack(packUrl, false);
  });
  document.getElementById('landingInputBtn').addEventListener('click', () => {
    document.getElementById('inputModal').classList.add('open');
  });
  document.getElementById('landingTierSelect').addEventListener('change', (e) => {
    state.tier = e.target.value;
    document.getElementById('tierQuickSelect').value = e.target.value;
    document.getElementById('modalTierSelect').value = e.target.value;
  });
  document.querySelectorAll('[data-run-pack]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const packUrl = btn.dataset.runPack;
      loadShowcasePack(packUrl, false);
    });
  });

  // Export menu toggle
  const exportBtn = document.getElementById('exportMenuBtn');
  const exportMenu = document.getElementById('exportMenu');
  exportBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    exportMenu.classList.toggle('open');
  });
  document.addEventListener('click', () => exportMenu.classList.remove('open'));
  exportMenu.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-export]');
    if (btn) handleExport(btn.dataset.export);
  });

  // Input modal & drag-and-drop
  const inputModal = document.getElementById('inputModal');
  const closeInput = () => inputModal.classList.remove('open');
  document.getElementById('openInputBtn').addEventListener('click', () => inputModal.classList.add('open'));
  document.getElementById('closeInputModalBtn').addEventListener('click', closeInput);
  document.getElementById('cancelInputBtn').addEventListener('click', closeInput);

  const dropZone = document.getElementById('fastaDropZone');
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      document.getElementById('customFastaInput').value = await file.text();
    }
  });
  document.getElementById('fastaFileInput').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (file) {
      document.getElementById('customFastaInput').value = await file.text();
    }
  });

  document.getElementById('runCustomBtn').addEventListener('click', async () => {
    const fastaText = document.getElementById('customFastaInput').value;
    const errMsg = validateCodonFastaClient(fastaText);
    const errEl = document.getElementById('inputValidationError');
    if (errMsg) {
      errEl.textContent = errMsg;
      return;
    }
    errEl.textContent = '';
    const tier = document.getElementById('modalTierSelect').value;
    const passMode = document.getElementById('modalPassSelect').value;
    state.tier = tier;
    state.passMode = passMode;
    document.getElementById('tierQuickSelect').value = tier;
    document.getElementById('passModeSelect').value = passMode;
    closeInput();
    try {
      const res = await callWorker('run_custom', {
        name: 'Custom Coding Cohort',
        fastaText,
        newickText: document.getElementById('customNewickInput').value,
        forceSquint: document.getElementById('modalForceSquintChk').checked,
        tier,
        passMode,
        params: state.params,
      });
      await applyWorkerCohortResult(res);
    } catch (err) {
      console.error(err);
      alert(`Custom cohort failed: ${err.message}`);
    }
  });

  // Help modal
  const helpModal = document.getElementById('helpModal');
  document.getElementById('helpBtn').addEventListener('click', () => helpModal.classList.add('open'));
  document.getElementById('closeHelpModalBtn').addEventListener('click', () => helpModal.classList.remove('open'));

  // Parameter ribbon events
  document.getElementById('presetSelect').addEventListener('change', (e) => {
    const p = PRESETS[e.target.value];
    if (p) {
      state.params = { ...p };
      applyRibbonParams();
    }
  });
  document.getElementById('readoutSelect').addEventListener('change', (e) => {
    state.params.readout_mode = e.target.value;
    applyRibbonParams();
  });
  document.getElementById('tauJSlider').addEventListener('input', (e) => {
    state.params.tau_j = parseFloat(e.target.value);
    applyRibbonParams();
  });
  document.getElementById('etaMinSlider').addEventListener('input', (e) => {
    state.params.eta_min = parseFloat(e.target.value);
    applyRibbonParams();
  });
  document.getElementById('omegaMinSlider').addEventListener('input', (e) => {
    state.params.omega_min = parseFloat(e.target.value);
    applyRibbonParams();
  });
  document.getElementById('resetParamsBtn').addEventListener('click', () => {
    document.getElementById('presetSelect').value = 'balanced';
    state.params = { ...DEFAULT_PARAMS };
    applyRibbonParams();
  });

  document.getElementById('tierQuickSelect').addEventListener('change', (e) => {
    state.tier = e.target.value;
  });
  document.getElementById('passModeSelect').addEventListener('change', (e) => {
    state.passMode = e.target.value;
  });
  document.getElementById('runLiveOnnxBtn').addEventListener('click', () => {
    loadShowcasePack(state.lastPackUrl, true);
  });
  document.getElementById('guidedRunLiveBtn').addEventListener('click', () => {
    loadShowcasePack(state.lastPackUrl, true);
  });

  // Matrix filtering & sorting & clicking
  document.getElementById('siteSearchInput').addEventListener('input', (e) => {
    state.search = e.target.value;
    renderSiteMatrix();
  });
  document.getElementById('sortSelect').addEventListener('change', (e) => {
    state.sort = e.target.value;
    renderSiteMatrix();
  });
  document.querySelectorAll('.filter-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-pill').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.filter = btn.dataset.filter;
      renderSiteMatrix();
    });
  });
  document.getElementById('siteTableBody').addEventListener('click', (e) => {
    const tr = e.target.closest('tr[data-site-idx]');
    if (tr) selectSite(parseInt(tr.dataset.siteIdx, 10), false);
  });

  // Tracks zoom
  document.getElementById('zoomFocusBtn').addEventListener('click', () => {
    if (!state.landscape) return;
    const n = state.landscape.sites.length;
    const a = Math.max(0, state.selectedSiteIdx - 30);
    const b = Math.min(n - 1, state.selectedSiteIdx + 30);
    state.zoomRange = [a, b];
    document.getElementById('trackRangeLabel').textContent = `Showing codons ${state.landscape.sites[a].pos_1}–${state.landscape.sites[b].pos_1}`;
    renderCurrentModeGraphics();
  });
  document.getElementById('zoomAllBtn').addEventListener('click', () => {
    state.zoomRange = null;
    document.getElementById('trackRangeLabel').textContent = 'Showing all codons · Scrub to inspect, click to lock focal residue';
    renderCurrentModeGraphics();
  });

  attachTracksInteraction('wbTracksCanvas');
  attachTracksInteraction('guidedTracksCanvas');

  // Inspector tabs
  const switchTab = (tabName) => {
    state.activeTab = tabName;
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabName));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('hidden', p.id !== `tab-${tabName}`));
    if (tabName === 'contacts') renderContactDetail();
  };
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Contacts table click
  document.getElementById('contactsTableBody').addEventListener('click', (e) => {
    const tr = e.target.closest('tr[data-edge-idx]');
    if (tr) selectEdge(parseInt(tr.dataset.edgeIdx, 10));
  });

  // Guided findings pills
  document.getElementById('guidedFindingPills').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-finding-idx]');
    if (btn) selectSite(parseInt(btn.dataset.findingIdx, 10), false);
  });

  // Variant scoring buttons
  document.getElementById('addWorstMutBtn').addEventListener('click', () => {
    if (!state.siteDetail || !state.landscape) return;
    const s = state.landscape.sites[state.selectedSiteIdx];
    const alt = state.siteDetail.aa_profiles.filter((a) => !a.is_wt).sort((a, b) => b.delta_e - a.delta_e)[0];
    if (alt) {
      document.getElementById('wbMutInput').value = `${s.wt}${s.pos_1}${alt.aa}`;
      switchTab('variants');
      runVariantScoring(`${s.wt}${s.pos_1}${alt.aa}`, 'wbMutOutput', document.getElementById('focalTaxonSelect').value, document.getElementById('carrierTaxonSelect').value);
    }
  });
  document.getElementById('wbSuggestMutBtn').addEventListener('click', () => {
    if (!state.landscape || !state.landscape.contacts.length) return;
    const c = state.landscape.contacts[0];
    const alt = (w) => (w === 'R' ? 'E' : 'R');
    document.getElementById('wbMutInput').value = `${c.wt_i}${c.pos_i_1}${alt(c.wt_i)}, ${c.wt_j}${c.pos_j_1}${alt(c.wt_j)}`;
  });
  document.getElementById('wbScoreMutBtn').addEventListener('click', () => {
    runVariantScoring(
      document.getElementById('wbMutInput').value,
      'wbMutOutput',
      document.getElementById('focalTaxonSelect').value,
      document.getElementById('carrierTaxonSelect').value,
    );
  });
  document.getElementById('guidedScoreBtn').addEventListener('click', () => {
    runVariantScoring(document.getElementById('guidedMutInput').value, 'guidedMutResult');
  });

  // Homolog generation
  document.getElementById('wbGenRunBtn').addEventListener('click', async () => {
    const nSeqs = parseInt(document.getElementById('genNSeqsInput').value, 10) || 5;
    const branchT = parseFloat(document.getElementById('genBranchTInput').value) || 0.5;
    const useEquilibrium = document.getElementById('genEqSelect').value === 'true';
    const enableRung6 = document.getElementById('genRung6Chk').checked;
    const res = await callWorker('generate_homologs', { nSeqs, branchT, useEquilibrium, enableRung6, seed: 42 });
    state.lastGeneratedFasta = res.fasta;
    document.getElementById('wbGenDownloadBtn').disabled = false;
    document.getElementById('wbGenSummary').innerHTML = `
      <table class="data-table">
        <thead><tr><th>ID</th><th class="num">AA Id</th><th class="num">AA Div</th><th class="num">C3pG1 O/E</th><th class="num">GC3</th></tr></thead>
        <tbody>${res.sequences
          .map(
            (q) => `<tr><td class="mono">${escapeHtml(q.id)}</td><td class="num mono">${(q.aa_identity * 100).toFixed(1)}%</td><td class="num mono">${(q.aa_divergence * 100).toFixed(1)}%</td><td class="num mono">${fmt(q.c3pg1_oe, 3)}</td><td class="num mono">${(q.gc3 * 100).toFixed(1)}%</td></tr>`,
          )
          .join('')}</tbody>
      </table>`;
  });
  document.getElementById('wbGenDownloadBtn').addEventListener('click', () => {
    if (state.lastGeneratedFasta) {
      downloadBlob('hyphaeon_homologs_codons.fasta', state.lastGeneratedFasta, 'text/plain');
    }
  });
  document.getElementById('guidedGenBtn').addEventListener('click', async () => {
    const branchT = parseFloat(document.getElementById('guidedBranchT').value) || 0.5;
    const enableRung6 = document.getElementById('guidedRung6Chk').checked;
    const res = await callWorker('generate_homologs', { nSeqs: 3, branchT, useEquilibrium: false, enableRung6, seed: 77 });
    const lines = res.sequences.map((q) => `${q.id} | id=${(q.aa_identity * 100).toFixed(1)}% | C3pG1=${fmt(q.c3pg1_oe, 3)} | ${q.dna.slice(0, 60)}...`);
    document.getElementById('guidedGenOut').textContent = lines.join('\n');
  });

  // Cache inspection/clear
  document.getElementById('clearCacheBtn').addEventListener('click', async () => {
    const st = await callWorker('cache_status');
    const mb = st.entries.reduce((acc, e) => acc + (e.bytes || 0), 0) / 1048576;
    if (confirm(`Cached browser assets: ${st.entries.length} files (${mb.toFixed(1)} MB). Clear browser cache?`)) {
      await callWorker('clear_cache');
      document.getElementById('clearCacheBtn').textContent = 'Cache: 0 MB';
    }
  });

  // Global Keyboard Shortcuts
  document.addEventListener('keydown', (e) => {
    const tag = (document.activeElement?.tagName || '').toUpperCase();
    const typing = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

    if (e.key === 'Escape') {
      inputModal.classList.remove('open');
      helpModal.classList.remove('open');
      exportMenu.classList.remove('open');
      if (typing && document.activeElement.id === 'siteSearchInput') {
        document.activeElement.value = '';
        state.search = '';
        document.activeElement.blur();
        renderSiteMatrix();
      }
      return;
    }

    if (typing) return;

    if (e.key === 'm') {
      setMode(state.mode === 'guided' ? 'workbench' : 'guided');
    } else if (e.key === '/') {
      e.preventDefault();
      if (!state.landscape) return;
      if (state.mode !== 'workbench') setMode('workbench');
      document.getElementById('siteSearchInput').focus();
    } else if (e.key === 'r') {
      if (!state.landscape) return;
      document.getElementById('presetSelect').value = 'balanced';
      state.params = { ...DEFAULT_PARAMS };
      applyRibbonParams();
    } else if (e.key === '?' || (e.key === '/' && e.shiftKey)) {
      helpModal.classList.toggle('open');
    } else if (e.key === '1') switchTab('site');
    else if (e.key === '2') switchTab('contacts');
    else if (e.key === '3') switchTab('variants');
    else if (e.key === '4') switchTab('generate');
    else if (e.key === 'j' || e.key === 'ArrowDown' || e.key === 'k' || e.key === 'ArrowUp') {
      const rows = getFilteredSites();
      if (!rows.length) return;
      e.preventDefault();
      const curPos = rows.findIndex((r) => r.idx === state.selectedSiteIdx);
      const step = e.key === 'j' || e.key === 'ArrowDown' ? 1 : -1;
      const nxt = curPos < 0 ? 0 : Math.max(0, Math.min(rows.length - 1, curPos + step));
      selectSite(rows[nxt].idx, true);
    }
  });

  window.addEventListener('resize', () => renderCurrentModeGraphics());
}

async function boot() {
  setMode(resolveInitialMode());
  wireEvents();
  try {
    const info = await callWorker('init');
    document.getElementById('statusBackend').textContent = info.webgpuAvailable
      ? 'WASM + WebGPU Ready (opt-in idle)'
      : 'WASM + ORT-WASM Ready (opt-in idle)';
    const cacheSt = await callWorker('cache_status');
    const mb = cacheSt.entries.reduce((acc, e) => acc + (e.bytes || 0), 0) / 1048576;
    document.getElementById('clearCacheBtn').textContent = `Cache: ${mb.toFixed(1)} MB`;
  } catch (err) {
    console.error(err);
    document.getElementById('statusBackend').textContent = `Boot error: ${err.message}`;
  }
}

boot();
