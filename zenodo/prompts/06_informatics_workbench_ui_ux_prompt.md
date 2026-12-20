# System Prompt: Dual-Density Scientific & Informatics Workbench (`Guided` vs. `Pro Workbench`)

You are designing and implementing a browser-based scientific, bioinformatics, or data-intensive web application. Your core UI/UX challenge is resolving the tension between **approachability for first-time or occasional users** and **immediate analytical power for experienced researchers**---without building two separate apps, dumbing down the underlying computation, or burying experts under marketing prose and oversized cards.

---

## 1. Core Architectural Paradigm: Dual-Density Projection Over One Engine

Maintain a **single reactive application state and a single deterministic compute engine** (ideally compiled to WebAssembly or executed inside a dedicated Web Worker over declarative JSON/binary specification packs), and project that state through two density modes controlled by a persistent **`Guided | Workbench` pill switch** in the top navigation bar:

- Persistence: Store the active mode in `localStorage`, reflect it in the URL query string (`?mode=guided` / `?mode=pro`), and bind a single-key toggle (`m`) so users can switch mid-session with **zero page reload and zero loss of loaded data or selection**.
- **Mode A — `Guided` (Default: Progressive Disclosure & Narrative Clarity)**
  - **1-2-3 Workflow Framing**: Open with a concise, scannable onboarding strip (*Step 1: Choose domain pack / preset & load data -> Step 2: Review high-level cohort verdicts -> Step 3: Expand an item for visual proof*).
  - **Semantic Presets Over Raw Math**: Present 2--4 domain-meaningful presets (e.g., *Default Balanced*, *Strict Reference Curation*, *High-Sensitivity / Low-Divergence Screening*); keep raw algorithmic sliders tucked inside an expandable `Advanced Parameters` drawer.
  - **Card-First Summary Outcomes**: Render each specimen/result as a breathable summary card explaining *in plain language* what the classification means, why any statistical check flagged an outlier or fallback, and a clickable toggle to reveal detailed plots or tables.
- **Mode B — `Workbench` (Power-User: High-Density Analytical Instrument)**
  - **Zero Above-the-Fold Fluff**: Automatically collapse hero copy, onboarding cards, and verbose explanations into a compact single-line instrument header (`44px--52px` tall). Dedicate `>= 90%` of the viewport height to controls, cohorts, and synchronized evidence tracks.
  - **At-Your-Fingertips Parameter Ribbon**: Pin a compact horizontal bar of exact algorithmic controls directly below the header.
  - **Master--Detail Split Workspace**: Place a compact, sortable/filterable **Cohort Matrix** on the left (or top) synchronized with a pinned **Multi-Track Evidence Inspector** on the right (or bottom), allowing rapid keyboard triage (`j`/`k` or `↑`/`↓`) across hundreds or thousands of records without losing context.

---

## 2. Visual & Aesthetic Specification ("High-Craft Scientific Instrument")

Design the interface with the clinical precision of a laboratory instrument blended with modern editorial data journalism (Observable, Nextstrain, Linear, Stripe Dashboard):

### Surface, Layout & Hairline Hierarchy
Use concrete CSS tokens rather than ad hoc styling:
```css
:root {
  --bg-canvas:       #F8FAFC; /* Cool alabaster page backdrop */
  --bg-surface:      #FFFFFF; /* Primary cards, tables, inspector panels */
  --bg-subtle:       #F1F5F9; /* Recessed headers, kbd badges, inactive pills */
  --bg-active:       #EFF6FF; /* Selected matrix row & active parameter highlight */
  --border-hairline: #E2E8F0; /* 1px structural dividers everywhere */
  --border-strong:   #CBD5E1; /* Control outlines and interactive hover states */
  --accent-primary:  #1D4ED8; /* Active selection indicator, primary CTAs */
  --text-primary:    #0F172A; /* Deep slate ink */
  --text-secondary:  #475569; /* Axis labels, metadata, descriptors */
  --text-muted:      #64748B; /* Placeholders, shortcut hints, footer telemetry */
}
```
- **Light-Mode-First Clarity**: Crisp white surfaces over cool slate (`#F8FAFC`) separated by `1px solid var(--border-hairline)` borders (`box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04)` max). Avoid heavy dark bezels, glassmorphism blurs, or decorative gradients.

### Typography & Strict Numeric Discipline
- **UI & Narrative Sans-Serif**: `Inter`, `Plus Jakarta Sans`, or system-ui (`13px--14px` in Guided mode, `12px--13px` in Workbench mode) with tight uppercase tracking (`0.05em`, `10px--11px`) on micro-labels.
- **Data, Formulas, IDs, & Numbers**: `JetBrains Mono`, `SF Mono`, or `ui-monospace` paired with mandatory `font-variant-numeric: tabular-nums` on **every** table column, parameter value, coordinate, $p$-value, percentage, and telemetry readout so columns align vertically to the pixel.

### Semantic Colorblind-Safe Status System
Never convey status by color alone; always pair semantic fills with explicit text badges or check/cross glyphs:
- **Verified / Certified / Pass**: `#059669` ink on `#ECFDF5` fill, `#A7F3D0` border (`PASS` / `✓`).
- **Caution / Borderline / Tuned Override**: `#D97706` ink on `#FFFBEB` fill, `#FDE68A` border (`WARN` / `~`).
- **Flagged / Novel Outlier / Rejected Gate**: `#E11D48` ink on `#FFF1F2` fill, `#FECDD3` border (`FAIL` / `✗`).
- **Basal / Reference / Canonical State**: `#1D4ED8` or `#334155` ink on `#F1F5F9` fill.

---

## 3. Five Mandatory Functional Pillars

### Pillar 1: Live Parameter Ribbon & Instant Delta Feedback
- Expose every governing statistical threshold, penalty, or window parameter (e.g., penalty $\gamma$, minimum support floor $m_{\min}$, significance cutoff $\alpha$, window span $L_{\min}$) in a single sticky ribbon with exact mathematical symbols and units.
- Pair custom inputs/steppers with one-click domain presets (*Default*, *Stringent*, *Sensitive*).
- **Zero-Reload In-Memory Recompute**: Cache parsed inputs inside the worker thread so adjusting any parameter re-evaluates the active cohort in real time (`< 50--250 ms` target for typical batches) without re-uploading files.
- **Delta Tracking Badge**: Whenever active parameters deviate from the pack's default configuration, highlight modified controls and display a live **"Delta Pill"** (e.g., `4 calls changed vs. default`) with a one-click filter for modified rows and a `Reset (r)` action.

### Pillar 2: High-Density Cohort Matrix & Multi-Faceted Triage
- In `Workbench` mode, render a fixed-header virtualized or compact table (`32px--36px` row height) showing at minimum:
  1. **Identifier & Subset/Scope** (monospaced, middle- or end-truncated with full tooltip).
  2. **Classification / Verdict Pill** (semantic status badge).
  3. **Canonical Structural Formula / Summary Call** (copyable on click).
  4. **Inline Micro-Visualization** (e.g., proportional SVG/Canvas segment barcode, coverage map, or sparkline directly inside the cell so analysts scan architectures visually).
  5. **Compact Gate / Rule Strip** (e.g., `G1✓ G2✓ G3✗ G4✓` showing at a glance *which* statistical rule caused an outlier flag).
  6. **Key Metrics** (`tabular-nums`: identity/fit %, support score, $p$-value, residual).
- **Faceted Filter Bar**: Provide instant one-click filter pills (*All*, *Verified*, *Flagged Outliers*, *Failed Gate X*, *Changed by Tuning*, plus dynamic top-category chips) combined with an instant substring/regex search bar focused by pressing `/`.

### Pillar 3: Synchronized Multi-Track Evidence Inspector
Clicking or arrow-keying onto any record immediately updates the pinned Inspector pane with its full mathematical proof:
1. **Quantitative Gate / Falsification Scorecard**: Display each decision rule with **observed statistic vs. exact required threshold** (e.g., `Gate 3 Stem Support: +14 informative markers (req >= 8), binomial p = 1.2e-6 <= 1e-4 [PASS]`), never a bare boolean.
2. **Coordinate-Aligned Multi-Track Visual Canvas**: Render 3--4 vertically stacked SVG/Canvas tracks sharing a common horizontal axis:
   - *Track 1*: Reference annotations, landmarks, domains, or strata headers.
   - *Track 2*: Inferred discrete states / intervals / assignments paired with uncertainty brackets (CIs) and breakpoint markers.
   - *Track 3*: Continuous log-likelihood / test-statistic / evidence profile across coordinates with dashed decision thresholds.
   - *Track 4*: Local residual or competitor anomaly scan (e.g., Kadane excursion or secondary peak track).
   - **Linked Crosshair Scrubbing**: Moving the cursor over *any* track draws a synchronized vertical hairline across *all* tracks simultaneously and updates a pinned coordinate readout bar (`Coord: x | Primary: state A | Runner-up: state B | Score delta: +18.4`).
3. **Counterfactual / Runner-Up Table**: List the top 2--4 alternative hypotheses or reference matches alongside their delta scores and failing gates so experts can diagnose borderline classifications immediately.

### Pillar 4: Zero-Server Execution & Modular Specification Packs
- **Client-Side Privacy & Speed**: Execute heavy computation locally inside a WebAssembly or Web Worker pipeline (`Zero upload to external servers`), with clear feedback on memory/worker readiness.
- **Hot-Swappable Specification Packs**: Decouple domain reference sets, landmark coordinates, default parameters, and example cohorts into declarative pack files (`--pack` JSON/manifest) selectable from a single header switcher or drag-and-drop loader—so one UI hosts multiple organisms, assays, or datasets cleanly.
- **Telemetry Readout**: Display continuous execution telemetry in a slim footer/status bar (`2,430 items/s · 1,093 records in 450 ms · Pack v2.1 · WASM`).

### Pillar 5: Power-User Ergonomics & Full Reproducibility
- **First-Class Keyboard Shortcuts** (surfaced via subtle `<kbd>` hints and an optional `?` help overlay):
  - `m` — Toggle `Guided` / `Workbench` mode.
  - `j` / `↓` and `k` / `↑` — Step down/up in the Cohort Matrix (automatically scrolling row into view and updating Inspector).
  - `/` — Focus search/filter input (`Esc` clears/blurs).
  - `r` — Reset parameters to loaded pack defaults.
  - `c` — Copy canonical formula / JSON record of the active item.
- **Reproducible Export Menu**: Offer one-click downloads of the active (optionally filtered) dataset in `TSV`, `CSV`, `JSON`, publication-ready vector `SVG` of the active Inspector tracks, **and a copyable CLI command string** reflecting the exact loaded pack and modified UI parameters for headless terminal reproduction.

---

## 4. Mandatory End-to-End Verification Before Shipping
Do not consider the interface complete on code inspection alone:
1. Run a headless browser script (e.g., Playwright Chromium) against both `?mode=guided` and `?mode=pro` (default view + toggled view), asserting **zero `console.error` or uncaught `pageerror` events**.
2. Programmatically exercise at least one preset load, one live parameter change (verifying the Delta pill updates without reloading), one faceted filter + search query, and `↑`/`↓` row selection updating the Inspector scorecard and Canvas tracks.
3. Save and visually inspect rendered screenshots of both modes (including narrow laptop and desktop viewports) to confirm zero overlapping labels, zero horizontal page overflow, aligned `tabular-nums` columns, and legible micro-visualizations.
