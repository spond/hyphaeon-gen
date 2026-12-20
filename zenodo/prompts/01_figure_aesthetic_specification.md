# Nature-Grade Scientific Figure Aesthetic & Design Prompt

Use this specification whenever designing, redesigning, or restyling multi-panel scientific figures (schematics, conceptual comparisons, empirical data panels, and sequence/micro-data zoom-ins) in Python (`matplotlib`). The goal is the restrained, ultra-legible, graphic-first editorial aesthetic of flagship *Nature* / *Science* articles.

---

## 1. Core Visual Philosophy

1. **Editorial Restraint over Visual Noise:**
   - Never use bright RGB primaries, heavy black frames, drop shadows, 3D effects, or busy gridlines.
   - Build visual hierarchy with **soft cool off-white containers (`#F8F9FB`)**, **hairline borders (`#D8DFE8`)**, generous breathing room, and **desaturated, print-safe semantic hues**.
2. **Graphic-First, Zero Text Walls:**
   - A reader should understand every panel in 3 seconds *before* reading the caption.
   - Inside conceptual or algorithmic panels, **ban bullet lists and multi-sentence prose boxes**. Express mechanisms visually with compact schematic icons: bit-length comparison bars, mini 2D heatmaps/corridors, sparse node-edge graphs, clean cladograms, icon-swatch legends, and short 2–5 word labels.
3. **Macro-to-Micro Narrative Rhythm (Gold-Standard Figure 1 Pattern):**
   - **Panel A (Representation / Conceptual Contrast):** Side-by-side "status quo vs. new method" framed inside twin rounded containers linked by a single crisp transition arrow. Highlight failure modes of the status quo in muted crimson hatching (`///`) and dashed cut-lines.
   - **Panel B (Visual Workflow):** 3 clean left-to-right rounded module cards (`1 ... -> 2 ... -> 3 ...`) showing *how* the method works graphically rather than verbally.
   - **Panel C (Authentic Empirical Anchor + Micro-Data Callouts):** One real flagship biological/empirical trace with aligned multi-track axes (`sharex`), anchored directly to 2–3 side-by-side zoom-in cards beneath the x-axis via color-coded step-connector leader lines. Showing real sequence letters, raw spectra, or real data snippets grounds the abstraction immediately.

---

## 2. Locked *Nature* Editorial Color System

Every semantic hue is desaturated, print-safe, and colorblind-friendly, defined as a **3-step ramp** (`FG` primary ink/bar, `BG` soft tint surface, `LT` light border/fill):

```python
# Neutrals & Surfaces (NEVER use harsh #000000 for body ink or borders)
INK       = "#1E293B"   # Primary titles, arrows, strong emphasis
SUBINK    = "#475569"   # Axis labels, ticks, secondary annotations, outgroups
MUTED     = "#94A3B8"   # Reference/null lines, inactive elements
HAIR      = "#D8DFE8"   # Card borders, subtle dividers (or #CBD5E1 for inner boxes)
SURFACE   = "#F8F9FB"   # Soft rounded module container background

# 5-Hue Semantic Palette (use consistently across ALL figures in a manuscript!)
INDIGO    = "#2B4C7E"   # Primary signal / Type I / Featured method
INDIGO_BG = "#EDF2F8"
INDIGO_LT = "#BACBE2"

SAGE      = "#2E7D73"   # Secondary class / Type II / Refinement / Positive control
SAGE_BG   = "#EDF6F4"
SAGE_LT   = "#A9D5CE"

OCHRE     = "#C2882A"   # Third class / Type III / Baseline / Disordered / Unaligned
OCHRE_BG  = "#FAF5E8"
OCHRE_LT  = "#E8D2A2"
OCHRE_DK  = "#8A5E18"   # Dark ochre for crisp readable text on white/cream

TERRA     = "#B5493A"   # Fourth class / Type IV / Contrast state A
TERRA_BG  = "#F9EEEC"
TERRA_LT  = "#E3B4AD"

PLUM      = "#6C5B7B"   # Fifth class / Outgroup state B / Secondary axis
PLUM_BG   = "#F3EFF6"
PLUM_LT   = "#C8BCD4"

# Reserved strictly for errors, artifacts, contamination, or clipping
CRIMSON   = "#9E2A2B"
CRIMSON_BG = "#F8E7E7"
```

**Hard Color Rules:**
- Assign each semantic category (e.g., method, data tier, clade, condition) **one fixed hue across every figure in the entire paper**.
- Never use default Matplotlib `tab10`, bright royal blues (`#2563EB`), neon oranges (`#E67E22`), hot pinks (`#E11D48`), or rainbow/jet colormaps.
- Use `OCHRE_DK` (`#8A5E18`) instead of `OCHRE` for small text on light backgrounds so contrast stays razor-sharp in print.

---

## 3. Typography, `rcParams`, and Vector Output

```python
import matplotlib as mpl

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,          # TrueType embedding (editable in Illustrator)
    "ps.fonttype": 42,
    "font.size": 9.0,
    "axes.titlesize": 10.4,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
})
```

**Typography Hierarchy:**
- **Panel headers:** Bold uppercase letter + 3 spaces + bold sentence-case descriptive title (`"A   Flat rectangular alignment versus..."`), `10.0–10.5 pt`, `color=INK`, left-aligned (`loc="left"`). Never wrap `A`/`B`/`C` in boxes or circles.
- **Module / card headers:** `8.5–9.2 pt`, bold, `color=INK` (or semantic `FG` hue for color-coded cards).
- **Axis labels & key callouts:** `8.2–9.0 pt`.
- **Secondary micro-labels / footers:** `6.5–7.6 pt` (never below `6.4 pt` at a `13.8 in` canvas width).
- **Monospace sequence/code strips:** `family="monospace"`, `6.7–7.3 pt`.
- **Glyph Safety:** Avoid raw Unicode arrows/inequalities that Helvetica lacks (`→`, `≥`, `≤`) inside non-mathtext strings — use Matplotlib mathtext (`r"$\Delta L \leq 0$"`, `r"$\to$"`) or crisp vector `FancyArrowPatch` arrows so PDF export emits zero missing-glyph warnings.

---

## 4. Geometric & Component Craft

1. **Rounded Module Containers:**
   - Use `FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.7", facecolor=SURFACE, edgecolor=HAIR, lw=0.85, zorder=0)`.
   - Inside schematic panels, use white inner plot frames (`facecolor="white", edgecolor="#CBD5E1", lw=0.8`) for embedded diagrams/matrices so figures read with clean layered depth.
2. **Restrained Connectors & Arrows:**
   - Primary stage arrows: `FancyArrowPatch(..., arrowstyle="-|>,head_length=5,head_width=3.5", color=INK, lw=1.35)`.
   - Feedback / refinement arcs: dashed `SAGE` curved arrows (`connectionstyle="arc3,rad=-0.28", ls="--", lw=1.2`).
   - Inline data callout arrows: thin `arrowstyle="->", lw=0.95`, with soft white halo padding (`bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.2)`) whenever an annotation crosses plotted bars or curves.
3. **Aligned Multi-Track Empirical Panels (`GridSpec` + `sharex`):**
   - Stack lightweight annotation tracks (domain bar, categorical tier ribbon) directly above quantitative tracks (continuous curve shaded against a dashed neutral/null reference line, then posterior/bar track) using `subgridspec(..., hspace=0.16–0.22)`.
   - Highlight key structural/functional intervals vertically across tracks using subtle `axvspan(..., color=INDIGO_BG, alpha=0.80, zorder=0)`.
   - Place compact horizontal color-chip legends cleanly in the top-right header margin (`clip_on=False`) rather than floating inside data axes.
4. **Zoom-In Real-Data / Sequence Callout Cards:**
   - Connect macro-track coordinates to side-by-side bottom cards using right-angle step-connector leader lines (`plot([x_top, x_top, x_card, x_card], ...)`) anchored by a small solid dot (`scatter(..., s=14)`) positioned cleanly *below* the macro x-axis title with generous vertical clearance.
   - **Aligned regions:** Render per-residue columns on an exact grid, shading conserved columns with soft pastel tiles (`INDIGO_BG` / `SAGE_BG`) and bolding majority letters; leave non-conserved residues clean white/grey so conservation jumps out visually.
   - **Absent / clade-restricted taxa:** Render explicit dotted grey lines (`ls=":"`) with an italic inline note (e.g., *"unpaired in fishes (no forced columns)"*) rather than empty blank space or artificial gap dashes.
   - **Deliberately unaligned / disordered regions:** Bracket with compact locked flanking anchor boxes (`INDIGO_BG`), place a dashed-border rounded container (`OCHRE_BG`, `ls="--"`) in the middle, and render each sequence as a **proportional-width rounded white pill containing its raw unaligned string + bold length badge (`95 aa`, `62 aa`, ...)** — ZERO vertical column grid and ZERO artificial `-` gaps.
   - Give every card a crisp italic 1-line bottom takeaway cleanly separated from inner borders.

---

## 5. Layout Discipline, Scientific Integrity & Mandatory Visual QA

1. **Zero Hardcoded Mock Data:**
   - Load every empirical trace, error bar, posterior, count, and sequence excerpt programmatically from audited data files (SQLite, JSON, CSV). Never draw synthetic placeholder curves as empirical data.
2. **Publication Sizing & LaTeX Fit:**
   - Export both vector PDF (`bbox_inches="tight", dpi=300`) and high-res PNG (`dpi=260`) on a crisp white background (`facecolor="white"`).
   - Keep full-page multi-panel figures near `13.8 in` width and `<= 12.1 in` height so they fit cleanly on a single manuscript page alongside a detailed caption without triggering LaTeX `Float too large` warnings.
3. **Mandatory Pixel-Level Visual Inspection Loop:**
   - **Always view the rendered PNG image after every generation** before presenting or embedding it.
   - Explicitly audit for:
     - [ ] Zero overlapping text, borders, ticks, leader dots, or axis labels.
     - [ ] Balanced whitespace inside every rounded card (equal top/bottom padding; footers cleanly clear of inner dashed boxes).
     - [ ] Readable typography when zoomed out to single-page print size.
     - [ ] Consistent semantic colors across all panels and against the rest of the manuscript.
     - [ ] Exact numeric and biological agreement between plotted labels, data files, and caption text.
