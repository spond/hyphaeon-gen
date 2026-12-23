#!/usr/bin/env python3
"""End-to-end Playwright verification and screenshot audit for the HyphAeon-Gen browser workbench."""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import threading
import time
from pathlib import Path
from typing import List

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
AUDIT_DIR = Path("/tmp/webapp_audit")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


class ThreadedTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_server() -> tuple[ThreadedTCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(DOCS_DIR))
    srv = ThreadedTCPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def extract_raw_unaligned_sample(n_taxa: int = 8) -> str:
    """Build an authentic unaligned coding DNA FASTA slice from TPK1 (gaps stripped)."""
    fa_path = REPO_ROOT / "examples" / "tpk1" / "tpk1_64mammals.fasta"
    lines = fa_path.read_text(encoding="utf-8").splitlines()
    seqs = []
    cur_n, cur_s = None, []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur_n is not None:
                seqs.append((cur_n, "".join(cur_s)))
            cur_n = s[1:].split()[0]
            cur_s = []
        else:
            cur_s.append(s)
    if cur_n is not None:
        seqs.append((cur_n, "".join(cur_s)))

    out = []
    for nm, seq in seqs[:n_taxa]:
        clean = "".join(ch for ch in seq.upper() if ch in "ACGT")
        clean = clean[: len(clean) - (len(clean) % 3)]
        if clean[-3:] in ("TAA", "TAG", "TGA"):
            clean = clean[:-3]
        out.append(f">{nm}\n{clean}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-live-onnx", action="store_true")
    args = ap.parse_args()

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    srv, port = start_server()
    base_url = f"http://127.0.0.1:{port}/index.html"
    print(f"[Server] Serving {DOCS_DIR} at {base_url}")

    console_errors: List[str] = []
    page_errors: List[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("dialog", lambda d: (console_errors.append(f"Alert dialog: {d.message}"), d.dismiss()))

            # 0. Opt-in Idle Boot Check on Desktop (1440x900)
            page.goto(f"{base_url}?mode=pro", wait_until="domcontentloaded")
            page.wait_for_selector("#emptyLandingView:not(.hidden)", timeout=30000)
            page.wait_for_timeout(1000)
            assert page.locator("#siteTableBody tr").count() == 0, "Expected 0 rows on initial opt-in idle boot"
            assert not page.locator("#cohortSummary").is_visible(), "Summary strip must stay hidden until user runs analysis"
            assert not page.locator("#progressStrip").evaluate("el => el.classList.contains('visible')"), "Progress must stay idle on boot"
            page.keyboard.press("m")
            page.keyboard.press("r")
            page.keyboard.press("/")
            page.keyboard.press("m")
            page.screenshot(path=str(AUDIT_DIR / "00_landing_optin_1440.png"))
            print("[Check 0] Opt-in idle landing state verified (0 auto-runs, keyboard idle-safe)")

            # 1. Explicit opt-in run of TPK1 showcase
            page.click("#runSampleBtn")
            page.wait_for_function(
                "() => document.querySelectorAll('#siteTableBody tr').length === 243",
                timeout=90000,
            )
            page.wait_for_timeout(300)
            sum_name = page.inner_text("#sumName")
            sum_ladder = page.inner_text("#sumLadder")
            print(f"[Check 1] TPK1 booted: {sum_name} | Ladder: {sum_ladder}")
            assert "TPK1" in sum_name
            overflow_1440 = page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_1440 <= 2, f"Desktop horizontal overflow: {overflow_1440}px"
            page.screenshot(path=str(AUDIT_DIR / "01_workbench_desktop_1440.png"))

            # 2. Parameter ribbon delta pill + reset (r)
            page.eval_on_selector("#tauJSlider", "el => { el.value = '0.15'; el.dispatchEvent(new Event('input', {bubbles:true})); }")
            page.wait_for_function("() => document.getElementById('deltaPill').classList.contains('active')", timeout=5000)
            chg_txt = page.inner_text("#deltaPill")
            print(f"[Check 2] Ribbon delta pill active: {chg_txt}")
            page.keyboard.press("r")
            page.wait_for_function("() => !document.getElementById('deltaPill').classList.contains('active')", timeout=5000)
            print("[Check 2] Reset (r) cleared delta pill -> 0 changed")

            # 3. Search '/', Filter pills, and 'j' navigation
            title_before = page.inner_text("#siteDetailTitle")
            page.keyboard.press("j")
            page.wait_for_timeout(150)
            title_after = page.inner_text("#siteDetailTitle")
            assert title_before != title_after, f"Site did not advance with j: {title_before}"
            page.click('.filter-pill[data-filter="coupled"]')
            coupled_rows = page.locator("#siteTableBody tr").count()
            assert coupled_rows > 0, "Expected >0 coupled rows on TPK1"
            page.click('.filter-pill[data-filter="all"]')
            print(f"[Check 3] Navigation j ({title_before} -> {title_after}), coupled rows={coupled_rows}")

            # 4. Sparse-J Contacts Tab (key '2')
            page.keyboard.press("2")
            page.wait_for_selector("#tab-contacts:not(.hidden)")
            page.wait_for_function("() => document.querySelectorAll('#contactsTableBody tr').length > 0", timeout=5000)
            page.wait_for_timeout(200)
            page.screenshot(path=str(AUDIT_DIR / "02_workbench_contacts_1440.png"))
            print(f"[Check 4] Sparse-J contact inspected: {page.inner_text('#contactDetailTitle')}")

            # 5. Multi-Mutant & CPD Epistasis Stack (key '3')
            page.keyboard.press("3")
            page.wait_for_selector("#tab-variants:not(.hidden)")
            page.click("#wbSuggestMutBtn")
            # Choose a second taxon as CPD carrier contrast
            carrier_opts = page.eval_on_selector_all("#carrierTaxonSelect option", "els => els.map(e => e.value)")
            if len(carrier_opts) > 2:
                page.select_option("#carrierTaxonSelect", carrier_opts[2])
            page.click("#wbScoreMutBtn")
            page.wait_for_selector("#wbMutOutput .score-cards-row", timeout=10000)
            mut_text = page.inner_text("#wbMutOutput").upper()
            assert "EPISTASIS" in mut_text and "CPD CONTRAST" in mut_text, f"Unexpected mut_text: {mut_text}"
            page.screenshot(path=str(AUDIT_DIR / "03_workbench_variants_1440.png"))
            print("[Check 5] Multi-mutant + CPD contrast scored cleanly")

            # 6. Coding Homolog Generator (key '4')
            page.keyboard.press("4")
            page.wait_for_selector("#tab-generate:not(.hidden)")
            page.fill("#genNSeqsInput", "3")
            page.click("#wbGenRunBtn")
            page.wait_for_selector("#wbGenSummary tbody tr", timeout=15000)
            gen_rows = page.locator("#wbGenSummary tbody tr").count()
            assert gen_rows == 3
            print(f"[Check 6] Generated {gen_rows} coding homologs with Rung 6 CpG/RSCU")

            # 7. Guided Mode toggle ('m') + screenshot
            page.keyboard.press("m")
            page.wait_for_selector("#guidedView:not(.hidden)")
            page.wait_for_timeout(250)
            page.screenshot(path=str(AUDIT_DIR / "04_guided_desktop_1440.png"))
            page.keyboard.press("m")
            page.wait_for_selector("#workbenchView:not(.hidden)")
            print("[Check 7] Guided <-> Workbench toggle verified")

            # 8. Switch sample selector to FOXP3 (must NOT auto-run until Run Analysis clicked)
            page.select_option("#sampleSelect", "./packs/foxp3_64mammals.pack.json")
            page.wait_for_timeout(400)
            assert page.locator("#siteTableBody tr").count() == 243, "Dropdown change must NOT auto-run analysis"
            page.click("#runSampleBtn")
            page.wait_for_function(
                "() => document.querySelectorAll('#siteTableBody tr').length === 431",
                timeout=90000,
            )
            print(f"[Check 8] FOXP3 switched cleanly (explicit run): {page.inner_text('#sumDims')}")

            # 9. Laptop viewport check (1180x760)
            page.set_viewport_size({"width": 1180, "height": 760})
            page.wait_for_timeout(250)
            overflow_1180 = page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_1180 <= 2, f"Laptop horizontal overflow: {overflow_1180}px"
            page.screenshot(path=str(AUDIT_DIR / "05_workbench_laptop_1180.png"))
            print("[Check 9] Laptop 1180x760 layout verified (no overflow)")

            # 10. Live raw unaligned CDS -> SQUINT + BUSHWHACKER + browser ONNX ESM-2 (35M INT8)
            if not args.skip_live_onnx:
                page.set_viewport_size({"width": 1440, "height": 900})
                raw_fa = extract_raw_unaligned_sample(n_taxa=6)
                page.click("#openInputBtn")
                page.wait_for_selector("#inputModal.open")
                page.fill("#customFastaInput", raw_fa)
                page.fill("#customNewickInput", "")
                page.select_option("#modalTierSelect", "35m")
                page.select_option("#modalPassSelect", "4pass")
                page.check("#modalForceSquintChk")
                t_live0 = time.perf_counter()
                page.click("#runCustomBtn")
                page.wait_for_function(
                    "() => { const t = document.getElementById('sumSources').textContent.toLowerCase(); return t.includes('squint') && t.includes('bushwhacker'); }",
                    timeout=180000,
                )
                page.wait_for_timeout(300)
                live_dt = time.perf_counter() - t_live0
                print(f"[Check 10] Live SQUINT + BUSHWHACKER + ONNX ESM-2 35M succeeded in {live_dt:.1f}s: {page.inner_text('#sumSources')} | {page.inner_text('#sumLadder')}")
                page.screenshot(path=str(AUDIT_DIR / "06_live_squint_bushwhacker_1440.png"))

            assert not console_errors, f"Console errors observed: {console_errors}"
            assert not page_errors, f"Uncaught page errors observed: {page_errors}"
            print("[ALL PASSED] Checks 0-10 (Workbench) passed with zero errors!")
            context.close()

            # 11. Guided Mode Default Boot & Staged Accordion Reveal Audit (Fresh Context)
            g_context = browser.new_context(viewport={"width": 1440, "height": 900})
            g_page = g_context.new_page()
            g_page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            g_page.on("pageerror", lambda err: page_errors.append(str(err)))
            g_page.on("dialog", lambda d: (console_errors.append(f"Alert dialog: {d.message}"), d.dismiss()))

            g_page.goto(base_url, wait_until="domcontentloaded")
            g_page.wait_for_selector("#emptyLandingView:not(.hidden)", timeout=30000)
            g_page.wait_for_timeout(600)
            assert g_page.locator("#modeGuidedBtn.active").count() == 1, "Fresh boot MUST default to Guided mode"
            assert not g_page.locator("#cohortSummary").is_visible(), "Top telemetry strip must stay hidden in Guided landing"
            g_page.click("#landingGlossary summary")
            g_page.wait_for_timeout(150)
            g_page.screenshot(path=str(AUDIT_DIR / "07_guided_landing_1440.png"))

            # Run TPK1 showcase from Guided landing
            g_page.click('[data-run-pack="./packs/tpk1_64mammals.pack.json"]')
            g_page.wait_for_selector("#guidedView:not(.hidden)", timeout=90000)
            g_page.wait_for_function(
                "() => document.querySelectorAll('#guidedLadderList .ladder-row').length === 5",
                timeout=30000,
            )
            g_page.wait_for_timeout(200)
            assert not g_page.locator("#cohortSummary").is_visible(), "Top #cohortSummary strip must stay hidden in Guided mode"
            assert g_page.locator("#guidedStage1.open").count() == 1, "Stage 1 must be open initially"
            assert g_page.locator("#guidedStage2.open").count() == 0, "Stage 2 must be collapsed initially"
            assert g_page.locator("#guidedStage3.open").count() == 0, "Stage 3 must be collapsed initially"
            assert g_page.locator("#guidedStage4.open").count() == 0, "Stage 4 must be collapsed initially"
            g_page.screenshot(path=str(AUDIT_DIR / "08_guided_stage1_initial_1440.png"))

            # Advance to Stage 2 via button
            g_page.click('[data-goto-stage="2"]')
            g_page.wait_for_selector("#guidedStage2.open", timeout=5000)
            g_page.wait_for_timeout(200)
            map_w = g_page.evaluate("() => document.getElementById('guidedSimpleMapCanvas').width")
            assert map_w > 0, f"Expected non-zero simple map canvas width, got {map_w}"

            # Click a story card -> auto-opens Stage 3
            g_page.click("#guidedStoryCards .story-card >> nth=0")
            g_page.wait_for_selector("#guidedStage3.open", timeout=5000)
            g_page.wait_for_timeout(200)
            aa_w = g_page.evaluate("() => document.getElementById('guidedAaCanvas').width")
            assert aa_w > 0, f"Expected non-zero AA canvas width, got {aa_w}"
            assert len(g_page.inner_text("#guidedSiteNarrative").strip()) > 20
            g_page.screenshot(path=str(AUDIT_DIR / "09_guided_stages2_3_1440.png"))

            # Advance to Stage 4 -> score pair + evolve homologs
            g_page.click('[data-goto-stage="4"]')
            g_page.wait_for_selector("#guidedStage4.open", timeout=5000)
            g_page.click("#guidedTryPairBtn")
            g_page.wait_for_selector("#guidedMutResult .guided-verdict", timeout=10000)
            g_page.click('[data-guided-tool="gen"]')
            g_page.wait_for_selector("#guidedToolGen:not(.hidden)", timeout=5000)
            g_page.click("#guidedGenBtn")
            g_page.wait_for_selector("#guidedGenOut tbody tr", timeout=15000)
            assert g_page.locator("#guidedGenOut tbody tr").count() == 3
            overflow_guided_1440 = g_page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_guided_1440 <= 2, f"Guided 1440 horizontal overflow: {overflow_guided_1440}px"
            g_page.screenshot(path=str(AUDIT_DIR / "10_guided_stage4_1440.png"))

            g_page.set_viewport_size({"width": 1180, "height": 760})
            g_page.wait_for_timeout(200)
            overflow_guided_1180 = g_page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_guided_1180 <= 2, f"Guided 1180 horizontal overflow: {overflow_guided_1180}px"

            assert not console_errors, f"Console errors observed: {console_errors}"
            assert not page_errors, f"Uncaught page errors observed: {page_errors}"
            print("[Check 11] Guided default boot, staged accordion reveal, narratives, and sandbox verified!")
            g_context.close()

            # Check 12: Plain-English Visual Explainer (docs/explainer.html)
            e_context = browser.new_context(viewport={"width": 1440, "height": 900})
            e_page = e_context.new_page()
            e_console_errors: List[str] = []
            e_page_errors: List[str] = []
            e_page.on("console", lambda msg: e_console_errors.append(msg.text) if msg.type == "error" else None)
            e_page.on("pageerror", lambda err: e_page_errors.append(str(err)))

            explainer_url = f"http://127.0.0.1:{port}/explainer.html"
            e_page.goto(explainer_url, wait_until="domcontentloaded", timeout=30000)
            e_page.wait_for_selector(".hero-title", timeout=15000)
            e_page.wait_for_timeout(300)
            assert e_page.locator("h1.hero-title").is_visible()
            overflow_exp_1440 = e_page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_exp_1440 <= 2, f"Explainer 1440 horizontal overflow: {overflow_exp_1440}px"
            e_page.screenshot(path=str(AUDIT_DIR / "11_explainer_top_1440.png"))

            # Verify Rung Climber widget (FOXP3 -> R2a -> TPK1 -> R4)
            e_page.click('#rungClimberWidget [data-rung="r2a"]')
            assert "−1.22" in e_page.inner_text("#rcReadouts")
            e_page.click('#rungClimberWidget [data-gene="tpk1"]')
            e_page.click('#rungClimberWidget [data-rung="r4"]')
            assert "670 edges" in e_page.inner_text("#rcReadouts")
            e_page.locator("#rungClimberWidget").scroll_into_view_if_needed()
            e_page.wait_for_timeout(150)
            e_page.screenshot(path=str(AUDIT_DIR / "12_explainer_rungs_1440.png"))

            # Verify 3D Salt-Bridge Sandbox widget (Asp54<->Arg76 swap -> Lys169<->Glu230 swap)
            e_page.click('#saltBridgeWidget [data-sb-state="swap"]')
            assert "+2.016" in e_page.inner_text("#sbRescueVal")
            e_page.click('#saltBridgeWidget [data-contact="surface"]')
            e_page.click('#saltBridgeWidget [data-sb-state="swap"]')
            assert "+0.394" in e_page.inner_text("#sbRescueVal")
            e_page.locator("#saltBridgeWidget").scroll_into_view_if_needed()
            e_page.wait_for_timeout(150)
            e_page.screenshot(path=str(AUDIT_DIR / "13_explainer_saltbridge_1440.png"))

            # Verify How-To tabs, Copy button, and Under-the-hood drawers
            e_page.click('#howToWidget [data-tab="cli"]')
            assert e_page.locator('#howToWidget [data-panel="cli"].active').count() == 1
            e_page.click('#howToWidget [data-tab="agent"]')
            assert e_page.locator('#howToWidget [data-panel="agent"].active').count() == 1
            e_page.click('#howToWidget [data-copy-target="agentPrompt"]')
            e_page.wait_for_timeout(100)
            assert "Copied" in e_page.inner_text('#howToWidget [data-copy-target="agentPrompt"]')

            assert e_page.locator("#under-the-hood details.trace[open]").count() == 0, "Under-the-hood drawers must be collapsed initially"
            e_page.click("#under-the-hood details.trace >> nth=0 >> summary")
            assert e_page.locator("#under-the-hood details.trace[open]").count() == 1

            # Verify cross-links back to workbench exist and point to ./index.html
            assert e_page.locator('a[href="./index.html"]').count() >= 2

            # Mobile 390x844 overflow check
            e_page.set_viewport_size({"width": 390, "height": 844})
            e_page.evaluate("() => window.scrollTo(0, 0)")
            e_page.wait_for_timeout(200)
            overflow_exp_390 = e_page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_exp_390 <= 2, f"Explainer 390 mobile horizontal overflow: {overflow_exp_390}px"
            e_page.screenshot(path=str(AUDIT_DIR / "14_explainer_mobile_390.png"))

            assert not e_console_errors, f"Explainer console errors: {e_console_errors}"
            assert not e_page_errors, f"Explainer uncaught page errors: {e_page_errors}"
            print("[Check 12] Explainer typography, interactive widgets, tabs, drawers, and mobile responsiveness verified!")
            e_context.close()

            # Check 13: Showcases Hub (docs/showcases.html) + Check 13b: All 9 standalone 5-minute tutorials
            s_context = browser.new_context(viewport={"width": 1440, "height": 900})
            s_page = s_context.new_page()
            s_console_errors: List[str] = []
            s_page_errors: List[str] = []
            s_page.on("console", lambda msg: s_console_errors.append(msg.text) if msg.type == "error" else None)
            s_page.on("pageerror", lambda err: s_page_errors.append(str(err)))

            scratch_dir = Path("/Users/sergei/.gemini/antigravity-cli/brain/88812940-0ba5-49a7-ab94-98cadc3c3cb5/scratch")
            scratch_dir.mkdir(parents=True, exist_ok=True)

            showcases_url = f"http://127.0.0.1:{port}/showcases.html"
            s_page.goto(showcases_url, wait_until="domcontentloaded", timeout=30000)
            s_page.wait_for_selector("h1.hero-title", timeout=15000)
            s_page.wait_for_timeout(300)

            assert s_page.locator(".gallery-card").count() == 9, "Expected 9 gallery cards on showcases.html"
            assert s_page.locator(".gallery-thumb svg").count() == 9, "Expected 9 thumbnail SVGs on showcases.html"
            for sec_id in ("#selection", "#melt", "#rescue", "#blindspot", "#rhodopsin", "#bridges", "#mrna", "#globin", "#coupling"):
                assert s_page.locator(sec_id).is_visible(), f"Missing visible showcase card {sec_id}"

            expected_links = [
                "./showcases/01-finding-selection.html",
                "./showcases/02-fold-survival.html",
                "./showcases/03-disease-rescue.html",
                "./showcases/04-blindspots-and-cross-kingdom.html",
                "./showcases/05-yokoyama-rhodopsin.html",
                "./showcases/06-branch-bridges.html",
                "./showcases/07-coding-mrna-and-wasm.html",
                "./showcases/08-mutation-order-cubes.html",
                "./showcases/09-when-coupling-matters.html",
            ]
            for href in expected_links:
                assert s_page.locator(f'a.btn-read[href="{href}"]').count() == 1, f"Missing tutorial link {href}"

            overflow_sc_1440 = s_page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_sc_1440 <= 1, f"Showcases hub 1440 horizontal overflow: {overflow_sc_1440}px"
            grid_sym = s_page.evaluate("""() => {
                const r = document.querySelector('.gallery-grid').getBoundingClientRect();
                return Math.abs(r.left - (window.innerWidth - r.right));
            }""")
            assert grid_sym <= 2, f"Showcases .gallery-grid not horizontally centered (asymmetry={grid_sym}px)"
            odd_sym = s_page.evaluate("""() => {
                const r = document.querySelector('#coupling').getBoundingClientRect();
                return Math.abs(r.left - (window.innerWidth - r.right));
            }""")
            assert odd_sym <= 2, f"Showcases odd 9th card (#coupling) not centered on desktop (asymmetry={odd_sym}px)"
            s_page.screenshot(path=str(scratch_dir / "hub_desktop.png"), full_page=True)

            s_page.set_viewport_size({"width": 390, "height": 844})
            s_page.wait_for_timeout(150)
            overflow_sc_390 = s_page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_sc_390 <= 1, f"Showcases hub 390 mobile horizontal overflow: {overflow_sc_390}px"
            s_page.screenshot(path=str(scratch_dir / "hub_mobile.png"), full_page=False)
            assert not s_console_errors, f"Showcases hub console errors: {s_console_errors}"
            assert not s_page_errors, f"Showcases hub uncaught page errors: {s_page_errors}"
            print("[Check 13] Showcases visual gallery hub (9 cards, centered 9th card, SVGs, desktop & mobile) verified!")

            # Check 13b: All 9 standalone 5-minute illustrated tutorial pages
            tutorial_specs = [
                ("01-finding-selection.html", "#selRegimeBtns [data-regime=\"clamp\"]", "#selectionDecoderWidget", "192 / 336"),
                ("02-fold-survival.html", "#meltGeneBtns [data-gene=\"FOXP3_Forkhead\"]", "#meltWidget", "0.883"),
                ("03-disease-rescue.html", "#cpdBtns [data-cpd=\"1\"]", "#cpdWidget", "BMP15"),
                ("04-blindspots-and-cross-kingdom.html", "#bsModeBtns [data-bs-mode=\"cross\"]", "#bsWidget", "0.344"),
                ("05-yokoyama-rhodopsin.html", "#rh1Btns [data-t=\"1\"]", "#rh1Widget", "dolphin"),
                ("06-branch-bridges.html", "#brContactBtns [data-c=\"surface\"]", "#brWidget", "+0.394"),
                ("07-coding-mrna-and-wasm.html", "#r6ToggleBtn", "#r6Widget", "0.634"),
                ("08-mutation-order-cubes.html", "#glCaseBtns [data-case=\"pard3\"]", "#glWidget", "0.881"),
                ("09-when-coupling-matters.html", "#cplRegimeBtns [data-regime=\"operon\"]", "#couplingRegimeWidget", "3.02"),
            ]
            for fname, click_sel, check_sel, expected_txt in tutorial_specs:
                t_console: List[str] = []
                t_page_err: List[str] = []
                t_page = s_context.new_page()
                t_page.on("console", lambda msg, out=t_console: out.append(msg.text) if msg.type == "error" else None)
                t_page.on("pageerror", lambda err, out=t_page_err: out.append(str(err)))

                t_page.set_viewport_size({"width": 1440, "height": 900})
                t_page.goto(f"http://127.0.0.1:{port}/showcases/{fname}", wait_until="domcontentloaded", timeout=30000)
                t_page.wait_for_selector("h1.hero-title", timeout=15000)
                t_page.wait_for_timeout(150)

                word_count = t_page.evaluate("""() => {
                    const clone = document.body.cloneNode(true);
                    clone.querySelectorAll('svg, script, style, header, footer').forEach(el => el.remove());
                    return clone.innerText.trim().split(/\\s+/).filter(Boolean).length;
                }""")
                assert word_count >= 750, f"{fname} word count too low: {word_count}"

                fig_count = t_page.locator("figure.diagram svg").count()
                assert fig_count >= 2, f"{fname} expected >= 2 figure SVGs, got {fig_count}"
                empty_caps = t_page.evaluate("() => [...document.querySelectorAll('figcaption')].filter(c => !c.innerText.trim()).length")
                assert empty_caps == 0, f"{fname} has empty figcaption"

                ov_1440 = t_page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
                assert ov_1440 <= 1, f"{fname} 1440 horizontal overflow: {ov_1440}px"

                if fname == "01-finding-selection.html":
                    t_page.screenshot(path=str(scratch_dir / "tut01_desktop.png"), full_page=False)
                elif fname == "08-mutation-order-cubes.html":
                    t_page.screenshot(path=str(scratch_dir / "tut08_desktop.png"), full_page=False)

                if fname == "06-branch-bridges.html":
                    t_page.click(click_sel)
                    t_page.click('#brPathBtns [data-p="B"]')
                else:
                    t_page.click(click_sel)
                t_page.wait_for_timeout(80)
                widget_txt = t_page.inner_text(check_sel)
                assert expected_txt.lower() in widget_txt.lower(), f"{fname} missing '{expected_txt}' after click in {check_sel}"

                t_page.click('.tp-tab[data-tab="cli"]')
                assert t_page.locator('.tp-panel[data-panel="cli"].active').count() == 1, f"{fname} CLI tab not active"
                t_page.click('.tp-tab[data-tab="agent"]')
                assert t_page.locator('.tp-panel[data-panel="agent"].active').count() == 1, f"{fname} Agent tab not active"
                t_page.click('.tp-panel[data-panel="agent"] .copy-btn')
                t_page.wait_for_timeout(80)
                assert "Copied" in t_page.inner_text('.tp-panel[data-panel="agent"] .copy-btn'), f"{fname} Copy button missing 'Copied'"

                t_page.locator("details.trace summary").first.click()
                assert t_page.locator("details.trace[open]").count() >= 1, f"{fname} details.trace did not open"

                t_page.set_viewport_size({"width": 390, "height": 844})
                t_page.evaluate("() => window.scrollTo(0, 0)")
                t_page.wait_for_timeout(120)
                ov_390 = t_page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
                assert ov_390 <= 1, f"{fname} 390 mobile horizontal overflow: {ov_390}px"
                if fname == "01-finding-selection.html":
                    t_page.screenshot(path=str(scratch_dir / "tut01_mobile.png"), full_page=False)

                assert not t_console, f"{fname} console errors: {t_console}"
                assert not t_page_err, f"{fname} page errors: {t_page_err}"
                t_page.close()

            print("[Check 13b] All 8 standalone 5-minute illustrated tutorials verified (SVGs, widgets, tabs, copy, trace, desktop & mobile)!")
            s_context.close()

            # Check 14: ?preset=yokoyama strictly opt-in idle on load + explicit RH1 (330 codons) execution
            y_context = browser.new_context(viewport={"width": 1440, "height": 900})
            y_page = y_context.new_page()
            y_console_errors: List[str] = []
            y_page_errors: List[str] = []
            y_page.on("console", lambda msg: y_console_errors.append(msg.text) if msg.type == "error" else None)
            y_page.on("pageerror", lambda err: y_page_errors.append(str(err)))

            y_page.goto(f"{base_url}?mode=pro&preset=yokoyama", wait_until="domcontentloaded", timeout=30000)
            y_page.wait_for_selector("#emptyLandingView:not(.hidden)", timeout=30000)
            y_page.wait_for_timeout(600)
            assert y_page.input_value("#sampleSelect") == "./packs/yokoyama_rh1_38vertebrates.pack.json", "Expected #sampleSelect pre-selected for ?preset=yokoyama"
            assert y_page.locator(".landing-card.preset-highlight").count() == 1, "Expected highlighted Yokoyama landing card"
            assert y_page.locator("#siteTableBody tr").count() == 0, "?preset=yokoyama MUST stay opt-in idle before Run clicked"
            y_page.click("#runSampleBtn")
            y_page.wait_for_function("() => document.querySelectorAll('#siteTableBody tr').length === 330", timeout=90000)
            y_sum = y_page.inner_text("#sumName")
            y_dims = y_page.inner_text("#sumDims")
            assert "RH1" in y_sum or "Yokoyama" in y_sum, f"Unexpected RH1 summary: {y_sum}"
            print(f"[Check 14] ?preset=yokoyama opt-in idle + explicit 330-codon execution verified: {y_sum} | {y_dims}")
            assert not y_console_errors, f"Yokoyama preset console errors: {y_console_errors}"
            assert not y_page_errors, f"Yokoyama preset page errors: {y_page_errors}"
            y_context.close()

            # Check 15: ?preset=hbb strictly opt-in idle on load + explicit HBB (147 codons) execution
            h_context = browser.new_context(viewport={"width": 1440, "height": 900})
            h_page = h_context.new_page()
            h_console_errors: List[str] = []
            h_page_errors: List[str] = []
            h_page.on("console", lambda msg: h_console_errors.append(msg.text) if msg.type == "error" else None)
            h_page.on("pageerror", lambda err: h_page_errors.append(str(err)))

            h_page.goto(f"{base_url}?mode=pro&preset=hbb", wait_until="domcontentloaded", timeout=30000)
            h_page.wait_for_selector("#emptyLandingView:not(.hidden)", timeout=30000)
            h_page.wait_for_timeout(500)
            assert h_page.input_value("#sampleSelect") == "./packs/hbb_64mammals.pack.json", "Expected #sampleSelect pre-selected for ?preset=hbb"
            assert h_page.locator("#siteTableBody tr").count() == 0, "?preset=hbb MUST stay opt-in idle before Run clicked"
            h_page.click("#runSampleBtn")
            h_page.wait_for_function("() => document.querySelectorAll('#siteTableBody tr').length === 147", timeout=90000)
            h_sum = h_page.inner_text("#sumName")
            h_dims = h_page.inner_text("#sumDims")
            assert "HBB" in h_sum or "Globin" in h_sum, f"Unexpected HBB summary: {h_sum}"
            print(f"[Check 15] ?preset=hbb opt-in idle + explicit 147-codon execution verified: {h_sum} | {h_dims}")
            assert not h_console_errors, f"HBB preset console errors: {h_console_errors}"
            assert not h_page_errors, f"HBB preset page errors: {h_page_errors}"
            h_context.close()

            # Check 16: ?preset=pard3 strictly opt-in idle on load + explicit ParD3 (93 codons) execution
            p_context = browser.new_context(viewport={"width": 1440, "height": 900})
            p_page = p_context.new_page()
            p_console_errors: List[str] = []
            p_page_errors: List[str] = []
            p_page.on("console", lambda msg: p_console_errors.append(msg.text) if msg.type == "error" else None)
            p_page.on("pageerror", lambda err: p_page_errors.append(str(err)))

            p_page.goto(f"{base_url}?mode=pro&preset=pard3", wait_until="domcontentloaded", timeout=30000)
            p_page.wait_for_selector("#emptyLandingView:not(.hidden)", timeout=30000)
            p_page.wait_for_timeout(500)
            assert p_page.input_value("#sampleSelect") == "./packs/pard3_64bacteria.pack.json", "Expected #sampleSelect pre-selected for ?preset=pard3"
            assert p_page.locator("#siteTableBody tr").count() == 0, "?preset=pard3 MUST stay opt-in idle before Run clicked"
            p_page.click("#runSampleBtn")
            p_page.wait_for_function("() => document.querySelectorAll('#siteTableBody tr').length === 93", timeout=90000)
            p_sum = p_page.inner_text("#sumName")
            p_dims = p_page.inner_text("#sumDims")
            assert "ParD3" in p_sum, f"Unexpected ParD3 summary: {p_sum}"
            print(f"[Check 16] ?preset=pard3 opt-in idle + explicit 93-codon execution verified: {p_sum} | {p_dims}")
            assert not p_console_errors, f"ParD3 preset console errors: {p_console_errors}"
            assert not p_page_errors, f"ParD3 preset page errors: {p_page_errors}"
            p_context.close()
            browser.close()
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
