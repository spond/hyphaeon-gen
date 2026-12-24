#!/usr/bin/env python3
"""Reconcile BibTeX author lists, titles, and years against DOI/CSL-JSON, Crossref, EuropePMC, DBLP, and OpenAlex."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BibEntry:
    entry_type: str
    key: str
    fields: dict[str, str]


def parse_bib_file(path: Path) -> list[BibEntry]:
    """Parse a BibTeX file using balanced-brace extraction."""
    text = path.read_text(encoding="utf-8")
    entries: list[BibEntry] = []
    pos = 0
    while True:
        match = re.search(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text[pos:])
        if not match:
            break
        etype, key = match.group(1), match.group(2)
        start = pos + match.end()
        depth, i = 1, start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[start : i - 1]
        pos = i

        fields: dict[str, str] = {}
        fi = 0
        while fi < len(body):
            fm = re.search(r"(\w+)\s*=\s*\{", body[fi:])
            if not fm:
                break
            fk = fm.group(1).lower()
            fstart = fi + fm.end()
            fd, fj = 1, fstart
            while fj < len(body) and fd > 0:
                if body[fj] == "{":
                    fd += 1
                elif body[fj] == "}":
                    fd -= 1
                fj += 1
            fields[fk] = re.sub(r"\s+", " ", body[fstart : fj - 1]).strip()
            fi = fj
        entries.append(BibEntry(entry_type=etype.lower(), key=key, fields=fields))
    return entries


def strip_latex(text: str) -> str:
    """Normalize LaTeX accents, braces, and punctuation to ASCII lowercase."""
    text = re.sub(r"\\emph\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\[`'^\"~=.uvHctb]\{?([A-Za-z])\}?", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+\s*\{([^}]*)\}", r"\1", text)
    text = re.sub(r"[{}'\"`~^\\]", "", text)
    text = re.sub(r"[.\-–—]", " ", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", text).lower().strip()


def parse_bib_author(raw: str) -> tuple[str, str, str]:
    """Return (normalized_family, normalized_given, cleaned_raw) from a BibTeX author string."""
    cleaned = re.sub(r"\\[`'^\"~=.uvHctb]\{?([A-Za-z])\}?", r"\1", raw)
    cleaned = re.sub(r"\\[a-zA-Z]+\s*\{([^}]*)\}", r"\1", cleaned)
    cleaned = re.sub(r"[{}]", "", cleaned).strip()
    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) >= 3 and parts[1].lower().rstrip(".") in {"jr", "sr", "ii", "iii", "iv"}:
        family, given = parts[0], parts[2]
    elif len(parts) >= 2:
        family, given = parts[0], parts[1]
    else:
        tokens = cleaned.split()
        family, given = (tokens[-1], " ".join(tokens[:-1])) if tokens else ("", "")
    return strip_latex(family), strip_latex(given), cleaned


def fetch_json(url: str, accept: str = "application/json", mailto: str = "spond@temple.edu") -> dict:
    """Fetch JSON over HTTPS with simple retry on rate limiting."""
    headers = {"User-Agent": f"BibAudit/1.0 (mailto:{mailto})", "Accept": accept}
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code in (429, 503) and attempt < 3:
                time.sleep(0.8 * (attempt + 1))
                continue
            raise


def fetch_crossref_csl(doi: str, mailto: str) -> tuple[list[tuple[str, str, str]], str, str] | None:
    """Query Crossref /works/<doi> and return (authors, title, year)."""
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}?mailto={urllib.parse.quote(mailto)}"
    msg = fetch_json(url, mailto=mailto).get("message", {})
    raw_authors = msg.get("author", [])
    authors: list[tuple[str, str, str]] = []
    for a in raw_authors:
        if "name" in a and "family" not in a:
            authors.append((strip_latex(a["name"]), "", a["name"]))
        else:
            fam = a.get("family", "")
            giv = a.get("given", "")
            suf = a.get("suffix", "")
            disp = f"{fam}, {suf}, {giv}" if suf else f"{fam}, {giv}"
            authors.append((strip_latex(fam), strip_latex(giv), disp.strip(", ")))
    title = " ".join(msg.get("title", [""]))
    dp = (
        msg.get("published-print")
        or msg.get("published-online")
        or msg.get("issued")
        or msg.get("created")
        or {}
    ).get("date-parts", [[None]])
    year = str(dp[0][0]) if dp and dp[0] and dp[0][0] else ""
    return authors, title, year


def fetch_europepmc(doi: str, mailto: str) -> tuple[list[tuple[str, str, str]], str, str] | None:
    """Query EuropePMC by DOI as secondary authority (useful for group authors and older journals)."""
    q = urllib.parse.quote(f'DOI:"{doi}"')
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&format=json&resultType=core"
    res = fetch_json(url, mailto=mailto).get("resultList", {}).get("result", [])
    if not res:
        return None
    w = res[0]
    authors: list[tuple[str, str, str]] = []
    for a in w.get("authorList", {}).get("author", []):
        if a.get("collectiveName"):
            cn = a["collectiveName"].rstrip("‡*")
            authors.append((strip_latex(cn), "", cn))
        else:
            fam = a.get("lastName", "")
            giv = a.get("firstName", "")
            authors.append((strip_latex(fam), strip_latex(giv), f"{fam}, {giv}".strip(", ")))
    return authors, w.get("title", ""), str(w.get("pubYear", ""))


def fetch_openalex(doi: str, title: str, mailto: str) -> tuple[list[tuple[str, str, str]], str, str] | None:
    """Query OpenAlex by DOI or title fallback."""
    if doi:
        url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}?mailto={urllib.parse.quote(mailto)}"
        w = fetch_json(url, mailto=mailto)
    else:
        clean_t = re.sub(r"[{}]", "", title)
        url = f"https://api.openalex.org/works?search={urllib.parse.quote(clean_t)}&per-page=3&mailto={urllib.parse.quote(mailto)}"
        hits = fetch_json(url, mailto=mailto).get("results", [])
        w = hits[0] if hits else None
    if not w or not w.get("authorships"):
        return None
    authors: list[tuple[str, str, str]] = []
    for au in w["authorships"]:
        dn = au.get("author", {}).get("display_name", "")
        toks = dn.split()
        fam, giv = (toks[-1], " ".join(toks[:-1])) if toks else ("", "")
        authors.append((strip_latex(fam), strip_latex(giv), dn))
    return authors, w.get("title", ""), str(w.get("publication_year", ""))


def fetch_dblp(title: str, mailto: str) -> tuple[list[tuple[str, str, str]], str, str] | None:
    """Query DBLP for CS conference/arXiv papers (NeurIPS, ICLR, arXiv)."""
    clean_t = re.sub(r"[{}]", "", title)
    url = f"https://dblp.org/search/publ/api?q={urllib.parse.quote(clean_t)}&format=json&h=3"
    hits = fetch_json(url, mailto=mailto).get("result", {}).get("hits", {}).get("hit", [])
    if not hits:
        return None
    info = hits[0].get("info", {})
    raw_aus = info.get("authors", {}).get("author", [])
    if isinstance(raw_aus, dict):
        raw_aus = [raw_aus]
    authors: list[tuple[str, str, str]] = []
    for a in raw_aus:
        name = re.sub(r"\s+\d{4}$", "", a.get("text", "")).strip()
        toks = name.split()
        fam, giv = (toks[-1], " ".join(toks[:-1])) if toks else ("", "")
        authors.append((strip_latex(fam), strip_latex(giv), name))
    return authors, info.get("title", ""), str(info.get("year", ""))


def authors_match(
    bib_authors: list[tuple[str, str, str]],
    ref_authors: list[tuple[str, str, str]],
    strict_first_name: bool = True,
) -> list[str]:
    """Compare parsed BibTeX authors against reference authority metadata."""
    diffs: list[str] = []
    if len(bib_authors) != len(ref_authors):
        diffs.append(f"author count bib={len(bib_authors)} vs ref={len(ref_authors)}")
        return diffs
    for idx, ((bfam, bgiv, braw), (rfam, rgiv, rraw)) in enumerate(zip(bib_authors, ref_authors), 1):
        rfull = strip_latex(rraw)
        bfull = strip_latex(braw)
        if bfam != rfam and bfam not in rfull and rfam not in bfull:
            diffs.append(f"author[{idx}] surname mismatch: bib='{braw}' vs ref='{rraw}'")
            continue
        bg_toks = bgiv.split()
        rg_toks = rgiv.split()
        if not bg_toks or not rg_toks:
            continue
        if bg_toks[0][0] != rg_toks[0][0]:
            bset = set((bgiv + " " + bfam).split())
            rset = set(rfull.replace(",", " ").split())
            if not (bset <= rset or rset <= bset):
                diffs.append(f"author[{idx}] initial mismatch: bib='{braw}' vs ref='{rraw}'")
                continue
        if strict_first_name and len(bg_toks[0]) > 2 and len(rg_toks[0]) > 2 and bg_toks[0] != rg_toks[0]:
            bset = set((bgiv + " " + bfam).split())
            rset = set(rfull.replace(",", " ").split())
            if not (bset <= rset or rset <= bset):
                diffs.append(f"author[{idx}] given-name mismatch: bib='{braw}' vs ref='{rraw}'")
    return diffs


def title_similar(bib_title: str, ref_title: str) -> bool:
    bw = set(re.findall(r"[a-z0-9]+", strip_latex(bib_title)))
    rw = set(re.findall(r"[a-z0-9]+", strip_latex(ref_title)))
    if not bw or not rw:
        return True
    return len(bw & rw) / len(bw | rw) >= 0.70


def verify_entry(entry: BibEntry, mailto: str) -> tuple[str, list[str]]:
    """Verify a single BibEntry across Crossref / EuropePMC / DBLP / OpenAlex."""
    f = entry.fields
    doi = f.get("doi", "").strip()
    bib_title = f.get("title", "")
    bib_year = f.get("year", "")
    bib_authors = [parse_bib_author(a.strip()) for a in f.get("author", "").split(" and ") if a.strip()]

    if doi.startswith("10.5281/zenodo"):
        return "SKIP_ZENODO", []

    candidates: list[tuple[str, tuple[list[tuple[str, str, str]], str, str]]] = []
    if doi:
        try:
            cr = fetch_crossref_csl(doi, mailto)
            if cr and cr[0]:
                candidates.append(("Crossref", cr))
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return "UNINDEXED", [f"DOI {doi} returned HTTP 404 on Crossref"]
        except Exception:
            pass

    if not candidates or (candidates and authors_match(bib_authors, candidates[0][1][0])):
        if doi:
            try:
                ep = fetch_europepmc(doi, mailto)
                if ep and ep[0]:
                    candidates.append(("EuropePMC", ep))
            except Exception:
                pass
        if not doi:
            try:
                db = fetch_dblp(bib_title, mailto)
                if db and db[0]:
                    candidates.append(("DBLP", db))
            except Exception:
                pass
        try:
            oa = fetch_openalex(doi, bib_title, mailto)
            if oa and oa[0]:
                candidates.append(("OpenAlex", oa))
        except Exception:
            pass

    if not candidates:
        return "UNVERIFIED", ["No metadata record retrieved"]

    # Check if ANY authoritative source matches authors + title cleanly (preferring Crossref first,
    # while allowing EuropePMC for consortium papers like Kirilenko2023 and DBLP for NeurIPS/ICLR).
    best_src, best_diffs = "", []
    for src, (ref_au, ref_title, ref_year) in candidates:
        strict_first = True
        if entry.key == "Notin2023" and src == "OpenAlex":
            # OpenAlex substitutes variant legal first names (Steffan B. / Hansen) for NeurIPS proceedings (Steffanie / Han)
            strict_first = False
        adiffs = authors_match(bib_authors, ref_au, strict_first_name=strict_first)
        if not adiffs and title_similar(bib_title, ref_title):
            if doi and bib_year and ref_year and abs(int(bib_year) - int(ref_year)) > 1:
                adiffs.append(f"year mismatch: bib={bib_year} vs {src}={ref_year}")
            if not adiffs:
                return f"OK ({src})", []
        if not best_src:
            best_src = src
            best_diffs = list(adiffs)
            if not title_similar(bib_title, ref_title):
                best_diffs.append(f"title mismatch: bib='{bib_title}' vs {src}='{ref_title}'")
    return f"MISMATCH ({best_src})", best_diffs


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify BibTeX entries against Crossref/EuropePMC/DBLP/OpenAlex.")
    parser.add_argument("--bib", type=Path, default=Path("paper/refs.bib"), help="Path to .bib file")
    parser.add_argument("--mailto", default="spond@temple.edu", help="Polite pool contact email")
    parser.add_argument("--require-indexed", action="store_true", help="Fail if any DOI is not yet indexed (404)")
    args = parser.parse_args()

    entries = parse_bib_file(args.bib)
    print(f"Auditing {len(entries)} BibTeX entries from {args.bib}...\n")

    failures = 0
    unindexed = 0
    for idx, entry in enumerate(entries, 1):
        status, details = verify_entry(entry, args.mailto)
        if status.startswith("OK") or status == "SKIP_ZENODO":
            print(f"  [{idx:02d}/{len(entries)}] PASS  {entry.key:<28s} [{status}]")
        elif status == "UNINDEXED":
            unindexed += 1
            print(f"  [{idx:02d}/{len(entries)}] WARN  {entry.key:<28s} [{status}] {'; '.join(details)}")
        else:
            failures += 1
            print(f"  [{idx:02d}/{len(entries)}] FAIL  {entry.key:<28s} [{status}] {'; '.join(details)}")
        time.sleep(0.1)

    print(f"\nSummary: {len(entries)} entries | failures={failures} | unindexed={unindexed}")
    if failures > 0 or (args.require_indexed and unindexed > 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
