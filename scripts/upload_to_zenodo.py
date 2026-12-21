#!/usr/bin/env python3
"""Manage Zenodo deposition via the official Zenodo REST API.

Security & Archival Guarantees:
  - Reads the API access token EXCLUSIVELY from `ZENODO_TOKEN` (never stored on disk).
  - Creates or updates an unpublished DRAFT deposition with `prereserve_doi: true`.
  - Streams `dist/hyphaeon-gen-zenodo-v1.0.tar.gz` via Zenodo's bucket PUT endpoint.
  - NEVER calls `/actions/publish` unless `--publish` is explicitly passed on the CLI.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZENODO_META = ROOT / "zenodo" / ".zenodo.json"
DOI_RECORD = ROOT / "zenodo" / "ZENODO_DOI.json"
DEFAULT_TAR = ROOT / "dist" / "hyphaeon-gen-zenodo-v1.0.1.tar.gz"


def api_json(method: str, url: str, token: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo HTTP {e.code} on {method} {url}: {body}") from e


def load_metadata_payload() -> dict:
    meta = json.loads(ZENODO_META.read_text(encoding="utf-8"))
    meta["prereserve_doi"] = True
    return {"metadata": meta}


def write_doi_record(dep: dict) -> dict:
    dep_id = dep["id"]
    pre = dep.get("metadata", {}).get("prereserve_doi", {})
    doi = pre.get("doi") or dep.get("doi") or f"10.5281/zenodo.{dep_id}"
    concept_doi = dep.get("conceptdoi") or doi
    html_draft = dep.get("links", {}).get("latest_draft_html") or dep.get("links", {}).get("html") or f"https://zenodo.org/uploads/{dep_id}"
    rec = {
        "deposition_id": dep_id,
        "doi": doi,
        "doi_url": f"https://doi.org/{doi}",
        "concept_doi": concept_doi,
        "concept_doi_url": f"https://doi.org/{concept_doi}",
        "version": dep.get("metadata", {}).get("version", "1.0.0"),
        "state": dep.get("state"),
        "submitted": dep.get("submitted"),
        "draft_edit_url": html_draft,
        "record_url": f"https://zenodo.org/records/{dep_id}",
    }
    DOI_RECORD.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def create_or_update_draft(api_base: str, token: str) -> tuple[dict, str]:
    payload = load_metadata_payload()
    if DOI_RECORD.exists():
        rec = json.loads(DOI_RECORD.read_text(encoding="utf-8"))
        dep_id = rec["deposition_id"]
        cur = api_json("GET", f"{api_base}/{dep_id}", token)
        if cur.get("submitted"):
            nv = api_json("POST", f"{api_base}/{dep_id}/actions/newversion", token)
            latest_draft_url = nv.get("links", {}).get("latest_draft") or f"{api_base}/{nv['id']}"
            dep = api_json("GET", latest_draft_url, token)
            new_id = dep["id"]
            if new_id == dep_id or dep.get("submitted"):
                raise RuntimeError(f"Expected new unsubmitted draft from newversion, got {new_id} (submitted={dep.get('submitted')})")
            for old_f in dep.get("files", []):
                fid = old_f.get("id")
                if fid:
                    api_json("DELETE", f"{api_base}/{new_id}/files/{fid}", token)
            dep = api_json("PUT", f"{api_base}/{new_id}", token, payload)
        else:
            for old_f in cur.get("files", []):
                fid = old_f.get("id")
                if fid:
                    api_json("DELETE", f"{api_base}/{dep_id}/files/{fid}", token)
            dep = api_json("PUT", f"{api_base}/{dep_id}", token, payload)
    else:
        dep = api_json("POST", api_base, token, payload)
    write_doi_record(dep)
    bucket = dep.get("links", {}).get("bucket", "")
    if not bucket:
        raise RuntimeError(f"Zenodo response did not include a bucket link: {dep}")
    return dep, bucket


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload the HyphAeon-Gen replication package to Zenodo.")
    ap.add_argument("--tar", type=Path, default=DEFAULT_TAR)
    ap.add_argument("--sandbox", action="store_true", help="Use https://sandbox.zenodo.org instead of production Zenodo")
    ap.add_argument("--reserve-only", action="store_true", help="Create/update draft and reserve DOI without uploading tarball")
    ap.add_argument("--publish", action="store_true", help="Publish the draft immediately after upload (default leaves draft unpublished)")
    args = ap.parse_args()

    token = os.environ.get("ZENODO_TOKEN", "").strip()
    if not token:
        raise SystemExit("ZENODO_TOKEN environment variable is required.")

    host = "https://sandbox.zenodo.org" if args.sandbox else "https://zenodo.org"
    api_base = f"{host}/api/deposit/depositions"

    dep, bucket_url = create_or_update_draft(api_base, token)
    if args.reserve_only:
        print(f"Reserved draft DOI in {DOI_RECORD}")
        return 0
    if not args.tar.is_file():
        raise SystemExit(f"Tarball not found: {args.tar}. Run `python3 scripts/build_zenodo_package.py --tar` first.")
    print(f"Uploading {args.tar} to {bucket_url}/{args.tar.name}...")
    subprocess.run(
        [
            "curl",
            "-fSL",
            "-H",
            f"Authorization: Bearer {token}",
            "-T",
            str(args.tar),
            f"{bucket_url}/{args.tar.name}",
        ],
        check=True,
    )
    if args.publish:
        pub = api_json("POST", f"{api_base}/{dep['id']}/actions/publish", token)
        write_doi_record(pub)
        print(f"Published Zenodo record ID={pub['id']}")
    else:
        print(f"Draft upload complete (unpublished): {DOI_RECORD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
