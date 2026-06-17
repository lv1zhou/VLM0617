#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download all image URLs from a CSV into a local folder.

The output CSV can be used directly by run_v13_evidence_batch_and_audit.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen


def clean_text(value: object) -> str:
    return str(value).strip() if value is not None else ""


def safe_name(text: str, fallback: str) -> str:
    text = unquote(clean_text(text))
    text = Path(text).name or text
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return text[:100] or fallback


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def choose_suffix(url: str, fallback: str = ".jpg") -> str:
    suffix = Path(unquote(urlparse(url).path)).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        return suffix
    return fallback


def download_one(url: str, dst: Path, timeout: int, retries: int, sleep: float) -> str:
    if dst.exists() and dst.stat().st_size > 0:
        return "exists"
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                raise RuntimeError("empty response")
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return "downloaded"
        except Exception as exc:
            last_error = str(exc)
            if attempt < retries:
                time.sleep(sleep * attempt)
    raise RuntimeError(last_error)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Input CSV containing url or image_url column")
    parser.add_argument("--output-dir", required=True, help="Local image output directory")
    parser.add_argument("--output-csv", default="", help="Pipeline CSV with local image_file column")
    parser.add_argument("--url-column", default="", help="Override URL column name")
    parser.add_argument("--object-column", default="object")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0, help="Download only the first N rows when N > 0")
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_csv = Path(args.output_csv) if args.output_csv else out_dir / "local_images_manifest.csv"

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    if args.limit > 0:
        rows = rows[: args.limit]
    url_column = args.url_column or ("url" if "url" in rows[0] else "image_url" if "image_url" in rows[0] else "")
    if not url_column:
        raise ValueError("CSV must contain url or image_url, or pass --url-column")

    records: List[Dict[str, object]] = []
    errors: List[Dict[str, object]] = []
    for idx, row in enumerate(rows, start=1):
        url = clean_text(row.get(url_column))
        obj = clean_text(row.get(args.object_column)) or Path(unquote(urlparse(url).path)).name
        if not url:
            rec = {"row_index": idx, "object": obj, "url": url, "status": "failed", "error": "missing_url"}
            records.append(rec)
            errors.append(rec)
            continue
        suffix = choose_suffix(url)
        filename = f"{idx:05d}_{safe_name(obj, f'sample_{idx:05d}')}"
        if not Path(filename).suffix:
            filename += suffix
        dst = out_dir / filename
        status = "failed"
        error = ""
        try:
            status = download_one(url, dst, timeout=args.timeout, retries=args.retries, sleep=args.sleep)
        except Exception as exc:
            error = str(exc)
            errors.append({"row_index": idx, "object": obj, "url": url, "error": error})
        rec = {
            "row_index": idx,
            "object": obj,
            "url": url,
            "filename": dst.name,
            "local_path": str(dst.resolve()),
            "status": status,
            "bytes": dst.stat().st_size if dst.exists() else 0,
            "sha256": sha256_file(dst) if dst.exists() and dst.stat().st_size > 0 else "",
            "error": error,
        }
        records.append(rec)
        print(f"[{idx}/{len(rows)}] {status}: {dst.name}")

    manifest = {
        "schema_version": "csv_image_download_manifest_v1",
        "csv": str(csv_path),
        "output_dir": str(out_dir.resolve()),
        "num_rows": len(rows),
        "num_success": sum(1 for r in records if r.get("status") in {"downloaded", "exists"}),
        "num_failed": len(errors),
        "records": records,
        "errors": errors,
    }
    (out_dir / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["object", "image_file", "url", "row_index", "sha256"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for rec in records:
            if rec.get("status") in {"downloaded", "exists"}:
                writer.writerow({
                    "object": rec.get("filename", ""),
                    "image_file": rec.get("local_path", ""),
                    "url": rec.get("url", ""),
                    "row_index": rec.get("row_index", ""),
                    "sha256": rec.get("sha256", ""),
                })
    print(f"manifest={out_dir / 'download_manifest.json'}")
    print(f"pipeline_csv={output_csv}")
    print(f"success={manifest['num_success']} failed={manifest['num_failed']}")
    return 2 if errors and args.fail_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())

