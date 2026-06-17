#!/usr/bin/env python3
"""Dump student inference JSONL into a readable JSON report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from evaluate_student_minimal_outputs import evaluate, parse_response


def as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def image_refs(row: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for item in as_list(row.get("images")):
        if isinstance(item, dict):
            out.append(str(item.get("path") or item.get("url") or item))
        else:
            out.append(str(item))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    src = Path(args.path)
    report = evaluate(src)
    detail_by_line = {int(d["line"]): d for d in as_list(report.get("details"))}
    rows: List[Dict[str, Any]] = []
    with src.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            parsed, raw = parse_response(row)
            rows.append({
                "line": line_no,
                "images": image_refs(row),
                "issues": detail_by_line.get(line_no, {}).get("issues", []),
                "response_raw": raw,
                "response_json": parsed or None,
            })

    output = {
        "summary": {k: v for k, v in report.items() if k != "details"},
        "rows": rows,
    }
    text = json.dumps(output, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
