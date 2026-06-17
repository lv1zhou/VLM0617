#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direct one-shot VLM baseline for V13 SOTIF TC/PL experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from sotif_teacher_V13_evidence_pipeline import OPERATIONAL_QUESTIONS, STUDENT_VISUAL_PL_KEYS
from sotif_teacher_V13_challenge_module import _call_qwen_text, _parse_json_lenient


DIRECT_VLM_BASELINE_PROMPT = """
You are a direct one-shot baseline for an ISO 21448 / SOTIF visual perception
experiment.

Primary source: inspect the driving image directly.

Task:
Return compact JSON that predicts whether the image contains SOTIF-relevant
visual Trigger Conditions (TCs) and fixed Perception Limitation (PL) labels.

This baseline intentionally has no W1 evidence ledger, no ISO review, no TC
merge/review stage, and no PL precision-check stage. Do not use keyword rules.

TC definition:
A TC is a visible condition or combination of visible conditions in the driving
image that can directly create perception insufficiency for an automated driving
system. Do not output ordinary object presence unless the visible condition is
perception-limiting, ambiguous, occluding, low-detail, low-contrast, unusual,
temporary-traffic-control-related, or rule-recognition-relevant.

Return one JSON object only:
{
  "schema_version": "direct_vlm_sotif_baseline_v1",
  "decision": "activate|abstain",
  "tc": [
    {
      "id": "T1",
      "text": "short image-grounded SOTIF triggering condition",
      "visual_basis": "brief visible evidence",
      "affected_functions": ["observability|existence_identity|classification|road_structure_boundary|free_space_occupancy|traffic_control_recognition|visual_quality"]
    }
  ],
  "pl": ["PL_object_detection_limitation"]
}

Allowed PL keys:
INPUT_ALLOWED_PL_KEYS

Allowed affected_functions:
INPUT_ALLOWED_FUNCTIONS

Rules:
1. Use only exact allowed PL keys.
1a. There is no PL_free_space_occupancy_limitation key. If free-space or curb
    ambiguity is relevant, use PL_road_structure_limitation only when supported.
1b. affected_functions must use exact allowed affected_functions, not PL keys.
    For VRU-related visibility, affected_functions must use "observability";
    "vru_observability" is not an allowed affected_function.
2. Use decision="abstain" with empty tc and pl if there is no clear
   SOTIF-relevant visual trigger condition.
3. Keep TC text image-specific and complete. Do not truncate with "...".
4. Traffic signs, signals, lane markings, and rule-bearing temporary controls
   may preserve compact rule semantics when visible, such as speed-limit-30 or
   no-right-turn.
5. Do not transcribe license plates, phone numbers, QR codes, advertisements,
   brand marks, decorative text, or random OCR as TC value.
""".strip()


def clean_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def safe_name(text: str, fallback: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", clean_text(text))[:100].strip("_")
    return value or fallback


def parse_indices(spec: str, total: int) -> List[int]:
    if not clean_text(spec):
        return list(range(total))
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start = max(1, int(a))
            end = min(total, int(b))
            out.extend(range(start - 1, end))
        else:
            idx = int(part)
            if 1 <= idx <= total:
                out.append(idx - 1)
    return sorted(set(out))


def validate_direct_baseline(obj: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[str] = []
    if clean_text(obj.get("schema_version")) != "direct_vlm_sotif_baseline_v1":
        issues.append("invalid_schema_version")
    decision = clean_text(obj.get("decision"))
    if decision not in {"activate", "abstain"}:
        issues.append("invalid_decision")
    tcs = obj.get("tc")
    pls = obj.get("pl")
    if not isinstance(tcs, list):
        issues.append("tc_not_list")
        tcs = []
    if not isinstance(pls, list):
        issues.append("pl_not_list")
        pls = []
    for tc in tcs:
        if not isinstance(tc, dict):
            issues.append("tc_item_not_object")
            continue
        if not clean_text(tc.get("id")):
            issues.append("tc_missing_id")
        text = clean_text(tc.get("text"))
        if not text:
            issues.append("tc_missing_text")
        if "..." in text or "\u2026" in text:
            issues.append("tc_text_has_ellipsis")
        funcs = tc.get("affected_functions")
        if not isinstance(funcs, list):
            issues.append("tc_affected_functions_not_list")
        else:
            for func in funcs:
                if clean_text(func) not in OPERATIONAL_QUESTIONS:
                    issues.append("unknown_affected_function")
    for pl in pls:
        if clean_text(pl) not in STUDENT_VISUAL_PL_KEYS:
            issues.append("unknown_pl_key")
    if decision == "abstain" and (tcs or pls):
        issues.append("abstain_has_positive_items")
    return {"valid": not issues, "issues": issues}


def run_one(row: Dict[str, str], row_number: int, output_root: Path, model: str, api_key: str, temperature: float, max_retries: int = 1) -> Dict[str, Any]:
    image_ref = clean_text(row.get("image_file")) or clean_text(row.get("url"))
    sample_name = safe_name(clean_text(row.get("object")) or Path(image_ref).name, f"row_{row_number:04d}")
    run_dir = output_root / sample_name / (datetime.now().strftime("%Y-%m-%d_%H%M%S") + "_direct_vlm_baseline")
    run_dir.mkdir(parents=True, exist_ok=True)
    prompt = DIRECT_VLM_BASELINE_PROMPT.replace(
        "INPUT_ALLOWED_PL_KEYS",
        json.dumps(STUDENT_VISUAL_PL_KEYS, ensure_ascii=False),
    ).replace(
        "INPUT_ALLOWED_FUNCTIONS",
        json.dumps(OPERATIONAL_QUESTIONS, ensure_ascii=False),
    )
    obj: Dict[str, Any] = {}
    quality: Dict[str, Any] = {"valid": False, "issues": ["not_run"]}
    prompt_i = prompt
    for attempt in range(max(1, int(max_retries or 0) + 1)):
        raw = _call_qwen_text(prompt_i, model=model, api_key=api_key, temperature=temperature, max_tokens=2200, image_ref=image_ref)
        obj = _parse_json_lenient(raw)
        quality = validate_direct_baseline(obj)
        if quality.get("valid"):
            break
        prompt_i = (
            prompt
            + "\n\nYour previous JSON failed structural validation. Repair only the JSON schema and enum values. "
            + "Do not invent new visual content, do not add new TCs, and do not use keyword rules. "
            + "Use only allowed PL keys and allowed affected_functions. Validation errors:\n"
            + json.dumps(quality, ensure_ascii=False, indent=2)
            + "\n\nPREVIOUS_JSON=\n"
            + json.dumps(obj, ensure_ascii=False, indent=2)
        )
    target = {
        "v": "direct1",
        "decision": clean_text(obj.get("decision")),
        "tc": obj.get("tc") if isinstance(obj.get("tc"), list) else [],
        "pl": obj.get("pl") if isinstance(obj.get("pl"), list) else [],
    }
    result = {
        "schema_version": "direct_vlm_sotif_baseline_result_v1",
        "sample_id": sample_name,
        "image_ref": image_ref,
        "ablation_config": {
            "schema_version": "v13_ablation_config_v1",
            "ablation_mode": "direct_vlm_one_shot",
            "semantic_hardcoding": False,
            "python_semantic_fallback": False,
        },
        "raw_model_output": obj,
        "student_ablation_target": target,
        "student_ablation_quality": quality,
        "pipeline_summary": {
            "ablation_mode": "direct_vlm_one_shot",
            "num_generated_tcs": len(target["tc"]),
            "num_retained_tcs": len(target["tc"]),
            "num_audit_only_tcs": 0,
            "num_rejected_tcs": 0,
            "num_tc_pl_links": 0,
            "student_ablation_valid": bool(quality.get("valid")),
            "student_lite_v6_valid": bool(quality.get("valid")),
            "abstain": target["decision"] == "abstain",
            "abstain_reason": "direct_vlm_baseline_abstain" if target["decision"] == "abstain" else "none",
        },
    }
    (run_dir / "v13_ablation_config.json").write_text(json.dumps(result["ablation_config"], ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "v13_evidence_pipeline_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "student_ablation_target.json").write_text(json.dumps(target, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "student_ablation_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"sample": sample_name, "run_dir": str(run_dir), "quality": quality}, ensure_ascii=False))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--row-indices", default="")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model", default=os.getenv("QWEN_VL_MODEL", "qwen-vl-max"))
    parser.add_argument("--api-key", default=os.getenv("DASHSCOPE_API_KEY", ""))
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-retries", type=int, default=1)
    args = parser.parse_args()
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    indices = parse_indices(args.row_indices, len(rows))
    if not args.api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is required for direct VLM baseline.")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    results = [run_one(rows[i], i + 1, output_root, args.model, args.api_key, args.temperature, args.max_retries) for i in indices]
    (output_root / "direct_vlm_baseline_manifest.json").write_text(json.dumps({
        "schema_version": "direct_vlm_baseline_manifest_v1",
        "num_rows": len(results),
        "row_indices": [i + 1 for i in indices],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
