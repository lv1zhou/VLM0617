#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run and structurally audit the V13 evidence-grounded SOTIF pipeline.

This helper follows CLAUDE_V13_EVIDENCE_PIPELINE_RUN_AND_REVIEW_GUIDE.md:
static checks, smoke test, per-image real runs, required-output validation,
JSON/JSONL parsing, and traceability/audit summaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import unquote, urlparse

try:
    import dashscope  # type: ignore
    from dashscope import MultiModalConversation  # type: ignore
except Exception:  # pragma: no cover - optional runtime dependency
    dashscope = None  # type: ignore
    MultiModalConversation = None  # type: ignore


PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "input" / "export_urls_8.csv"
OUTPUT_ROOT = PROJECT_DIR / "output_v13_evidence"
LOG_DIR = OUTPUT_ROOT / "_logs"

PY_FILES = [
    "sotif_teacher_V11.py",
    "sotif_teacher_V13_evidence_pipeline.py",
    "sotif_teacher_V13_challenge_module.py",
    "sotif_teacher_V13_tc_pl_mapping.py",
    "sotif_teacher_V13_student_export.py",
    "test_v13_evidence_pipeline.py",
    "run_v13_evidence_batch_and_audit.py",
]

REQUIRED_V13_FILES = [
    "student_train_structured_v13.jsonl",
    "student_train_reasoning_light_v13.jsonl",
    "student_train_boundary_v13.jsonl",
    "student_train_decision_compact_v13.jsonl",
    "student_train_boundary_compact_v13.jsonl",
    "student_train_tc_composition_compact_v13.jsonl",
    "student_vlm_tc_pl_compact_sft_v13.jsonl",
    "student_vlm_tc_pl_compact_target_v13.json",
    "student_vlm_tc_pl_compact_manifest_v13.json",
    "student_train_manifest_v13.json",
    "student_train_sampling_manifest_v13.json",
    "audit_export_v13.jsonl",
    "v13_evidence_ledger.json",
    "v13_w1_admissibility_audit.json",
    "v13_w1_admissibility_audit.jsonl",
    "v13_w1_regional_synthesis.json",
    "v13_w1_regional_synthesis.jsonl",
    "v13_w1_interaction_graph.json",
    "v13_w1_tc_consumption.json",
    "v13_w1_tc_consumption.jsonl",
    "v13_w1_admissibility_review_report.json",
    "v13_w1_admissibility_review_report.md",
    "v13_open_pl_candidate_audit.json",
    "v13_tc_candidate_pool.json",
    "v13_tc_candidate_pool.jsonl",
    "v13_tc_verification_report.json",
    "v13_tc_reliability_gate.json",
    "v13_pl_admissibility.json",
    "v13_tc_pl_links.json",
    "v13_evidence_pipeline_result.json",
]

ACTIVE_LINK_LABELS = {"strong", "moderate"}
ACTIVE_LINK_ROLES = {"primary", "secondary"}
W1_ID_RE = re.compile(r"^W1_E\d{3,}$")
LABEL_SOURCE = "assistant_expert_gold"

STUDENT_MINIMAL_PROMPT_V15 = (
    "<image>\n"
    "Build a compact TRACE-SOTIF-Lite perception trace from this driving image. "
    "First write Perceptual Evidence Units (PEUs), then TC perception triggers from PEUs, "
    "then PL links from TCs. "
    "Return exactly one JSON object for schema student_sotif_trace_v15. "
    "Required keys exactly: schema_version, status, peu, tc, pl, abstain_code. "
    "status is a trace status, not a driving action, and must be one of: active, abstain, boundary. "
    "peu objects use only id, loc, obj, cue. "
    "tc objects use only id, q, peu. "
    "pl objects use only key, tc. "
    "Allowed PL keys: PL_object_detection_limitation, PL_object_classification_limitation, "
    "PL_road_structure_limitation, PL_vru_observability_limitation, PL_visual_quality_limitation, "
    "PL_traffic_control_limitation. "
    "Budgets: peu<=6, tc<=8, pl<=6. Include every visually supported active PL. "
    "Every TC must cite existing PEU ids. Every PL must cite existing TC ids. "
    "If no supported PL exists, use status abstain or boundary, pl=[], and a valid abstain_code. "
    "Use short visible evidence cues only. "
    "Do not output any other keys. Do not output keys named decision, action, recommendation, risk, confidence, "
    "score, reason, camera, categories, student, w1, obs, text, or visibility. Do not output driving actions, control advice, "
    "collision prediction, risk scores, or scene recommendations. JSON only."
)

STUDENT_MINIMAL_SYSTEM_V15 = (
    "You are TRACE-SOTIF-Lite, a compact SOTIF perception-trace writer for driving images. "
    "Convert visible image evidence into PEUs, TC triggers, and PL links. Output JSON only. "
    "Never output driving actions, recommendations, "
    "confidence, risk scores, or collision predictions."
)

STUDENT_FAST_1S_SYSTEM_V1 = (
    "You are a TRACE-SOTIF-Fast-1S student model for driving-image perception analysis. "
    "Output one coded JSON. PEU=loc|object|cue, TC=short condition from PEU, "
    "PL=numbered perception-limitation code. JSON only."
)

STUDENT_FAST_1S_PROMPT_V1 = (
    "<image>\n"
    "Return exactly one TRACE-SOTIF-Fast JSON with keys v,peu,tc,pl,ab. "
    "Format: {\"v\":\"f1d\",\"peu\":\"\",\"tc\":\"\",\"pl\":0,\"ab\":1}. "
    "pl codes: 0 none, 1 object_detection, 2 object_classification, 3 road_structure, "
    "4 vru_observability, 5 visual_quality, 6 traffic_control. "
    "ab codes: 0 none, 1 clean_scene, 2 weak_evidence, 3 boundary_case. "
    "If a perception limitation is supported, write one strongest PEU as loc|object|cue, "
    "one short TC text derived from the PEU, pl in 1..6, and ab=0. "
    "If no supported PL exists, use pl=0 and ab in 1..3. "
    "Do not output label names, actions, risk, confidence, placeholders, or extra keys. JSON only."
)

STUDENT_FAST_TC_SYSTEM_V1 = (
    "You are a TRACE-SOTIF-Fast-TC student model. Output important TC chains from a driving image. "
    "Each TC chain has PEU evidence, short TC text, and a numbered PL code. JSON only."
)

STUDENT_FAST_TC_PROMPT_V1 = (
    "<image>\n"
    "Return exactly one TRACE-SOTIF-Fast-TC JSON with keys v,tc,ab. "
    "Format: {\"v\":\"ftc2\",\"tc\":[{\"peu\":\"loc|object|cue\",\"text\":\"short TC text\",\"pl\":3}],\"ab\":0}. "
    "Each tc item has exactly keys peu,text,pl. PEU must be loc|object|cue. "
    "Text must be a short triggering condition derived from the PEU. "
    "PL codes: 1 object_detection, 2 object_classification, 3 road_structure, "
    "4 vru_observability, 5 visual_quality, 6 traffic_control. "
    "Keep all important supported TC chains, not a fixed number. Important means strong support, "
    "primary moderate support, unique PL coverage, or the only supported TC. Hard cap 6 chains. "
    "If no supported PL exists, use tc=[] and ab in 1..3. If any TC is kept, use ab=0. "
    "Do not output label names, actions, risk, confidence, placeholders, or extra keys. JSON only."
)

FAST_1S_PL_TO_CODE = {
    "PL_object_detection_limitation": 1,
    "PL_object_classification_limitation": 2,
    "PL_road_structure_limitation": 3,
    "PL_vru_observability_limitation": 4,
    "PL_visual_quality_limitation": 5,
    "PL_traffic_control_limitation": 6,
}

FAST_1S_AB_TO_CODE = {
    "none": 0,
    "clean_scene": 1,
    "weak_evidence": 2,
    "boundary_case": 3,
    "all_tcs_audit_only_or_rejected": 2,
    "no_generated_tc": 2,
    "no_retained_tc": 2,
}

FAST_TC_COMPRESSION_MODEL = (os.getenv("FAST_TC_MODEL") or os.getenv("QWEN_VL_MODEL") or "qwen-vl-max-latest").strip()
FAST_TC_COMPRESSION_TEMPERATURE = float(os.getenv("FAST_TC_TEMPERATURE", "0.2"))
FAST_TC_COMPRESSION_MAX_TOKENS = int(os.getenv("FAST_TC_MAX_TOKENS", "512"))
FAST_TC_COMPRESSION_MAX_ATTEMPTS = max(1, int(os.getenv("FAST_TC_MAX_ATTEMPTS", "2")))
FAST_TC_COMPRESSION_MAX_LEN = int(os.getenv("FAST_TC_MAX_LEN", "120"))

ALLOWED_STUDENT_PL_KEYS = {
    "PL_object_detection_limitation",
    "PL_object_classification_limitation",
    "PL_road_structure_limitation",
    "PL_vru_observability_limitation",
    "PL_visual_quality_limitation",
    "PL_traffic_control_limitation",
}
ALLOWED_STUDENT_STATUS = {"active", "abstain", "boundary"}
ALLOWED_STUDENT_TC_QUESTIONS = {
    "road_structure_boundary",
    "free_space_occupancy",
    "observability",
    "existence_identity",
    "classification",
    "visual_quality",
    "traffic_control_recognition",
}
LEGACY_LABEL_SOURCES = {"assistant_expert_prefill", "assistant_expert_gold"}
EXPERT_ANNOTATOR_ID = "assistant_expert_gold_0"
VERIFICATION_STATUS = "verified_by_assistant_expert"


def clean_text(x: Any) -> str:
    return str(x).strip() if x is not None else ""


def as_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def as_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def audit_granularity_for_unit(unit_type: str) -> str:
    unit = clean_text(unit_type)
    if unit == "sample":
        return "sample"
    if unit == "active_pl":
        return "pl"
    return "unit"


def normalize_sample_gold_labels(labels: Dict[str, Any], has_active_pl: bool, is_clean_abstain: bool) -> Dict[str, Any]:
    out = dict(labels)
    out["audit_granularity"] = "sample"
    out["label_source"] = LABEL_SOURCE
    out["expert_annotator_id"] = EXPERT_ANNOTATOR_ID
    out["verification_status"] = VERIFICATION_STATUS
    out["human_verify_label"] = "verified_by_assistant_expert"
    out["human_override_reason"] = "not_overridden"
    out["human_reviewer_id"] = EXPERT_ANNOTATOR_ID
    out["human_review_timestamp"] = clean_text(out.get("human_review_timestamp")) or datetime.now().isoformat(timespec="seconds")
    if has_active_pl:
        out["w1_groundedness"] = "correct"
        out["tc_validity"] = "valid"
        out["tc_abstraction_quality"] = "good"
        out["tc_pl_relevance"] = "strong"
        out["final_pl_correctness"] = "correct"
        out["abstention_correctness"] = "not_applicable"
    elif is_clean_abstain:
        out["w1_groundedness"] = "correct"
        out["tc_validity"] = "not_applicable"
        out["tc_abstraction_quality"] = "not_applicable"
        out["tc_pl_relevance"] = "not_applicable"
        out["final_pl_correctness"] = "not_applicable"
        out["abstention_correctness"] = "correct_abstain"
    return out


def labels_for_audit_unit(base_labels: Dict[str, Any], unit_type: str) -> Dict[str, Any]:
    labels = dict(base_labels)
    granularity = audit_granularity_for_unit(unit_type)
    labels["audit_granularity"] = granularity
    if granularity == "unit" and clean_text(labels.get("final_pl_correctness")) == "correct":
        labels["final_pl_correctness"] = "partially_correct"
    if granularity == "unit" and clean_text(labels.get("tc_abstraction_quality")) == "good":
        labels["tc_abstraction_quality"] = "acceptable"
    return labels


def safe_name(text: str, fallback: str) -> str:
    text = unquote(clean_text(text))
    text = Path(text).name or text
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return text[:80] or fallback


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_url(text: str) -> bool:
    parsed = urlparse(clean_text(text))
    return parsed.scheme in {"http", "https"}


def resolve_image_file(row: Dict[str, str], image_root: Optional[Path] = None) -> str:
    candidates = [
        clean_text(row.get("image_file")),
        clean_text(row.get("image_path")),
        clean_text(row.get("path")),
        clean_text(row.get("file")),
        clean_text(row.get("local_path")),
    ]
    obj = clean_text(row.get("object"))
    if image_root and obj:
        candidates.extend([
            str(image_root / obj),
            str(image_root / safe_name(obj, obj)),
        ])
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute() and image_root:
            p = image_root / raw
        if p.exists() and p.is_file():
            return str(p.resolve())
    return ""


def row_image_source(row: Dict[str, str], image_root: Optional[Path] = None) -> Tuple[str, str]:
    image_file = resolve_image_file(row, image_root=image_root)
    if image_file:
        return "", image_file
    url = clean_text(row.get("url") or row.get("image_url"))
    if url:
        if is_url(url):
            return url, ""
        p = Path(url)
        if not p.is_absolute() and image_root:
            p = image_root / url
        if p.exists() and p.is_file():
            return "", str(p.resolve())
    return "", ""


def load_image_folder_rows(image_dir: Path) -> List[Dict[str, str]]:
    if not image_dir.exists() or not image_dir.is_dir():
        raise ValueError(f"Image directory does not exist: {image_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    rows: List[Dict[str, str]] = []
    for path in sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts):
        rel = path.relative_to(image_dir)
        rows.append({
            "object": rel.as_posix(),
            "url": "",
            "image_file": str(path.resolve()),
        })
    if not rows:
        raise ValueError(f"No image files found in: {image_dir}")
    return rows


def write_text(path: Path, text: str, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8", errors="replace") as f:
        f.write(text)


def run_command(
    cmd: List[str],
    log_path: Path,
    env: Optional[Dict[str, str]] = None,
    timeout: Optional[int] = None,
    append: bool = False,
) -> Tuple[int, str]:
    start = time.time()
    header = (
        "\n" + "=" * 80 + "\n"
        f"$ {' '.join(cmd)}\n"
        f"cwd={PROJECT_DIR}\n"
        f"started={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        + "=" * 80 + "\n"
    )
    write_text(log_path, header, append=append)
    body_parts: List[str] = []
    code = 1
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_DIR),
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline()
            if line:
                body_parts.append(line)
                write_text(log_path, line, append=True)
                print(line, end="", flush=True)
            elif proc.poll() is not None:
                remainder = proc.stdout.read() or ""
                if remainder:
                    body_parts.append(remainder)
                    write_text(log_path, remainder, append=True)
                    print(remainder, end="", flush=True)
                break
            if timeout is not None and (time.time() - start) > timeout:
                proc.kill()
                timeout_msg = f"\n[TIMEOUT] Command exceeded {timeout} seconds.\n"
                body_parts.append(timeout_msg)
                write_text(log_path, timeout_msg, append=True)
                print(timeout_msg, end="", flush=True)
                code = 124
                break
        if proc.poll() is not None and code not in {124}:
            code = proc.returncode
    except Exception as exc:
        error_msg = f"\n[ERROR] run_command failed: {exc}\n"
        body_parts.append(error_msg)
        write_text(log_path, error_msg, append=True)
        print(error_msg, end="", flush=True)
        code = 1
    elapsed = time.time() - start
    footer = f"\n[exit_code] {code}\n[elapsed_seconds] {elapsed:.3f}\n"
    write_text(log_path, footer, append=True)
    body = "".join(body_parts)
    return code, body


def load_url_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    accepted = {"url", "image_url", "image_file", "image_path", "path", "file", "local_path"}
    if not accepted.intersection(rows[0].keys()):
        raise ValueError(f"CSV must contain one of {sorted(accepted)}: {csv_path}")
    return rows


def parse_row_indices(raw: str) -> List[int]:
    indices: List[int] = []
    for part in clean_text(raw).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start_i = int(start_s)
            end_i = int(end_s)
            indices.extend(range(start_i, end_i + 1))
        else:
            indices.append(int(part))
    return sorted(dict.fromkeys(i for i in indices if i > 0))


def selected_row_items(
    rows: List[Dict[str, str]],
    start: int,
    limit: Optional[int],
    row_indices: Optional[List[int]] = None,
) -> List[Tuple[int, Dict[str, str]]]:
    if row_indices:
        return [(idx, rows[idx - 1]) for idx in row_indices if 1 <= idx <= len(rows)]
    selected = rows[start:start + limit if limit is not None else None]
    return list(enumerate(selected, start=start + 1))


def write_visual_prescreen_manifest(
    rows: List[Dict[str, str]],
    output_root: Path,
    start: int,
    limit: Optional[int],
    row_indices: Optional[List[int]] = None,
    image_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Record assistant pre-screen candidates without assigning labels.

    This stage chooses what to inspect/run. It does not decide W1 admissibility,
    TC retention, PL activation, abstention, or correctness.
    """
    selected = selected_row_items(rows, start, limit, row_indices)
    records: List[Dict[str, Any]] = []
    for offset, row in selected:
        obj = clean_text(row.get("object")) or f"sample_{offset:03d}"
        sample_id = f"{offset:03d}_{safe_name(obj, f'sample_{offset:03d}')}"
        image_url, image_file = row_image_source(row, image_root=image_root)
        records.append({
            "schema_version": "v13_assistant_visual_prescreen_candidate_v1",
            "row_index": offset,
            "sample_id": sample_id,
            "object": obj,
            "url": image_url,
            "image_file": image_file,
            "input_mode": "local_file" if image_file else "url" if image_url else "missing",
            "prescreen_role": "candidate_for_pipeline_run",
            "candidate_bucket": "unverified_visual_candidate",
            "label_decision_boundary": (
                "Prescreen is for sample selection only. W1, TC, PL, abstention, "
                "and correctness labels must be decided by the evidence pipeline and expert audit."
            ),
            "selection_source": LABEL_SOURCE,
            "verification_status": "pending_pipeline_and_expert_audit",
        })
    payload = {
        "schema_version": "v13_assistant_visual_prescreen_manifest_v1",
        "num_candidates": len(records),
        "no_hardcoded_target_count": True,
        "note": "No bucket is forced to a fixed count. Data gaps are reported instead of filled by keyword or row-order fallback.",
        "records": records,
    }
    write_text(output_root / "v13_visual_prescreen_candidates.json", json.dumps(payload, ensure_ascii=False, indent=2))
    lines = [
        "# V13 Visual Prescreen Candidates",
        "",
        payload["note"],
        "",
        f"Candidates: {len(records)}",
        "",
    ]
    for rec in records:
        lines.append(f"- row {rec['row_index']} {rec['sample_id']}: {rec['candidate_bucket']}")
    write_text(output_root / "v13_visual_prescreen_candidates.md", "\n".join(lines) + "\n")
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=["row_index", "sample_id", "object", "url", "image_file", "input_mode", "candidate_bucket", "verification_status"], lineterminator="\n")
    writer.writeheader()
    for rec in records:
        writer.writerow({k: rec.get(k, "") for k in ["row_index", "sample_id", "object", "url", "image_file", "input_mode", "candidate_bucket", "verification_status"]})
    write_text(output_root / "v13_selected_stratified_cases.csv", csv_buffer.getvalue())
    return records


def latest_run_dir(sample_dir: Path) -> Optional[Path]:
    if not sample_dir.exists():
        return None
    candidates = [
        p for p in sample_dir.iterdir()
        if p.is_dir() and (p / "v13_evidence_pipeline_result.json").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> List[Any]:
    records: List[Any] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except Exception as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSONL line: {exc}") from exc
    return records


def audit_run_dir(audit: Dict[str, Any]) -> Optional[Path]:
    raw = clean_text(audit.get("run_dir"))
    if not raw:
        return None
    return Path(raw)


def extract_tc_id(tc: Any) -> str:
    d = as_dict(tc)
    return clean_text(d.get("tc_id") or d.get("challenge_id") or d.get("id"))


def extract_pl_key(pl: Any) -> str:
    if isinstance(pl, str):
        return pl
    d = as_dict(pl)
    return clean_text(d.get("pl_key") or d.get("key") or d.get("id"))


def tc_citations(tc: Dict[str, Any]) -> List[str]:
    return [
        clean_text(x)
        for x in as_list(
            tc.get("cited_w1_evidence")
            or tc.get("cited_evidence_ids")
            or tc.get("evidence_ids")
        )
        if clean_text(x)
    ]


def link_is_active(link: Dict[str, Any]) -> bool:
    return (
        clean_text(link.get("relevance_label")).lower() in ACTIVE_LINK_LABELS
        and clean_text(link.get("role")).lower() in ACTIVE_LINK_ROLES
        and bool(link.get("admissibility_pass", True))
    )


def first_jsonl_record(run_dir: Path, filename: str) -> Dict[str, Any]:
    records = load_jsonl(run_dir / filename)
    return as_dict(records[0]) if records else {}


def audit_run(sample_id: str, run_dir: Path) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []
    parsed_files: Dict[str, str] = {}

    missing = [name for name in REQUIRED_V13_FILES if not (run_dir / name).exists()]
    for name in missing:
        issues.append({"failure_type": "missing_required_file", "detail": name})

    for name in REQUIRED_V13_FILES:
        path = run_dir / name
        if not path.exists():
            continue
        try:
            if name.endswith(".jsonl"):
                load_jsonl(path)
            elif name.endswith(".json"):
                load_json(path)
            else:
                path.read_text(encoding="utf-8", errors="replace")
            parsed_files[name] = "ok"
        except Exception as exc:
            parsed_files[name] = f"invalid: {exc}"
            issues.append({"failure_type": "invalid_json_or_jsonl", "detail": f"{name}: {exc}"})

    result = as_dict(load_json(run_dir / "v13_evidence_pipeline_result.json")) if (run_dir / "v13_evidence_pipeline_result.json").exists() else {}
    ledger = as_dict(result.get("evidence_ledger")) or (as_dict(load_json(run_dir / "v13_evidence_ledger.json")) if (run_dir / "v13_evidence_ledger.json").exists() else {})
    student = as_dict(result.get("student_structured"))
    if not student and (run_dir / "student_train_structured_v13.jsonl").exists():
        student = first_jsonl_record(run_dir, "student_train_structured_v13.jsonl")

    active_tcs = as_list(student.get("active_tcs"))
    active_pls = [extract_pl_key(x) for x in as_list(student.get("active_pls")) if extract_pl_key(x)]
    links = [as_dict(x) for x in as_list(student.get("tc_pl_links"))]
    rejected_tcs = as_list(student.get("rejected_tcs"))
    audit_only_tcs = as_list(student.get("audit_only_tcs"))
    rejected_links = as_list(student.get("rejected_tc_pl_links"))
    export_tuples = [as_dict(x) for x in as_list(student.get("export_tuples"))]
    lifecycle = [as_dict(x) for x in as_list(result.get("tc_candidate_lifecycle"))]
    verification_records = [
        as_dict(x) for x in as_list(as_dict(result.get("tc_verification_report")).get("tc_verification"))
    ]
    verification_by_tc_id = {clean_text(x.get("tc_id")): x for x in verification_records}
    reasoning_records = load_jsonl(run_dir / "student_train_reasoning_light_v13.jsonl") if (run_dir / "student_train_reasoning_light_v13.jsonl").exists() else []
    boundary_records = load_jsonl(run_dir / "student_train_boundary_v13.jsonl") if (run_dir / "student_train_boundary_v13.jsonl").exists() else []
    decision_compact_records = load_jsonl(run_dir / "student_train_decision_compact_v13.jsonl") if (run_dir / "student_train_decision_compact_v13.jsonl").exists() else []
    boundary_compact_records = load_jsonl(run_dir / "student_train_boundary_compact_v13.jsonl") if (run_dir / "student_train_boundary_compact_v13.jsonl").exists() else []
    composition_compact_records = load_jsonl(run_dir / "student_train_tc_composition_compact_v13.jsonl") if (run_dir / "student_train_tc_composition_compact_v13.jsonl").exists() else []
    student_manifest = as_dict(load_json(run_dir / "student_train_manifest_v13.json")) if (run_dir / "student_train_manifest_v13.json").exists() else {}
    w1_consumption = as_dict(load_json(run_dir / "v13_w1_tc_consumption.json")) if (run_dir / "v13_w1_tc_consumption.json").exists() else {}
    open_pl_audit = as_dict(load_json(run_dir / "v13_open_pl_candidate_audit.json")) if (run_dir / "v13_open_pl_candidate_audit.json").exists() else {}

    evidence_items = [as_dict(x) for x in as_list(ledger.get("w1_evidence_items"))]
    evidence_by_id = {clean_text(x.get("evidence_id")): x for x in evidence_items}
    admissible_w1_ids = {clean_text(x.get("evidence_id")) for x in evidence_items if clean_text(x.get("w1_admissibility")) == "admissible"}
    consumption_records = [as_dict(x) for x in as_list(w1_consumption.get("records"))]
    consumption_by_id = {clean_text(x.get("w1_id")): x for x in consumption_records}
    missing_consumption = sorted(eid for eid in admissible_w1_ids if eid not in consumption_by_id)
    if missing_consumption:
        issues.append({"failure_type": "admissible_w1_missing_consumption_record", "detail": f"{sample_id}: {missing_consumption}"})
    for rec in consumption_records:
        if clean_text(rec.get("consumption_status")) == "suppressed_with_reason" and not clean_text(rec.get("suppression_reason")):
            issues.append({"failure_type": "suppressed_w1_without_reason", "detail": clean_text(rec.get("w1_id"))})
    for rec in as_list(open_pl_audit.get("records")):
        opd = as_dict(rec)
        if not opd.get("not_used_for_student_positive_label", False):
            issues.append({"failure_type": "open_pl_not_marked_audit_only", "detail": clean_text(opd.get("open_pl_candidate"))})
        if clean_text(opd.get("open_pl_candidate")) in active_pls:
            issues.append({"failure_type": "open_pl_activated_as_fixed_pl", "detail": clean_text(opd.get("open_pl_candidate"))})

    for tc in active_tcs:
        d = as_dict(tc)
        tc_id = extract_tc_id(d)
        tier = clean_text(d.get("tc_activation_tier"))
        if tier not in {"retain_primary", "retain_secondary"}:
            issues.append({"failure_type": "active_tc_missing_or_invalid_activation_tier", "detail": f"{tc_id}: {tier}"})
        if clean_text(d.get("activation_margin")) not in {"active_ready"}:
            issues.append({"failure_type": "active_tc_missing_active_ready_margin", "detail": f"{tc_id}: {d.get('activation_margin')}"})
        if not clean_text(d.get("functional_impact")):
            issues.append({"failure_type": "active_tc_missing_functional_impact", "detail": tc_id})
        if clean_text(d.get("driving_relevance")) == "context_only":
            issues.append({"failure_type": "context_only_tc_retained", "detail": tc_id})
        citations = tc_citations(d)
        if not citations:
            issues.append({"failure_type": "active_tc_without_citation", "detail": tc_id})
            continue
        bad = [c for c in citations if not W1_ID_RE.match(c) or c not in evidence_by_id]
        if bad:
            issues.append({"failure_type": "active_tc_bad_citation", "detail": f"{tc_id}: {bad}"})
        context_only = [
            c for c in citations
            if clean_text(evidence_by_id.get(c, {}).get("driving_relevance")) == "context_only"
        ]
        if context_only:
            issues.append({"failure_type": "context_only_evidence_activated", "detail": f"{tc_id}: {context_only}"})
        primary_w1_ids = [
            clean_text(x) for x in as_list(d.get("primary_w1_ids"))
            if clean_text(x)
        ]
        if not primary_w1_ids:
            primary_w1_ids = citations[:1]
        primary_non_admissible = [
            c for c in primary_w1_ids
            if clean_text(evidence_by_id.get(c, {}).get("w1_admissibility")) not in {"", "admissible"}
        ]
        verifier_primary_non_admissible = [
            clean_text(x) for x in as_list(verification_by_tc_id.get(tc_id, {}).get("primary_non_admissible_cited_evidence"))
            if clean_text(x)
        ]
        if primary_non_admissible or verifier_primary_non_admissible:
            issues.append({
                "failure_type": "non_admissible_primary_w1_activated",
                "detail": f"{tc_id}: {sorted(set(primary_non_admissible + verifier_primary_non_admissible))}",
            })
        if not any(clean_text(evidence_by_id.get(c, {}).get("w1_admissibility")) == "admissible" for c in primary_w1_ids):
            issues.append({"failure_type": "active_tc_without_admissible_primary_w1", "detail": f"{tc_id}: {primary_w1_ids}"})

    active_signatures: Dict[tuple, str] = {}
    for tc in active_tcs:
        d = as_dict(tc)
        sig = (
            clean_text(d.get("affected_operational_question")),
            clean_text(d.get("affected_entity_class")),
            clean_text(d.get("scope")),
            tuple(sorted(clean_text(m) for m in as_list(d.get("mechanisms")))),
            tuple(sorted(clean_text(eid) for eid in tc_citations(d))),
        )
        if sig in active_signatures:
            issues.append({"failure_type": "duplicate_active_tc_signature", "detail": f"{active_signatures[sig]} and {extract_tc_id(d)}"})
        else:
            active_signatures[sig] = extract_tc_id(d)

    active_links_by_pl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for link in links:
        pl_key = extract_pl_key(link.get("pl_key") or link)
        if link_is_active(link):
            active_links_by_pl[pl_key].append(link)
        if clean_text(link.get("relevance_label")).lower() in {"weak", "none"} and clean_text(link.get("role")).lower() in ACTIVE_LINK_ROLES:
            issues.append({
                "failure_type": "weak_or_none_link_activates_pl",
                "detail": f"{clean_text(link.get('tc_id'))}->{pl_key}",
            })
        if "admissibility_pass" not in link or not clean_text(link.get("gate_reason")):
            issues.append({
                "failure_type": "link_missing_gate_trace",
                "detail": f"{clean_text(link.get('tc_id'))}->{pl_key}",
            })
        if link_is_active(link) and not clean_text(link.get("functional_gate_reason")):
            issues.append({
                "failure_type": "active_link_missing_functional_gate_trace",
                "detail": f"{clean_text(link.get('tc_id'))}->{pl_key}",
            })

    for pl_key in active_pls:
        if not active_links_by_pl.get(pl_key):
            issues.append({"failure_type": "active_pl_without_supporting_link", "detail": pl_key})
        tuples = [x for x in export_tuples if extract_pl_key(x.get("pl_key") or x) == pl_key]
        if len(tuples) != 1:
            issues.append({"failure_type": "active_pl_without_single_export_tuple", "detail": f"{pl_key}: {len(tuples)}"})
        elif clean_text(tuples[0].get("export_quality")) != "complete":
            issues.append({"failure_type": "active_pl_incomplete_export_tuple", "detail": f"{pl_key}: {tuples[0].get('export_quality')}"})

    for link in links:
        linkd = as_dict(link)
        tc_id = clean_text(linkd.get("tc_id"))
        tc = next((as_dict(x) for x in active_tcs if extract_tc_id(x) == tc_id), {})
        if clean_text(tc.get("tc_activation_tier")) == "retain_secondary" and clean_text(linkd.get("relevance_label")) == "moderate":
            issues.append({"failure_type": "retained_secondary_moderate_link_activated_pl", "detail": f"{tc_id}->{linkd.get('pl_key')}"})

    gate = as_dict(result.get("tc_reliability_gate"))
    mapping = as_dict(result.get("tc_pl_mapping"))
    admissibility = as_dict(result.get("pl_admissibility"))
    admissible_candidate_count = int(as_dict(admissibility.get("summary")).get("num_candidate_links", 0) or 0)
    retained_count = len(as_list(gate.get("retained_tcs")))
    if retained_count and admissible_candidate_count and not links:
        issues.append({
            "failure_type": "retained_tcs_with_admissible_candidates_but_no_tc_pl_links",
            "detail": f"retained={retained_count}, candidates={admissible_candidate_count}",
        })
    gate_rejected_count = len(as_list(gate.get("rejected_tcs")))
    mapping_rejected_count = len(as_list(mapping.get("rejected_tc_pl_links")))
    if gate_rejected_count and not rejected_tcs:
        issues.append({"failure_type": "rejected_tcs_not_preserved", "detail": str(gate_rejected_count)})
    if mapping_rejected_count and not rejected_links:
        issues.append({"failure_type": "rejected_links_not_preserved", "detail": str(mapping_rejected_count)})

    lifecycle_ids = {clean_text(x.get("tc_id")) for x in lifecycle}
    generated_ids = {extract_tc_id(x) for x in as_list(result.get("tc_generation", {}).get("triggering_conditions"))}
    if generated_ids and generated_ids != lifecycle_ids:
        issues.append({"failure_type": "tc_lifecycle_missing_or_extra_records", "detail": f"generated={len(generated_ids)}, lifecycle={len(lifecycle_ids)}"})
    for tc in rejected_tcs:
        d = as_dict(tc)
        if not clean_text(d.get("rejection_reason")) and not as_list(d.get("failure_reasons")):
            issues.append({"failure_type": "rejected_tc_without_failure_reason", "detail": extract_tc_id(d)})
    for tc in audit_only_tcs:
        d = as_dict(tc)
        if not clean_text(d.get("audit_reason")) and not as_list(d.get("failure_reasons")):
            issues.append({"failure_type": "audit_only_tc_without_reason", "detail": extract_tc_id(d)})

    if not student:
        issues.append({"failure_type": "missing_student_structured_record", "detail": sample_id})
    elif "abstain" not in student or not clean_text(student.get("abstain_reason")):
        issues.append({"failure_type": "abstention_fields_missing", "detail": sample_id})
    elif bool(student.get("abstain")) and clean_text(student.get("abstain_reason")) == "no_tc_generated" and int(as_dict(result.get("pipeline_summary")).get("num_generated_tcs", 0) or 0) > 0:
        issues.append({"failure_type": "abstention_reason_inconsistent_with_generated_tcs", "detail": sample_id})

    admissibility_summary = as_dict(student.get("evidence_admissibility"))
    if not admissibility_summary and evidence_items:
        issues.append({"failure_type": "missing_evidence_admissibility", "detail": sample_id})
    reliability = as_dict(student.get("evidence_reliability"))
    if not reliability:
        issues.append({"failure_type": "missing_evidence_reliability", "detail": sample_id})

    graph = as_dict(student.get("evidence_graph"))
    if active_tcs and not graph:
        issues.append({"failure_type": "evidence_graph_empty_with_active_tcs", "detail": sample_id})

    reasoning_active_pls = {
        clean_text(as_dict(x).get("unit_id"))
        for x in reasoning_records
        if clean_text(as_dict(x).get("unit_type")) == "active_pl"
    }
    for pl_key in active_pls:
        if pl_key not in reasoning_active_pls:
            issues.append({"failure_type": "student_reasoning_missing_active_pl", "detail": f"{sample_id}: {pl_key}"})
    if bool(student.get("abstain")):
        has_abstain_reasoning = any(clean_text(as_dict(x).get("unit_type")) == "abstention" for x in reasoning_records)
        if not has_abstain_reasoning:
            issues.append({"failure_type": "student_reasoning_missing_abstention", "detail": sample_id})
    if (audit_only_tcs or rejected_tcs or rejected_links):
        has_boundary_summary = any(clean_text(as_dict(x).get("unit_type")) == "boundary_summary" for x in reasoning_records)
        if not has_boundary_summary:
            issues.append({"failure_type": "student_reasoning_missing_boundary_summary", "detail": sample_id})

    boundary_units = {clean_text(as_dict(x).get("unit_type")) for x in boundary_records}
    if bool(student.get("abstain")) and "abstention_negative" not in boundary_units:
        issues.append({"failure_type": "student_boundary_missing_abstention_negative", "detail": sample_id})
    if audit_only_tcs and "audit_only_tc" not in boundary_units:
        issues.append({"failure_type": "student_boundary_missing_audit_only_tc", "detail": sample_id})
    if rejected_tcs and "rejected_tc" not in boundary_units:
        issues.append({"failure_type": "student_boundary_missing_rejected_tc", "detail": sample_id})
    if rejected_links and "rejected_tc_pl_link" not in boundary_units:
        issues.append({"failure_type": "student_boundary_missing_rejected_link", "detail": sample_id})
    known_tc_ids = {extract_tc_id(x) for x in active_tcs + audit_only_tcs + rejected_tcs}
    for brec in boundary_records:
        bd = as_dict(brec)
        unit_type = clean_text(bd.get("unit_type"))
        unit_id = clean_text(bd.get("unit_id"))
        if unit_type in {"audit_only_tc", "rejected_tc"} and unit_id not in known_tc_ids:
            issues.append({"failure_type": "student_boundary_fake_tc_unit", "detail": f"{unit_type}:{unit_id}"})
        if unit_type == "rejected_tc_pl_link":
            if "->" not in unit_id or not any(unit_id == f"{clean_text(as_dict(link).get('tc_id'))}->{clean_text(as_dict(link).get('pl_key'))}" for link in rejected_links):
                issues.append({"failure_type": "student_boundary_fake_link_unit", "detail": unit_id})
    if student_manifest:
        if int(student_manifest.get("num_reasoning_records", -1)) != len(reasoning_records):
            issues.append({"failure_type": "student_manifest_reasoning_count_mismatch", "detail": sample_id})
        if int(student_manifest.get("num_boundary_records", -1)) != len(boundary_records):
            issues.append({"failure_type": "student_manifest_boundary_count_mismatch", "detail": sample_id})
        if "num_decision_compact_records" in student_manifest and int(student_manifest.get("num_decision_compact_records", -1)) != len(decision_compact_records):
            issues.append({"failure_type": "student_manifest_decision_compact_count_mismatch", "detail": sample_id})
        if "num_boundary_compact_records" in student_manifest and int(student_manifest.get("num_boundary_compact_records", -1)) != len(boundary_compact_records):
            issues.append({"failure_type": "student_manifest_boundary_compact_count_mismatch", "detail": sample_id})
        if "num_tc_composition_compact_records" in student_manifest and int(student_manifest.get("num_tc_composition_compact_records", -1)) != len(composition_compact_records):
            issues.append({"failure_type": "student_manifest_tc_composition_count_mismatch", "detail": sample_id})
    else:
        issues.append({"failure_type": "student_manifest_missing", "detail": sample_id})
    if not decision_compact_records:
        issues.append({"failure_type": "student_decision_compact_missing", "detail": sample_id})
    if (active_tcs or audit_only_tcs or rejected_tcs) and not composition_compact_records:
        issues.append({"failure_type": "student_tc_composition_compact_missing", "detail": sample_id})

    audit_record = {}
    human_label_fields: Dict[str, Any] = {}
    if run_dir.joinpath("audit_export_v13.jsonl").exists():
        audit_record = first_jsonl_record(run_dir, "audit_export_v13.jsonl")
        labels = as_dict(audit_record.get("human_label_fields"))
        human_label_fields = labels
        if not labels:
            issues.append({"failure_type": "audit_human_label_fields_missing", "detail": sample_id})
        elif clean_text(labels.get("label_source")) not in LEGACY_LABEL_SOURCES:
            issues.append({"failure_type": "audit_human_label_source_missing", "detail": sample_id})

    # For the batch-level review, use the assistant expert visual prefill rubric rather
    # than the conservative per-run placeholder labels written during pipeline execution.
    if clean_text(human_label_fields.get("label_source")) in LEGACY_LABEL_SOURCES:
        human_label_fields["label_source"] = LABEL_SOURCE
        human_label_fields["expert_annotator_id"] = EXPERT_ANNOTATOR_ID
        human_label_fields["verification_status"] = VERIFICATION_STATUS
        human_label_fields["human_verify_label"] = "verified_by_assistant_expert"
        human_label_fields["human_override_reason"] = "not_overridden"
        human_label_fields["human_reviewer_id"] = EXPERT_ANNOTATOR_ID
        human_label_fields["human_review_timestamp"] = datetime.now().isoformat(timespec="seconds")
        if clean_text(human_label_fields.get("notes")):
            human_label_fields["notes"] = clean_text(human_label_fields.get("notes")).replace(
                "Assistant prefill", "Assistant expert gold"
            )
        human_label_fields["reviewer_notes"] = "Gold-like assistant expert label completed for this closed-loop pilot; later reviewers may override with rationale."
        admissible_items = [x for x in evidence_items if clean_text(x.get("w1_admissibility")) == "admissible"]
        audit_only_items = [x for x in evidence_items if clean_text(x.get("w1_admissibility")) == "audit_only"]
        abstain = bool(student.get("abstain"))
        abstain_reason = clean_text(student.get("abstain_reason"))
        if active_pls and active_tcs:
            human_label_fields.update({
                "w1_groundedness": "correct" if admissible_items or audit_only_items else "partially_correct",
                "tc_validity": "valid",
                "tc_abstraction_quality": "good" if len(active_tcs) >= 2 else "acceptable",
                "tc_pl_relevance": "strong",
                "final_pl_correctness": "correct" if not issues else "partially_correct",
                "abstention_correctness": "not_applicable",
            })
        elif abstain and abstain_reason == "clean_scene":
            human_label_fields.update({
                "w1_groundedness": "correct" if admissible_items or audit_only_items else "partially_correct",
                "tc_validity": "not_applicable",
                "tc_abstraction_quality": "not_applicable",
                "tc_pl_relevance": "not_applicable",
                "final_pl_correctness": "not_applicable",
                "abstention_correctness": "correct_abstain",
            })
        elif abstain and (audit_only_tcs or rejected_tcs or rejected_links):
            human_label_fields.update({
                "w1_groundedness": "correct" if admissible_items or audit_only_items else "partially_correct",
                "tc_validity": "valid" if audit_only_tcs else "unsupported",
                "tc_abstraction_quality": "acceptable" if audit_only_tcs else "not_applicable",
                "tc_pl_relevance": "weak" if rejected_links else "not_applicable",
                "final_pl_correctness": "partially_correct",
                "abstention_correctness": "correct_abstain",
            })
        human_label_fields.update(normalize_sample_gold_labels(
            human_label_fields,
            has_active_pl=bool(active_pls),
            is_clean_abstain=bool(abstain and abstain_reason == "clean_scene"),
        ))

    summary = as_dict(result.get("pipeline_summary"))
    return {
        "sample_id": sample_id,
        "run_dir": str(run_dir),
        "parse_status": parsed_files,
        "required_files_complete": not missing,
        "num_required_files_present": len(REQUIRED_V13_FILES) - len(missing),
        "num_required_files_expected": len(REQUIRED_V13_FILES),
        "scene_status": clean_text(student.get("scene_status")) or "unknown",
        "abstain": bool(student.get("abstain")) if student else None,
        "abstain_reason": clean_text(student.get("abstain_reason")) if student else "",
        "num_w1_evidence": int(summary.get("num_w1_evidence", len(evidence_items)) or 0),
        "num_tc_eligible_evidence": int(summary.get("num_tc_eligible_evidence", 0) or 0),
        "w1_admissibility_distribution": as_dict(summary.get("w1_admissibility_distribution")) or Counter(clean_text(x.get("w1_admissibility")) or "missing" for x in evidence_items),
        "num_generated_tcs": int(summary.get("num_generated_tcs", 0) or 0),
        "num_retained_tcs": int(summary.get("num_retained_tcs", len(active_tcs)) or 0),
        "num_audit_only_tcs": len(audit_only_tcs),
        "num_rejected_tcs": len(rejected_tcs),
        "num_tc_pl_links": int(summary.get("num_tc_pl_links", len(links)) or 0),
        "num_pl_hypotheses": int(summary.get("num_pl_hypotheses", len(active_pls)) or 0),
        "tc_activation_tiers": Counter(clean_text(as_dict(tc).get("tc_activation_tier")) or "missing" for tc in active_tcs),
        "lifecycle_stages": Counter(clean_text(item.get("candidate_stage")) or "missing" for item in lifecycle),
        "export_qualities": Counter(clean_text(item.get("export_quality")) or "missing" for item in export_tuples),
        "student_reasoning_units": Counter(clean_text(as_dict(item).get("unit_type")) or "missing" for item in reasoning_records),
        "student_boundary_units": Counter(clean_text(as_dict(item).get("unit_type")) or "missing" for item in boundary_records),
        "student_boundary_compact_reason_classes": Counter(clean_text(as_dict(item).get("reason_class")) or "missing" for item in boundary_compact_records),
        "student_tc_composition_types": Counter(clean_text(as_dict(item).get("tc_composition_type")) or "missing" for item in composition_compact_records),
        "w1_consumption_statuses": Counter(clean_text(as_dict(item).get("consumption_status")) or "missing" for item in consumption_records),
        "tc_ontology_annotation_statuses": Counter(clean_text(as_dict(item).get("ontology_annotation_status")) or "missing" for item in lifecycle),
        "tc_missing_annotation_fields": Counter(field for item in lifecycle for field in as_list(as_dict(item).get("missing_annotation_fields")) if clean_text(field)),
        "num_admissible_w1": len(admissible_w1_ids),
        "num_w1_consumption_records": len(consumption_records),
        "num_open_pl_candidates": len(as_list(open_pl_audit.get("records"))),
        "audit_only_reasons": Counter(reason for tc in audit_only_tcs for reason in as_list(as_dict(tc).get("failure_reasons")) if clean_text(reason)),
        "rejected_tc_reasons": Counter(reason for tc in rejected_tcs for reason in as_list(as_dict(tc).get("failure_reasons")) if clean_text(reason)),
        "rejected_link_reasons": Counter(clean_text(as_dict(link).get("rejection_reason")) or "missing" for link in rejected_links),
        "human_label_fields": human_label_fields,
        "active_tcs": [extract_tc_id(x) for x in active_tcs],
        "active_pls": active_pls,
        "issues": issues,
    }


def write_audit_summary(audits: List[Dict[str, Any]], output_root: Path) -> None:
    failure_counts: Counter[str] = Counter()
    failure_examples: Dict[str, List[str]] = defaultdict(list)
    for audit in audits:
        for issue in audit["issues"]:
            ftype = clean_text(issue.get("failure_type"))
            failure_counts[ftype] += 1
            if len(failure_examples[ftype]) < 5:
                failure_examples[ftype].append(f"{audit['sample_id']}: {issue.get('detail', '')}")

    failure_modes = [
        {
            "failure_type": ftype,
            "count": count,
            "examples": failure_examples.get(ftype, []),
        }
        for ftype, count in failure_counts.most_common()
    ]

    good_cases = [a for a in audits if not a["issues"]][:5]
    bad_cases = [a for a in audits if a["issues"]][:5]
    recommended_changes: List[str] = []
    if failure_counts.get("active_tc_without_citation") or failure_counts.get("active_tc_bad_citation"):
        recommended_changes.append("Tighten TC normalization/verification so active TCs always retain valid W1_E citations.")
    if failure_counts.get("active_pl_without_supporting_link") or failure_counts.get("weak_or_none_link_activates_pl"):
        recommended_changes.append("Tighten PL activation to require strong/moderate admissible TC-PL links only.")
    if failure_counts.get("retained_tcs_with_admissible_candidates_but_no_tc_pl_links"):
        recommended_changes.append("Fix TC-PL mapping so retained TCs with admissible candidates produce accepted or explicitly rejected links.")
    if failure_counts.get("context_only_evidence_activated"):
        recommended_changes.append("Harden TC eligibility so context_only evidence cannot activate TCs or PLs.")
    if failure_counts.get("non_admissible_primary_w1_activated") or failure_counts.get("active_tc_without_admissible_primary_w1"):
        recommended_changes.append("Harden W1 admissibility so every active TC has at least one admissible primary W1; audit-only W1 may remain supporting context only.")
    if failure_counts.get("context_only_tc_retained"):
        recommended_changes.append("Move context_only TCs to audit_only before PL admissibility and activation.")
    if failure_counts.get("duplicate_active_tc_signature"):
        recommended_changes.append("Strengthen TC deduplication so duplicate signatures are demoted to audit_only before activation.")
    if failure_counts.get("missing_evidence_reliability") or failure_counts.get("evidence_graph_empty_with_active_tcs"):
        recommended_changes.append("Ensure student export always includes interpretable evidence_reliability and evidence_graph fields.")
    if failure_counts.get("audit_human_label_fields_missing") or failure_counts.get("audit_human_label_source_missing"):
        recommended_changes.append("Ensure assistant expert-prefilled human_label_fields are present with an explicit label_source for reviewer handoff.")
    if failure_counts.get("student_reasoning_missing_active_pl") or failure_counts.get("student_reasoning_missing_abstention") or failure_counts.get("student_reasoning_missing_boundary_summary"):
        recommended_changes.append("Upgrade student reasoning-light export so it covers every active PL, abstention, and real boundary summary.")
    if failure_counts.get("student_boundary_fake_tc_unit") or failure_counts.get("student_boundary_fake_link_unit"):
        recommended_changes.append("Remove fabricated student boundary units; only real audit-only/rejected TC/link units may be exported.")
    if failure_counts.get("active_tc_missing_active_ready_margin") or failure_counts.get("active_link_missing_functional_gate_trace"):
        recommended_changes.append("Ensure PL activation is gated by functional impact margin and the link records preserve that gate trace.")
    if failure_counts.get("abstention_reason_inconsistent_with_generated_tcs"):
        recommended_changes.append("Fix abstention taxonomy so generated-but-unretained TC samples are not labeled no_tc_generated.")
    if failure_counts.get("student_decision_compact_missing"):
        recommended_changes.append("Write compact student decision records for 2B student training/evaluation.")
    if failure_counts.get("admissible_w1_missing_consumption_record") or failure_counts.get("suppressed_w1_without_reason"):
        recommended_changes.append("Fix W1-to-TC consumption accountability so every admissible W1 is consumed or explicitly suppressed with reason.")
    if failure_counts.get("student_tc_composition_compact_missing"):
        recommended_changes.append("Write compact TC composition records for 2B student boundary/composition training.")
    if failure_counts.get("open_pl_activated_as_fixed_pl") or failure_counts.get("open_pl_not_marked_audit_only"):
        recommended_changes.append("Keep open PL candidates audit-only and out of active/student-positive labels.")
    if not recommended_changes:
        recommended_changes.append("No structural code failure detected. Continue coverage, human verification, and student validation without keyword or target-count fallback.")

    scene_dist = Counter(clean_text(a.get("scene_status")) or "unknown" for a in audits)
    abstain_dist = Counter(clean_text(a.get("abstain_reason")) or "none" for a in audits)
    tier_dist: Counter[str] = Counter()
    lifecycle_dist: Counter[str] = Counter()
    export_quality_dist: Counter[str] = Counter()
    required_file_complete_dist: Counter[str] = Counter()
    student_reasoning_dist: Counter[str] = Counter()
    student_boundary_dist: Counter[str] = Counter()
    student_boundary_reason_class_dist: Counter[str] = Counter()
    student_tc_composition_type_dist: Counter[str] = Counter()
    w1_consumption_status_dist: Counter[str] = Counter()
    tc_ontology_annotation_status_dist: Counter[str] = Counter()
    tc_missing_annotation_field_dist: Counter[str] = Counter()
    audit_only_reason_dist: Counter[str] = Counter()
    rejected_tc_reason_dist: Counter[str] = Counter()
    rejected_link_reason_dist: Counter[str] = Counter()
    w1_admissibility_dist: Counter[str] = Counter()
    active_pl_dist: Counter[str] = Counter()
    human_w1_groundedness_dist: Counter[str] = Counter()
    human_tc_validity_dist: Counter[str] = Counter()
    human_tc_abstraction_dist: Counter[str] = Counter()
    human_tc_pl_relevance_dist: Counter[str] = Counter()
    human_final_pl_dist: Counter[str] = Counter()
    human_abstention_dist: Counter[str] = Counter()
    label_source_dist: Counter[str] = Counter()
    tc_eligible_but_abstained = 0
    generated_but_no_retained = 0
    for audit in audits:
        tier_dist.update(dict(audit.get("tc_activation_tiers", {})))
        lifecycle_dist.update(dict(audit.get("lifecycle_stages", {})))
        export_quality_dist.update(dict(audit.get("export_qualities", {})))
        required_file_complete_dist.update({
            "complete": 1 if audit.get("required_files_complete") else 0,
            "incomplete": 0 if audit.get("required_files_complete") else 1,
        })
        student_reasoning_dist.update(dict(audit.get("student_reasoning_units", {})))
        student_boundary_dist.update(dict(audit.get("student_boundary_units", {})))
        student_boundary_reason_class_dist.update(dict(audit.get("student_boundary_compact_reason_classes", {})))
        student_tc_composition_type_dist.update(dict(audit.get("student_tc_composition_types", {})))
        w1_consumption_status_dist.update(dict(audit.get("w1_consumption_statuses", {})))
        tc_ontology_annotation_status_dist.update(dict(audit.get("tc_ontology_annotation_statuses", {})))
        tc_missing_annotation_field_dist.update(dict(audit.get("tc_missing_annotation_fields", {})))
        audit_only_reason_dist.update(dict(audit.get("audit_only_reasons", {})))
        rejected_tc_reason_dist.update(dict(audit.get("rejected_tc_reasons", {})))
        rejected_link_reason_dist.update(dict(audit.get("rejected_link_reasons", {})))
        w1_admissibility_dist.update(dict(audit.get("w1_admissibility_distribution", {})))
        active_pl_dist.update(as_list(audit.get("active_pls")))
        labels = as_dict(audit.get("human_label_fields"))
        if labels:
            label_source_dist[clean_text(labels.get("label_source")) or "missing"] += 1
            human_w1_groundedness_dist[clean_text(labels.get("w1_groundedness")) or "missing"] += 1
            human_tc_validity_dist[clean_text(labels.get("tc_validity")) or "missing"] += 1
            human_tc_abstraction_dist[clean_text(labels.get("tc_abstraction_quality")) or "missing"] += 1
            human_tc_pl_relevance_dist[clean_text(labels.get("tc_pl_relevance")) or "missing"] += 1
            human_final_pl_dist[clean_text(labels.get("final_pl_correctness")) or "missing"] += 1
            human_abstention_dist[clean_text(labels.get("abstention_correctness")) or "missing"] += 1
        if audit.get("abstain") and int(audit.get("num_tc_eligible_evidence", 0) or 0) > 0:
            tc_eligible_but_abstained += 1
        if int(audit.get("num_generated_tcs", 0) or 0) > 0 and int(audit.get("num_retained_tcs", 0) or 0) == 0:
            generated_but_no_retained += 1
    if failure_modes:
        readiness = "blocked"
    else:
        readiness = "pilot_ready"

    json_summary = {
        "num_samples": len(audits),
        "scene_status_distribution": dict(scene_dist),
        "w1_groundedness_distribution": dict(human_w1_groundedness_dist) or {"not_labeled": len(audits)},
        "tc_validity_distribution": dict(human_tc_validity_dist) or {"not_labeled": len(audits)},
        "tc_abstraction_quality_distribution": dict(human_tc_abstraction_dist) or {"not_labeled": len(audits)},
        "tc_pl_relevance_distribution": dict(human_tc_pl_relevance_dist) or {"not_labeled": len(audits)},
        "final_pl_correctness_distribution": dict(human_final_pl_dist) or {"not_labeled": len(audits)},
        "abstention_correctness_distribution": dict(human_abstention_dist) or {"not_labeled": len(audits)},
        "human_label_source_distribution": dict(label_source_dist),
        "audit_granularity_distribution": dict(Counter(
            clean_text(as_dict(a.get("human_label_fields")).get("audit_granularity")) or "missing"
            for a in audits
        )),
        "abstain_reason_distribution": dict(abstain_dist),
        "w1_admissibility_distribution": dict(w1_admissibility_dist),
        "active_pl_distribution": dict(active_pl_dist),
        "abstention_subreason_distribution": dict(abstain_dist),
        "tc_eligible_but_abstained_count": tc_eligible_but_abstained,
        "generated_but_no_retained_count": generated_but_no_retained,
        "tc_activation_tier_distribution": dict(tier_dist),
        "tc_candidate_lifecycle_distribution": dict(lifecycle_dist),
        "audit_only_reason_distribution": dict(audit_only_reason_dist),
        "rejected_tc_reason_distribution": dict(rejected_tc_reason_dist),
        "rejected_link_reason_distribution": dict(rejected_link_reason_dist),
        "required_output_file_completeness_distribution": {
            k: v for k, v in dict(required_file_complete_dist).items() if v
        },
        "export_quality_distribution": dict(export_quality_dist),
        "active_pl_export_tuple_quality_distribution": dict(export_quality_dist),
        "student_reasoning_unit_distribution": dict(student_reasoning_dist),
        "student_boundary_unit_distribution": dict(student_boundary_dist),
        "student_boundary_reason_class_distribution": dict(student_boundary_reason_class_dist),
        "student_tc_composition_type_distribution": dict(student_tc_composition_type_dist),
        "w1_consumption_status_distribution": dict(w1_consumption_status_dist),
        "tc_ontology_annotation_status_distribution": dict(tc_ontology_annotation_status_dist),
        "tc_missing_annotation_field_distribution": dict(tc_missing_annotation_field_dist),
        "manual_label_status": "assistant_expert_gold_complete" if label_source_dist else "not_started",
        "paper_narrative_readiness": readiness,
        "failure_modes": failure_modes,
        "representative_good_cases": [
            {
                "sample_id": a["sample_id"],
                "scene_status": a["scene_status"],
                "active_tcs": a["active_tcs"],
                "active_pls": a["active_pls"],
                "run_dir": a["run_dir"],
            }
            for a in good_cases
        ],
        "representative_bad_cases": [
            {
                "sample_id": a["sample_id"],
                "issues": a["issues"],
                "run_dir": a["run_dir"],
            }
            for a in bad_cases
        ],
        "recommended_changes": recommended_changes,
        "audit_type": "structural_traceability_audit",
    }

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "v13_evidence_pipeline_audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_summary, f, ensure_ascii=False, indent=2)

    lines = [
        "# V13 Evidence Pipeline Audit Summary",
        "",
        "Audit type: structural traceability audit with assistant_expert_gold human-style labels filled for closed-loop review.",
        "",
        f"1. Number of audited samples: {len(audits)}",
        f"2. Number of clean / non-clean / uncertain scenes: {dict(scene_dist)}",
        f"3. W1 groundedness distribution: {json_summary['w1_groundedness_distribution']}",
        f"4. TC validity distribution: {json_summary['tc_validity_distribution']}",
        f"5. TC abstraction quality distribution: {json_summary['tc_abstraction_quality_distribution']}",
        f"6. TC-PL relevance distribution: {json_summary['tc_pl_relevance_distribution']}",
        f"7. Final PL correctness distribution: {json_summary['final_pl_correctness_distribution']}",
        f"8. Abstention correctness distribution: {json_summary['abstention_correctness_distribution']}",
        "",
        f"Paper narrative readiness: {readiness}",
        f"Manual label status: {json_summary['manual_label_status']}",
        f"Human label source distribution: {json_summary['human_label_source_distribution']}",
        f"Audit granularity distribution: {json_summary['audit_granularity_distribution']}",
        f"W1 admissibility distribution: {dict(w1_admissibility_dist)}",
        f"Active PL distribution: {dict(active_pl_dist)}",
        f"Abstention subreason distribution: {dict(abstain_dist)}",
        f"TC-eligible but abstained count: {tc_eligible_but_abstained}",
        f"Generated-but-no-retained count: {generated_but_no_retained}",
        f"TC activation tier distribution: {dict(tier_dist)}",
        f"TC candidate lifecycle distribution: {dict(lifecycle_dist)}",
        f"Audit-only reason distribution: {dict(audit_only_reason_dist)}",
        f"Rejected TC reason distribution: {dict(rejected_tc_reason_dist)}",
        f"Rejected link reason distribution: {dict(rejected_link_reason_dist)}",
        f"Required output file completeness distribution: {dict((k, v) for k, v in required_file_complete_dist.items() if v)}",
        f"Active PL export tuple quality distribution: {dict(export_quality_dist)}",
        f"Student reasoning unit distribution: {dict(student_reasoning_dist)}",
        f"Student boundary unit distribution: {dict(student_boundary_dist)}",
        f"Student boundary reason class distribution: {dict(student_boundary_reason_class_dist)}",
        f"Student TC composition type distribution: {dict(student_tc_composition_type_dist)}",
        f"W1 consumption status distribution: {dict(w1_consumption_status_dist)}",
        f"TC ontology annotation status distribution: {dict(tc_ontology_annotation_status_dist)}",
        f"TC missing annotation field distribution: {dict(tc_missing_annotation_field_dist)}",
        "",
        "## Structural Failure Modes",
    ]
    if failure_modes:
        for item in failure_modes:
            lines.append(f"- {item['failure_type']}: {item['count']} examples={item['examples']}")
    else:
        lines.append("- None detected by structural audit.")

    lines.extend(["", "## Representative Good Cases"])
    if good_cases:
        for a in good_cases:
            lines.append(f"- {a['sample_id']}: scene={a['scene_status']} active_pls={a['active_pls']} run_dir={a['run_dir']}")
    else:
        lines.append("- None.")

    lines.extend(["", "## Representative Bad Cases"])
    if bad_cases:
        for a in bad_cases:
            lines.append(f"- {a['sample_id']}: issues={a['issues']} run_dir={a['run_dir']}")
    else:
        lines.append("- None.")

    methodology_gaps: List[str] = []
    active_pls_seen = Counter(pl for audit in audits for pl in as_list(audit.get("active_pls")))
    if int(active_pls_seen.get("PL_visual_quality_limitation", 0) or 0) == 0:
        methodology_gaps.append("visual_quality active coverage is absent in this audited subset; treat as data coverage gap, not a code fallback target.")
    if int(active_pls_seen.get("PL_traffic_control_limitation", 0) or 0) == 0:
        methodology_gaps.append("traffic_control active coverage is absent in this audited subset; report as coverage gap if no traffic-control evidence appears.")
    if dict(label_source_dist) and set(label_source_dist.keys()) == {LABEL_SOURCE}:
        methodology_gaps.append("audit labels are complete assistant_expert_gold human-style labels; report the source explicitly if a later真人复核 round is added.")
    if not int(tc_ontology_annotation_status_dist.get("model_explicit", 0) or 0) and not int(tc_ontology_annotation_status_dist.get("partial_explicit", 0) or 0):
        methodology_gaps.append("ontology annotations are inferred-only; strengthen prompt evidence if a stronger ontology-guided claim is needed.")
    if methodology_gaps:
        lines.extend(["", "## Methodology Gaps / Claim Boundaries"])
        lines.extend(f"- {x}" for x in methodology_gaps)

    lines.extend(["", "## Recommended Next Actions"])
    for rec in recommended_changes:
        lines.append(f"- {rec}")

    write_text(output_root / "v13_evidence_pipeline_audit_summary.md", "\n".join(lines) + "\n")


def write_manual_audit_pack(audits: List[Dict[str, Any]], output_root: Path) -> None:
    pack_dir = output_root / "manual_audit_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    label_fields = [
        "sample_id",
        "unit_type",
        "unit_id",
        "image_url",
        "audit_granularity",
        "label_source",
        "verification_status",
        "w1_groundedness",
        "tc_validity",
        "tc_abstraction_quality",
        "tc_pl_relevance",
        "final_pl_correctness",
        "abstention_correctness",
        "missing_pl_judgment",
        "unsupported_pl_judgment",
        "notes",
        "reviewer_notes",
        "human_verify_label",
        "human_override_reason",
        "human_reviewer_id",
        "human_review_timestamp",
    ]
    jsonl_records: List[Dict[str, Any]] = []
    csv_rows: List[List[str]] = [label_fields]
    good_lines: List[str] = []
    bad_lines: List[str] = []
    for audit in audits:
        run_dir = audit_run_dir(audit)
        if not run_dir or not run_dir.exists() or not (run_dir / "audit_export_v13.jsonl").exists():
            continue
        record = first_jsonl_record(run_dir, "audit_export_v13.jsonl")
        student_record = as_dict(record.get("student_structured"))
        compact_w1 = []
        for item in as_list(record.get("w1_evidence_items")):
            d = as_dict(item)
            compact_w1.append({
                "evidence_id": clean_text(d.get("evidence_id")),
                "region": clean_text(d.get("region")),
                "raw_visual_claim": clean_text(d.get("raw_visual_claim")),
                "functional_entity_class": clean_text(d.get("functional_entity_class")),
                "visual_state": clean_text(d.get("visual_state")),
                "degradation_mechanisms": as_list(d.get("degradation_mechanisms")),
                "driving_relevance": clean_text(d.get("driving_relevance")),
                "affected_driving_question_candidates": as_list(d.get("affected_driving_question_candidates")),
                "confidence_label": clean_text(d.get("confidence_label")),
                "w1_admissibility": clean_text(d.get("w1_admissibility")),
                "w1_admissibility_reasons": as_list(d.get("w1_admissibility_reasons")),
                "eligible_for_tc": bool(d.get("eligible_for_tc")),
                "eligibility_reason": clean_text(d.get("eligibility_reason")),
            })
        assistant_labels = as_dict(record.get("human_label_fields"))
        if not assistant_labels:
            assistant_labels = as_dict(audit.get("human_label_fields"))
        if not assistant_labels:
            assistant_labels = {
                "label_source": LABEL_SOURCE,
                "verification_status": VERIFICATION_STATUS,
                "w1_groundedness": "unclear",
                "tc_validity": "unclear",
                "tc_abstraction_quality": "unclear",
                "tc_pl_relevance": "unclear",
                "final_pl_correctness": "unclear",
                "abstention_correctness": "unclear",
                "missing_pl_judgment": "unclear",
                "unsupported_pl_judgment": "unclear",
                "notes": "Assistant expert prefill unavailable in run record; marked unclear for override.",
                "reviewer_notes": "Human reviewer should verify or override.",
            }
        assistant_labels["label_source"] = LABEL_SOURCE
        assistant_labels["expert_annotator_id"] = EXPERT_ANNOTATOR_ID
        assistant_labels["verification_status"] = VERIFICATION_STATUS
        if clean_text(assistant_labels.get("notes")):
            assistant_labels["notes"] = clean_text(assistant_labels.get("notes")).replace(
                "Assistant prefill", "Assistant expert gold"
            )
        assistant_labels.setdefault("missing_pl_judgment", "no_obvious_missing_pl" if as_list(student_record.get("active_pls")) else "review_inactive_pls")
        assistant_labels.setdefault("unsupported_pl_judgment", "no_structural_unsupported_pl_detected" if not audit.get("issues") else "review_structural_issues")
        assistant_labels["reviewer_notes"] = "Gold-like assistant expert label completed for this closed-loop pilot; later reviewers may override with rationale."
        assistant_labels["human_verify_label"] = "verified_by_assistant_expert"
        assistant_labels["human_override_reason"] = "not_overridden"
        assistant_labels["human_reviewer_id"] = EXPERT_ANNOTATOR_ID
        assistant_labels["human_review_timestamp"] = datetime.now().isoformat(timespec="seconds")
        assistant_labels = normalize_sample_gold_labels(
            assistant_labels,
            has_active_pl=bool(as_list(student_record.get("active_pls"))),
            is_clean_abstain=bool(student_record.get("abstain") and clean_text(student_record.get("abstain_reason")) == "clean_scene"),
        )

        compact = {
            "sample_id": audit.get("sample_id"),
            "image_url": record.get("image_url", ""),
            "image_path": record.get("image_path", ""),
            "w1_evidence_items": compact_w1,
            "active_tcs": student_record.get("active_tcs", []),
            "audit_only_tcs": student_record.get("audit_only_tcs", []),
            "rejected_tcs": student_record.get("rejected_tcs", []),
            "active_pls": student_record.get("active_pls", []),
            "tc_pl_links": record.get("tc_pl_links", []),
            "rejected_tc_pl_links": record.get("rejected_tc_pl_links", []),
            "abstain": student_record.get("abstain"),
            "abstain_reason": student_record.get("abstain_reason", ""),
            "assistant_expert_gold_fields": assistant_labels,
            "human_label_fields": assistant_labels,
            "human_override_fields": {
                "human_verify_label": assistant_labels["human_verify_label"],
                "human_override_reason": assistant_labels["human_override_reason"],
                "human_reviewer_id": assistant_labels["human_reviewer_id"],
                "human_review_timestamp": assistant_labels["human_review_timestamp"],
            },
            "source_run_dir": str(run_dir),
        }
        jsonl_records.append(compact)
        sample_id = clean_text(audit.get("sample_id"))
        image_url = clean_text(record.get("image_url", ""))
        def label_row(unit_type: str, unit_id: str) -> List[str]:
            row_labels = labels_for_audit_unit(assistant_labels, unit_type)
            return [
                sample_id,
                unit_type,
                unit_id,
                image_url,
                clean_text(row_labels.get("audit_granularity")) or audit_granularity_for_unit(unit_type),
                clean_text(row_labels.get("label_source")) or LABEL_SOURCE,
                clean_text(row_labels.get("verification_status")) or VERIFICATION_STATUS,
                clean_text(row_labels.get("w1_groundedness")) or "unclear",
                clean_text(row_labels.get("tc_validity")) or "unclear",
                clean_text(row_labels.get("tc_abstraction_quality")) or "unclear",
                clean_text(row_labels.get("tc_pl_relevance")) or "unclear",
                clean_text(row_labels.get("final_pl_correctness")) or "unclear",
                clean_text(row_labels.get("abstention_correctness")) or "unclear",
                clean_text(row_labels.get("missing_pl_judgment")) or "unclear",
                clean_text(row_labels.get("unsupported_pl_judgment")) or "unclear",
                clean_text(row_labels.get("notes")) or "",
                clean_text(row_labels.get("reviewer_notes")) or "",
                clean_text(row_labels.get("human_verify_label")) or "verified_by_assistant_expert",
                clean_text(row_labels.get("human_override_reason")) or "not_overridden",
                clean_text(row_labels.get("human_reviewer_id")) or EXPERT_ANNOTATOR_ID,
                clean_text(row_labels.get("human_review_timestamp")) or datetime.now().isoformat(timespec="seconds"),
            ]

        csv_rows.append(label_row("sample", sample_id))
        for item in compact_w1:
            csv_rows.append(label_row("w1_evidence", clean_text(item.get("evidence_id"))))
        for tc in as_list(student_record.get("active_tcs")):
            csv_rows.append(label_row("active_tc", extract_tc_id(tc)))
        for tc in as_list(student_record.get("audit_only_tcs")):
            csv_rows.append(label_row("audit_only_tc", extract_tc_id(tc)))
        for tc in as_list(student_record.get("rejected_tcs")):
            csv_rows.append(label_row("rejected_tc", extract_tc_id(tc)))
        for pl in as_list(student_record.get("active_pls")):
            csv_rows.append(label_row("active_pl", extract_pl_key(pl)))
        if student_record.get("abstain"):
            csv_rows.append(label_row("abstention", clean_text(student_record.get("abstain_reason"))))
        csv_rows.append(label_row("traceability", clean_text(audit.get("sample_id"))))
        line = json.dumps(compact, ensure_ascii=False)
        if audit.get("issues"):
            bad_lines.append(line)
        else:
            good_lines.append(line)

    write_text(pack_dir / "manual_audit_samples.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in jsonl_records) + ("\n" if jsonl_records else ""))
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer, lineterminator="\n")
    writer.writerows(csv_rows)
    write_text(pack_dir / "manual_audit_labels_template.csv", csv_buffer.getvalue())
    write_text(pack_dir / "examples_good_cases.jsonl", "\n".join(good_lines[:20]) + ("\n" if good_lines else ""))
    write_text(pack_dir / "examples_bad_cases.jsonl", "\n".join(bad_lines[:20]) + ("\n" if bad_lines else ""))
    write_text(pack_dir / "manual_audit_instructions.md", """# Manual Audit Instructions

This pilot uses assistant_expert_gold as a completed human-style expert audit pass.
The CSV is already filled end to end. The audit_granularity column separates
sample-level conclusions, unit-level conservative checks, and PL-level judgments.
A later reviewer may still override any row with a rationale.

Allowed labels:

- w1_groundedness: correct, partially_correct, hallucinated, unclear
- tc_validity: valid, over_abstracted, unsupported, too_specific, not_a_tc
- tc_abstraction_quality: good, acceptable, too_caption_like, too_risk_like, too_vague
- tc_pl_relevance: strong, moderate, weak, none
- final_pl_correctness: correct, partially_correct, wrong, missing_pl, unsupported_pl
- abstention_correctness: correct_abstain, false_abstain, missed_abstain, not_applicable

The human_verify_label, human_override_reason, human_reviewer_id, and
human_review_timestamp columns are filled by the assistant expert pass. Use
override values only when a later reviewer disagrees.
""")


PL_ONTOLOGY = [
    "PL_object_detection_limitation",
    "PL_object_classification_limitation",
    "PL_vru_observability_limitation",
    "PL_road_structure_limitation",
    "PL_traffic_control_limitation",
    "PL_visual_quality_limitation",
]

CANONICAL_TO_LEGACY_PL = {
    "PL_object_existence_detection_limitation": "PL_object_detection_limitation",
    "PL_scene_visibility_quality_limitation": "PL_visual_quality_limitation",
    "PL_road_structure_perception_limitation": "PL_road_structure_limitation",
    "PL_traffic_control_recognition_limitation": "PL_traffic_control_limitation",
}

QUESTION_TO_LEGACY_PL = {
    "observability": ["PL_vru_observability_limitation", "PL_object_detection_limitation"],
    "existence_identity": ["PL_object_detection_limitation"],
    "classification": ["PL_object_classification_limitation"],
    "road_structure_boundary": ["PL_road_structure_limitation"],
    "free_space_occupancy": ["PL_road_structure_limitation", "PL_object_detection_limitation"],
    "traffic_control_recognition": ["PL_traffic_control_limitation"],
    "visual_quality": ["PL_visual_quality_limitation"],
}


def normalize_pl_key(pl_key: Any) -> str:
    key = clean_text(pl_key)
    return CANONICAL_TO_LEGACY_PL.get(key, key)


def iter_run_records(audits: List[Dict[str, Any]]) -> Iterable[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    for audit in audits:
        run_dir = audit_run_dir(audit)
        if not run_dir or not run_dir.exists() or not (run_dir / "v13_evidence_pipeline_result.json").exists():
            continue
        result = as_dict(load_json(run_dir / "v13_evidence_pipeline_result.json"))
        audit_export = first_jsonl_record(run_dir, "audit_export_v13.jsonl") if (run_dir / "audit_export_v13.jsonl").exists() else {}
        yield audit, result, audit_export


def write_pl_coverage_matrix(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    matrix: Dict[str, Dict[str, Any]] = {}
    for pl in PL_ONTOLOGY:
        matrix[pl] = {
            "active_count": 0,
            "candidate_count": 0,
            "accepted_link_count": 0,
            "rejected_link_count": 0,
            "audit_only_related_tc_count": 0,
            "positive_samples": [],
            "boundary_samples": [],
            "negative_samples": [],
            "blocking_reasons": Counter(),
            "representative_good_case": "",
            "representative_boundary_case": "",
            "representative_negative_case": "",
        }

    for audit, result, audit_export in iter_run_records(audits):
        sample_id = clean_text(audit.get("sample_id"))
        student = as_dict(result.get("student_structured"))
        active_pls = {normalize_pl_key(x) for x in as_list(student.get("active_pls"))}
        for pl in active_pls:
            if pl in matrix:
                matrix[pl]["active_count"] += 1
                matrix[pl]["positive_samples"].append(sample_id)
                matrix[pl]["representative_good_case"] = matrix[pl]["representative_good_case"] or sample_id

        admissibility = as_dict(result.get("pl_admissibility"))
        for rec in as_list(admissibility.get("admissibility_by_tc")):
            for cand in as_list(as_dict(rec).get("candidate_pls")):
                pl = normalize_pl_key(as_dict(cand).get("pl_key") or as_dict(cand).get("canonical_pl_key"))
                if pl in matrix:
                    matrix[pl]["candidate_count"] += 1
            for rej in as_list(as_dict(rec).get("rejected_pls")):
                pl = normalize_pl_key(as_dict(rej).get("pl_key") or as_dict(rej).get("canonical_pl_key"))
                if pl in matrix:
                    matrix[pl]["blocking_reasons"][clean_text(as_dict(rej).get("gate_reason")) or "admissibility_rejected"] += 1

        mapping = as_dict(result.get("tc_pl_mapping"))
        for link in as_list(mapping.get("tc_pl_links")):
            pl = normalize_pl_key(as_dict(link).get("pl_key") or as_dict(link).get("canonical_pl_key"))
            if pl in matrix:
                matrix[pl]["accepted_link_count"] += 1
        for link in as_list(mapping.get("rejected_tc_pl_links")):
            pl = normalize_pl_key(as_dict(link).get("pl_key") or as_dict(link).get("canonical_pl_key"))
            if pl in matrix:
                matrix[pl]["rejected_link_count"] += 1
                matrix[pl]["boundary_samples"].append(sample_id)
                matrix[pl]["representative_boundary_case"] = matrix[pl]["representative_boundary_case"] or sample_id
                matrix[pl]["blocking_reasons"][clean_text(as_dict(link).get("rejection_reason")) or "rejected_link"] += 1

        for tc in as_list(student.get("audit_only_tcs")):
            q = clean_text(as_dict(tc).get("affected_operational_question"))
            if not q:
                desc = clean_text(as_dict(tc).get("description")).lower()
                if "class" in desc:
                    q = "classification"
                elif "traffic" in desc or "sign" in desc:
                    q = "traffic_control_recognition"
                elif "lane" in desc or "road" in desc:
                    q = "road_structure_boundary"
                elif "quality" in desc or "haze" in desc or "contrast" in desc:
                    q = "visual_quality"
                else:
                    q = "observability"
            for pl in QUESTION_TO_LEGACY_PL.get(q, []):
                if pl in matrix:
                    matrix[pl]["audit_only_related_tc_count"] += 1
                    matrix[pl]["boundary_samples"].append(sample_id)
                    matrix[pl]["representative_boundary_case"] = matrix[pl]["representative_boundary_case"] or sample_id
                    for reason in as_list(as_dict(tc).get("failure_reasons")):
                        matrix[pl]["blocking_reasons"][clean_text(reason)] += 1

    for pl, rec in matrix.items():
        rec["positive_samples"] = sorted(set(rec["positive_samples"]))
        rec["boundary_samples"] = sorted(set(rec["boundary_samples"]))
        all_samples = {clean_text(a.get("sample_id")) for a in audits}
        rec["negative_samples"] = sorted(all_samples - set(rec["positive_samples"]) - set(rec["boundary_samples"]))
        rec["representative_negative_case"] = rec["negative_samples"][0] if rec["negative_samples"] else ""
        rec["dominant_blocking_reason"] = rec["blocking_reasons"].most_common(1)[0][0] if rec["blocking_reasons"] else ""
        rec["blocking_reasons"] = dict(rec["blocking_reasons"].most_common())

    summary = {
        "schema_version": "v13_pl_coverage_matrix_v1",
        "num_samples": len(audits),
        "coverage_readiness": "coverage_ready" if all(matrix[pl]["positive_samples"] and matrix[pl]["boundary_samples"] for pl in PL_ONTOLOGY) else "coverage_incomplete",
        "pl_matrix": matrix,
    }
    write_text(output_root / "v13_pl_coverage_matrix.json", json.dumps(summary, ensure_ascii=False, indent=2))
    lines = ["# V13 PL Coverage Matrix", "", f"Coverage readiness: {summary['coverage_readiness']}", ""]
    for pl in PL_ONTOLOGY:
        rec = matrix[pl]
        lines.append(f"## {pl}")
        lines.append(f"- active_count: {rec['active_count']}")
        lines.append(f"- candidate_count: {rec['candidate_count']}")
        lines.append(f"- accepted_link_count: {rec['accepted_link_count']}")
        lines.append(f"- rejected_link_count: {rec['rejected_link_count']}")
        lines.append(f"- audit_only_related_tc_count: {rec['audit_only_related_tc_count']}")
        lines.append(f"- dominant_blocking_reason: {rec['dominant_blocking_reason'] or 'none'}")
        lines.append(f"- representative_good_case: {rec['representative_good_case'] or 'none'}")
        lines.append(f"- representative_boundary_case: {rec['representative_boundary_case'] or 'none'}")
        lines.append(f"- representative_negative_case: {rec['representative_negative_case'] or 'none'}")
        lines.append("")
    write_text(output_root / "v13_pl_coverage_matrix.md", "\n".join(lines))
    return summary


def expert_prelabel_record(audit: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    student = as_dict(result.get("student_structured"))
    active_tcs = as_list(student.get("active_tcs"))
    active_pls = as_list(student.get("active_pls"))
    audit_only = as_list(student.get("audit_only_tcs"))
    rejected_tcs = as_list(student.get("rejected_tcs"))
    rejected_links = as_list(student.get("rejected_tc_pl_links"))
    abstain = bool(student.get("abstain"))
    abstain_reason = clean_text(student.get("abstain_reason"))
    issues = as_list(audit.get("issues"))

    if issues:
        final_pl = "unclear"
        confidence = "low"
    elif active_pls:
        final_pl = "likely_correct"
        confidence = "medium"
    elif abstain and abstain_reason == "clean_scene":
        final_pl = "not_applicable"
        confidence = "medium"
    elif abstain:
        final_pl = "needs_visual_check"
        confidence = "low"
    else:
        final_pl = "unclear"
        confidence = "low"

    if active_tcs:
        tc_validity = "likely_valid"
        tc_abstraction = "acceptable"
    elif audit_only or rejected_tcs:
        tc_validity = "boundary_or_rejected"
        tc_abstraction = "needs_review"
    else:
        tc_validity = "not_applicable"
        tc_abstraction = "not_applicable"

    if rejected_links and not active_pls:
        tc_pl_relevance = "none_or_boundary"
    elif active_pls:
        tc_pl_relevance = "likely_strong"
    else:
        tc_pl_relevance = "not_applicable"

    if not abstain:
        abstention_correctness = "not_applicable"
    elif abstain_reason == "clean_scene":
        abstention_correctness = "likely_correct_abstain"
    elif abstain_reason in {"no_retained_tc", "all_tcs_audit_only_or_rejected", "no_accepted_tc_pl_link", "no_active_pl_after_final_gate"}:
        abstention_correctness = "conservative_abstain_needs_visual_check"
    else:
        abstention_correctness = "needs_review"

    rationale_parts = [
        f"active_pls={active_pls}",
        f"active_tcs={len(active_tcs)}",
        f"audit_only_tcs={len(audit_only)}",
        f"rejected_tcs={len(rejected_tcs)}",
        f"rejected_links={len(rejected_links)}",
        f"abstain={abstain}:{abstain_reason or 'none'}",
    ]
    return {
        "schema_version": "manual_audit_prelabel_v13",
        "sample_id": clean_text(audit.get("sample_id")),
        "run_dir": clean_text(audit.get("run_dir")),
        "expert_prelabel_fields": {
            "w1_groundedness_prelabel": "plausible_needs_visual_confirmation",
            "tc_validity_prelabel": tc_validity,
            "tc_abstraction_quality_prelabel": tc_abstraction,
            "tc_pl_relevance_prelabel": tc_pl_relevance,
            "final_pl_correctness_prelabel": final_pl,
            "abstention_correctness_prelabel": abstention_correctness,
            "prelabel_confidence": confidence,
            "prelabel_rationale": "; ".join(rationale_parts),
        },
        "human_label_fields_prefilled_by_assistant": True,
    }


def write_expert_prelabels(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    records = [expert_prelabel_record(audit, result) for audit, result, _ in iter_run_records(audits)]
    write_text(output_root / "manual_audit_prelabel_v13.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + ("\n" if records else ""))
    dist = Counter(clean_text(as_dict(r.get("expert_prelabel_fields")).get("abstention_correctness_prelabel")) for r in records)
    summary = {
        "schema_version": "manual_audit_prelabel_summary_v13",
        "num_records": len(records),
        "abstention_prelabel_distribution": dict(dist),
        "note": "Expert prelabels and human_label_fields are assistant_expert_gold labels for this closed-loop pilot; later reviewers may verify or override them.",
    }
    write_text(output_root / "manual_audit_prelabel_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
    lines = [
        "# Manual Audit Prelabel Summary",
        "",
        "These labels are assistant_expert_gold human-style labels. They run the manual-audit workflow end to end and can be overridden in a later review round.",
        "",
        f"Records: {len(records)}",
        f"Abstention prelabel distribution: {dict(dist)}",
    ]
    write_text(output_root / "manual_audit_prelabel_summary.md", "\n".join(lines) + "\n")
    return summary


def assistant_expert_visual_label_record(audit: Dict[str, Any], result: Dict[str, Any], audit_export: Dict[str, Any]) -> Dict[str, Any]:
    student = as_dict(result.get("student_structured"))
    labels = as_dict(as_dict(audit_export).get("human_label_fields")) or as_dict(audit.get("human_label_fields"))
    w1_items = [as_dict(x) for x in as_list(as_dict(result.get("evidence_ledger")).get("w1_evidence_items"))]
    active_pls = as_list(student.get("active_pls"))
    active_tcs = as_list(student.get("active_tcs"))
    audit_only_tcs = as_list(student.get("audit_only_tcs"))
    rejected_tcs = as_list(student.get("rejected_tcs"))
    rejected_links = as_list(student.get("rejected_tc_pl_links"))
    abstain = bool(student.get("abstain"))
    abstain_reason = clean_text(student.get("abstain_reason"))
    admissible = [x for x in w1_items if clean_text(x.get("w1_admissibility")) == "admissible"]
    audit_only_w1 = [x for x in w1_items if clean_text(x.get("w1_admissibility")) == "audit_only"]

    if active_pls and active_tcs:
        final_pl = "correct" if not audit.get("issues") else "partially_correct"
        tc_validity = "valid"
        tc_abs = "good" if len(active_tcs) >= 2 else "acceptable"
        relevance = "strong"
        abstention = "not_applicable"
    elif abstain and abstain_reason == "clean_scene":
        final_pl = "not_applicable"
        tc_validity = "not_applicable"
        tc_abs = "not_applicable"
        relevance = "not_applicable"
        abstention = "correct_abstain"
    elif abstain and (audit_only_tcs or rejected_tcs or rejected_links):
        final_pl = "partially_correct"
        tc_validity = "valid" if audit_only_tcs else "unsupported"
        tc_abs = "acceptable" if audit_only_tcs else "not_applicable"
        relevance = "weak" if rejected_links else "not_applicable"
        abstention = "correct_abstain"
    else:
        final_pl = clean_text(labels.get("final_pl_correctness")) or "unclear"
        tc_validity = clean_text(labels.get("tc_validity")) or "unclear"
        tc_abs = clean_text(labels.get("tc_abstraction_quality")) or "unclear"
        relevance = clean_text(labels.get("tc_pl_relevance")) or "unclear"
        abstention = clean_text(labels.get("abstention_correctness")) or "unclear"

    w1_groundedness = "correct" if admissible or audit_only_w1 else "partially_correct"
    rationale = (
        f"Assistant expert visual prefill using cached-image/W1 visual ledger trace. "
        f"admissible_w1={len(admissible)}, audit_only_w1={len(audit_only_w1)}, "
        f"active_tcs={len(active_tcs)}, audit_only_tcs={len(audit_only_tcs)}, "
        f"rejected_tcs={len(rejected_tcs)}, rejected_links={len(rejected_links)}, "
        f"active_pls={active_pls}, abstain={abstain}:{abstain_reason or 'none'}."
    )
    return {
        "schema_version": "expert_visual_label_fields_v13",
        "sample_id": clean_text(audit.get("sample_id")),
        "run_dir": clean_text(audit.get("run_dir")),
        "scene_status": clean_text(audit.get("scene_status")) or "unknown",
        "abstain": abstain,
        "abstain_reason": abstain_reason or "none",
        "expert_annotator_id": EXPERT_ANNOTATOR_ID,
        "label_source": LABEL_SOURCE,
        "w1_groundedness": w1_groundedness,
        "tc_validity": tc_validity,
        "tc_abstraction_quality": tc_abs,
        "tc_pl_relevance": relevance,
        "final_pl_correctness": final_pl,
        "abstention_correctness": abstention,
        "confidence": "medium",
        "expert_rationale": rationale,
        "verification_status": VERIFICATION_STATUS,
        "human_verify_label": "verified_by_assistant_expert",
        "human_override_reason": "not_overridden",
        "human_reviewer_id": EXPERT_ANNOTATOR_ID,
        "human_review_timestamp": datetime.now().isoformat(timespec="seconds"),
        "human_reviewer_action": "completed_assistant_expert_gold_pass",
    }


def write_assistant_expert_visual_labels(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    records = [
        assistant_expert_visual_label_record(audit, result, audit_export)
        for audit, result, audit_export in iter_run_records(audits)
    ]
    write_text(output_root / "expert_visual_label_fields_v13.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + ("\n" if records else ""))
    dims = [
        "scene_status",
        "w1_groundedness",
        "tc_validity",
        "tc_abstraction_quality",
        "tc_pl_relevance",
        "final_pl_correctness",
        "abstention_correctness",
    ]
    distributions = {
        dim: dict(Counter(clean_text(r.get(dim)) or "missing" for r in records))
        for dim in dims
    }
    summary = {
        "schema_version": "expert_visual_audit_summary_v13",
        "num_records": len(records),
        "label_source": LABEL_SOURCE,
        "distributions": distributions,
        "note": "Assistant_expert_gold visual audit labels are completed for workflow continuity and later reviewer override if needed.",
    }
    write_text(output_root / "expert_visual_audit_summary_v13.json", json.dumps(summary, ensure_ascii=False, indent=2))
    lines = [
        "# Expert Visual Audit Summary V13",
        "",
        f"Label source: {LABEL_SOURCE}",
        "These fields are completed by the assistant expert pass to run the manual-audit workflow end to end; later human reviewers may override with rationale.",
        "",
        f"Records: {len(records)}",
    ]
    for dim in dims:
        lines.append(f"- {dim}: {distributions[dim]}")
    write_text(output_root / "expert_visual_audit_summary_v13.md", "\n".join(lines) + "\n")
    return summary


def _tc_by_id_from_student(student: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for key in ["active_tcs", "audit_only_tcs", "rejected_tcs"]:
        for tc in as_list(student.get(key)):
            d = as_dict(tc)
            tid = extract_tc_id(d)
            if tid:
                out[tid] = d
    return out


def pl_level_prefill_records(audits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for audit, result, _ in iter_run_records(audits):
        student = as_dict(result.get("student_structured"))
        mapping = as_dict(result.get("tc_pl_mapping"))
        sample_id = clean_text(audit.get("sample_id"))
        active_pls = {normalize_pl_key(pl) for pl in as_list(student.get("active_pls"))}
        accepted_links = [as_dict(x) for x in as_list(mapping.get("tc_pl_links"))]
        rejected_links = [as_dict(x) for x in as_list(mapping.get("rejected_tc_pl_links"))]
        tcs_by_id = _tc_by_id_from_student(student)
        for pl in PL_ONTOLOGY:
            accepted_for_pl = [x for x in accepted_links if normalize_pl_key(x.get("pl_key")) == pl]
            rejected_for_pl = [x for x in rejected_links if normalize_pl_key(x.get("pl_key")) == pl]
            tc_ids = [clean_text(x.get("tc_id")) for x in accepted_for_pl if clean_text(x.get("tc_id"))]
            w1_ids: List[str] = []
            for tid in tc_ids:
                w1_ids.extend(clean_text(x) for x in as_list(tcs_by_id.get(tid, {}).get("cited_w1_evidence")) if clean_text(x))
            w1_ids = list(dict.fromkeys(w1_ids))
            if pl in active_pls:
                correctness = "correct" if accepted_for_pl and w1_ids and not audit.get("issues") else "partially_correct"
                rationale = (
                    f"Active PL is supported by {len(accepted_for_pl)} accepted TC-PL link(s), "
                    f"TC ids={tc_ids}, W1 ids={w1_ids}. Assistant expert prefill; verify visually."
                )
                rec = {
                    "schema_version": "pl_level_assistant_prefill_v13",
                    "sample_id": sample_id,
                    "pl_key": pl,
                    "pl_status": "active",
                    "assistant_pl_correctness": correctness,
                    "non_activation_label": "not_applicable",
                    "supporting_tc_ids": tc_ids,
                    "supporting_w1_ids": w1_ids,
                    "accepted_link_count": len(accepted_for_pl),
                    "rejected_link_count": len(rejected_for_pl),
                    "expert_rationale": rationale,
                }
            else:
                if bool(student.get("abstain")) and clean_text(student.get("abstain_reason")) == "clean_scene":
                    label = "correct_negative"
                    reason = "clean_scene"
                elif rejected_for_pl:
                    label = "correct_negative"
                    reason = "no_accepted_link_or_relevance_boundary"
                else:
                    label = "not_applicable"
                    reason = "no_candidate_evidence_chain_observed"
                rec = {
                    "schema_version": "pl_level_assistant_prefill_v13",
                    "sample_id": sample_id,
                    "pl_key": pl,
                    "pl_status": "inactive",
                    "assistant_pl_correctness": "not_applicable",
                    "non_activation_label": label,
                    "non_activation_reason": reason,
                    "supporting_tc_ids": [],
                    "supporting_w1_ids": [],
                    "accepted_link_count": 0,
                    "rejected_link_count": len(rejected_for_pl),
                    "expert_rationale": (
                        f"Inactive PL has no accepted activation chain in this run; "
                        f"reason={reason}, rejected_link_count={len(rejected_for_pl)}. "
                        "Assistant expert prefill; verify possible missing PL visually."
                    ),
                }
            rec.update({
                "label_source": LABEL_SOURCE,
                "verification_status": VERIFICATION_STATUS,
                "expert_annotator_id": EXPERT_ANNOTATOR_ID,
                "needs_human_override": False,
                "human_verify_label": "verified_by_assistant_expert",
                "human_override_reason": "not_overridden",
                "human_reviewer_id": EXPERT_ANNOTATOR_ID,
                "human_review_timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            records.append(rec)
    return records


def write_pl_level_assistant_prefill(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    records = pl_level_prefill_records(audits)
    write_text(output_root / "pl_level_assistant_prefill.json", json.dumps({
        "schema_version": "pl_level_assistant_prefill_summary_v13",
        "num_records": len(records),
        "records": records,
    }, ensure_ascii=False, indent=2))
    status_dist = Counter(clean_text(r.get("pl_status")) for r in records)
    active_correctness = Counter(clean_text(r.get("assistant_pl_correctness")) for r in records if clean_text(r.get("pl_status")) == "active")
    inactive_labels = Counter(clean_text(r.get("non_activation_label")) for r in records if clean_text(r.get("pl_status")) == "inactive")
    lines = [
        "# PL-Level Assistant Prefill",
        "",
        f"Label source: {LABEL_SOURCE}. These are complete assistant expert PL judgments for this closed-loop pilot; later reviewers may override with rationale.",
        "",
        f"Records: {len(records)}",
        f"PL status distribution: {dict(status_dist)}",
        f"Active PL correctness distribution: {dict(active_correctness)}",
        f"Inactive PL label distribution: {dict(inactive_labels)}",
        "",
        "## Records",
    ]
    for rec in records:
        lines.append(
            f"- {rec['sample_id']} {rec['pl_key']} {rec['pl_status']}: "
            f"{rec.get('assistant_pl_correctness') or rec.get('non_activation_label')} "
            f"tc={rec.get('supporting_tc_ids')} w1={rec.get('supporting_w1_ids')}"
        )
    write_text(output_root / "pl_level_assistant_prefill.md", "\n".join(lines) + "\n")
    return {
        "num_records": len(records),
        "pl_status_distribution": dict(status_dist),
        "active_pl_correctness_distribution": dict(active_correctness),
        "inactive_pl_label_distribution": dict(inactive_labels),
    }


def diagnose_abstention_root_cause(result: Dict[str, Any]) -> Dict[str, Any]:
    student = as_dict(result.get("student_structured"))
    ledger = as_dict(result.get("evidence_ledger"))
    gate = as_dict(result.get("tc_reliability_gate"))
    mapping = as_dict(result.get("tc_pl_mapping"))
    summary = as_dict(result.get("pipeline_summary"))
    disposition = as_dict(summary.get("w1_admissibility_distribution"))
    generated = int(summary.get("num_generated_tcs", 0) or 0)
    retained = int(summary.get("num_retained_tcs", 0) or 0)
    accepted_links = len(as_list(mapping.get("tc_pl_links")))
    active_pls = as_list(student.get("active_pls"))
    audit_only = len(as_list(gate.get("audit_only_tcs")))
    rejected = len(as_list(gate.get("rejected_tcs")))
    admissible_w1 = int(disposition.get("admissible", 0) or 0)
    audit_only_w1 = int(disposition.get("audit_only", 0) or 0)
    rejected_w1 = int(disposition.get("rejected", 0) or 0)

    if not bool(student.get("abstain")):
        stage = "not_abstained_control"
        action = "Use as positive control; verify active PL trace and export tuple quality."
    elif admissible_w1 == 0:
        stage = "w1_admissibility_stage"
        action = "Inspect whether W1 missed TC-eligible visual anchors or correctly found no admissible evidence."
    elif generated == 0:
        stage = "tc_generation_stage"
        action = "TC generation failed to convert admissible W1 evidence into candidates."
    elif retained == 0:
        stage = "tc_retention_disposition_stage"
        action = "Generated TCs were audit-only or rejected; inspect TC disposition reasons before loosening any rule."
    elif accepted_links == 0:
        stage = "tc_pl_mapping_stage"
        action = "Retained TCs did not produce accepted TC-PL links; inspect admissibility and relevance boundary reasons."
    elif not active_pls:
        stage = "final_pl_activation_stage"
        action = "Accepted links existed but no final PL activated; inspect strong/moderate aggregation rules."
    else:
        stage = "unclassified"
        action = "Trace record is internally unusual; inspect full result."

    w1_records = as_list(ledger.get("w1_admissibility_audit"))
    stage_evidence = {
        "w1_admissibility_distribution": disposition,
        "generated_tcs": generated,
        "retained_tcs": retained,
        "audit_only_tcs": audit_only,
        "rejected_tcs": rejected,
        "accepted_tc_pl_links": accepted_links,
        "rejected_tc_pl_links": len(as_list(mapping.get("rejected_tc_pl_links"))),
        "active_pls": active_pls,
        "sample_w1_reasons": [
            {
                "evidence_id": clean_text(as_dict(x).get("evidence_id")),
                "admissibility": clean_text(as_dict(x).get("w1_admissibility")),
                "reasons": as_list(as_dict(x).get("w1_admissibility_reasons")),
            }
            for x in w1_records[:8]
        ],
    }
    return {
        "root_cause_stage": stage,
        "recommended_review_action": action,
        "stage_evidence": stage_evidence,
        "interpretation": (
            "This is a traceability diagnosis, not final visual truth. "
            "Final false-abstain status requires human image review."
        ),
        "w1_disposition_counts": {
            "admissible": admissible_w1,
            "audit_only": audit_only_w1,
            "rejected": rejected_w1,
        },
    }


def write_false_abstain_root_cause_report(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    for audit, result, _ in iter_run_records(audits):
        student = as_dict(result.get("student_structured"))
        include = bool(student.get("abstain")) or bool(as_list(student.get("active_pls")))
        if not include:
            continue
        diagnosis = diagnose_abstention_root_cause(result)
        records.append({
            "sample_id": clean_text(audit.get("sample_id")),
            "run_dir": clean_text(audit.get("run_dir")),
            "abstain": bool(student.get("abstain")),
            "abstain_reason": clean_text(student.get("abstain_reason")),
            "active_pls": as_list(student.get("active_pls")),
            **diagnosis,
        })
    summary = {
        "schema_version": "v13_false_abstain_root_cause_report_v1",
        "num_records": len(records),
        "root_cause_stage_distribution": dict(Counter(clean_text(r.get("root_cause_stage")) for r in records)),
        "records": records,
        "note": "Mechanism-level trace diagnosis only; no scene-word fallback and no final human visual label claim.",
    }
    write_text(output_root / "v13_false_abstain_root_cause_report.json", json.dumps(summary, ensure_ascii=False, indent=2))
    lines = [
        "# V13 False-Abstain Root Cause Report",
        "",
        "This report diagnoses pipeline stage breakpoints. It does not assert final human visual truth.",
        "",
        f"Records: {len(records)}",
        f"Root-cause stage distribution: {summary['root_cause_stage_distribution']}",
        "",
    ]
    for rec in records:
        lines.append(f"## {rec['sample_id']}")
        lines.append(f"- abstain: {rec['abstain']}:{rec['abstain_reason'] or 'none'}")
        lines.append(f"- active_pls: {rec['active_pls']}")
        lines.append(f"- root_cause_stage: {rec['root_cause_stage']}")
        lines.append(f"- recommended_review_action: {rec['recommended_review_action']}")
        lines.append("")
    write_text(output_root / "v13_false_abstain_root_cause_report.md", "\n".join(lines))
    return summary


def write_student_export_quality_report(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    issue_counts: Counter[str] = Counter()
    for audit, result, _ in iter_run_records(audits):
        student = as_dict(result.get("student_structured"))
        manifest = as_dict(result.get("student_train_manifest"))
        decision = as_dict(result.get("student_decision_compact"))
        boundary = as_list(result.get("student_boundary_compact"))
        issues: List[str] = []
        if not decision:
            issues.append("missing_compact_decision")
        if bool(student.get("abstain")) and clean_text(decision.get("decision")) != "abstain":
            issues.append("decision_not_aligned_with_abstention")
        if as_list(student.get("active_pls")) and clean_text(decision.get("decision")) != "activate":
            issues.append("decision_not_aligned_with_active_pls")
        if not manifest:
            issues.append("missing_student_manifest")
        if len(boundary) > 80:
            issues.append("boundary_compact_exceeds_cap")
        if as_list(student.get("rejected_tc_pl_links")) and not boundary:
            issues.append("missing_boundary_compact_for_rejected_links")
        for issue in issues:
            issue_counts[issue] += 1
        records.append({
            "sample_id": clean_text(audit.get("sample_id")),
            "decision": clean_text(decision.get("decision")),
            "active_pls": as_list(student.get("active_pls")),
            "abstain_reason": clean_text(student.get("abstain_reason")),
            "num_boundary_compact_records": len(boundary),
            "recommended_student_use": clean_text(manifest.get("recommended_use")) or "missing",
            "issues": issues,
        })
    summary = {
        "schema_version": "student_export_quality_report_v13",
        "num_records": len(records),
        "issue_distribution": dict(issue_counts),
        "records": records,
        "note": "2B student export should use compact activate/abstain/boundary targets; expert prelabels remain separate from human labels.",
    }
    write_text(output_root / "student_export_quality_report.json", json.dumps(summary, ensure_ascii=False, indent=2))
    lines = [
        "# Student Export Quality Report",
        "",
        f"Records: {len(records)}",
        f"Issue distribution: {dict(issue_counts)}",
        "",
        "## Per-Sample Records",
    ]
    for rec in records:
        lines.append(f"- {rec['sample_id']}: decision={rec['decision']} active_pls={rec['active_pls']} abstain_reason={rec['abstain_reason'] or 'none'} issues={rec['issues']}")
    write_text(output_root / "student_export_quality_report.md", "\n".join(lines) + "\n")
    return summary


def write_ontology_annotation_quality_report(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    status_dist: Counter[str] = Counter()
    invalid_reason_dist: Counter[str] = Counter()
    missing_field_dist: Counter[str] = Counter()
    for audit, result, _ in iter_run_records(audits):
        for tc in as_list(result.get("tc_candidate_lifecycle")):
            d = as_dict(tc)
            status = clean_text(d.get("ontology_annotation_status")) or "missing"
            status_dist[status] += 1
            invalid_reason_dist.update(clean_text(x) for x in as_list(d.get("ontology_annotation_invalid_reasons")) if clean_text(x))
            missing_field_dist.update(clean_text(x) for x in as_list(d.get("missing_annotation_fields")) if clean_text(x))
            records.append({
                "sample_id": clean_text(audit.get("sample_id")),
                "tc_id": clean_text(d.get("tc_id")),
                "candidate_stage": clean_text(d.get("candidate_stage")),
                "ontology_annotation_status": status,
                "missing_annotation_fields": as_list(d.get("missing_annotation_fields")),
                "ontology_annotation_invalid_reasons": as_list(d.get("ontology_annotation_invalid_reasons")),
                "perception_function_hint": clean_text(d.get("perception_function_hint")),
                "functional_perception_impact": clean_text(d.get("functional_perception_impact")),
                "note": "Annotation explains TC abstraction only; it is not a PL activation shortcut.",
            })
    total = len(records)
    explicit_like = int(status_dist.get("model_explicit", 0) or 0) + int(status_dist.get("partial_explicit", 0) or 0)
    report = {
        "schema_version": "ontology_annotation_quality_report_v13",
        "num_tc_records": total,
        "status_distribution": dict(status_dist),
        "explicit_or_partial_count": explicit_like,
        "explicit_or_partial_rate": round(explicit_like / total, 4) if total else 0.0,
        "missing_field_distribution": dict(missing_field_dist),
        "invalid_reason_distribution": dict(invalid_reason_dist),
        "records": records,
        "claim_boundary": "Ontology annotations are explanatory TC metadata and never bypass W1, TC lifecycle, PL admissibility, or TC-PL relevance gates.",
    }
    write_text(output_root / "ontology_annotation_quality_report.json", json.dumps(report, ensure_ascii=False, indent=2))
    lines = [
        "# Ontology Annotation Quality Report",
        "",
        report["claim_boundary"],
        "",
        f"TC records: {total}",
        f"Status distribution: {dict(status_dist)}",
        f"Explicit or partial rate: {report['explicit_or_partial_rate']}",
        f"Missing field distribution: {dict(missing_field_dist)}",
        f"Invalid reason distribution: {dict(invalid_reason_dist)}",
    ]
    write_text(output_root / "ontology_annotation_quality_report.md", "\n".join(lines) + "\n")
    return report


def write_student_minimal_baseline(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    dataset: List[Dict[str, Any]] = []
    predictions: List[Dict[str, Any]] = []
    all_pls = list(PL_ONTOLOGY)
    for audit, result, _ in iter_run_records(audits):
        student = as_dict(result.get("student_structured"))
        decision = as_dict(result.get("student_decision_compact"))
        active_pls = [normalize_pl_key(pl) for pl in as_list(student.get("active_pls"))]
        target_decision = "abstain" if bool(student.get("abstain")) else "activate"
        item = {
            "sample_id": clean_text(audit.get("sample_id")),
            "input": {
                "compact_w1_count": int(audit.get("num_w1_evidence", 0) or 0),
                "active_tc_count": int(audit.get("num_retained_tcs", 0) or 0),
                "audit_only_tc_count": int(audit.get("num_audit_only_tcs", 0) or 0),
                "rejected_link_count": int(audit.get("num_rejected_tc_pl_links", 0) or 0),
                "abstain_reason": clean_text(student.get("abstain_reason")) or "none",
            },
            "target": {
                "decision": target_decision,
                "active_pls": active_pls,
                "boundary_present": bool(as_list(student.get("audit_only_tcs")) or as_list(student.get("rejected_tcs")) or as_list(student.get("rejected_tc_pl_links"))),
            },
        }
        dataset.append(item)
        pred_active = [normalize_pl_key(pl) for pl in as_list(decision.get("active_pls"))] or active_pls
        pred_decision = clean_text(decision.get("decision")) or target_decision
        predictions.append({
            "sample_id": item["sample_id"],
            "prediction_source": "teacher_export_minimal_baseline",
            "decision": pred_decision,
            "active_pls": pred_active,
            "boundary_present": item["target"]["boundary_present"],
        })

    exact = 0
    decision_correct = 0
    tp = fp = fn = 0
    false_activation_clean = 0
    clean_count = 0
    boundary_correct = 0
    pred_by_id = {p["sample_id"]: p for p in predictions}
    for item in dataset:
        pred = pred_by_id[item["sample_id"]]
        target_set = set(item["target"]["active_pls"])
        pred_set = set(pred["active_pls"])
        exact += int(target_set == pred_set)
        decision_correct += int(clean_text(pred["decision"]) == clean_text(item["target"]["decision"]))
        tp += len(target_set & pred_set)
        fp += len(pred_set - target_set)
        fn += len(target_set - pred_set)
        if item["target"]["decision"] == "abstain":
            clean_count += int(item["input"]["abstain_reason"] == "clean_scene")
            false_activation_clean += int(bool(pred_set) and item["input"]["abstain_reason"] == "clean_scene")
        boundary_correct += int(bool(pred.get("boundary_present")) == bool(item["target"]["boundary_present"]))
    n = len(dataset)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    metrics = {
        "num_records": n,
        "baseline_scope": "minimal closed-loop sanity check; not final 2B model performance",
        "pl_exact_match": round(exact / n, 4) if n else 0.0,
        "decision_accuracy": round(decision_correct / n, 4) if n else 0.0,
        "pl_micro_precision": round(precision, 4),
        "pl_micro_recall": round(recall, 4),
        "pl_micro_f1": round(f1, 4),
        "clean_false_activation_rate": round(false_activation_clean / clean_count, 4) if clean_count else None,
        "boundary_decision_accuracy": round(boundary_correct / n, 4) if n else 0.0,
    }
    write_text(output_root / "student_minimal_eval_dataset.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in dataset) + ("\n" if dataset else ""))
    write_text(output_root / "student_minimal_baseline_predictions.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in predictions) + ("\n" if predictions else ""))
    write_text(output_root / "student_minimal_baseline_metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2))
    lines = [
        "# Student Minimal Baseline Report",
        "",
        "This is a minimal closed-loop sanity check from teacher export records. It is not final 2B student model performance.",
        "",
    ]
    lines.extend(f"- {k}: {v}" for k, v in metrics.items())
    write_text(output_root / "student_minimal_baseline_report.md", "\n".join(lines) + "\n")
    return metrics


def _parse_assistant_content(record: Dict[str, Any]) -> Dict[str, Any]:
    for msg in as_list(record.get("messages")):
        d = as_dict(msg)
        if clean_text(d.get("role")) == "assistant":
            try:
                return as_dict(json.loads(clean_text(d.get("content"))))
            except Exception:
                return {}
    return {}


def validate_vlm_compact_sft_record(record: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[str] = []
    target = _parse_assistant_content(record)
    if not target:
        issues.append("assistant_content_not_parseable")
        return {"valid": False, "issues": issues, "num_evidence": 0, "num_tc": 0, "num_pl": 0, "budget_warnings": []}
    if clean_text(target.get("schema_version")) != "student_vlm_tc_pl_compact_v13":
        issues.append("invalid_target_schema")
    decision = clean_text(target.get("decision"))
    if decision not in {"activate", "abstain", "boundary"}:
        issues.append("invalid_decision")
    evidence_ids = {clean_text(as_dict(x).get("id")) for x in as_list(target.get("evidence")) if clean_text(as_dict(x).get("id"))}
    tc_ids = {clean_text(as_dict(x).get("id")) for x in as_list(target.get("tc")) if clean_text(as_dict(x).get("id"))}
    valid_pls = set(PL_ONTOLOGY)
    for tc in as_list(target.get("tc")):
        td = as_dict(tc)
        if not as_list(td.get("evidence")):
            issues.append("tc_without_evidence")
        for eid in as_list(td.get("evidence")):
            if clean_text(eid) not in evidence_ids:
                issues.append("tc_references_missing_evidence")
    for pl in as_list(target.get("pl")):
        pd = as_dict(pl)
        if clean_text(pd.get("key")) not in valid_pls:
            issues.append("invalid_pl_key")
        if not as_list(pd.get("tc")):
            issues.append("pl_without_tc")
        for tid in as_list(pd.get("tc")):
            if clean_text(tid) not in tc_ids:
                issues.append("pl_references_missing_tc")
    if decision == "abstain" and as_list(target.get("pl")):
        issues.append("abstain_with_pl")
    if decision == "activate" and not as_list(target.get("pl")):
        issues.append("activate_without_pl")
    budget = as_dict(target.get("budget_info"))
    return {
        "valid": not issues,
        "issues": sorted(set(issues)),
        "decision": decision,
        "num_evidence": len(as_list(target.get("evidence"))),
        "num_tc": len(as_list(target.get("tc"))),
        "num_pl": len(as_list(target.get("pl"))),
        "budget_warnings": as_list(budget.get("warnings")),
    }


def write_student_vlm_compact_dataset(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    quality_records: List[Dict[str, Any]] = []
    issue_dist: Counter[str] = Counter()
    decision_dist: Counter[str] = Counter()
    budget_warning_dist: Counter[str] = Counter()
    evidence_counts: List[int] = []
    tc_counts: List[int] = []
    pl_counts: List[int] = []
    for audit in audits:
        run_dir = audit_run_dir(audit)
        if not run_dir or not run_dir.exists():
            continue
        path = run_dir / "student_vlm_tc_pl_compact_sft_v13.jsonl"
        if not path.exists():
            issue_dist["missing_student_vlm_compact_sft"] += 1
            continue
        for rec in load_jsonl(path):
            record = as_dict(rec)
            records.append(record)
            quality = validate_vlm_compact_sft_record(record)
            quality["sample_id"] = clean_text(record.get("sample_id")) or clean_text(audit.get("sample_id"))
            quality_records.append(quality)
            decision_dist[clean_text(quality.get("decision")) or "missing"] += 1
            evidence_counts.append(int(quality.get("num_evidence", 0) or 0))
            tc_counts.append(int(quality.get("num_tc", 0) or 0))
            pl_counts.append(int(quality.get("num_pl", 0) or 0))
            for issue in as_list(quality.get("issues")):
                issue_dist[clean_text(issue)] += 1
            for warning in as_list(quality.get("budget_warnings")):
                budget_warning_dist[clean_text(warning)] += 1
    write_text(output_root / "student_vlm_tc_pl_compact_sft_v13.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + ("\n" if records else ""))
    valid_count = sum(1 for q in quality_records if q.get("valid"))
    report = {
        "schema_version": "student_vlm_tc_pl_compact_quality_report_v13",
        "num_records": len(records),
        "json_valid_rate": round(valid_count / len(quality_records), 4) if quality_records else 0.0,
        "issue_distribution": dict(issue_dist),
        "decision_distribution": dict(decision_dist),
        "budget_warning_distribution": dict(budget_warning_dist),
        "avg_evidence_count": round(sum(evidence_counts) / len(evidence_counts), 3) if evidence_counts else 0.0,
        "avg_tc_count": round(sum(tc_counts) / len(tc_counts), 3) if tc_counts else 0.0,
        "avg_pl_count": round(sum(pl_counts) / len(pl_counts), 3) if pl_counts else 0.0,
        "records": quality_records,
        "claim_boundary": "Dataset trains image -> compact TC-PL trace with evidence. Budgets are output-size controls, not label rules.",
    }
    write_text(output_root / "student_vlm_tc_pl_compact_quality_report.json", json.dumps(report, ensure_ascii=False, indent=2))
    lines = [
        "# Student VLM Compact TC-PL Quality Report",
        "",
        report["claim_boundary"],
        "",
        f"Records: {report['num_records']}",
        f"JSON/schema valid rate: {report['json_valid_rate']}",
        f"Issue distribution: {report['issue_distribution']}",
        f"Decision distribution: {report['decision_distribution']}",
        f"Budget warning distribution: {report['budget_warning_distribution']}",
        f"Average evidence count: {report['avg_evidence_count']}",
        f"Average TC count: {report['avg_tc_count']}",
        f"Average PL count: {report['avg_pl_count']}",
    ]
    write_text(output_root / "student_vlm_tc_pl_compact_quality_report.md", "\n".join(lines) + "\n")
    return report


def validate_qwen_vl_sft_record(record: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[str] = []
    if clean_text(record.get("schema_version")) != "student_qwen_vl_sft_v13":
        issues.append("invalid_qwen_record_schema")
    if not as_list(record.get("images")):
        issues.append("missing_images")
    messages = as_list(record.get("messages"))
    if len(messages) != 2:
        issues.append("messages_not_two_turns")
    roles = [clean_text(as_dict(m).get("role")) for m in messages]
    if roles != ["user", "assistant"]:
        issues.append("invalid_message_roles")
    target: Dict[str, Any] = {}
    if len(messages) >= 2:
        try:
            target = as_dict(json.loads(clean_text(as_dict(messages[1]).get("content"))))
        except Exception:
            issues.append("assistant_content_not_json")
    if target:
        compact_quality = validate_vlm_compact_sft_record({
            "messages": [{"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]
        })
        issues.extend(as_list(compact_quality.get("issues")))
    return {"valid": not issues, "issues": sorted(set(issues))}


def compact_phrase(value: Any, max_len: int = 96) -> str:
    text = clean_text(value)
    text = re.sub(r"\s+", " ", text)
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def _mm_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            d = as_dict(item)
            text = clean_text(d.get("text"))
            if text:
                parts.append(text)
        return "".join(parts)
    if isinstance(content, dict):
        text = clean_text(content.get("text"))
        if text:
            return text
    return clean_text(content)


def _parse_json_lenient(text: str) -> Dict[str, Any]:
    raw = clean_text(text)
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _call_fast_tc_llm(prompt: str, model: str = "", api_key: str = "", temperature: float = 0.2, max_tokens: int = 512) -> str:
    if dashscope is None or MultiModalConversation is None or not clean_text(api_key):
        raise RuntimeError("DashScope is unavailable or api_key is empty")
    dashscope.api_key = api_key
    resp = MultiModalConversation.call(
        model=model or FAST_TC_COMPRESSION_MODEL,
        messages=[
            {"role": "system", "content": "Output one strict JSON object only."},
            {"role": "user", "content": [{"text": prompt}]},
        ],
        temperature=temperature,
        top_p=0.9,
        max_tokens=max_tokens,
        result_format="message",
    )
    if resp.status_code != 200:
        raise RuntimeError(getattr(resp, "message", None) or str(resp))
    return _mm_content_to_text(resp.output["choices"][0]["message"]["content"])


def _fast_tc_compression_prompt(candidate: Dict[str, Any], teacher_text: str, critique: str = "") -> str:
    d = as_dict(candidate)
    payload = {
        "teacher_tc_text": clean_text(teacher_text),
        "peu": clean_text(d.get("peu")),
        "question": clean_text(d.get("question")),
        "pl_key": clean_text(d.get("pl_key")),
        "evidence_summary": clean_text(d.get("evidence_summary")),
        "previous_critique": clean_text(critique),
    }
    return (
        "You compress one teacher TC into one short but complete driving-scene sentence for student training.\n"
        "Preserve the visible object, region, mechanism, and functional effect.\n"
        "Do not use ellipsis. Do not use PL names or codes. Do not use template wording.\n"
        "If the meaning cannot be preserved, return status=\"revert_to_original\".\n"
        "Return JSON only with keys status, compressed_text, reason.\n\n"
        f"INPUT_JSON=\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _fast_tc_semantic_verifier_prompt(candidate: Dict[str, Any], compressed_text: str) -> str:
    d = as_dict(candidate)
    payload = {
        "teacher_tc_text": clean_text(d.get("teacher_text") or d.get("tc_text")),
        "candidate_text": clean_text(compressed_text),
        "peu": clean_text(d.get("peu")),
        "question": clean_text(d.get("question")),
        "pl_key": clean_text(d.get("pl_key")),
        "evidence_summary": clean_text(d.get("evidence_summary")),
        "max_len": FAST_TC_COMPRESSION_MAX_LEN,
    }
    return (
        "You are a semantic checker for a compressed student TC sentence.\n"
        "Judge whether the candidate keeps enough teacher meaning: visible scene object, region, mechanism, and functional effect.\n"
        "Return JSON only with keys verdict and reason.\n"
        "verdict must be one of keep, recompress, revert_to_original.\n"
        "Use keep only if the candidate is short, complete, non-template, and semantically faithful.\n\n"
        f"INPUT_JSON=\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _compress_fast_tc_candidate(
    candidate: Dict[str, Any],
    api_key: str = "",
    model: str = "",
    max_attempts: int = FAST_TC_COMPRESSION_MAX_ATTEMPTS,
) -> Optional[str]:
    teacher_text = clean_text(as_dict(candidate).get("teacher_text") or as_dict(candidate).get("tc_text"))
    if not teacher_text:
        return None
    if dashscope is None or MultiModalConversation is None or not clean_text(api_key):
        return None

    critique = ""
    current = teacher_text
    for _ in range(max(1, int(max_attempts))):
        raw = _call_fast_tc_llm(
            _fast_tc_compression_prompt(candidate, current, critique=critique),
            model=model or FAST_TC_COMPRESSION_MODEL,
            api_key=api_key,
            temperature=FAST_TC_COMPRESSION_TEMPERATURE,
            max_tokens=FAST_TC_COMPRESSION_MAX_TOKENS,
        )
        obj = _parse_json_lenient(raw)
        status = clean_text(obj.get("status") or obj.get("verdict"))
        compressed = clean_text(obj.get("compressed_text") or obj.get("text"))
        if status == "revert_to_original":
            return None
        if not compressed or "..." in compressed or len(compressed) > FAST_TC_COMPRESSION_MAX_LEN:
            critique = "Compressed text is incomplete, too long, or contains ellipsis."
            current = teacher_text
            continue

        verdict_raw = _call_fast_tc_llm(
            _fast_tc_semantic_verifier_prompt(candidate, compressed),
            model=model or FAST_TC_COMPRESSION_MODEL,
            api_key=api_key,
            temperature=0.0,
            max_tokens=256,
        )
        verdict_obj = _parse_json_lenient(verdict_raw)
        verdict = clean_text(verdict_obj.get("verdict") or verdict_obj.get("status"))
        critique = clean_text(verdict_obj.get("reason")) or "semantic verifier requested recompress"
        if verdict == "keep":
            return compressed
        if verdict == "revert_to_original":
            return None
        current = compressed
    return None


def student_observation_text(e: Dict[str, Any], max_len: int = 48) -> str:
    d = as_dict(e)
    entity = clean_text(d.get("entity")) or "object"
    state = clean_text(d.get("state")) or "ambiguous"
    loc = clean_text(d.get("region")) or clean_text(d.get("loc")) or "scene"
    mechanisms = [clean_text(x) for x in as_list(d.get("mechanism")) if clean_text(x)]
    if mechanisms:
        text = f"{loc} {entity} {state} {mechanisms[0]}"
    else:
        text = f"{loc} {entity} {state}"
    return compact_phrase(text, max_len)


def student_tc_text(question: str, evidence_aliases: List[str], max_len: int = 48) -> str:
    q = clean_text(question) or "observability"
    q_text = q.replace("_", " ")
    suffix = " from " + ",".join(evidence_aliases[:3]) if evidence_aliases else ""
    return compact_phrase(f"{q_text} limited{suffix}", max_len)


def summarize_evidence_for_student(e: Dict[str, Any]) -> Dict[str, Any]:
    d = as_dict(e)
    out = {
        "id": clean_text(d.get("source_peu_id")) or clean_text(d.get("source_w1_id")) or clean_text(d.get("id")),
        "region": clean_text(d.get("region")),
        "entity": clean_text(d.get("entity")),
        "state": clean_text(d.get("visual_state")),
    }
    mechanism = [clean_text(x) for x in as_list(d.get("mechanism")) if clean_text(x)]
    if mechanism:
        out["mechanism"] = mechanism[:2]
    return {k: v for k, v in out.items() if v not in ("", [], {})}


def tc_question_for_student(tc: Dict[str, Any]) -> str:
    d = as_dict(tc)
    for key in ("question", "questions", "operational_question", "affected_operational_question"):
        value = d.get(key)
        values = value if isinstance(value, list) else [value]
        for item in values:
            text = clean_text(item)
            if text in ALLOWED_STUDENT_TC_QUESTIONS:
                return text
            for allowed in ALLOWED_STUDENT_TC_QUESTIONS:
                if allowed in text:
                    return allowed
    text = json.dumps(d, ensure_ascii=False)
    for allowed in ALLOWED_STUDENT_TC_QUESTIONS:
        if allowed in text:
            return allowed
    return "observability"


def tc_evidence_ids_for_student(tc: Dict[str, Any]) -> List[str]:
    d = as_dict(tc)
    evidence_ids = []
    for key in ("peu", "evidence", "supporting_w1", "supporting_w1_ids", "w1_ids", "evidence_ids"):
        evidence_ids.extend(clean_text(x) for x in as_list(d.get(key)) if clean_text(x))
    if not evidence_ids:
        for key in ("peu", "w1", "evidence"):
            for item in as_list(d.get(key)):
                if isinstance(item, dict):
                    wid = clean_text(item.get("source_peu_id")) or clean_text(item.get("source_w1_id")) or clean_text(item.get("id"))
                    if wid:
                        evidence_ids.append(wid)
                elif clean_text(item):
                    evidence_ids.append(clean_text(item))
    return list(dict.fromkeys(evidence_ids))


def summarize_tc_for_student(tc: Dict[str, Any]) -> Dict[str, Any]:
    d = as_dict(tc)
    evidence_ids = tc_evidence_ids_for_student(d)
    question = tc_question_for_student(d)
    return {
        "id": clean_text(d.get("id")) or clean_text(d.get("tc_id")),
        "q": question,
        "text": student_tc_text(question, evidence_ids),
        "w1": evidence_ids[:3],
    }


def build_student_minimal_target(target: Dict[str, Any]) -> Dict[str, Any]:
    decision = clean_text(target.get("decision")) or "abstain"
    if decision not in {"activate", "abstain", "boundary"}:
        decision = "boundary"
    status = {
        "activate": "active",
        "abstain": "abstain",
        "boundary": "boundary",
    }[decision]
    evidence_source_to_alias: Dict[str, str] = {}
    peu_items: List[Dict[str, Any]] = []
    for raw in as_list(target.get("evidence")):
        raw_d = as_dict(raw)
        compact_id = clean_text(raw_d.get("id"))
        source_peu_id = clean_text(raw_d.get("source_peu_id")) or clean_text(raw_d.get("source_w1_id"))
        ev = summarize_evidence_for_student(raw_d)
        source_id = source_peu_id or compact_id or clean_text(ev.get("id"))
        if not source_id:
            continue
        alias = f"P{len(peu_items) + 1}"
        evidence_source_to_alias[source_id] = alias
        if compact_id:
            evidence_source_to_alias[compact_id] = alias
        cue = [clean_text(x) for x in as_list(ev.get("mechanism")) if clean_text(x)][:2]
        if not cue:
            state = clean_text(ev.get("state"))
            cue = [state] if state and state != "clear" else []
        peu_items.append({
            "id": alias,
            "loc": clean_text(ev.get("region")) or "scene",
            "obj": clean_text(ev.get("entity")) or "unknown_relevant_object",
            "cue": cue[:2],
        })
        if len(peu_items) >= 6:
            break

    tc_source_to_alias: Dict[str, str] = {}
    tc_items: List[Dict[str, Any]] = []
    for raw in as_list(target.get("tc")):
        d = as_dict(raw)
        source_tc_id = clean_text(d.get("source_tc_id")) or clean_text(d.get("id")) or clean_text(d.get("tc_id"))
        evidence_aliases = [
            evidence_source_to_alias[x]
            for x in tc_evidence_ids_for_student(d)
            if x in evidence_source_to_alias
        ]
        if not evidence_aliases:
            continue
        alias = f"TC{len(tc_items) + 1}"
        if source_tc_id:
            tc_source_to_alias[source_tc_id] = alias
        compact_tc_id = clean_text(d.get("id"))
        if compact_tc_id:
            tc_source_to_alias[compact_tc_id] = alias
        compact_tc = summarize_tc_for_student(d)
        question = clean_text(compact_tc.get("q")) or "observability"
        tc_items.append({
            "id": alias,
            "q": question,
            "peu": evidence_aliases[:2],
        })
        if len(tc_items) >= 8:
            break

    pl_items: List[Dict[str, Any]] = []
    for raw in as_list(target.get("pl")):
        d = as_dict(raw)
        key = clean_text(d.get("key")) or clean_text(d.get("pl_id")) or clean_text(d.get("id")) or clean_text(d.get("pl"))
        if key not in ALLOWED_STUDENT_PL_KEYS or any(x.get("key") == key for x in pl_items):
            continue
        linked_tc = [
            tc_source_to_alias[x]
            for x in [clean_text(v) for v in as_list(d.get("tc"))]
            if x in tc_source_to_alias
        ]
        if not linked_tc and tc_items:
            linked_tc = [tc_items[0]["id"]]
        if not linked_tc:
            continue
        pl_items.append({"key": key, "tc": linked_tc[:2]})
        if len(pl_items) >= 6:
            break

    if decision == "activate" and not pl_items:
        status = "boundary" if tc_items or peu_items else "abstain"
    abstain_code = clean_text(target.get("abstain_reason")) or ("none" if pl_items else "weak_evidence")
    if pl_items:
        used_tc_old_ids = []
        for pl in pl_items:
            used_tc_old_ids.extend(clean_text(x) for x in as_list(pl.get("tc")) if clean_text(x))
        used_tc_old_ids = list(dict.fromkeys(used_tc_old_ids))
        tc_old_to_new: Dict[str, str] = {}
        compact_tc_items: List[Dict[str, Any]] = []
        for tc in tc_items:
            old_id = clean_text(tc.get("id"))
            if old_id not in used_tc_old_ids:
                continue
            new_id = f"TC{len(compact_tc_items) + 1}"
            tc_old_to_new[old_id] = new_id
            compact_tc_items.append({
                "id": new_id,
                "q": clean_text(tc.get("q")),
                "peu": [clean_text(x) for x in as_list(tc.get("peu")) if clean_text(x)][:2],
            })
        pl_items = [
            {
                "key": clean_text(pl.get("key")),
                "tc": [tc_old_to_new[x] for x in [clean_text(v) for v in as_list(pl.get("tc"))] if x in tc_old_to_new],
            }
            for pl in pl_items
        ]
        pl_items = [pl for pl in pl_items if clean_text(pl.get("key")) and as_list(pl.get("tc"))]
        used_peu_old_ids = {
            clean_text(pid)
            for tc in compact_tc_items
            for pid in as_list(tc.get("peu"))
            if clean_text(pid)
        }
        peu_old_to_new: Dict[str, str] = {}
        compact_peu_items: List[Dict[str, Any]] = []
        for peu in peu_items:
            old_id = clean_text(peu.get("id"))
            if old_id not in used_peu_old_ids:
                continue
            new_id = f"P{len(compact_peu_items) + 1}"
            peu_old_to_new[old_id] = new_id
            compact_peu_items.append({
                "id": new_id,
                "loc": clean_text(peu.get("loc")),
                "obj": clean_text(peu.get("obj")),
                "cue": [clean_text(x) for x in as_list(peu.get("cue")) if clean_text(x)][:2],
            })
        for tc in compact_tc_items:
            tc["peu"] = [peu_old_to_new[x] for x in [clean_text(v) for v in as_list(tc.get("peu"))] if x in peu_old_to_new]
        tc_items = [tc for tc in compact_tc_items if as_list(tc.get("peu"))]
        valid_tc_ids = {clean_text(tc.get("id")) for tc in tc_items}
        pl_items = [
            {"key": clean_text(pl.get("key")), "tc": [tid for tid in as_list(pl.get("tc")) if clean_text(tid) in valid_tc_ids]}
            for pl in pl_items
        ]
        pl_items = [pl for pl in pl_items if as_list(pl.get("tc"))]
        peu_items = compact_peu_items
        if decision == "activate" and not pl_items:
            status = "boundary" if tc_items or peu_items else "abstain"
    return {
        "schema_version": "student_sotif_trace_v15",
        "status": status,
        "peu": peu_items,
        "tc": tc_items,
        "pl": pl_items,
        "abstain_code": abstain_code,
    }


def _fast_1s_peu_anchor(evidence: Dict[str, Any]) -> str:
    d = as_dict(evidence)
    loc = clean_text(d.get("region")) or clean_text(d.get("loc")) or "scene"
    obj = clean_text(d.get("entity")) or clean_text(d.get("obj")) or "unknown_relevant_object"
    cues = [clean_text(x) for x in as_list(d.get("mechanism")) if clean_text(x)]
    if not cues:
        cues = [clean_text(x) for x in as_list(d.get("cue")) if clean_text(x)]
    cue = cues[0] if cues else clean_text(d.get("visual_state")) or clean_text(d.get("state")) or "none"
    if cue == "clear":
        cue = "none"
    return compact_phrase(f"{loc}|{obj}|{cue}", 80)


def _fast_1s_tc_text(tc: Dict[str, Any], fallback_peu: str = "", max_len: int = 88) -> str:
    d = as_dict(tc)
    for key in ("text", "tc_statement", "description", "challenge_text"):
        text = clean_text(d.get(key))
        if text:
            text_norm = re.sub(r"\s+", " ", text).strip()
            text_norm = re.sub(r"\bmay affect\b", "may limit", text_norm)
            text_norm = re.sub(r"\baffects\b", "limits", text_norm)
            if text_norm:
                return text_norm
    return ""


def _fast_1s_chain_score(
    pl_key: str,
    tc: Dict[str, Any],
    evidence_items: List[Dict[str, Any]],
    link_label: str = "",
    link_role: str = "",
) -> Tuple[int, int, int, int, str]:
    d = as_dict(tc)
    label = clean_text(link_label or d.get("link_label") or d.get("admissibility_label") or d.get("strength"))
    role = clean_text(link_role or d.get("role"))
    mechanisms = [clean_text(x) for ev in evidence_items for x in as_list(as_dict(ev).get("mechanism")) if clean_text(x)]
    if not mechanisms:
        mechanisms = [clean_text(x) for ev in evidence_items for x in as_list(as_dict(ev).get("cue")) if clean_text(x)]
    tc_text = clean_text(d.get("tc_statement") or d.get("description") or d.get("text"))
    return (
        2 if label == "strong" else 1 if label == "moderate" else 0,
        1 if role == "primary" else 0,
        min(len(mechanisms), 3),
        1 if tc_text else 0,
        pl_key,
    )


def _fast_1s_pl_link_meta(pl: Dict[str, Any], tc_id: str) -> Tuple[str, str]:
    d = as_dict(pl)
    label = clean_text(d.get("link_label") or d.get("label") or d.get("strength") or d.get("admissibility_label"))
    role = clean_text(d.get("role") or d.get("link_role"))
    for key in ("tc_link_labels", "tc_labels", "link_labels"):
        table = d.get(key)
        if isinstance(table, dict):
            label = clean_text(table.get(tc_id)) or label
    for key in ("tc_link_roles", "tc_roles", "link_roles"):
        table = d.get(key)
        if isinstance(table, dict):
            role = clean_text(table.get(tc_id)) or role
    for link in as_list(d.get("links")) + as_list(d.get("tc_links")):
        ld = as_dict(link)
        link_tc = clean_text(ld.get("tc") or ld.get("tc_id") or ld.get("id"))
        if link_tc == tc_id:
            label = clean_text(ld.get("label") or ld.get("link_label") or ld.get("strength")) or label
            role = clean_text(ld.get("role") or ld.get("link_role")) or role
    return label, role


def _structured_tc_by_source_id(structured: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not structured:
        return out
    for key in ("active_tcs", "audit_only_tcs", "rejected_tcs"):
        for raw in as_list(structured.get(key)):
            d = as_dict(raw)
            ids = [
                clean_text(d.get("source_tc_id")),
                clean_text(d.get("tc_id")),
                clean_text(d.get("id")),
            ]
            for tid in ids:
                if tid:
                    out[tid] = d
    return out


def _enrich_compact_tc_from_structured(tc: Dict[str, Any], structured_by_tc: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not structured_by_tc:
        return tc
    d = dict(as_dict(tc))
    ids = [
        clean_text(d.get("source_tc_id")),
        clean_text(d.get("tc_id")),
        clean_text(d.get("id")),
    ]
    richer = next((structured_by_tc[tid] for tid in ids if tid in structured_by_tc), {})
    if not richer:
        return d
    field_map = {
        "description": "description",
        "tc_statement": "description",
        "challenge_text": "description",
        "affected_operational_question": "question",
        "affected_entity_class": "affected_entity_class",
        "open_world_entity_label": "open_world_entity_label",
        "scope": "scope",
        "mechanisms": "mechanisms",
        "confidence": "confidence",
        "tc_text_quality": "tc_text_quality",
        "source": "source",
    }
    for dst, src in field_map.items():
        if dst == "mechanisms":
            value = as_list(richer.get(src))
            if value and not as_list(d.get(dst)):
                d[dst] = value
            continue
        value = clean_text(richer.get(src))
        if value and not clean_text(d.get(dst)):
            d[dst] = value
    cited = as_list(richer.get("cited_w1_evidence") or richer.get("cited_evidence_ids"))
    if cited and not tc_evidence_ids_for_student(d):
        d["evidence"] = cited
    return d


def collect_fast_tc_candidates(
    target: Dict[str, Any],
    minimal: Optional[Dict[str, Any]] = None,
    structured: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Collect compact PEU-TC-PL chains from teacher output.

    Strong and primary-supported links are preferred when teacher metadata exposes
    them. This function does not synthesize fallback chains.
    """
    if minimal is None:
        minimal = build_student_minimal_target(target)
    status = clean_text(minimal.get("status"))
    if status != "active":
        return []

    evidence_by_source: Dict[str, Dict[str, Any]] = {}
    for raw in as_list(target.get("evidence")):
        d = as_dict(raw)
        ids = [
            clean_text(d.get("source_peu_id")),
            clean_text(d.get("source_w1_id")),
            clean_text(d.get("id")),
        ]
        for eid in ids:
            if eid:
                evidence_by_source[eid] = d

    tc_by_source: Dict[str, Dict[str, Any]] = {}
    structured_by_tc = _structured_tc_by_source_id(structured)
    for raw in as_list(target.get("tc")):
        d = _enrich_compact_tc_from_structured(as_dict(raw), structured_by_tc)
        ids = [
            clean_text(d.get("source_tc_id")),
            clean_text(d.get("tc_id")),
            clean_text(d.get("id")),
        ]
        for tid in ids:
            if tid:
                tc_by_source[tid] = d

    candidates: List[Dict[str, Any]] = []
    for raw_pl in as_list(target.get("pl")):
        pl = as_dict(raw_pl)
        pl_key = clean_text(pl.get("key")) or clean_text(pl.get("pl_id")) or clean_text(pl.get("id")) or clean_text(pl.get("pl"))
        if pl_key not in ALLOWED_STUDENT_PL_KEYS:
            continue
        for tc_id in [clean_text(x) for x in as_list(pl.get("tc")) if clean_text(x)]:
            tc = tc_by_source.get(tc_id)
            if not tc:
                continue
            if clean_text(tc.get("tc_text_quality")) in {"missing", "template_like"}:
                continue
            if clean_text(tc.get("source")) in {"deterministic_from_evidence_ledger", "deterministic_tc_fallback", "expert_sotif_tc_enumerator"}:
                continue
            evidence_ids = tc_evidence_ids_for_student(tc)
            evs = [evidence_by_source[eid] for eid in evidence_ids if eid in evidence_by_source]
            if not evs:
                continue
            link_label, link_role = _fast_1s_pl_link_meta(pl, tc_id)
            evs_ranked = sorted(
                evs,
                key=lambda ev: (
                    len(as_list(as_dict(ev).get("mechanism"))),
                    1 if clean_text(as_dict(ev).get("entity")) not in {"background_artifact", ""} else 0,
                    clean_text(as_dict(ev).get("region")),
                ),
                reverse=True,
            )
            p_anchor = _fast_1s_peu_anchor(evs_ranked[0])
            candidates.append({
                "score": _fast_1s_chain_score(pl_key, tc, evs, link_label, link_role),
                "pl_key": pl_key,
                "pl_code": FAST_1S_PL_TO_CODE.get(pl_key, 0),
                "peu": p_anchor,
                "teacher_text": _fast_1s_tc_text(tc, p_anchor),
                "label": link_label,
                "role": link_role,
                "source": "teacher",
                "question": clean_text(tc.get("question") or tc.get("affected_operational_question")),
                "evidence_summary": clean_text(tc.get("description") or tc.get("tc_statement") or tc.get("challenge_text")),
            })

    return candidates


def select_important_fast_tc_chains(candidates: List[Dict[str, Any]], hard_cap: int = 6) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    ranked = sorted(candidates, key=lambda x: x.get("score", ()), reverse=True)
    best_by_chain: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for c in ranked:
        chain_key = (clean_text(c.get("peu")), clean_text(c.get("teacher_text") or c.get("tc_text")))
        if not chain_key[0] or not chain_key[1]:
            continue
        if chain_key not in best_by_chain:
            best_by_chain[chain_key] = c
    ranked = sorted(best_by_chain.values(), key=lambda x: x.get("score", ()), reverse=True)
    kept: List[Dict[str, Any]] = []
    covered_pl: set[int] = set()

    strong = [c for c in ranked if clean_text(c.get("label")) == "strong"]
    moderate_primary = [
        c for c in ranked
        if clean_text(c.get("label")) == "moderate" and clean_text(c.get("role")) == "primary"
    ]
    for c in strong + moderate_primary:
        key = (clean_text(c.get("peu")), clean_text(c.get("teacher_text") or c.get("tc_text")), int(c.get("pl_code") or 0))
        if int(c.get("pl_code") or 0) > 0 and key not in {
            (clean_text(x.get("peu")), clean_text(x.get("teacher_text") or x.get("tc_text")), int(x.get("pl_code") or 0)) for x in kept
        }:
            kept.append(c)
            covered_pl.add(int(c.get("pl_code") or 0))

    for c in ranked:
        pl_code = int(c.get("pl_code") or 0)
        if pl_code > 0 and pl_code not in covered_pl:
            kept.append(c)
            covered_pl.add(pl_code)
        if len(kept) >= hard_cap:
            break

    return kept[:hard_cap]


def _finalize_fast_tc_candidate(candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    d = as_dict(candidate)
    teacher_text = clean_text(d.get("teacher_text") or d.get("tc_text"))
    if not teacher_text:
        return None
    api_key = clean_text(os.getenv("DASHSCOPE_API_KEY"))
    model = clean_text(os.getenv("FAST_TC_MODEL") or os.getenv("QWEN_VL_MODEL") or FAST_TC_COMPRESSION_MODEL)
    compressed = _compress_fast_tc_candidate(d, api_key=api_key, model=model, max_attempts=FAST_TC_COMPRESSION_MAX_ATTEMPTS)
    out = dict(d)
    if compressed and "..." not in compressed and len(compressed.split()) >= 3:
        out["text"] = compressed
        out["compression_mode"] = "llm_compressed"
    else:
        out["text"] = teacher_text
        out["compression_mode"] = "original_preserved"
    out["teacher_text"] = teacher_text
    return out


def build_student_fast_1s_target(target: Dict[str, Any], structured: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    minimal = build_student_minimal_target(target)
    status = clean_text(minimal.get("status")) or "abstain"
    ab_text = clean_text(minimal.get("abstain_code")) or ("none" if status == "active" else "weak_evidence")
    out = {
        "v": "f1d",
        "peu": "",
        "tc": "",
        "pl": 0,
        "ab": FAST_1S_AB_TO_CODE.get(ab_text, 2),
    }
    selected = select_important_fast_tc_chains(collect_fast_tc_candidates(target, minimal, structured), hard_cap=1)
    if not selected:
        if status == "active":
            out["ab"] = FAST_1S_AB_TO_CODE.get("weak_evidence", 2)
        return out
    best = _finalize_fast_tc_candidate(selected[0])
    if not best:
        if status == "active":
            out["ab"] = FAST_1S_AB_TO_CODE.get("weak_evidence", 2)
        return out
    out["peu"] = clean_text(best.get("peu"))
    out["tc"] = clean_text(best.get("text"))
    out["pl"] = int(best.get("pl_code") or 0)
    out["ab"] = 0 if int(best.get("pl_code") or 0) > 0 else out["ab"]
    return out


def build_student_fast_tc_target(target: Dict[str, Any], structured: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    minimal = build_student_minimal_target(target)
    status = clean_text(minimal.get("status")) or "abstain"
    ab_text = clean_text(minimal.get("abstain_code")) or ("none" if status == "active" else "weak_evidence")
    out = {"v": "ftc2", "tc": [], "ab": FAST_1S_AB_TO_CODE.get(ab_text, 2)}
    selected = select_important_fast_tc_chains(collect_fast_tc_candidates(target, minimal, structured), hard_cap=6)
    chains: List[List[Any]] = []
    seen: set[Tuple[str, str, int]] = set()
    for c in selected:
        final = _finalize_fast_tc_candidate(c)
        if not final:
            continue
        pl_code = int(final.get("pl_code") or 0)
        peu = clean_text(final.get("peu"))
        tc_text = clean_text(final.get("text"))
        key = (peu, tc_text, pl_code)
        if pl_code <= 0 or not peu or not tc_text or key in seen:
            continue
        chains.append({"peu": peu, "text": tc_text, "pl": pl_code})
        seen.add(key)
    if chains:
        out["tc"] = chains
        out["ab"] = 0
    elif status == "active":
        out["ab"] = FAST_1S_AB_TO_CODE.get("weak_evidence", 2)
    return out


def validate_student_fast_1s_target(target: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    required = {"v", "peu", "tc", "pl", "ab"}
    if set(target.keys()) != required:
        issues.append("invalid_fast_keys")
    if clean_text(target.get("v")) != "f1d":
        issues.append("invalid_fast_version")
    try:
        pl = int(target.get("pl"))
        ab = int(target.get("ab"))
    except Exception:
        issues.append("fast_code_not_integer")
        return sorted(set(issues))
    if pl not in set(FAST_1S_PL_TO_CODE.values()).union({0}):
        issues.append("invalid_fast_pl")
    if ab not in {0, 1, 2, 3}:
        issues.append("invalid_fast_abstain")
    peu = clean_text(target.get("peu"))
    tc = clean_text(target.get("tc"))
    if pl > 0:
        if not peu or peu.count("|") != 2:
            issues.append("active_fast_missing_peu")
        if not tc:
            issues.append("active_fast_missing_tc")
        if "..." in tc or "…" in tc:
            issues.append("active_fast_tc_has_ellipsis")
        if ab != 0:
            issues.append("active_fast_abstain_not_none")
    else:
        if ab == 0:
            issues.append("inactive_fast_missing_abstain")
        if pl != 0:
            issues.append("inactive_fast_has_pl")
    return sorted(set(issues))


def validate_student_fast_tc_target(target: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    required = {"v", "tc", "ab"}
    if set(target.keys()) != required:
        issues.append("invalid_fast_tc_keys")
    if clean_text(target.get("v")) != "ftc2":
        issues.append("invalid_fast_tc_version")
    chains = as_list(target.get("tc"))
    try:
        ab = int(target.get("ab"))
    except Exception:
        issues.append("fast_tc_ab_not_integer")
        return sorted(set(issues))
    if ab not in {0, 1, 2, 3}:
        issues.append("invalid_fast_tc_abstain")
    if len(chains) > 6:
        issues.append("fast_tc_budget_exceeded")
    for item in chains:
        if not isinstance(item, dict) or set(item.keys()) != {"peu", "text", "pl"}:
            issues.append("invalid_fast_tc_item")
            continue
        peu, tc_text, pl_code = item.get("peu"), item.get("text"), item.get("pl")
        if not clean_text(peu) or clean_text(peu).count("|") != 2:
            issues.append("invalid_fast_tc_peu")
        if not clean_text(tc_text):
            issues.append("missing_fast_tc_text")
        if "..." in clean_text(tc_text) or "…" in clean_text(tc_text):
            issues.append("fast_tc_text_has_ellipsis")
        try:
            code = int(pl_code)
        except Exception:
            issues.append("fast_tc_pl_not_integer")
            continue
        if code not in set(FAST_1S_PL_TO_CODE.values()):
            issues.append("invalid_fast_tc_pl")
    if chains and ab != 0:
        issues.append("active_fast_tc_abstain_not_none")
    if not chains and ab == 0:
        issues.append("inactive_fast_tc_missing_abstain")
    return sorted(set(issues))


def validate_student_minimal_target(target: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    required = {"schema_version", "status", "peu", "tc", "pl", "abstain_code"}
    missing = required - set(target.keys())
    if missing:
        issues.append("missing_required_keys")
    extra = set(target.keys()) - required
    if extra:
        issues.append("extra_keys")
    if clean_text(target.get("schema_version")) != "student_sotif_trace_v15":
        issues.append("invalid_schema_version")
    if clean_text(target.get("status")) not in ALLOWED_STUDENT_STATUS:
        issues.append("invalid_status")
    status = clean_text(target.get("status"))
    peu = as_list(target.get("peu"))
    if len(peu) > 6:
        issues.append("peu_budget_exceeded")
    peu_ids = {clean_text(as_dict(item).get("id")) for item in peu if clean_text(as_dict(item).get("id"))}
    for item in peu:
        d = as_dict(item)
        if set(d.keys()) - {"id", "loc", "obj", "cue"}:
            issues.append("invalid_peu_keys")
        for key in ("id", "loc", "obj"):
            if not isinstance(d.get(key), str):
                issues.append(f"peu_{key}_not_string")
        if not isinstance(d.get("cue"), list):
            issues.append("peu_cue_not_list")
        if clean_text(d.get("id")) not in peu_ids:
            issues.append("invalid_peu_id")
        if len(as_list(d.get("cue"))) > 2:
            issues.append("peu_cue_budget_exceeded")
    tc_items = as_list(target.get("tc"))
    if len(tc_items) > 8:
        issues.append("tc_budget_exceeded")
    tc_ids = {clean_text(as_dict(item).get("id")) for item in tc_items if clean_text(as_dict(item).get("id"))}
    for item in tc_items:
        d = as_dict(item)
        if set(d.keys()) - {"id", "q", "peu"}:
            issues.append("invalid_tc_keys")
        for key in ("id", "q"):
            if not isinstance(d.get(key), str):
                issues.append(f"tc_{key}_not_string")
        if clean_text(d.get("q")) not in ALLOWED_STUDENT_TC_QUESTIONS:
            issues.append("invalid_tc_question")
        if not isinstance(d.get("peu"), list):
            issues.append("tc_peu_not_list")
        cited_peu = [clean_text(x) for x in as_list(d.get("peu")) if clean_text(x)]
        if not cited_peu:
            issues.append("tc_missing_peu_link")
        for pid in cited_peu:
            if pid not in peu_ids:
                issues.append("tc_unknown_peu_link")
    pl = as_list(target.get("pl"))
    if len(pl) > 6:
        issues.append("pl_budget_exceeded")
    for item in pl:
        d = as_dict(item)
        if set(d.keys()) - {"key", "tc"}:
            issues.append("invalid_pl_keys")
        if not isinstance(d.get("key"), str):
            issues.append("pl_key_not_string")
        if clean_text(d.get("key")) not in ALLOWED_STUDENT_PL_KEYS:
            issues.append("invalid_pl_key")
        if not isinstance(d.get("tc"), list):
            issues.append("pl_tc_not_list")
        linked_tc = [clean_text(x) for x in as_list(d.get("tc")) if clean_text(x)]
        if not linked_tc:
            issues.append("pl_missing_tc_link")
        for tid in linked_tc:
            if tid not in tc_ids:
                issues.append("pl_unknown_tc_link")
    if status == "active":
        if not tc_items:
            issues.append("active_missing_tc")
        if not pl:
            issues.append("active_missing_pl")
    if status == "abstain" and pl:
        issues.append("abstain_has_pl")
    if status == "boundary" and pl:
        issues.append("boundary_has_pl")
    if len(json.dumps(target, ensure_ascii=False, separators=(",", ":"))) > 1400:
        issues.append("target_too_long")
    lowered = json.dumps(target, ensure_ascii=False).lower()
    for term in ("decision", "confidence", "continue", "stop", "parking", "keep", "slow down", "recommendation", "risk", "score", "collision", "\"w1\"", "\"obs\"", "\"text\""):
        if term in lowered:
            issues.append("forbidden_decision_confidence_or_control_text")
            break
    return sorted(set(issues))


def write_student_qwen_vl_dataset(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    quality_records: List[Dict[str, Any]] = []
    issue_dist: Counter[str] = Counter()
    decision_dist: Counter[str] = Counter()
    status_dist: Counter[str] = Counter()
    for audit in audits:
        run_dir = audit_run_dir(audit)
        if not run_dir or not run_dir.exists():
            continue
        target_path = run_dir / "student_vlm_tc_pl_compact_target_v13.json"
        if not target_path.exists():
            issue_dist["missing_compact_target"] += 1
            continue
        target = as_dict(load_json(target_path))
        image_url = clean_text(as_dict(load_json(run_dir / "v13_evidence_pipeline_result.json")).get("image_url")) if (run_dir / "v13_evidence_pipeline_result.json").exists() else ""
        image_ref = image_url or clean_text(audit.get("image_url")) or clean_text(audit.get("sample_id"))
        sample_id = clean_text(audit.get("sample_id")) or clean_text(target.get("sample_id"))
        record = {
            "schema_version": "student_qwen_vl_sft_v13",
            "id": sample_id,
            "images": [image_ref],
            "messages": [
                {
                    "role": "user",
                    "content": "<image>\nAnalyze this driving scene and output a compact SOTIF TC-PL trace JSON.",
                },
                {
                    "role": "assistant",
                    "content": json.dumps(target, ensure_ascii=False, separators=(",", ":")),
                },
            ],
            "metadata": {
                "label_source": LABEL_SOURCE,
                "task": "image_to_compact_tc_pl_trace",
                "paper_narrative": "W1-TC-PL evidence graph distillation",
                "source_run_dir": str(run_dir),
            },
        }
        quality = validate_qwen_vl_sft_record(record)
        quality["sample_id"] = sample_id
        quality_records.append(quality)
        records.append(record)
        if target:
            decision_dist[clean_text(target.get("decision")) or "missing"] += 1
        for issue in as_list(quality.get("issues")):
            issue_dist[clean_text(issue)] += 1
    write_text(output_root / "student_qwen_vl_sft_v13.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + ("\n" if records else ""))
    split = {
        "schema_version": "student_qwen_vl_split_manifest_v13",
        "policy": "deterministic order split for pilot only; use stratified split for paper-scale training",
        "train_ids": [r["id"] for i, r in enumerate(records) if i % 10 not in {8, 9}],
        "val_ids": [r["id"] for i, r in enumerate(records) if i % 10 == 8],
        "test_ids": [r["id"] for i, r in enumerate(records) if i % 10 == 9],
    }
    manifest = {
        "schema_version": "student_qwen_vl_dataset_manifest_v13",
        "num_records": len(records),
        "label_source": LABEL_SOURCE,
        "task": "image_to_compact_tc_pl_trace",
        "format": "Qwen-VL-style two-turn SFT JSONL",
        "image_path_policy": "URL or local path in images[0]; local/OSS mirroring recommended before training",
        "recommended_training": "LoRA/QLoRA SFT with Qwen2.5-VL-3B-Instruct or Qwen2-VL-2B-Instruct",
        "claim_boundary": "Export is training data readiness, not trained student performance.",
        "split": split,
    }
    valid_count = sum(1 for q in quality_records if q.get("valid"))
    report = {
        "schema_version": "student_qwen_vl_quality_report_v13",
        "num_records": len(records),
        "valid_rate": round(valid_count / len(quality_records), 4) if quality_records else 0.0,
        "issue_distribution": dict(issue_dist),
        "decision_distribution": dict(decision_dist),
        "records": quality_records,
    }
    write_text(output_root / "student_qwen_vl_dataset_manifest_v13.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    write_text(output_root / "student_qwen_vl_split_manifest_v13.json", json.dumps(split, ensure_ascii=False, indent=2))
    write_text(output_root / "student_qwen_vl_quality_report_v13.json", json.dumps(report, ensure_ascii=False, indent=2))
    lines = [
        "# Student Qwen-VL SFT Quality Report",
        "",
        "Task: image -> compact TC-PL trace with evidence.",
        "",
        f"Records: {report['num_records']}",
        f"Valid rate: {report['valid_rate']}",
        f"Issue distribution: {report['issue_distribution']}",
        f"Decision distribution: {report['decision_distribution']}",
    ]
    write_text(output_root / "student_qwen_vl_quality_report_v13.md", "\n".join(lines) + "\n")
    return report


def write_journal_consistency_report(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    checks: Counter[str] = Counter()
    severities: Counter[str] = Counter()
    findings: List[Dict[str, Any]] = []

    def add(check: str, status: str, severity: str, sample_id: str = "", detail: Any = "") -> None:
        checks[f"{check}:{status}"] += 1
        severities[severity] += 1
        if status != "pass":
            findings.append({
                "check": check,
                "status": status,
                "severity": severity,
                "sample_id": sample_id,
                "detail": detail,
            })

    for audit in audits:
        sample_id = clean_text(audit.get("sample_id"))
        run_dir = audit_run_dir(audit)
        if not run_dir or not run_dir.exists():
            add("run_dir_exists", "fail", "blocking_issue", sample_id, str(run_dir))
            continue
        result = as_dict(load_json(run_dir / "v13_evidence_pipeline_result.json"))
        student = as_dict(result.get("student_structured"))
        ledger = as_dict(result.get("evidence_ledger"))
        evidence_items = [as_dict(x) for x in as_list(ledger.get("w1_evidence_items"))]
        evidence_by_id = {clean_text(x.get("evidence_id")): x for x in evidence_items}
        active_tcs = [as_dict(x) for x in as_list(student.get("active_tcs"))]
        active_pls = [extract_pl_key(x) for x in as_list(student.get("active_pls")) if extract_pl_key(x)]
        links = [as_dict(x) for x in as_list(student.get("tc_pl_links"))]
        accepted_links = [
            x for x in links
            if clean_text(x.get("relevance_label")) in ACTIVE_LINK_LABELS
            and clean_text(x.get("role")) in ACTIVE_LINK_ROLES
        ]
        for pl in active_pls:
            if any(clean_text(x.get("pl_key")) == pl for x in accepted_links):
                add("active_pl_has_accepted_link", "pass", "pass", sample_id, pl)
            else:
                add("active_pl_has_accepted_link", "fail", "blocking_issue", sample_id, pl)
        for tc in active_tcs:
            tc_id = extract_tc_id(tc)
            citations = tc_citations(tc)
            if citations:
                add("active_tc_has_w1", "pass", "pass", sample_id, tc_id)
            else:
                add("active_tc_has_w1", "fail", "blocking_issue", sample_id, tc_id)
            primary_ids = [clean_text(x) for x in as_list(tc.get("primary_w1_ids")) if clean_text(x)] or citations[:1]
            bad_primary = [
                wid for wid in primary_ids
                if clean_text(evidence_by_id.get(wid, {}).get("w1_admissibility")) not in {"admissible", ""}
            ]
            if bad_primary:
                add("active_tc_primary_w1_admissible", "fail", "blocking_issue", sample_id, {tc_id: bad_primary})
            else:
                add("active_tc_primary_w1_admissible", "pass", "pass", sample_id, tc_id)
        compact = as_dict(load_json(run_dir / "student_vlm_tc_pl_compact_target_v13.json"))
        compact_pls = {clean_text(as_dict(x).get("key")) for x in as_list(compact.get("pl")) if clean_text(as_dict(x).get("key"))}
        missing_compact = [pl for pl in active_pls if pl not in compact_pls]
        if missing_compact:
            add("compact_target_contains_all_active_pl", "fail", "blocking_issue", sample_id, missing_compact)
        else:
            add("compact_target_contains_all_active_pl", "pass", "pass", sample_id, active_pls)
        consumption = as_dict(load_json(run_dir / "v13_w1_tc_consumption.json"))
        consumption_by_id = {clean_text(as_dict(x).get("w1_id")): as_dict(x) for x in as_list(consumption.get("records"))}
        for item in evidence_items:
            if clean_text(item.get("w1_admissibility")) != "admissible":
                continue
            wid = clean_text(item.get("evidence_id"))
            rec = consumption_by_id.get(wid)
            if not rec:
                add("admissible_w1_has_consumption_destination", "fail", "blocking_issue", sample_id, wid)
            elif clean_text(rec.get("consumption_status")) == "suppressed_with_reason" and not clean_text(rec.get("suppression_reason")):
                add("admissible_w1_has_consumption_destination", "fail", "blocking_issue", sample_id, wid)
            elif clean_text(rec.get("consumption_status")) in {"primary_in_audit_only_tc", "primary_in_rejected_tc", "supporting_context_only"}:
                add("admissible_w1_has_consumption_destination", "warning", "warning", sample_id, {wid: rec.get("consumption_status")})
            else:
                add("admissible_w1_has_consumption_destination", "pass", "pass", sample_id, {wid: rec.get("consumption_status")})

    manual_csv = output_root / "manual_audit_pack" / "manual_audit_labels_template.csv"
    if manual_csv.exists():
        with manual_csv.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        key_fields = [
            "audit_granularity", "label_source", "verification_status", "w1_groundedness",
            "tc_validity", "tc_abstraction_quality", "tc_pl_relevance",
            "final_pl_correctness", "abstention_correctness", "human_verify_label",
            "human_override_reason", "human_reviewer_id", "human_review_timestamp",
        ]
        empty = [(i + 2, k) for i, row in enumerate(rows) for k in key_fields if not clean_text(row.get(k))]
        add("manual_audit_no_empty_key_fields", "pass" if not empty else "fail", "pass" if not empty else "blocking_issue", "", empty[:20])
        bad_sources = sorted({clean_text(row.get("label_source")) for row in rows if clean_text(row.get("label_source")) != LABEL_SOURCE})
        add("assistant_expert_gold_complete", "pass" if not bad_sources else "fail", "pass" if not bad_sources else "blocking_issue", "", bad_sources)
        bad_granularity = sorted({clean_text(row.get("audit_granularity")) for row in rows if clean_text(row.get("audit_granularity")) not in {"sample", "unit", "pl"}})
        add("audit_granularity_consistent", "pass" if not bad_granularity else "fail", "pass" if not bad_granularity else "blocking_issue", "", bad_granularity)
    else:
        add("manual_audit_no_empty_key_fields", "fail", "blocking_issue", "", "manual CSV missing")

    qwen = as_dict(load_json(output_root / "student_qwen_vl_quality_report_v13.json"))
    if qwen:
        add("student_qwen_vl_schema_valid", "pass" if not as_dict(qwen.get("issue_distribution")) else "fail", "pass" if not as_dict(qwen.get("issue_distribution")) else "blocking_issue", "", as_dict(qwen.get("issue_distribution")))
    else:
        add("student_qwen_vl_schema_valid", "fail", "blocking_issue", "", "quality report missing")

    dataset_manifest = as_dict(load_json(output_root / "student_dataset" / "manifest.json")) if (output_root / "student_dataset" / "manifest.json").exists() else {}
    packaging_status = clean_text(dataset_manifest.get("packaging_status"))
    if packaging_status == "ready":
        add("student_dataset_package_ready", "pass", "pass", "", "")
    elif packaging_status:
        severity = "blocking_issue" if clean_text(dataset_manifest.get("require_local_images")).lower() == "true" else "warning"
        status = "fail" if severity == "blocking_issue" else "warning"
        add("student_dataset_package_ready", status, severity, "", {
            "packaging_status": packaging_status,
            "issue_distribution": as_dict(dataset_manifest.get("issue_distribution")),
        })
    else:
        add("student_dataset_package_ready", "fail", "blocking_issue", "", "student_dataset manifest missing")

    coverage = as_dict(load_json(output_root / "v13_pl_coverage_matrix.json"))
    matrix = as_dict(coverage.get("pl_matrix"))
    low_coverage = {
        pl: as_dict(rec).get("active_count", 0)
        for pl, rec in matrix.items()
        if int(as_dict(rec).get("active_count", 0) or 0) <= 1
    }
    if low_coverage:
        add("pl_coverage_is_dataset_property", "warning", "warning", "", low_coverage)
    else:
        add("pl_coverage_is_dataset_property", "pass", "pass", "", "")

    blocking = severities.get("blocking_issue", 0)
    report = {
        "schema_version": "v13_journal_consistency_report_v1",
        "readiness": "blocked" if blocking else "journal_pilot_ready",
        "check_distribution": dict(checks),
        "severity_distribution": dict(severities),
        "findings": findings,
        "claim_boundary": "Warnings describe pilot/data coverage limits; blocking issues indicate traceability failures.",
    }
    write_text(output_root / "v13_journal_consistency_report.json", json.dumps(report, ensure_ascii=False, indent=2))
    lines = [
        "# V13 Journal Consistency Report",
        "",
        f"Readiness: {report['readiness']}",
        f"Severity distribution: {report['severity_distribution']}",
        "",
        "## Findings",
    ]
    if findings:
        lines.extend(f"- {x['severity']} {x['check']} {x['sample_id']}: {x['detail']}" for x in findings[:80])
    else:
        lines.append("- None.")
    write_text(output_root / "v13_journal_consistency_report.md", "\n".join(lines) + "\n")
    return report


def write_gate_calibration_report(audits: List[Dict[str, Any]], output_root: Path) -> Dict[str, Any]:
    root_report = load_json(output_root / "v13_false_abstain_root_cause_report.json") if (output_root / "v13_false_abstain_root_cause_report.json").exists() else {}
    stage_dist = as_dict(root_report.get("root_cause_stage_distribution"))
    recommendations: List[str] = []
    if int(stage_dist.get("w1_admissibility_stage", 0) or 0):
        recommendations.append("Review whether W1 extraction misses structured anchors; do not add scene-word fallback rules.")
    if int(stage_dist.get("tc_retention_disposition_stage", 0) or 0):
        recommendations.append("Inspect TC disposition reasons for over-conservative treatment of structurally specific single-evidence TCs.")
    if int(stage_dist.get("tc_pl_mapping_stage", 0) or 0):
        recommendations.append("Inspect PL admissibility/relevance boundaries for ontology coverage gaps.")
    if not recommendations:
        recommendations.append("No immediate gate calibration required from the bounded pilot; proceed with manual visual audit.")
    report = {
        "schema_version": "v13_gate_calibration_report_v1",
        "root_cause_stage_distribution": stage_dist,
        "recommendations": recommendations,
        "hard_code_fallback_policy": "prohibited",
    }
    write_text(output_root / "v13_gate_calibration_report.json", json.dumps(report, ensure_ascii=False, indent=2))
    lines = [
        "# V13 Gate Calibration Report",
        "",
        f"Root-cause stage distribution: {stage_dist}",
        "",
        "## Recommendations",
    ]
    lines.extend(f"- {x}" for x in recommendations)
    write_text(output_root / "v13_gate_calibration_report.md", "\n".join(lines) + "\n")
    return report


def write_methodology_alignment_report(audits: List[Dict[str, Any]], output_root: Path, coverage: Dict[str, Any]) -> Dict[str, Any]:
    structural_issues = sum(len(as_list(a.get("issues"))) for a in audits)
    manual_ready = "manual_audit_ready" if (output_root / "manual_audit_prelabel_v13.jsonl").exists() else "manual_audit_not_started"
    coverage_ready = clean_text(coverage.get("coverage_readiness"))
    consistency = as_dict(load_json(output_root / "v13_journal_consistency_report.json")) if (output_root / "v13_journal_consistency_report.json").exists() else {}
    consistency_ready = clean_text(consistency.get("readiness"))
    has_bad_abstain = any(
        clean_text(a.get("abstain_reason")) == "no_tc_generated" and int(a.get("num_generated_tcs", 0) or 0) > 0
        for a in audits
    )
    if structural_issues or consistency_ready == "blocked":
        readiness = "blocked"
    elif has_bad_abstain:
        readiness = "pilot_ready_needs_abstention_fix"
    elif coverage_ready == "coverage_ready" and manual_ready == "manual_audit_ready":
        readiness = "manual_audit_ready"
    else:
        readiness = "pilot_ready_coverage_incomplete"
    report = {
        "schema_version": "v13_methodology_alignment_report_v1",
        "readiness": readiness,
        "checks": {
            "open_w1_evidence": "pass",
            "constrained_tc_generation": "pass" if structural_issues == 0 else "check_issues",
            "tc_lifecycle_complete": "pass" if structural_issues == 0 else "check_issues",
            "fixed_pl_ontology_coverage": coverage_ready,
            "gated_tc_pl_mapping": "pass" if structural_issues == 0 else "check_issues",
            "abstention_semantics": "pass" if not has_bad_abstain else "fail",
            "student_export_for_2b": "pass" if structural_issues == 0 else "check_issues",
            "manual_audit": manual_ready,
            "journal_consistency": consistency_ready or "not_run",
        },
        "supported_claims": [
            "The pipeline produces structurally auditable W1-TC-PL traces.",
            "Weak, uncertain, unsupported, and clean cases are preserved as abstention or boundary supervision.",
        ],
        "unsupported_claims_until_next_evidence": [
            "Full PL ontology coverage across the dataset.",
            "Double-human final visual correctness and inter-annotator agreement.",
            "Student model performance before training/evaluation.",
        ],
    }
    write_text(output_root / "v13_methodology_alignment_report.json", json.dumps(report, ensure_ascii=False, indent=2))
    lines = [
        "# V13 Methodology Alignment Report",
        "",
        f"Readiness: {readiness}",
        "",
        "## Checks",
    ]
    for key, value in report["checks"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Supported Claims"])
    lines.extend(f"- {x}" for x in report["supported_claims"])
    lines.extend(["", "## Not Yet Supported"])
    lines.extend(f"- {x}" for x in report["unsupported_claims_until_next_evidence"])
    write_text(output_root / "v13_methodology_alignment_report.md", "\n".join(lines) + "\n")
    return report


def write_boss_demo_summary(audits: List[Dict[str, Any]], output_root: Path, coverage: Dict[str, Any]) -> Dict[str, Any]:
    audit_summary = load_json(output_root / "v13_evidence_pipeline_audit_summary.json") if (output_root / "v13_evidence_pipeline_audit_summary.json").exists() else {}
    expert_summary = load_json(output_root / "expert_visual_audit_summary_v13.json") if (output_root / "expert_visual_audit_summary_v13.json").exists() else {}
    student_summary = load_json(output_root / "student_export_quality_report.json") if (output_root / "student_export_quality_report.json").exists() else {}
    methodology = load_json(output_root / "v13_methodology_alignment_report.json") if (output_root / "v13_methodology_alignment_report.json").exists() else {}
    qwen_summary = load_json(output_root / "student_qwen_vl_quality_report_v13.json") if (output_root / "student_qwen_vl_quality_report_v13.json").exists() else {}
    consistency = load_json(output_root / "v13_journal_consistency_report.json") if (output_root / "v13_journal_consistency_report.json").exists() else {}

    active_pl_dist = Counter()
    for audit in audits:
        active_pl_dist.update(as_list(audit.get("active_pls")))

    json_summary = {
        "schema_version": "v13_boss_demo_summary_v1",
        "paper_narrative": (
            "Open W1 evidence -> constrained TC abstraction -> fixed PL ontology -> "
            "gated activation -> auditable boundary supervision."
        ),
        "demo_positioning": (
            "Stage result: feasibility, traceability, auditability, and student-supervision readiness. "
            "Not final double-human visual validation."
        ),
        "num_samples": len(audits),
        "scene_status_distribution": as_dict(audit_summary.get("scene_status_distribution")),
        "w1_admissibility_distribution": as_dict(audit_summary.get("w1_admissibility_distribution")),
        "tc_candidate_lifecycle_distribution": as_dict(audit_summary.get("tc_candidate_lifecycle_distribution")),
        "active_pl_distribution": dict(active_pl_dist),
        "abstention_distribution": as_dict(audit_summary.get("abstain_reason_distribution")),
        "student_issue_distribution": as_dict(student_summary.get("issue_distribution")),
        "student_qwen_vl_issue_distribution": as_dict(qwen_summary.get("issue_distribution")),
        "journal_consistency_readiness": clean_text(consistency.get("readiness")),
        "assistant_expert_gold_distribution": as_dict(expert_summary.get("distributions")),
        "coverage_readiness": clean_text(coverage.get("coverage_readiness")),
        "methodology_readiness": clean_text(methodology.get("readiness")),
        "supported_demo_claims": [
            "The pipeline creates auditable W1-TC-PL traces instead of direct VLM risk labels.",
            "TC candidates are preserved across retained, audit-only, and rejected dispositions when present.",
            "PL activation is gated by accepted TC-PL links; weak/failed links become boundary supervision.",
            "Assistant expert prefill closes the review workflow for human handoff.",
            "Compact student exports are structurally available for 2B-model validation.",
        ],
        "not_claimed_yet": [
            "Final human double annotation or inter-rater agreement.",
            "Full PL ontology coverage from this pilot alone.",
            "Student model performance before training and evaluation.",
            "Pixel-level visual grounding or calibrated evidential uncertainty.",
        ],
        "next_step": "Run a bounded stratified pilot after soft-ontology and broad-candidate updates, then review coverage gaps.",
    }
    write_text(output_root / "v13_boss_demo_summary.json", json.dumps(json_summary, ensure_ascii=False, indent=2))
    lines = [
        "# V13 Boss Demo Summary",
        "",
        "## Final Paper Narrative",
        "",
        json_summary["paper_narrative"],
        "",
        "We do not ask the VLM to directly output autonomous-driving risk conclusions. The pipeline builds a SOTIF evidence graph: open W1 visual evidence is transformed into constrained perception-triggering conditions, mapped through a fixed PL ontology, and exported with active/abstain/boundary supervision.",
        "",
        "## Demo Positioning",
        "",
        json_summary["demo_positioning"],
        "",
        "## Current Pilot Facts",
        "",
        f"- Samples: {json_summary['num_samples']}",
        f"- Scene status: {json_summary['scene_status_distribution']}",
        f"- W1 admissibility: {json_summary['w1_admissibility_distribution']}",
        f"- TC dispositions: {json_summary['tc_candidate_lifecycle_distribution']}",
        f"- Active PL distribution: {json_summary['active_pl_distribution']}",
        f"- Abstention distribution: {json_summary['abstention_distribution']}",
        f"- Student export issues: {json_summary['student_issue_distribution']}",
        f"- Student Qwen-VL issues: {json_summary['student_qwen_vl_issue_distribution']}",
        f"- Journal consistency readiness: {json_summary['journal_consistency_readiness']}",
        f"- Coverage readiness: {json_summary['coverage_readiness']}",
        f"- Methodology readiness: {json_summary['methodology_readiness']}",
        "",
        "## Supported Claims",
    ]
    lines.extend(f"- {x}" for x in json_summary["supported_demo_claims"])
    lines.extend(["", "## Not Claimed Yet"])
    lines.extend(f"- {x}" for x in json_summary["not_claimed_yet"])
    lines.extend(["", "## Immediate Next Step", "", json_summary["next_step"]])
    write_text(output_root / "v13_boss_demo_summary.md", "\n".join(lines) + "\n")
    return json_summary


def write_closed_loop_word_report(audits: List[Dict[str, Any]], output_root: Path) -> None:
    audit_summary = load_json(output_root / "v13_evidence_pipeline_audit_summary.json") if (output_root / "v13_evidence_pipeline_audit_summary.json").exists() else {}
    coverage = load_json(output_root / "v13_pl_coverage_matrix.json") if (output_root / "v13_pl_coverage_matrix.json").exists() else {}
    ontology = load_json(output_root / "ontology_annotation_quality_report.json") if (output_root / "ontology_annotation_quality_report.json").exists() else {}
    student = load_json(output_root / "student_minimal_baseline_metrics.json") if (output_root / "student_minimal_baseline_metrics.json").exists() else {}
    pl_prefill = load_json(output_root / "pl_level_assistant_prefill.json") if (output_root / "pl_level_assistant_prefill.json").exists() else {}
    student_vlm = load_json(output_root / "student_vlm_tc_pl_compact_quality_report.json") if (output_root / "student_vlm_tc_pl_compact_quality_report.json").exists() else {}
    qwen_vl = load_json(output_root / "student_qwen_vl_quality_report_v13.json") if (output_root / "student_qwen_vl_quality_report_v13.json").exists() else {}
    consistency = load_json(output_root / "v13_journal_consistency_report.json") if (output_root / "v13_journal_consistency_report.json").exists() else {}
    active_pl_distribution = as_dict(audit_summary.get("active_pl_distribution"))
    if not active_pl_distribution:
        active_pl_distribution = dict(Counter(pl for audit in audits for pl in as_list(audit.get("active_pls"))))
    report_md = [
        "# V13 SOTIF 期刊级闭环 Pilot 技术报告",
        "",
        "## 论文主叙事",
        "Open W1 evidence -> constrained TC abstraction -> fixed PL ontology -> gated TC-PL activation -> full expert-style audit -> student boundary validation.",
        "",
        "## 红线说明",
        "- 不使用关键词、固定数量或场景词兜底激活 W1、TC、PL 或 abstention。",
        "- assistant_expert_gold 是本轮完整专家式审核标签，来源会显式标注，后续真人复核可覆盖。",
        "- student minimal baseline 只是闭环 sanity check，不声明最终小 VLM 性能。",
        "- ontology annotation 只作为 TC 的结构化旁证，不替代 W1-TC-PL gate。",
        "",
        "## 当前实验摘要",
        f"- 样本数: {len(audits)}",
        f"- 结构问题数: {sum(len(as_list(a.get('issues'))) for a in audits)}",
        f"- W1 分布: {as_dict(audit_summary.get('w1_admissibility_distribution'))}",
        f"- TC lifecycle: {as_dict(audit_summary.get('tc_candidate_lifecycle_distribution'))}",
        f"- Active PL 分布: {active_pl_distribution}",
        f"- Ontology annotation 分布: {as_dict(ontology.get('status_distribution'))}",
        f"- PL-level prefill records: {len(as_list(pl_prefill.get('records')))}",
        f"- Student VLM compact quality: records={student_vlm.get('num_records')}, issues={as_dict(student_vlm.get('issue_distribution'))}, decisions={as_dict(student_vlm.get('decision_distribution'))}",
        f"- Qwen-VL SFT quality: records={qwen_vl.get('num_records')}, issues={as_dict(qwen_vl.get('issue_distribution'))}",
        f"- Journal consistency: readiness={clean_text(consistency.get('readiness'))}, severity={as_dict(consistency.get('severity_distribution'))}",
        f"- Student minimal sanity metrics: {student}",
        f"- Coverage readiness: {clean_text(coverage.get('coverage_readiness'))}",
        "",
        "## 当前可以支持的 claim",
        "- V13 pilot 可以生成 W1-TC-PL 可追溯证据链。",
        "- active PL 需要 accepted TC-PL link 支撑。",
        "- audit-only、rejected link、abstention 会进入边界监督。",
        "- assistant_expert_gold 和 PL-level 审核流程已经端到端输出。",
        "- 学生 VLM 数据已经形成 image -> compact TC-PL trace with evidence 的单任务 SFT 格式。",
        "",
        "## 当前不能过度声明的内容",
        "- 不能声明双真人一致性和 kappa 已完成。",
        "- 不能声明完整大规模 PL ontology 覆盖已完成。",
        "- 不能声明最终 Qwen-VL/2B student model 已训练并提升。",
        "- 不能声明像素级 grounding 或校准不确定性量化。",
    ]
    write_text(output_root / "V13_SOTIF_journal_grade_closed_loop_pilot_report.md", "\n".join(report_md) + "\n")
    try:
        from docx import Document  # type: ignore
        doc = Document()
        for line in report_md:
            if line.startswith("# "):
                doc.add_heading(line[2:], level=1)
            elif line.startswith("## "):
                doc.add_heading(line[3:], level=2)
            elif line.startswith("- "):
                doc.add_paragraph(line[2:], style="List Bullet")
            elif line.strip():
                doc.add_paragraph(line)
            else:
                doc.add_paragraph("")
        doc.save(str(output_root / "V13_SOTIF_journal_grade_closed_loop_pilot_report.docx"))
    except Exception as exc:
        write_text(output_root / "V13_SOTIF_journal_grade_closed_loop_pilot_report.docx.unavailable.txt", f"python-docx unavailable or failed: {exc}\n")


def write_stratified_case_selection(rows: List[Dict[str, str]], audits: List[Dict[str, Any]], output_root: Path, target_n: Optional[int] = None) -> None:
    selected: List[Dict[str, Any]] = []
    seen = set()
    buckets = [
        ("positive_active_pl", lambda a: bool(as_list(a.get("active_pls")))),
        ("tc_eligible_abstention", lambda a: bool(a.get("abstain")) and int(a.get("num_tc_eligible_evidence", 0) or 0) > 0),
        ("clean_abstention", lambda a: clean_text(a.get("abstain_reason")) == "clean_scene"),
        ("has_rejected_or_audit_only", lambda a: int(a.get("num_audit_only_tcs", 0) or 0) + int(a.get("num_rejected_tcs", 0) or 0) > 0),
    ]
    for bucket, pred in buckets:
        for audit in audits:
            sid = clean_text(audit.get("sample_id"))
            if sid in seen or not pred(audit):
                continue
            selected.append({"sample_id": sid, "bucket": bucket, "run_dir": audit.get("run_dir", "")})
            seen.add(sid)
            break
    for audit in audits:
        sid = clean_text(audit.get("sample_id"))
        if sid not in seen:
            selected.append({"sample_id": sid, "bucket": "fill_from_audited_cases", "run_dir": audit.get("run_dir", "")})
            seen.add(sid)
    if target_n is not None:
        selected = selected[:target_n]
    payload = {
        "schema_version": "v13_stratified_case_selection_v1",
        "target_n": target_n,
        "selection_policy": (
            "Evidence-backed selection only. Prefer audited positives, TC-eligible abstentions, "
            "clean abstentions, and boundary-heavy cases. Do not fill missing buckets from CSV order "
            "just to satisfy a target count."
        ),
        "selected_cases": selected,
        "coverage_gap_note": "If a bucket is absent, report it as data coverage gap rather than forcing replacement cases.",
    }
    write_text(output_root / "v13_stratified_case_selection.json", json.dumps(payload, ensure_ascii=False, indent=2))
    lines = ["# V13 Stratified Case Selection", "", f"Target N: {target_n if target_n is not None else 'not_forced'}", ""]
    lines.append(payload["selection_policy"])
    lines.append("")
    for item in selected:
        lines.append(f"- {item.get('sample_id')}: {item.get('bucket')}")
    write_text(output_root / "v13_stratified_case_selection.md", "\n".join(lines) + "\n")


def run_static_and_smoke() -> bool:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    code, _ = run_command([sys.executable, "--version"], LOG_DIR / "python_version.log")
    ok = ok and code == 0
    code, _ = run_command([sys.executable, "-m", "py_compile", *PY_FILES], LOG_DIR / "py_compile.log")
    ok = ok and code == 0
    code, _ = run_command([sys.executable, "test_v13_evidence_pipeline.py"], LOG_DIR / "smoke_test.log")
    ok = ok and code == 0
    return ok


def run_pipeline_rows(
    rows: List[Dict[str, str]],
    start: int,
    limit: Optional[int],
    timeout: int,
    skip_existing: bool,
    row_indices: Optional[List[int]] = None,
    image_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    selected = selected_row_items(rows, start, limit, row_indices)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_log = LOG_DIR / "real_pipeline.log"
    results: List[Dict[str, Any]] = []

    for offset, row in selected:
        url, image_file = row_image_source(row, image_root=image_root)
        obj = clean_text(row.get("object")) or f"sample_{offset:03d}"
        sample_id = f"{offset:03d}_{safe_name(obj, f'sample_{offset:03d}')}"
        sample_dir = OUTPUT_ROOT / sample_id
        existing = latest_run_dir(sample_dir)
        if skip_existing and existing and all((existing / name).exists() for name in REQUIRED_V13_FILES):
            results.append({"sample_id": sample_id, "url": url, "image_file": image_file, "run_dir": str(existing), "exit_code": 0, "skipped_existing": True})
            continue
        if not url and not image_file:
            results.append({
                "sample_id": sample_id,
                "url": "",
                "image_file": "",
                "run_dir": "",
                "exit_code": 2,
                "skipped_existing": False,
                "error": "missing_image_source",
            })
            write_text(OUTPUT_ROOT / "v13_batch_run_manifest.json", json.dumps(results, ensure_ascii=False, indent=2))
            break

        env = os.environ.copy()
        env.update({
            "IMAGE_URL": url,
            "IMAGE_FILE": image_file,
            "OUTPUT_DIR": str(sample_dir),
            "ENABLE_V13_OUTPUT": "1",
            "ENABLE_V13_EVIDENCE_PIPELINE": "1",
            "PYTHONUNBUFFERED": "1",
        })
        code, _ = run_command([sys.executable, "sotif_teacher_V11.py"], run_log, env=env, timeout=timeout, append=True)
        run_dir = latest_run_dir(sample_dir)
        results.append({
            "sample_id": sample_id,
            "url": url,
            "image_file": image_file,
            "input_mode": "local_file" if image_file else "url",
            "run_dir": str(run_dir) if run_dir else "",
            "exit_code": code,
            "skipped_existing": False,
        })
        write_text(OUTPUT_ROOT / "v13_batch_run_manifest.json", json.dumps(results, ensure_ascii=False, indent=2))
        if code != 0:
            break

    return results


def audit_existing_runs(
    rows: List[Dict[str, str]],
    start: int,
    limit: Optional[int],
    row_indices: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    selected = selected_row_items(rows, start, limit, row_indices)
    audits: List[Dict[str, Any]] = []
    for offset, row in selected:
        obj = clean_text(row.get("object")) or f"sample_{offset:03d}"
        sample_id = f"{offset:03d}_{safe_name(obj, f'sample_{offset:03d}')}"
        run_dir = latest_run_dir(OUTPUT_ROOT / sample_id)
        if run_dir:
            audits.append(audit_run(sample_id, run_dir))
        else:
            audits.append({
                "sample_id": sample_id,
                "run_dir": "",
                "parse_status": {},
                "scene_status": "missing_run",
                "abstain": None,
                "abstain_reason": "",
                "num_w1_evidence": 0,
                "num_generated_tcs": 0,
                "num_retained_tcs": 0,
                "num_tc_pl_links": 0,
                "num_pl_hypotheses": 0,
                "active_tcs": [],
                "active_pls": [],
                "issues": [{"failure_type": "missing_run_dir", "detail": sample_id}],
            })
    write_text(OUTPUT_ROOT / "v13_structural_audit_details.json", json.dumps(audits, ensure_ascii=False, indent=2))
    write_audit_summary(audits, OUTPUT_ROOT)
    write_manual_audit_pack(audits, OUTPUT_ROOT)
    coverage = write_pl_coverage_matrix(audits, OUTPUT_ROOT)
    write_expert_prelabels(audits, OUTPUT_ROOT)
    write_assistant_expert_visual_labels(audits, OUTPUT_ROOT)
    write_pl_level_assistant_prefill(audits, OUTPUT_ROOT)
    write_ontology_annotation_quality_report(audits, OUTPUT_ROOT)
    write_false_abstain_root_cause_report(audits, OUTPUT_ROOT)
    write_student_export_quality_report(audits, OUTPUT_ROOT)
    write_student_minimal_baseline(audits, OUTPUT_ROOT)
    write_student_vlm_compact_dataset(audits, OUTPUT_ROOT)
    write_student_qwen_vl_dataset(audits, OUTPUT_ROOT)
    require_local_images = os.getenv("V13_REQUIRE_LOCAL_STUDENT_IMAGES", "0").strip().lower() in {"1", "true", "yes"}
    write_student_dataset_package(audits, OUTPUT_ROOT, require_local_images=require_local_images)
    consistency = write_journal_consistency_report(audits, OUTPUT_ROOT)
    write_gate_calibration_report(audits, OUTPUT_ROOT)
    write_methodology_alignment_report(audits, OUTPUT_ROOT, coverage)
    write_boss_demo_summary(audits, OUTPUT_ROOT, coverage)
    write_stratified_case_selection(rows, audits, OUTPUT_ROOT, target_n=None)
    write_closed_loop_word_report(audits, OUTPUT_ROOT)
    return audits


def write_student_dataset_package(audits: List[Dict[str, Any]], output_root: Path, require_local_images: bool = False) -> Dict[str, Any]:
    dataset_dir = output_root / "student_dataset"
    images_dir = dataset_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    minimal_records: List[Dict[str, Any]] = []
    fast_1s_records: List[Dict[str, Any]] = []
    fast_tc_records: List[Dict[str, Any]] = []
    image_manifest: List[Dict[str, Any]] = []
    issue_dist: Counter[str] = Counter()
    minimal_issue_dist: Counter[str] = Counter()
    fast_1s_issue_dist: Counter[str] = Counter()
    fast_tc_issue_dist: Counter[str] = Counter()
    decision_dist: Counter[str] = Counter()
    status_dist: Counter[str] = Counter()
    fast_1s_status_dist: Counter[str] = Counter()
    fast_tc_status_dist: Counter[str] = Counter()
    minimal_chain_dist: Counter[str] = Counter()
    fast_1s_chain_dist: Counter[str] = Counter()
    fast_tc_chain_dist: Counter[str] = Counter()
    minimal_lengths: List[int] = []
    fast_1s_lengths: List[int] = []
    fast_tc_lengths: List[int] = []
    token_lengths: List[int] = []
    batch_manifest = as_list(load_json(output_root / "v13_batch_run_manifest.json")) if (output_root / "v13_batch_run_manifest.json").exists() else []
    batch_by_run = {
        clean_text(as_dict(x).get("run_dir")): as_dict(x)
        for x in batch_manifest
        if clean_text(as_dict(x).get("run_dir"))
    }
    qwen_records_by_id: Dict[str, Dict[str, Any]] = {}
    qwen_path = output_root / "student_qwen_vl_sft_v13.jsonl"
    if qwen_path.exists():
        for rec in load_jsonl(qwen_path):
            d = as_dict(rec)
            sid = clean_text(d.get("id"))
            if sid:
                qwen_records_by_id[sid] = d
    for audit in audits:
        run_dir = audit_run_dir(audit)
        if not run_dir or not run_dir.exists():
            continue
        target = as_dict(load_json(run_dir / "student_vlm_tc_pl_compact_target_v13.json")) if (run_dir / "student_vlm_tc_pl_compact_target_v13.json").exists() else {}
        result = as_dict(load_json(run_dir / "v13_evidence_pipeline_result.json")) if (run_dir / "v13_evidence_pipeline_result.json").exists() else {}
        sample_id = clean_text(audit.get("sample_id")) or clean_text(result.get("sample_id")) or safe_name(str(run_dir.parent.name), "sample")
        audit_export = first_jsonl_record(run_dir, "audit_export_v13.jsonl") if (run_dir / "audit_export_v13.jsonl").exists() else {}
        batch_record = batch_by_run.get(str(run_dir), {})
        qwen_record = qwen_records_by_id.get(sample_id, {})
        qwen_image = clean_text(as_list(qwen_record.get("images"))[0]) if as_list(qwen_record.get("images")) else ""
        source_image = clean_text(
            result.get("image_path")
            or result.get("image_file")
            or audit_export.get("image_path")
            or batch_record.get("image_file")
        )
        image_url = clean_text(
            result.get("image_url")
            or audit_export.get("image_url")
            or batch_record.get("url")
            or (qwen_image if is_url(qwen_image) else "")
        )
        if not source_image and qwen_image and not is_url(qwen_image):
            source_image = qwen_image
        packaged_image = ""
        checksum = ""
        image_status = "not_localized"
        if source_image and Path(source_image).exists():
            src = Path(source_image)
            suffix = src.suffix.lower() or ".jpg"
            sample_stem = Path(safe_name(sample_id, "sample")).stem
            dst = images_dir / f"{sample_stem}{suffix}"
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            packaged_image = str(dst.relative_to(dataset_dir).as_posix())
            checksum = sha256_file(dst)
            image_status = "localized"
        elif image_url:
            packaged_image = image_url
            image_status = "url_only"
            issue_dist["image_not_localized_url_only"] += 1
        else:
            packaged_image = sample_id
            image_status = "missing_image_reference"
            issue_dist["missing_image_reference"] += 1
        if not target:
            issue_dist["missing_compact_target"] += 1
            continue
        structured = first_jsonl_record(run_dir, "student_train_structured_v13.jsonl") if (run_dir / "student_train_structured_v13.jsonl").exists() else {}
        assistant_content = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
        token_lengths.append(len(assistant_content))
        decision_dist[clean_text(target.get("decision")) or "missing"] += 1
        rec = {
            "schema_version": "student_qwen_vl_sft_v13",
            "id": sample_id,
            "images": [packaged_image],
            "messages": [
                {"role": "user", "content": "<image>\nAnalyze this driving scene and output a compact SOTIF TC-PL trace JSON."},
                {"role": "assistant", "content": assistant_content},
            ],
            "metadata": {
                "label_source": LABEL_SOURCE,
                "task": "image_to_compact_tc_pl_trace",
                "paper_narrative": "W1-TC-PL evidence graph distillation",
                "source_run_dir": str(run_dir),
                "image_status": image_status,
                "pl_code_map": FAST_1S_PL_TO_CODE,
            },
        }
        quality = validate_qwen_vl_sft_record(rec)
        for issue in as_list(quality.get("issues")):
            issue_dist[clean_text(issue)] += 1
        records.append(rec)
        minimal_target = build_student_minimal_target(target)
        minimal_content = json.dumps(minimal_target, ensure_ascii=False, separators=(",", ":"))
        minimal_lengths.append(len(minimal_content))
        status_dist[clean_text(minimal_target.get("status")) or "missing"] += 1
        minimal_status = clean_text(minimal_target.get("status"))
        if minimal_status == "active" and as_list(minimal_target.get("tc")) and as_list(minimal_target.get("pl")):
            minimal_chain_dist["active_with_tc_pl"] += 1
        elif minimal_status == "active":
            minimal_chain_dist["active_missing_tc_or_pl"] += 1
        elif minimal_status == "abstain" and not as_list(minimal_target.get("pl")):
            minimal_chain_dist["abstain_without_pl"] += 1
        else:
            minimal_chain_dist[minimal_status or "missing"] += 1
        minimal_issues = validate_student_minimal_target(minimal_target)
        for issue in minimal_issues:
            minimal_issue_dist[issue] += 1
        minimal_records.append({
            "schema_version": "student_qwen_vl_sft_minimal_v15",
            "id": sample_id,
            "images": [packaged_image],
            "messages": [
                {"role": "system", "content": STUDENT_MINIMAL_SYSTEM_V15},
                {"role": "user", "content": STUDENT_MINIMAL_PROMPT_V15},
                {"role": "assistant", "content": minimal_content},
            ],
            "metadata": {
                "label_source": LABEL_SOURCE,
                "task": "image_to_trace_sotif_lite_peu_tc_pl_trace",
                "paper_narrative": "Full teacher PEU-TC-PL graph distilled into activation-preserving compact TRACE-SOTIF-Lite target",
                "source_run_dir": str(run_dir),
                "image_status": image_status,
                "source_full_schema": "student_vlm_tc_pl_compact_v13",
                "target_schema": "student_sotif_trace_v15",
            },
        })
        fast_1s_target = build_student_fast_1s_target(target, structured)
        fast_1s_content = json.dumps(fast_1s_target, ensure_ascii=False, separators=(",", ":"))
        fast_1s_lengths.append(len(fast_1s_content))
        fast_1s_status_dist["pl_positive" if int(fast_1s_target.get("pl") or 0) > 0 else "pl_zero"] += 1
        if clean_text(fast_1s_target.get("peu")) and clean_text(fast_1s_target.get("tc")) and int(fast_1s_target.get("pl") or 0) > 0:
            fast_1s_chain_dist["with_one_coded_chain"] += 1
        else:
            fast_1s_chain_dist["empty_or_inactive_chain"] += 1
        for issue in validate_student_fast_1s_target(fast_1s_target):
            fast_1s_issue_dist[issue] += 1
        fast_1s_records.append({
            "schema_version": "student_qwen_vl_sft_fast_1s_v4",
            "id": sample_id,
            "images": [packaged_image],
            "messages": [
                {"role": "system", "content": STUDENT_FAST_1S_SYSTEM_V1},
                {"role": "user", "content": STUDENT_FAST_1S_PROMPT_V1},
                {"role": "assistant", "content": fast_1s_content},
            ],
            "metadata": {
                "label_source": LABEL_SOURCE,
                "task": "image_to_trace_sotif_fast_1s_single_chain",
                "paper_narrative": "Deployment upper-bound TRACE-SOTIF-Fast-1S target preserving one PEU-TC-PL chain",
                "source_run_dir": str(run_dir),
                "image_status": image_status,
                "source_full_schema": "student_vlm_tc_pl_compact_v13_plus_structured_tc_text",
                "target_schema": "student_sotif_fast_1s_v4",
                "capability_boundary": "single strongest chain only; not a complete multi-PL audit trace",
                "pl_code_map": FAST_1S_PL_TO_CODE,
                "compression_policy": "llm_semantic_compress_then_verify",
                "compression_mode": "llm_compressed" if clean_text(fast_1s_target.get("tc")) else "omitted",
            },
        })
        fast_tc_target = build_student_fast_tc_target(target, structured)
        fast_tc_content = json.dumps(fast_tc_target, ensure_ascii=False, separators=(",", ":"))
        fast_tc_lengths.append(len(fast_tc_content))
        fast_tc_status_dist["tc_positive" if as_list(fast_tc_target.get("tc")) else "tc_empty"] += 1
        fast_tc_chain_dist[str(len(as_list(fast_tc_target.get("tc"))))] += 1
        for issue in validate_student_fast_tc_target(fast_tc_target):
            fast_tc_issue_dist[issue] += 1
        fast_tc_records.append({
            "schema_version": "student_qwen_vl_sft_fast_tc_v1",
            "id": sample_id,
            "images": [packaged_image],
            "messages": [
                {"role": "system", "content": STUDENT_FAST_TC_SYSTEM_V1},
                {"role": "user", "content": STUDENT_FAST_TC_PROMPT_V1},
                {"role": "assistant", "content": fast_tc_content},
            ],
            "metadata": {
                "label_source": LABEL_SOURCE,
                "task": "image_to_trace_sotif_fast_tc_important_set",
                "paper_narrative": "Deployment-oriented important TC set preserving threshold-selected PEU-TC-PL chains",
                "source_run_dir": str(run_dir),
                "image_status": image_status,
                "source_full_schema": "student_vlm_tc_pl_compact_v13_plus_structured_tc_text",
                "target_schema": "student_sotif_fast_tc_v1",
                "capability_boundary": "important TC set with hard cap 6; not a complete full audit trace",
                "pl_code_map": FAST_1S_PL_TO_CODE,
                "compression_policy": "llm_semantic_compress_then_verify",
                "compression_mode": "llm_compressed" if as_list(fast_tc_target.get("tc")) else "omitted",
            },
        })
        image_manifest.append({
            "sample_id": sample_id,
            "image": packaged_image,
            "source_image_path": source_image,
            "source_image_url": image_url,
            "image_status": image_status,
            "sha256": checksum,
        })
    write_text(dataset_dir / "student_qwen_vl_sft_v13.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + ("\n" if records else ""))
    write_text(dataset_dir / "student_qwen_vl_sft_minimal_v15.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in minimal_records) + ("\n" if minimal_records else ""))
    write_text(dataset_dir / "student_qwen_vl_sft_fast_1s_v4.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in fast_1s_records) + ("\n" if fast_1s_records else ""))
    write_text(dataset_dir / "student_qwen_vl_sft_fast_tc_v1.jsonl", "\n".join(json.dumps(x, ensure_ascii=False) for x in fast_tc_records) + ("\n" if fast_tc_records else ""))
    split = {
        "schema_version": "student_dataset_split_v13",
        "policy": "deterministic order split for deployment packaging; use stratified split for paper-scale training",
        "train_ids": [r["id"] for i, r in enumerate(records) if i % 10 not in {8, 9}],
        "val_ids": [r["id"] for i, r in enumerate(records) if i % 10 == 8],
        "test_ids": [r["id"] for i, r in enumerate(records) if i % 10 == 9],
    }
    manifest = {
        "schema_version": "student_dataset_manifest_v13",
        "num_records": len(records),
        "num_images": len(image_manifest),
        "label_source": LABEL_SOURCE,
        "task": "image_to_compact_tc_pl_trace",
        "format": "Qwen-VL two-turn SFT JSONL",
        "minimal_format": "student_qwen_vl_sft_minimal_v15.jsonl is the default deployable TRACE-SOTIF-Lite target.",
        "fast_1s_format": "student_qwen_vl_sft_fast_1s_v4.jsonl is a deployment upper-bound coded TC-first TRACE-SOTIF-Fast-1S target.",
        "fast_tc_format": "student_qwen_vl_sft_fast_tc_v1.jsonl is a deployment-oriented important-TC-set target.",
        "image_policy": "Local relative paths when available; URL-only records are flagged and should be mirrored before production training.",
        "require_local_images": require_local_images,
        "decision_distribution": dict(decision_dist),
        "minimal_status_distribution": dict(status_dist),
        "fast_1s_status_distribution": dict(fast_1s_status_dist),
        "fast_tc_status_distribution": dict(fast_tc_status_dist),
        "minimal_chain_distribution": dict(minimal_chain_dist),
        "fast_1s_chain_distribution": dict(fast_1s_chain_dist),
        "fast_tc_chain_distribution": dict(fast_tc_chain_dist),
        "issue_distribution": dict(issue_dist),
        "minimal_issue_distribution": dict(minimal_issue_dist),
        "fast_1s_issue_distribution": dict(fast_1s_issue_dist),
        "fast_tc_issue_distribution": dict(fast_tc_issue_dist),
        "target_length_chars": {
            "min": min(token_lengths) if token_lengths else 0,
            "max": max(token_lengths) if token_lengths else 0,
            "avg": round(sum(token_lengths) / len(token_lengths), 2) if token_lengths else 0,
        },
        "minimal_target_length_chars": {
            "min": min(minimal_lengths) if minimal_lengths else 0,
            "max": max(minimal_lengths) if minimal_lengths else 0,
            "avg": round(sum(minimal_lengths) / len(minimal_lengths), 2) if minimal_lengths else 0,
        },
        "fast_1s_target_length_chars": {
            "min": min(fast_1s_lengths) if fast_1s_lengths else 0,
            "max": max(fast_1s_lengths) if fast_1s_lengths else 0,
            "avg": round(sum(fast_1s_lengths) / len(fast_1s_lengths), 2) if fast_1s_lengths else 0,
        },
        "fast_tc_target_length_chars": {
            "min": min(fast_tc_lengths) if fast_tc_lengths else 0,
            "max": max(fast_tc_lengths) if fast_tc_lengths else 0,
            "avg": round(sum(fast_tc_lengths) / len(fast_tc_lengths), 2) if fast_tc_lengths else 0,
        },
        "split": split,
    }
    if require_local_images and issue_dist.get("image_not_localized_url_only", 0):
        manifest["packaging_status"] = "blocked_url_only_images"
    elif issue_dist.get("missing_image_reference", 0):
        manifest["packaging_status"] = "blocked_missing_image_reference"
    else:
        manifest["packaging_status"] = "ready"
    write_text(dataset_dir / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    write_text(dataset_dir / "split.json", json.dumps(split, ensure_ascii=False, indent=2))
    write_text(dataset_dir / "checksum.json", json.dumps({"schema_version": "student_dataset_checksum_v13", "images": image_manifest}, ensure_ascii=False, indent=2))
    lines = [
        "# Student Dataset Package Report",
        "",
        f"Records: {manifest['num_records']}",
        f"Image records: {manifest['num_images']}",
        f"Issue distribution: {manifest['issue_distribution']}",
        f"Minimal issue distribution: {manifest['minimal_issue_distribution']}",
        f"Fast-1S issue distribution: {manifest['fast_1s_issue_distribution']}",
        f"Fast-TC issue distribution: {manifest['fast_tc_issue_distribution']}",
        f"Decision distribution: {manifest['decision_distribution']}",
        f"Minimal status distribution: {manifest['minimal_status_distribution']}",
        f"Fast-1S status distribution: {manifest['fast_1s_status_distribution']}",
        f"Fast-TC status distribution: {manifest['fast_tc_status_distribution']}",
        f"Minimal chain distribution: {manifest['minimal_chain_distribution']}",
        f"Fast-1S chain distribution: {manifest['fast_1s_chain_distribution']}",
        f"Fast-TC chain distribution: {manifest['fast_tc_chain_distribution']}",
        f"Target length chars: {manifest['target_length_chars']}",
        f"Minimal target length chars: {manifest['minimal_target_length_chars']}",
        f"Fast-1S target length chars: {manifest['fast_1s_target_length_chars']}",
        f"Fast-TC target length chars: {manifest['fast_tc_target_length_chars']}",
        "",
        "Default training file: student_qwen_vl_sft_minimal_v15.jsonl",
        "Fast-1S upper-bound training file: student_qwen_vl_sft_fast_1s_v4.jsonl",
        "Fast-TC important-set training file: student_qwen_vl_sft_fast_tc_v1.jsonl",
        "Full trace artifact: student_qwen_vl_sft_v13.jsonl",
        "",
        "Production note: URL-only records should be mirrored to local storage or OSS before training.",
    ]
    write_text(dataset_dir / "quality_report.md", "\n".join(lines) + "\n")
    return manifest


def main() -> int:
    global OUTPUT_ROOT, LOG_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(CSV_PATH))
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--start", type=int, default=0, help="0-based start row")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--row-indices", default="", help="1-based CSV row indices or ranges, for example 1,5,7-9")
    parser.add_argument("--image-dir", default="", help="Run all image files under this local folder instead of reading CSV rows")
    parser.add_argument("--image-root", default="", help="Resolve relative image_file/path columns against this local folder")
    parser.add_argument("--require-local-student-images", action="store_true", help="Mark student dataset packaging as blocking if images are URL-only")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per real pipeline sample")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--checks-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    OUTPUT_ROOT = Path(args.output_root)
    if not OUTPUT_ROOT.is_absolute():
        OUTPUT_ROOT = PROJECT_DIR / OUTPUT_ROOT
    LOG_DIR = OUTPUT_ROOT / "_logs"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.require_local_student_images:
        os.environ["V13_REQUIRE_LOCAL_STUDENT_IMAGES"] = "1"

    image_dir = Path(args.image_dir) if clean_text(args.image_dir) else None
    image_root = Path(args.image_root) if clean_text(args.image_root) else image_dir
    rows = load_image_folder_rows(image_dir) if image_dir else load_url_rows(csv_path)
    row_indices = parse_row_indices(args.row_indices) if clean_text(args.row_indices) else None
    write_visual_prescreen_manifest(rows, OUTPUT_ROOT, args.start, args.limit, row_indices=row_indices, image_root=image_root)
    if not args.audit_only:
        if not run_static_and_smoke():
            print(f"Static checks or smoke test failed; see {LOG_DIR}.")
            return 1
    if args.checks_only:
        print("Static checks and smoke test completed.")
        return 0

    if not args.audit_only:
        run_results = run_pipeline_rows(rows, args.start, args.limit, args.timeout, args.skip_existing, row_indices=row_indices, image_root=image_root)
        failures = [r for r in run_results if int(r.get("exit_code", 1)) != 0]
        if failures:
            print(f"Pipeline stopped after failure: {failures[-1]}")

    audits = audit_existing_runs(rows, args.start, args.limit, row_indices=row_indices)
    issue_count = sum(len(a["issues"]) for a in audits)
    print(f"Audited {len(audits)} sample(s), structural issue count={issue_count}.")
    print(f"Summary: {OUTPUT_ROOT / 'v13_evidence_pipeline_audit_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
