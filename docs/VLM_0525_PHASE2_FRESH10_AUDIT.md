# VLM-0525 Phase 2 Fresh-10 Audit

Output root: `output_v13_fresh10_phase2_skill_v1`

Date: 2026-06-03

## Purpose

Phase 2 verifies the latest SOTIF-VLM methodology lock and student TC
compression change on a fresh 10-case run. The main regression target is:

- no structural failure;
- no destructive TC truncation;
- no dropped active PL in student target;
- no early dropping of salient, image-distinct TCs merely because PL coverage
  is already satisfied;
- no Python semantic hardcoding or keyword fallback.

## Code/Method Changes Covered

- Added project methodology skill:
  `skills/sotif-vlm-methodology/SKILL.md`
- Added method lock:
  `docs/SOTIF_VLM_METHODOLOGY_LOCK.md`
- Student selector now respects LLM `student_keep=true` for salient distinct
  TCs within the 3-TC budget, even when PL coverage overlaps.
- ISO review contract feedback now explicitly handles duplicate source IDs and
  empty placeholder reviewed records.
- W1 eligibility review now emphasizes visible occlusion/screening relations:
  a clear foreground object may still be eligible if it blocks a
  driving-relevant cue.

## Validation

- `python -m py_compile ...`: passed
- `python test_v13_evidence_pipeline.py`: 25/25 passed
- Fresh-10 structural audit: 0 structural issues

## Fresh-10 Summary

- Decisions: `activate=10`
- Student target validity: `10/10`
- Hard truncation `...` / `…`: `0`
- Dropped active PL: `0`
- Activate compression ratio average: `0.0767`
- Compression ratio range: `0.0656 - 0.0853`
- Student TC count distribution:
  - 1 TC: 1 case
  - 2 TCs: 5 cases
  - 3 TCs: 4 cases

## Active PL Distribution

- `PL_road_structure_limitation`: 6
- `PL_visual_quality_limitation`: 6
- `PL_object_classification_limitation`: 4
- `PL_traffic_control_limitation`: 4
- `PL_vru_observability_limitation`: 2
- `PL_object_detection_limitation`: 2

## Case Rows

| Case | Decision | Generated TC | Retained TC | Audit-only TC | Rejected TC | Student TC | Candidate-FN W1 | Active PL |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 001_00001_0001_N.jpg | activate | 4 | 2 | 2 | 0 | 2 | 1 | object_classification, road_structure |
| 002_00002_0002_N.jpg | activate | 4 | 3 | 1 | 0 | 3 | 0 | road_structure, traffic_control, visual_quality |
| 003_00003_0003_N.jpg | activate | 4 | 2 | 0 | 2 | 2 | 0 | road_structure |
| 004_00004_0004_N.jpg | activate | 4 | 2 | 0 | 2 | 2 | 0 | object_classification, visual_quality, vru_observability |
| 005_00005_0005_N.jpg | activate | 3 | 1 | 0 | 2 | 1 | 0 | traffic_control |
| 006_00006_0006_N.jpg | activate | 4 | 2 | 1 | 1 | 2 | 0 | visual_quality, vru_observability |
| 007_00007_0007_Y.jpg | activate | 3 | 3 | 0 | 0 | 3 | 0 | road_structure, traffic_control, visual_quality |
| 008_00008_0008_N.jpg | activate | 3 | 3 | 0 | 0 | 3 | 0 | object_classification, object_detection, traffic_control |
| 009_00009_0009_N.jpg | activate | 4 | 3 | 0 | 1 | 3 | 0 | object_classification, object_detection, road_structure, visual_quality |
| 010_00010_0010_N.jpg | activate | 5 | 2 | 3 | 0 | 2 | 0 | road_structure, visual_quality |

## Important Observations

1. The first fresh-10 attempt exposed two useful failure cases:
   - 006: raw TCs existed, but ISO review failed the structural contract due
     duplicate source assignment and an invalid placeholder reviewed item.
   - 008: strong image TC existed, but W1 support was too conservative for a
     foreground-object occlusion relation.
2. Both were fixed through LLM prompt/contract principles, not Python semantic
   fallback.
3. After rerun, 006 and 008 both activated with valid student targets and no
   structural issues.
4. Student TC count increased in a controlled way. The distribution now favors
   2-3 TCs, which is appropriate for Qwen 2B/3B while preserving salient
   distinct visual triggers.

## Readiness

Phase 2 passes. The current code and methodology lock are ready for a fresh
50-case rerun, with attention to:

- candidate false-negative W1 count;
- any Y-file activation that requires manual interpretation;
- repeated TC near-duplicates;
- overly broad PL mapping;
- student TC count not exceeding compact-budget expectations.
