# SOTIF VLM 20case Record Summary

- Source package: `release_packages\SOTIF_VLM_migration_20260615_20case_qwen37`
- Samples: 20
- Trainable student targets: 19
- Not for training: 1
- Student TC distribution: {0: 1, 1: 11, 2: 6, 3: 2}
- Student target status distribution: {'eligible_for_training': 19, 'blocked_no_llm_rank': 1}
- Ranking source distribution: {'llm_student_tc_priority_rank': 19, 'student_tc_rank_unavailable_no_python_fallback': 1}

## Known Special Cases

- `00005_0005_N_jpg`: `blocked_no_llm_rank`, recommended action `rerun_student_ranking_or_full_case`.

## Files

- `case_index_20case.json`: per-case teacher/student metrics and copied artifact locations.
- `case_index_20case.csv`: spreadsheet-friendly case index.
- `case_key_artifacts/<sample>/`: selected JSON/JSONL files required for audit comparison.
- `../rerun/rerun_manifest_20case.json`: rerun action table.
- `../rerun/blocked_samples_for_retry.json`: cases requiring retry or manual inspection.
