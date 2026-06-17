# Combined 20-case qwen3.7-plus Summary

- schema_version: combined_20case_qwen37_summary_v1
- num_samples: 20
- num_valid_ledger: 20
- activate: 20
- abstain: 0
- student_valid: 20
- student_not_for_training: 1
- dropped_unique_pl_total: 0
- ranking_sources: {'llm_student_tc_priority_rank': 19, 'student_tc_rank_unavailable_no_python_fallback': 1}
- active_pl_distribution: {'PL_road_structure_limitation': 11, 'PL_vru_observability_limitation': 6, 'PL_traffic_control_limitation': 7, 'PL_object_classification_limitation': 6, 'PL_visual_quality_limitation': 6, 'PL_object_detection_limitation': 2}
- w1_sum: 229
- w1_avg: 11.45
- w1_max: 15
- tc_eligible_sum: 97
- tc_eligible_avg: 4.85
- tc_eligible_max: 8
- generated_tcs_sum: 54
- generated_tcs_avg: 2.7
- generated_tcs_max: 4
- retained_tcs_sum: 30
- retained_tcs_avg: 1.5
- retained_tcs_max: 3
- audit_only_tcs_sum: 10
- audit_only_tcs_avg: 0.5
- audit_only_tcs_max: 2
- rejected_tcs_sum: 14
- rejected_tcs_avg: 0.7
- rejected_tcs_max: 2
- tc_pl_links_sum: 43
- tc_pl_links_avg: 2.15
- tc_pl_links_max: 5
- pl_hypotheses_sum: 40
- pl_hypotheses_avg: 2.0
- pl_hypotheses_max: 4
- candidate_false_negative_w1_sum: 56
- candidate_false_negative_w1_avg: 2.8
- candidate_false_negative_w1_max: 7

| sample | W1 | eligible | generated | retained | links | FN W1 | student valid | abstain |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 00001_0001_N_jpg | 10 | 4 | 1 | 1 | 2 | 3 | True | False |
| 00002_0002_N_jpg | 12 | 4 | 3 | 2 | 2 | 1 | True | False |
| 00003_0003_N_jpg | 10 | 7 | 3 | 1 | 1 | 2 | True | False |
| 00004_0004_N_jpg | 11 | 5 | 3 | 3 | 5 | 4 | True | False |
| 00005_0005_N_jpg | 11 | 1 | 2 | 1 | 2 | 7 | True | False |
| 00006_0006_N_jpg | 13 | 4 | 3 | 3 | 4 | 6 | True | False |
| 00007_0007_Y_jpg | 14 | 8 | 2 | 2 | 3 | 0 | True | False |
| 00008_0008_N_jpg | 12 | 2 | 2 | 1 | 1 | 3 | True | False |
| 00009_0009_N_jpg | 15 | 4 | 3 | 1 | 2 | 7 | True | False |
| 00010_0010_N_jpg | 10 | 3 | 2 | 1 | 1 | 1 | True | False |
| 00011_0011_N_jpg | 12 | 8 | 4 | 2 | 3 | 0 | True | False |
| 00012_0012_N_jpg | 10 | 3 | 3 | 1 | 1 | 5 | True | False |
| 00013_0013_N_jpg | 12 | 7 | 3 | 1 | 1 | 0 | True | False |
| 00014_0014_N_jpg | 13 | 3 | 3 | 1 | 1 | 7 | True | False |
| 00015_0015_N_jpg | 12 | 8 | 4 | 2 | 2 | 1 | True | False |
| 00016_0016_Y_jpg | 11 | 5 | 3 | 1 | 1 | 3 | True | False |
| 00017_0017_N_jpg | 8 | 2 | 2 | 1 | 2 | 4 | True | False |
| 00018_0018_N_jpg | 11 | 7 | 3 | 2 | 3 | 1 | True | False |
| 00019_0019_N_jpg | 12 | 7 | 2 | 2 | 4 | 1 | True | False |
| 00020_0020_N_jpg | 10 | 5 | 3 | 1 | 2 | 0 | True | False |
