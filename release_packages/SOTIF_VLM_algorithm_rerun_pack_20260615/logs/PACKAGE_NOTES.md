# Package Notes

Created for the 2026-06-15 SOTIF VLM handoff.

Purpose:

- Freeze the current algorithm files.
- Preserve the 20-case Qwen 3.7 result summary and key per-case artifacts.
- Record the known student ranking blocked case.
- Provide a clean folder for future data ingestion and server reruns.

Known current issue:

- `00005_0005_N_jpg` has a valid teacher result but no valid student LLM rank.
  It is intentionally marked not-for-training.

Recommended immediate next action:

- Run a 100-case server pilot with retry/resume discipline and clean-scene sampling.
