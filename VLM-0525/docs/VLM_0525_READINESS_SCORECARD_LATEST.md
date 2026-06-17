# VLM-0525 Readiness Scorecard

Date: 2026-06-01

## Current Method Position

The current pipeline is aligned with the intended paper narrative:

```text
image
-> VLM W1 visual evidence ledger
-> LLM W1-to-TC eligibility review
-> image-first high-recall TC generation
-> ISO 21448 TC semantic review / merge / rewrite
-> LLM-only TC-PL semantic mapping as precision gate
-> compact stc6 student target
```

The key methodological split is:

- TC generation is recall-oriented and image-first.
- PL activation is precision-oriented and ontology-constrained.
- Python validates schema, IDs, enums, trace consistency, packaging, and
  training eligibility only.

## Code Cleanup Completed

- Removed unused Python PL candidate/entity rule functions from the active
  pipeline.
- Renamed PL-stage wording from admissibility-style language to LLM semantic
  mapping / precision-gate language in current code comments and latest docs.
- Kept old deprecated-output deletion checks only as compatibility cleanup.
- Synchronized the latest source and docs into the `VLM-0525` clean package.

## Verification

Local root:

```bash
python -m py_compile sotif_teacher_V13_challenge_module.py sotif_teacher_V13_evidence_pipeline.py run_v13_direct_sample.py run_v13_evidence_batch_and_audit.py test_v13_evidence_pipeline.py
python test_v13_evidence_pipeline.py
```

Packaged `VLM-0525`:

```bash
python -m py_compile sotif_teacher_V13_challenge_module.py sotif_teacher_V13_evidence_pipeline.py run_v13_direct_sample.py run_v13_evidence_batch_and_audit.py test_v13_evidence_pipeline.py
python test_v13_evidence_pipeline.py
```

Result: 12 / 12 smoke and regression tests passed in both locations.

## Scores

| Dimension | Score | Basis |
| --- | ---: | --- |
| Paper narrative coherence | 8.4 / 10 | W1, TC, PL, and student target now have clean conceptual separation. The strongest narrative is high-recall image-first TC plus strict LLM PL precision gate. |
| Code red-line compliance | 8.6 / 10 | Current tests cover direct VLM W1, no semantic repair, no teacher-order student rank fallback, LLM-only TC-PL mapping, and compact student validity. |
| Engineering readiness for 10-case rerun | 8.5 / 10 | Static compile and smoke tests pass in root and packaged repo. |
| Server-scale readiness | 7.8 / 10 | Ready for a fresh 10-case run, then a 50-case pilot. Full batch stability still needs empirical confirmation after the latest cleanup. |
| Paper-scale evidence strength | 7.2 / 10 | The design is strong, but the paper still needs fresh 10-case/50-case tables and human-verified examples before making broad performance claims. |

## Recommended Next Step

Run a fresh 10-case experiment with the cleaned code package, then inspect:

- strict abstain count;
- student `stc6` validity;
- TC examples that are object-presence-like;
- low-contrast / overcast PL breadth;
- ontology annotation completeness;
- training-eligible positive count.

If the 10-case result remains structurally clean, proceed to a 50-case pilot
before server-scale generation.
