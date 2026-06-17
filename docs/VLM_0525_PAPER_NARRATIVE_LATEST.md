# VLM-0525 Paper Narrative

## Core Claim

VLM-0525 studies whether a large vision-language model can act as an auditable
teacher for SOTIF-oriented visual trigger-condition discovery, and whether that
teacher trace can be distilled into a compact Qwen-VL student format.

The method is image-first. Trigger Conditions are not produced by Python
templates or keyword rules. The teacher model first observes the image, writes a
visual evidence ledger, and then performs SOTIF abstraction through explicit LLM
review stages.

## Concept Separation

W1 is an evidence ledger. It records visible elements, locations, and visual
states. W1 is not the final Trigger Condition.

TC is an ISO 21448-style Trigger Condition. In this project, a TC is a visible
scenario condition that may trigger perception or planning insufficiency. A TC
may cite multiple W1 evidence ids and may support multiple PLs.

PL is a fixed Perception Limitation hypothesis. PL activation is based on
LLM-only semantic mapping from retained TCs to the fixed PL ontology. In the
paper narrative, TC generation is recall-oriented and image-first, while PL
mapping is precision-oriented and ontology-constrained.

## Method Chain

```text
Driving image
-> VLM pure visual W1 evidence ledger
-> LLM W1-to-TC eligibility review
-> image-first TC candidates
-> LLM ISO 21448 semantic review, merge, and rewrite
-> LLM-only TC-PL semantic mapping / precision gate
-> compact student trace
```

The split is important:

- W1 preserves observable visual evidence.
- TC performs SOTIF abstraction over visible conditions and may remain broad
  enough to preserve recall.
- PL performs strict functional limitation alignment; only strong direct
  TC-PL links become positive labels.
- Student data receives only a compact trace, not the full teacher audit.

## Red-Line Methodology

The implementation intentionally avoids semantic fallback logic in Python:

- no Python-generated TC text;
- no keyword blacklist for content decisions;
- no Python fallback from missing LLM rank to teacher order;
- no deterministic PL semantic mapping;
- no legacy V11 W1 conversion path.

Python is used for:

- schema validation;
- ID and enum validation;
- trace consistency checks;
- output packaging;
- student training eligibility filtering;
- audit summaries.

If an LLM semantic stage fails structural validation after retry, the pipeline
fails closed or marks the sample not-for-training.

## Student Distillation Narrative

The student target is compact `stc6` JSON:

```json
{"v":"stc6","decision":"activate","ve":[],"tc":[],"pl":[]}
```

This is designed for Qwen-VL 2B/3B-style students:

- `ve` keeps only phrase-level visual evidence;
- `tc.text` keeps the core visible triggering condition;
- `tc.func` keeps affected functions;
- `pl` links fixed PL keys to TC ids.

The system prompt explicitly expands TC and PL, so the student is not expected
to infer abbreviations.

## Evidence Expected in Experiments

For each case, the paper should report:

- number of W1 visual evidence items;
- number of reviewed W1 trace items;
- number of generated / retained / audit-only / rejected TCs;
- number of accepted TC-PL links;
- whether the student target is valid and training-eligible;
- representative teacher TC and compact student output.

The strongest paper story is not simply high activation rate. It is that each
activation is traceable from image evidence to TC and then to PL without hidden
Python semantic generation.
