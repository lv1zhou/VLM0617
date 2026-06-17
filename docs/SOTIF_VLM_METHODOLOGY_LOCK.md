# SOTIF-VLM Methodology Lock

This project uses `skills/sotif-vlm-methodology/SKILL.md` as the authoritative
method-governance document for the SOTIF-VLM pipeline.

The skill is not a runtime semantic rule engine. It defines project concepts,
paper-claim boundaries, audit checklists, and code-modification red lines for:

- VLM-generated W1 visual evidence ledgers;
- image-first ISO 21448/SOTIF triggering-condition generation;
- LLM TC review, merge, and partition;
- LLM semantic TC-PL mapping to the fixed PL ontology;
- compact student VLM distillation into `ve -> tc -> pl` supervision.

Before changing prompts, schema contracts, TC-PL mapping, student compression,
or experiment reporting, consult the skill and preserve its red lines:

- no Python semantic hardcoding;
- no keyword blacklist;
- no fabricated fallback TC/PL/W1 text;
- LLM repair or fail-closed behavior for invalid outputs;
- image-first TC judgment;
- compact student target without destructive text truncation.
