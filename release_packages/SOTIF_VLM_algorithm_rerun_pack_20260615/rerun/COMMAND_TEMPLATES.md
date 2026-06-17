# Command Templates

## Checks Only

```bash
cd algorithm
python run_v13_evidence_batch_and_audit.py --checks-only
```

## One Sample From CSV

```bash
cd algorithm
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/smoke_1case_YYYYMMDD \
  --limit 1 \
  --timeout 1800
```

## Selected Rows

```bash
cd algorithm
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/selected_rows_YYYYMMDD \
  --row-indices 5,15-20 \
  --timeout 1800
```

## Local Image Folder

```bash
cd algorithm
python run_v13_evidence_batch_and_audit.py \
  --image-dir ../incoming_data/images \
  --output-root ../runs/local_images_YYYYMMDD \
  --timeout 1800 \
  --skip-existing
```

## Audit Only

```bash
cd algorithm
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/existing_run_YYYYMMDD \
  --audit-only
```
