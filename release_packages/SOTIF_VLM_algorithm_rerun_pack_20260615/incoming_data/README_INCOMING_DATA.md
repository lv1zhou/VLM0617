# Incoming Data

Put future input CSV files or image folders here before server runs.

## CSV Format

Use `NEW_DATA_TEMPLATE.csv` as the minimal template.

Supported columns are intentionally simple:

```text
sample_id,image_url,image_file,notes,split_hint
```

Use either:

- `image_url` for downloadable images, or
- `image_file` for local images.

For local images, either provide an absolute path or run with `--image-root`.

## Recommended Sampling For Next 100 Cases

Use a balanced pilot set:

- 60 ordinary road/city scenes
- 20 complex scenes: VRU, occlusion, construction, unusual traffic controls
- 20 likely clean or low-risk scenes

Mark this in `split_hint` or `notes`; the algorithm does not require the label,
but it helps later analysis.

## Do Not Store Secrets

Do not put API keys in CSV files, notes, or scripts. Use environment variables.
