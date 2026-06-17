param(
    [string]$CsvPath = "output_v13_latest_clean_50case_input.csv",
    [string]$RowIndices = "1-10",
    [string]$OutputRoot = "output_v13_ablation_10case",
    [int]$TimeoutSeconds = 7200,
    [switch]$SkipExisting
)

$ErrorActionPreference = "Stop"

if (-not $env:DASHSCOPE_API_KEY) {
    throw "Please set DASHSCOPE_API_KEY before running this script."
}

if (-not $env:QWEN_VL_MODEL) { $env:QWEN_VL_MODEL = "qwen-vl-max" }
if (-not $env:VLM0525_UNIFIED_ONLY) { $env:VLM0525_UNIFIED_ONLY = "1" }
if (-not $env:V13_TC_NUM_SAMPLES) { $env:V13_TC_NUM_SAMPLES = "2" }
if (-not $env:V13_TC_TEMPERATURE) { $env:V13_TC_TEMPERATURE = "0.3" }
if (-not $env:V13_MAPPING_TEMPERATURE) { $env:V13_MAPPING_TEMPERATURE = "0.05" }

$Modes = @(
    "full",
    "no_iso_review",
    "no_pl_precision",
    "student_answer_only",
    "student_no_salient_overlap"
)

foreach ($mode in $Modes) {
    Write-Host "[V13 ABLATION] mode=$mode rows=$RowIndices"
    $args = @(
        "run_v13_evidence_batch_and_audit.py",
        "--csv", $CsvPath,
        "--row-indices", $RowIndices,
        "--output-root", (Join-Path $OutputRoot $mode),
        "--ablation", $mode,
        "--timeout", $TimeoutSeconds
    )
    if ($SkipExisting) {
        $args += "--skip-existing"
    }
    python @args
}

python tools/aggregate_v13_ablation_results.py `
    --root $OutputRoot `
    --output-dir $OutputRoot

Write-Host "[V13 ABLATION] summary: $OutputRoot/ablation_report.md"
