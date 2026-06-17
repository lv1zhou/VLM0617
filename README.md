# VLM0617: SOTIF-VLM Evidence Pipeline

这个仓库是当前 SOTIF-VLM 方法的完整代码与复跑记录包。它的目标不是只做一次 VLM 问答，而是把自动驾驶图像中的可见证据转成可审计的 SOTIF trace:

```text
driving image
-> VLM pure visual W1 evidence ledger
-> LLM W1-to-TC eligibility review
-> image-first TC generation
-> LLM ISO 21448 TC review / merge / rewrite
-> LLM-only TC-PL semantic mapping
-> LLM-ranked compact stc6 Qwen-VL student target
```

当前版本对应 2026-06-17 封装后的 `VLM0617` 仓库，并保留了 2026-06-15 的 20case qwen3.7-plus 试验记录。仓库里不保存 API key。

## 一句话结论

- 教师模型数据: 保留完整 evidence ledger、TC 生成/审查、TC-PL 映射和审计记录。
- 学生模型数据: 从教师 trace 中压缩成 Qwen-VL SFT JSONL，目标格式为 compact `stc6`。
- 学生 TC 保留规则: 必须有 LLM ranking；默认最多保留 3 个 TC，若额外 TC 覆盖独有强 PL 或剩余 PL，可扩展到 4 个。
- 失败安全规则: 如果 student ranking 缺失，不用 teacher 原顺序兜底，样本标记 `not_for_training=true`。
- 当前 20case 结果: teacher 20/20 有效，student 可训练 19/20，已知 blocked 样本为 `00005_0005_N_jpg`。

## 目录结构

```text
.
|-- run_v13_direct_sample.py
|-- run_v13_evidence_batch_and_audit.py
|-- run_v13_server_pipeline.sh
|-- sotif_teacher_V13_evidence_pipeline.py
|-- sotif_teacher_V13_challenge_module.py
|-- sotif_teacher_V13_student_export.py
|-- test_v13_evidence_pipeline.py
|-- requirements.txt
|-- input/
|-- tools/
|-- docs/
|-- VLM-0525/
|-- skills/
`-- release_packages/
    |-- SOTIF_VLM_algorithm_rerun_pack_20260615/
    `-- SOTIF_VLM_algorithm_rerun_pack_20260615.zip
```

## 核心代码作用

| 文件 | 作用 |
| --- | --- |
| `run_v13_direct_sample.py` | 单张图片入口。通过环境变量读取 `IMAGE_FILE` 或 `IMAGE_URL`，直接调用 V13 pipeline。 |
| `run_v13_evidence_batch_and_audit.py` | 批量执行入口。负责静态检查、smoke test、逐样本运行、结构审计、报告生成和 student dataset 打包。 |
| `run_v13_server_pipeline.sh` | 服务器一键流程。先下载 CSV 里的图片到本地，再运行 batch，再刷新 audit。适合 URL 会过期的数据。 |
| `sotif_teacher_V13_evidence_pipeline.py` | 主算法文件。包含 W1 evidence ledger、TC 证据门控、TC-PL 映射、student `stc6` 目标构建、审计导出。 |
| `sotif_teacher_V13_challenge_module.py` | LLM/VLM 调用和 prompt 模块。包含 Qwen/DashScope 调用、image-first TC 生成、ISO 21448 review、student TC ranking。 |
| `sotif_teacher_V13_student_export.py` | 学生导出辅助代码，主要用于兼容和检查旧导出逻辑。当前主训练文件由 batch 脚本打包。 |
| `test_v13_evidence_pipeline.py` | 回归测试。覆盖 no-API fail closed、无 LLM rank 标记 not-for-training、schema 约束等红线。 |
| `requirements.txt` | Python 依赖: `dashscope`, `numpy`, `python-docx`。 |

## 工具文件作用

| 文件 | 作用 |
| --- | --- |
| `tools/download_csv_images.py` | 把 CSV 中的 `url` 或 `image_url` 下载成本地图片，并生成可直接运行的 local image CSV。 |
| `tools/audit_v13_teacher_quality.py` | 对教师输出做质量审计。 |
| `tools/check_teacher_tc_specificity.py` | 检查 TC 是否过于模板化或缺少具体可见锚点。 |
| `tools/aggregate_v13_ablation_results.py` | 聚合 ablation 结果。 |
| `tools/direct_qwen2vl_fast_infer.py` | 直接跑 Qwen2-VL fast inference 的辅助脚本。 |
| `tools/dump_student_infer_outputs.py` | 导出学生模型推理输出。 |
| `tools/merge_qwen2vl_lora.py` | 合并 LoRA 权重，用于后续模型发布或推理。 |

## 重要资料目录

| 目录 | 说明 |
| --- | --- |
| `docs/` | 方法叙事、消融计划、代码流、readiness scorecard、TVT evaluation protocol 等研究记录。 |
| `VLM-0525/` | 干净迁移版算法包，适合单独复制到服务器。 |
| `skills/sotif-vlm-methodology/` | 本项目方法锁定说明，可作为后续写作或实验的本地 skill。 |
| `release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/` | 当前最重要的迁移与复跑包，包含算法、20case 记录、失败样本复跑清单和新数据模板。 |
| `release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615.zip` | 同一内容的压缩包，便于服务器迁移。 |

## 环境准备

推荐 Python 3.10+。

Bash:

```bash
git clone git@github.com:lv1zhou/VLM0617.git
cd VLM0617
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DASHSCOPE_API_KEY="your_key_here"
export QWEN_VL_MODEL="qwen-vl-max"
```

PowerShell:

```powershell
git clone git@github.com:lv1zhou/VLM0617.git
cd VLM0617
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:DASHSCOPE_API_KEY="your_key_here"
$env:QWEN_VL_MODEL="qwen-vl-max"
```

说明:

- 不要把真实 API key 写进代码、CSV、README 或 commit。
- `QWEN_VL_MODEL` 控制实际使用的 VLM/LLM 模型；历史 20case 记录使用的是 `qwen3.7-plus`。
- `run_v13_server_pipeline.sh` 默认使用 `qwen-vl-max`，也可以通过环境变量覆盖。
- 如果服务器没有 bash，可以直接用 Python batch 命令运行。

## 运行前检查

先做静态编译和回归测试:

```bash
python -m py_compile \
  run_v13_direct_sample.py \
  sotif_teacher_V13_evidence_pipeline.py \
  sotif_teacher_V13_challenge_module.py \
  sotif_teacher_V13_student_export.py \
  test_v13_evidence_pipeline.py \
  run_v13_evidence_batch_and_audit.py

python test_v13_evidence_pipeline.py
```

也可以用 batch 入口的一键检查:

```bash
python run_v13_evidence_batch_and_audit.py --checks-only
```

当前封装时的验证结果:

```text
py_compile: pass
test_v13_evidence_pipeline.py: 31/31 pass
secret scan: 0 hits
```

## 1case 冒烟测试

`run_v13_direct_sample.py` 不是 argparse 入口，它通过环境变量运行。

Bash:

```bash
export DASHSCOPE_API_KEY="your_key_here"
export QWEN_VL_MODEL="qwen-vl-max"
export IMAGE_FILE="/path/to/image.jpg"
export OUTPUT_DIR="runs/smoke_1case"
python run_v13_direct_sample.py
```

PowerShell:

```powershell
$env:DASHSCOPE_API_KEY="your_key_here"
$env:QWEN_VL_MODEL="qwen-vl-max"
$env:IMAGE_FILE="C:\path\to\image.jpg"
$env:OUTPUT_DIR="runs\smoke_1case"
python run_v13_direct_sample.py
```

也可以用 URL:

```bash
export IMAGE_URL="https://example.com/image.jpg"
export OUTPUT_DIR="runs/smoke_1case_url"
python run_v13_direct_sample.py
```

运行成功后，`OUTPUT_DIR` 下会出现一个时间戳目录，例如:

```text
runs/smoke_1case/2026-06-17_120000_strict_run/
```

重点查看:

```text
run_manifest_v13_direct.json
v13_evidence_ledger.json
v13_w1_visual_evidence.json
v13_w1_tc_eligibility_review.json
v13_reviewed_tc_set.json
v13_tc_pl_links.json
v13_student_tc_priority_rank.json
student_visual_tc_pl_lite_target_v6.json
student_visual_tc_pl_lite_manifest_v6.json
audit_export_v13.jsonl
```

## 20case 或 N-case 批量测试

如果 CSV 已经包含本地 `image_file`，可以直接跑:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv path/to/local_images_manifest.csv \
  --output-root runs/qwen_run_20case \
  --limit 20 \
  --timeout 1800 \
  --skip-existing \
  --require-local-student-images
```

如果 CSV 是 URL，推荐先下载，避免 URL 过期:

```bash
python tools/download_csv_images.py \
  --csv input/export_urls_8.csv \
  --output-dir runs/qwen_run_20case/downloaded_images \
  --output-csv runs/qwen_run_20case/downloaded_images/local_images_manifest.csv \
  --limit 20 \
  --fail-on-error

python run_v13_evidence_batch_and_audit.py \
  --csv runs/qwen_run_20case/downloaded_images/local_images_manifest.csv \
  --image-root runs/qwen_run_20case/downloaded_images \
  --output-root runs/qwen_run_20case \
  --limit 20 \
  --timeout 1800 \
  --skip-existing \
  --require-local-student-images
```

Bash 服务器可以用封装好的脚本:

```bash
export DASHSCOPE_API_KEY="your_key_here"
export QWEN_VL_MODEL="qwen-vl-max"
LIMIT=20 TIMEOUT=3600 bash run_v13_server_pipeline.sh input/export_urls_8.csv runs/qwen_run_20case
```

脚本会做 4 步:

1. 下载 CSV 图片到本地。
2. 用本地图片路径运行 V13 teacher pipeline。
3. 做 audit-only refresh。
4. 输出 student dataset 和审计报告。

## 只跑指定行或补跑失败样本

`--row-indices` 使用 1-based CSV 行号，支持逗号和范围:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv path/to/local_images_manifest.csv \
  --output-root runs/retry_selected_rows \
  --row-indices 5,15-20 \
  --timeout 1800 \
  --skip-existing
```

当前已知 blocked 样本:

```text
sample: 00005_0005_N_jpg
csv_row_1_based: 5
student_target_status: blocked_no_llm_rank
ranking_source: student_tc_rank_unavailable_no_python_fallback
recommended_action: rerun_student_ranking_or_full_case
```

补跑 row 5:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv path/to/local_images_manifest.csv \
  --output-root runs/retry_00005 \
  --row-indices 5 \
  --timeout 1800
```

修复原则:

- 优先用同一算法和同一模型重试。
- 如果仍然 blocked，再换可用的 Qwen 模型重试。
- 不允许用 teacher TC 原顺序伪造 student ranking。
- 保留原 blocked 记录，用于对比和论文审计。

## Audit-only 刷新

如果样本已经跑完，只想重新生成 summary、quality report、student dataset package:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv path/to/local_images_manifest.csv \
  --output-root runs/qwen_run_20case \
  --limit 20 \
  --audit-only \
  --require-local-student-images
```

`audit-only` 不会重新调用 VLM/LLM，只读取已有 run directory。

## 本地图片文件夹模式

如果所有图片已经在一个文件夹中:

```bash
python run_v13_evidence_batch_and_audit.py \
  --image-dir path/to/images \
  --output-root runs/local_images_run \
  --timeout 1800 \
  --skip-existing \
  --require-local-student-images
```

脚本会扫描常见图片后缀，并自动构造样本行。

## 新数据接入

迁移包提供模板:

```text
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/incoming_data/NEW_DATA_TEMPLATE.csv
```

推荐 CSV 字段:

```text
sample_id,image_url,image_file,notes,split_hint
```

主 batch 脚本可识别的图片字段包括:

```text
url, image_url, image_file, image_path, path, file, local_path
```

如果是相对路径，运行时加 `--image-root`:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv incoming_data/new_data.csv \
  --image-root incoming_data/images \
  --output-root runs/new_data_100case \
  --limit 100 \
  --timeout 1800 \
  --skip-existing
```

推荐下一步 100case pilot:

- 60 个普通道路或城市驾驶场景。
- 20 个复杂场景，例如 VRU、遮挡、施工、异常交通控制。
- 20 个 clean 或低风险候选场景。

## 每个样本的关键输出

单个样本的时间戳目录中，最重要的文件如下:

| 文件 | 说明 |
| --- | --- |
| `run_manifest_v13_direct.json` | 本次运行的模型、输入图片、开始结束时间、pipeline summary。 |
| `v13_w1_visual_evidence.json` | VLM 生成的纯视觉 W1 evidence。 |
| `v13_w1_tc_eligibility_review.json` | LLM 判断哪些 W1 可用于 TC。 |
| `v13_reviewed_w1_trace.json` | W1 复核后的 trace。 |
| `v13_image_first_tc_candidates.json` | image-first 生成的候选 TC。 |
| `v13_iso21448_tc_review.json` | ISO 21448 风格的 TC review、merge、rewrite。 |
| `v13_reviewed_tc_set.json` | 最终 retained/audit-only/rejected TC 集合。 |
| `v13_tc_pl_links.json` | TC 到固定 PL ontology 的语义映射。 |
| `v13_student_tc_priority_rank.json` | LLM 对 student compact target 中 TC 优先级的 ranking。 |
| `student_visual_tc_pl_lite_target_v6.json` | 学生模型的 compact `stc6` target。 |
| `student_visual_tc_pl_lite_manifest_v6.json` | 学生 target 的质量、预算、保留和阻塞状态。 |
| `student_visual_tc_pl_lite_sft_v6.jsonl` | 单样本 SFT 记录。 |
| `audit_export_v13.jsonl` | teacher trace 的审计导出。 |

完整 required file 列表在 `run_v13_evidence_batch_and_audit.py` 的 `REQUIRED_V13_FILES` 中。

## 批量级输出

批量运行结束后，`--output-root` 下会生成:

| 文件或目录 | 说明 |
| --- | --- |
| `v13_batch_run_manifest.json` | 每个样本的 run dir、输入、退出码、是否 skip-existing。 |
| `v13_evidence_pipeline_audit_summary.json/md` | 结构审计 summary。 |
| `v13_structural_audit_details.json` | 每个样本的细粒度审计结果。 |
| `student_visual_tc_pl_lite_sft_v6.jsonl` | 汇总后的 compact visual TC-PL lite 数据。 |
| `student_visual_tc_pl_lite_quality_report_v6.json/md` | compact target 质量报告。 |
| `student_qwen_vl_sft_v13.jsonl` | 当前主训练 JSONL。 |
| `student_qwen_vl_quality_report_v13.json/md` | Qwen-VL SFT 格式质量报告。 |
| `student_dataset/` | 可迁移的训练数据包，含图片、JSONL、manifest、split 和 checksum。 |
| `v13_journal_consistency_report.json/md` | 面向论文/日志一致性的检查报告。 |
| `v13_methodology_alignment_report.json/md` | 方法一致性检查报告。 |
| `_logs/` | 静态检查、smoke test、真实 pipeline 的日志。 |

`student_dataset/` 中的关键文件:

```text
student_dataset/
  images/
  student_qwen_vl_sft_v13.jsonl
  manifest.json
  split.json
  checksum.json
  quality_report.md
```

训练时默认使用:

```text
student_dataset/student_qwen_vl_sft_v13.jsonl
```

## 教师模型数据如何保留

教师数据不是一个单独的简单 label 文件，而是一套可审计 trace。以一个样本为例:

```text
v13_w1_visual_evidence.json
  保存纯视觉证据，例如道路结构、交通控制、VRU、遮挡、可见质量等。

v13_w1_tc_eligibility_review.json
  保存每条 W1 是否可用于形成 TC，避免普通背景物体直接触发 TC。

v13_image_first_tc_candidates.json
  保存由图像证据生成的候选 Trigger Condition。

v13_iso21448_tc_review.json
  保存 TC 的 review/merge/rewrite 决策。

v13_reviewed_tc_set.json
  保存 retained_tcs、audit_only_tcs、dropped/rejected_tcs。

v13_tc_pl_links.json
  保存 retained TC 与固定 PL key 的 strong/moderate/rejected 语义链接。

audit_export_v13.jsonl
  保存给人工或论文审计用的完整记录。
```

换句话说，teacher 输出用于解释“为什么这个图像有 TC/PL”，student 输出用于训练小模型复现压缩后的 trace。

## 学生模型数据如何保留

学生训练目标是 compact `stc6` JSON:

```json
{"v":"stc6","decision":"activate","ve":[],"tc":[],"pl":[]}
```

字段含义:

- `ve`: phrase-level visual evidence，只保留短语级视觉证据。
- `tc`: SOTIF Trigger Condition，只写具体可见条件，不写风险推理和控制建议。
- `pl`: Perception Limitation，与一个或多个 TC 关联。
- `decision`: `activate` 或 `abstain`。

打包后的 Qwen-VL SFT 记录在 `student_qwen_vl_sft_v13.jsonl` 中，每条记录包含:

```text
schema_version
id
images
messages[0].role = system
messages[1].role = user
messages[2].role = assistant
metadata
```

`assistant` 内容就是压缩后的 `stc6` JSON 字符串。

## 学生 TC 保留逻辑

实际保留逻辑在 `sotif_teacher_V13_evidence_pipeline.py` 的 `_lite_v6_select_tcs(...)` 和 `build_student_visual_tc_pl_lite_target_v6(...)` 中。

核心规则:

1. 只从 teacher 的 `active_tcs` 中选择，不从 audit-only 或 rejected TC 中选择。
2. 必须读取 `v13_student_tc_priority_rank.json` 中的 `ranked_tcs`。
3. 如果 `ranked_tcs` 为空或无效，返回空 `abstain` target，并标记 `not_for_training=true`。
4. 排序来源必须是 LLM ranking，正常值为 `llm_student_tc_priority_rank`。
5. 默认 `tc_budget=3`，即通常最多保留 3 个 TC。
6. 如果额外 TC 覆盖独有 strong PL 或剩余 active PL，可触发 `tc_unique_pl_exception=4`，最多扩展到 4 个。
7. 如果压缩后丢失 active PL，样本也会标记 `not_for_training=true`。
8. 不使用 teacher 原始顺序做 fallback。

Blocked 样本的 manifest 形式:

```json
{
  "ranking_source": "student_tc_rank_unavailable_no_python_fallback",
  "student_target_status": "blocked_no_llm_rank",
  "not_for_training": true,
  "blocked_reason": "student_tc_rank_unavailable_no_python_fallback",
  "ranking_required": true
}
```

对应 target 会是:

```json
{"v":"stc6","decision":"abstain","ve":[],"tc":[],"pl":[]}
```

注意: 这个 `abstain` 是 fail-closed 的空 target，不代表 teacher 判断该图像是 clean case。

## 当前 20case 记录

记录位置:

```text
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/records/
```

摘要文件:

```text
combined_20case_qwen37_summary.md
combined_20case_qwen37_summary.json
combined_20case_qwen37_rows.json
CASE_RECORD_SUMMARY.md
case_index_20case.csv
case_index_20case.json
```

当前结果:

```text
num_samples: 20
num_valid_ledger: 20
teacher activate: 20
teacher abstain: 0
student_valid: 20
trainable student targets: 19
student_not_for_training: 1
dropped_unique_pl_total: 0
ranking_sources:
  llm_student_tc_priority_rank: 19
  student_tc_rank_unavailable_no_python_fallback: 1
student TC distribution:
  all samples: {0: 1, 1: 11, 2: 6, 3: 2}
  trainable samples: {1: 11, 2: 6, 3: 2}
```

已知特殊样本:

```text
00005_0005_N_jpg
teacher result: valid
student target: blocked_no_llm_rank
ranking_source: student_tc_rank_unavailable_no_python_fallback
not_for_training: true
recommended action: rerun_student_ranking_or_full_case
```

关键样本 artifact 位置:

```text
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/records/case_key_artifacts/<sample>/
```

例如 blocked 样本:

```text
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/records/case_key_artifacts/00005_0005_N_jpg/
```

## 迁移包使用方式

如果只想把最小可复跑包复制到服务器，用:

```text
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/
```

或者压缩包:

```text
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615.zip
```

迁移包结构:

```text
algorithm/
  当前算法代码和 requirements.txt

records/
  20case 结果摘要和每个 case 的关键 artifact

rerun/
  RERUN_RUNBOOK.md
  COMMAND_TEMPLATES.md
  rerun_manifest_20case.json
  blocked_samples_for_retry.json

incoming_data/
  NEW_DATA_TEMPLATE.csv
  README_INCOMING_DATA.md
```

在迁移包中运行:

```bash
cd release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/algorithm
pip install -r requirements.txt
export DASHSCOPE_API_KEY="your_key_here"
export QWEN_VL_MODEL="qwen-vl-max"
python run_v13_evidence_batch_and_audit.py --checks-only
```

新数据放在:

```text
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/incoming_data/
```

然后参考:

```text
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/rerun/RERUN_RUNBOOK.md
release_packages/SOTIF_VLM_algorithm_rerun_pack_20260615/rerun/COMMAND_TEMPLATES.md
```

## Ablation 模式

batch 支持:

```text
full
no_iso_review
no_pl_precision
student_answer_only
student_no_salient_overlap
```

示例:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv path/to/local_images_manifest.csv \
  --output-root runs/ablation_no_pl_precision \
  --limit 10 \
  --ablation no_pl_precision \
  --timeout 1800
```

也可以使用:

```text
run_v13_ablation_10case.sh
run_v13_ablation_10case.ps1
run_v13_ablation_replay.py
```

## 方法红线

- Python 不生成语义 W1、TC、PL 或 student target 文本。
- Python 只做结构校验、ID 对齐、枚举检查、文件写入和 fail-closed 控制。
- W1 必须来自图像可见证据，不能用关键词规则补语义。
- TC 生成是 image-first，TC-PL mapping 是 precision gate。
- TC-PL mapping 只允许 LLM semantic mapping 到固定 PL ontology。
- student compact target 必须有 LLM ranking。
- teacher order fallback 被禁用。
- blocked/not-for-training 样本不进入最终 SFT dataset。
- 不要把 student export 当成已经训练好的学生模型性能。

## 推荐的大规模试验门槛

先做 100case pilot，再扩大到 500-1000case。100case 通过条件建议:

- valid ledger rate >= 95%。
- trainable student target rate >= 90-95%。
- structural issue count = 0。
- dropped unique PL 接近 0。
- clean/abstain 样本存在，并通过人工 spot-check。
- 随机人工审计至少 20 个 teacher TC 输出。
- API retry rate 可控，没有系统性 quota 或 timeout 问题。
- 没有系统性普通物体过触发或 TC 幻觉。

## 常见问题

### 为什么 GitHub 上看不到更新?

通常有四类原因:

1. 本地修改没有 commit。
2. commit 后没有 `git push`。
3. push 到了不同 remote 或不同 branch。
4. GitHub 页面缓存或浏览器没有刷新。

检查命令:

```bash
git status -sb
git remote -v
git log --oneline -5
git branch -vv
git push
```

### 为什么 API key 不能写进 README?

因为 GitHub 仓库是长期可见记录，key 一旦进入 commit 历史就很难彻底删除。所有 key 都必须通过环境变量设置。

### `blocked_no_llm_rank` 是算法坏了吗?

不是。它表示 teacher trace 有效，但 student compact target 所需的 LLM ranking 没拿到有效 ranked TC。项目规则要求 fail closed，所以该样本不进入训练。可以重跑该样本或换模型重试，但不能用 teacher 原顺序替代 ranking。

### 训练数据最终看哪个文件?

看:

```text
<output-root>/student_dataset/student_qwen_vl_sft_v13.jsonl
<output-root>/student_dataset/manifest.json
<output-root>/student_dataset/quality_report.md
```

### 教师输出看哪个文件?

单样本看:

```text
v13_evidence_ledger.json
v13_reviewed_tc_set.json
v13_tc_pl_links.json
audit_export_v13.jsonl
```

批量看:

```text
v13_evidence_pipeline_audit_summary.md
v13_structural_audit_details.json
v13_journal_consistency_report.md
```

## 最小复现顺序

从零开始建议按这个顺序:

```bash
git clone git@github.com:lv1zhou/VLM0617.git
cd VLM0617
pip install -r requirements.txt
export DASHSCOPE_API_KEY="your_key_here"
export QWEN_VL_MODEL="qwen-vl-max"
python run_v13_evidence_batch_and_audit.py --checks-only
LIMIT=1 TIMEOUT=1800 bash run_v13_server_pipeline.sh input/export_urls_8.csv runs/smoke_1case
LIMIT=20 TIMEOUT=3600 bash run_v13_server_pipeline.sh input/export_urls_8.csv runs/qwen_run_20case
```

如果没有 bash，则用 Python 命令:

```bash
python tools/download_csv_images.py \
  --csv input/export_urls_8.csv \
  --output-dir runs/qwen_run_20case/downloaded_images \
  --output-csv runs/qwen_run_20case/downloaded_images/local_images_manifest.csv \
  --limit 20 \
  --fail-on-error

python run_v13_evidence_batch_and_audit.py \
  --csv runs/qwen_run_20case/downloaded_images/local_images_manifest.csv \
  --image-root runs/qwen_run_20case/downloaded_images \
  --output-root runs/qwen_run_20case \
  --limit 20 \
  --timeout 3600 \
  --skip-existing \
  --require-local-student-images
```

完成后先读:

```text
runs/qwen_run_20case/v13_evidence_pipeline_audit_summary.md
runs/qwen_run_20case/student_visual_tc_pl_lite_quality_report_v6.md
runs/qwen_run_20case/student_dataset/manifest.json
runs/qwen_run_20case/student_dataset/quality_report.md
```
