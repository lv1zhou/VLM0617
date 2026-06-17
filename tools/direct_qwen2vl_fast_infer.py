#!/usr/bin/env python3
"""Low-overhead Qwen2-VL inference for unified SOTIF student JSONL datasets."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def message_text(messages: List[Dict[str, Any]], role: str) -> str:
    for msg in messages:
        if msg.get("role") == role:
            content = msg.get("content", "")
            return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return ""


def build_qwen_messages(row: Dict[str, Any], max_pixels: int) -> List[Dict[str, Any]]:
    images = row.get("images") or []
    if not images:
        raise ValueError(f"row {row.get('id')} has no image")
    messages = row.get("messages") or []
    system = message_text(messages, "system")
    user = message_text(messages, "user").replace("<image>", "").strip()
    image = str(images[0])
    out: List[Dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    out.append({
        "role": "user",
        "content": [
            {"type": "image", "image": image, "max_pixels": max_pixels},
            {"type": "text", "text": user},
        ],
    })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--adapter", default="", help="LoRA adapter/checkpoint path. Omit for merged model.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-pixels", type=int, default=262144)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--merge-lora", action="store_true", help="Merge PEFT adapter before generation.")
    parser.add_argument("--attn-implementation", default="", help="Optional: flash_attention_2, sdpa, eager.")
    args = parser.parse_args()

    try:
        from qwen_vl_utils import process_vision_info
    except Exception as exc:
        raise SystemExit("Missing qwen-vl-utils. Install with: pip install qwen-vl-utils") from exc

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    model_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "device_map": "auto",
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(args.model, trust_remote_code=True, **model_kwargs)
    if args.adapter:
        try:
            from peft import PeftModel
        except Exception as exc:
            raise SystemExit("Missing peft. Install with: pip install peft") from exc
        model = PeftModel.from_pretrained(model, args.adapter)
        if args.merge_lora:
            model = model.merge_and_unload()
    model.eval()
    device = next(model.parameters()).device

    rows = load_jsonl(Path(args.dataset))
    if args.limit:
        rows = rows[: args.limit]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    total_runtime = 0.0
    total_generated = 0
    with Path(args.output).open("w", encoding="utf-8") as f:
        for row in rows:
            qwen_messages = build_qwen_messages(row, args.max_pixels)
            prompt = processor.apply_chat_template(qwen_messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(qwen_messages)
            inputs = processor(
                text=[prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(device)

            start = time.perf_counter()
            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.05,
                )
            runtime = time.perf_counter() - start
            input_len = inputs.input_ids.shape[1]
            generated_trimmed = generated_ids[:, input_len:]
            response = processor.batch_decode(
                generated_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
            generated_tokens = int(generated_trimmed.shape[1])
            total_runtime += runtime
            total_generated += generated_tokens
            out = {
                "id": row.get("id"),
                "images": row.get("images"),
                "response": response,
                "runtime_s": round(runtime, 4),
                "prompt_tokens": int(input_len),
                "generated_tokens": generated_tokens,
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    summary = {
        "records": len(rows),
        "runtime_s": round(total_runtime, 4),
        "sec_per_image": round(total_runtime / len(rows), 4) if rows else 0.0,
        "generated_tokens": total_generated,
        "generated_tokens_per_s": round(total_generated / total_runtime, 4) if total_runtime else 0.0,
        "output": args.output,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
