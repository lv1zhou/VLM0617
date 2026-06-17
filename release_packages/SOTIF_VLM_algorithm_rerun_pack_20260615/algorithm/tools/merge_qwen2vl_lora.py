#!/usr/bin/env python3
"""Merge a Qwen2-VL LoRA adapter into the base model for lower-overhead inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    processor.save_pretrained(out_dir)
    print(f"merged_model={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
