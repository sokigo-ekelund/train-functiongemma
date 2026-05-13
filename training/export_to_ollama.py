#!/usr/bin/env python3
"""
Merge LoRA adapter into FunctionGemma base model and convert to GGUF for Ollama.

Usage:
    python training/export_to_ollama.py --adapter mac     # Mac-trained adapter (r=64)
    python training/export_to_ollama.py --adapter colab   # Colab-trained adapter (r=128)

Requirements:
    pip install -r requirements.txt

The script outputs a merged HuggingFace model directory (default: ./merged-model
relative to current working directory, typically the repo root) that can then be
converted to GGUF with llama.cpp's convert_hf_to_gguf.py.

Adapter paths are resolved relative to this script, so it works regardless of
where you invoke it from.
"""

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ADAPTER_PATHS = {
    "mac": SCRIPT_DIR / "tasks" / "aktor" / "adapter-mac",
    "colab": SCRIPT_DIR / "tasks" / "aktor" / "adapter-colab",
}
BASE_MODEL = "unsloth/functiongemma-270m-it"
OUTPUT_DIR = Path("merged-model")


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument(
        "--adapter",
        choices=["mac", "colab"],
        default="mac",
        help="Which LoRA adapter to use (default: mac)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Output directory for merged model (default: {OUTPUT_DIR})",
    )
    args = parser.parse_args()

    adapter_path = ADAPTER_PATHS[args.adapter]
    if not (adapter_path / "adapter_model.safetensors").exists():
        print(f"ERROR: Adapter weights not found at {adapter_path}/adapter_model.safetensors")
        sys.exit(1)

    print(f"=== LoRA → Full Model Merge ===")
    print(f"Base model:  {BASE_MODEL}")
    print(f"Adapter:     {adapter_path}")
    print(f"Output:      {args.output}")
    print()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
        device_map="cpu",
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))

    print(f"Loading LoRA adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(base_model, str(adapter_path))

    print("Merging LoRA weights into base model...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {args.output}/...")
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output))
    tokenizer.save_pretrained(str(args.output))

    param_count = sum(p.numel() for p in model.parameters())
    print()
    print(f"Done! Merged model saved ({param_count / 1e6:.0f}M parameters)")
    print()
    print("Next steps:")
    print(f"  1. Convert to GGUF:")
    print(f"     python llama.cpp/convert_hf_to_gguf.py {args.output} --outtype f16 --outfile functiongemma-sidecar.gguf")
    print(f"  2. (Optional) Quantize:")
    print(f"     llama.cpp/build/bin/llama-quantize functiongemma-sidecar.gguf functiongemma-sidecar-Q8_0.gguf Q8_0")
    print(f"  3. Import in Ollama:")
    print(f"     ollama create functiongemma-sidecar -f training/tasks/aktor/Modelfile")


if __name__ == "__main__":
    main()
