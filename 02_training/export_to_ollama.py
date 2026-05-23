#!/usr/bin/env python3
"""
Merge LoRA adapter into FunctionGemma base model and convert to GGUF for Ollama.

Usage:
    python 02_training/export_to_ollama.py --adapter mac     # Mac-trained adapter (r=64)
    python 02_training/export_to_ollama.py --adapter colab   # Colab-trained adapter (r=128)

Requirements:
    pip install -r requirements.txt

The script reads a LoRA adapter from 03_artefacts/action/adapter-{mac|colab}/ and
writes a merged HuggingFace model to 03_artefacts/action/merged-model/ (default).
That merged model can then be converted to GGUF with llama.cpp's convert_hf_to_gguf.py.

Paths are resolved relative to the repo root (the parent of this script), so the
command works regardless of where you invoke it from.

Future: when a second model (e.g. router) is added, a --task action|router flag
can select which artefact subtree to operate on. Today the only task is `action`.
"""

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
ARTEFACTS_DIR = REPO_ROOT / "03_artefacts" / "action"

ADAPTER_PATHS = {
    "mac": ARTEFACTS_DIR / "adapter-mac",
    "colab": ARTEFACTS_DIR / "adapter-colab",
}
BASE_MODEL = "unsloth/functiongemma-270m-it"
DEFAULT_OUTPUT_DIR = ARTEFACTS_DIR / "merged-model"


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
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for merged model (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()

    adapter_path = ADAPTER_PATHS[args.adapter]
    if not (adapter_path / "adapter_model.safetensors").exists():
        print(f"ERROR: Adapter weights not found at {adapter_path}/adapter_model.safetensors")
        sys.exit(1)

    print(f"=== LoRA -> Full Model Merge ===")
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
    print(f"     python llama.cpp/convert_hf_to_gguf.py {args.output} --outtype f16 \\")
    print(f"         --outfile 03_artefacts/action/functiongemma-action.gguf")
    print(f"  2. (Optional) Quantize:")
    print(f"     llama.cpp/build/bin/llama-quantize \\")
    print(f"         03_artefacts/action/functiongemma-action.gguf \\")
    print(f"         03_artefacts/action/functiongemma-action-Q8_0.gguf Q8_0")
    print(f"  3. Import in Ollama:")
    print(f"     ollama create functiongemma-action -f 02_training/action/Modelfile")


if __name__ == "__main__":
    main()
