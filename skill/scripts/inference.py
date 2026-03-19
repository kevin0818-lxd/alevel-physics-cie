#!/usr/bin/env python3
"""
Inference script for the A-Level Physics CIE answer template model.

Usage:
  python skill/scripts/inference.py "Your physics question here"
  python skill/scripts/inference.py --file questions.txt
  python skill/scripts/inference.py --interactive

As a library:
  from skill.scripts.inference import generate_template
  print(generate_template("Define specific heat capacity."))
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADAPTER_PATH = PROJECT_ROOT / "adapters"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-MLX-4bit"

_model = None
_tokenizer = None


def load_model(
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_path: Optional[str] = None,
):
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    from mlx_lm import load

    ap = str(adapter_path or DEFAULT_ADAPTER_PATH)
    _model, _tokenizer = load(base_model, adapter_path=ap)
    return _model, _tokenizer


def generate_template(
    question: str,
    max_tokens: int = 400,
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_path: Optional[str] = None,
) -> str:
    from mlx_lm import generate

    model, tokenizer = load_model(base_model, adapter_path)
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens)


def main():
    ap = argparse.ArgumentParser(description="CIE 9702 Physics answer template generator")
    ap.add_argument("question", nargs="?", help="Physics question text")
    ap.add_argument("--file", type=str, help="File with one question per line")
    ap.add_argument("--interactive", action="store_true", help="Interactive mode")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter-path", type=str, default=str(DEFAULT_ADAPTER_PATH))
    args = ap.parse_args()

    if args.interactive:
        print("A-Level Physics CIE — Answer Template Generator")
        print("Type a question and press Enter. Ctrl+C to exit.\n")
        while True:
            try:
                q = input("Q: ").strip()
                if not q:
                    continue
                print()
                print(generate_template(q, args.max_tokens, args.base_model, args.adapter_path))
                print()
            except (KeyboardInterrupt, EOFError):
                print("\nBye.")
                break
    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            questions = [line.strip() for line in f if line.strip()]
        for i, q in enumerate(questions, 1):
            print(f"\n{'='*60}\nQ{i}: {q}\n{'='*60}")
            print(generate_template(q, args.max_tokens, args.base_model, args.adapter_path))
    elif args.question:
        print(generate_template(args.question, args.max_tokens, args.base_model, args.adapter_path))
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
