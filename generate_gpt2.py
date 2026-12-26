#!/usr/bin/env python3
"""Generate stories with a pretrained small language model (distilgpt2).

This is the half of the project that is *not* trained here: distilgpt2 comes
from Hugging Face with its own pretraining on a web corpus. No fine-tuning is
done in this script, and the README says so. Use it as the fluent baseline
against the LSTM this repo trains from scratch.

    python generate_gpt2.py --prompt "the little girl found a key" --count 3
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "distilgpt2"
SAMPLES_DIR = "samples"

DEFAULT_PROMPTS = [
    "Once upon a time, in a village at the edge of the forest,",
    "The girl opened the wooden door and saw",
    "The old king promised half his kingdom to whoever could",
]


def load(model_name: str = MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def generate(tokenizer, model, prompt: str, max_new_tokens: int = 90, temperature: float = 0.9,
             top_p: float = 0.95, seed: int = 0) -> str:
    torch.manual_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", nargs="*", default=DEFAULT_PROMPTS)
    ap.add_argument("--count", type=int, default=1, help="samples per prompt")
    ap.add_argument("--max-new-tokens", type=int, default=90)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=os.path.join(SAMPLES_DIR, "gpt2_samples.json"))
    args = ap.parse_args()

    tokenizer, model = load(args.model)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    results = []
    started = time.time()
    for prompt in args.prompt:
        for index in range(args.count):
            seed = index
            text = generate(tokenizer, model, prompt, args.max_new_tokens, args.temperature, args.top_p, seed)
            results.append({"prompt": prompt, "seed": seed, "text": text})
            print("-" * 70)
            print(text)

    payload = {
        "model": args.model,
        "pretrained": True,
        "fine_tuned_here": False,
        "settings": {"temperature": args.temperature, "top_p": args.top_p,
                     "max_new_tokens": args.max_new_tokens},
        "seconds": round(time.time() - started, 1),
        "samples": results,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out} ({len(results)} samples, {payload['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
