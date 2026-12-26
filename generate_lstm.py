#!/usr/bin/env python3
"""Generate stories with the LSTM this repo trained itself.

    python generate_lstm.py --prompt "the king" --count 3 --temperature 0.8
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from train_lstm import StoryLSTM, generate

MODEL_PATH = os.path.join("models", "lstm_story.pt")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", nargs="*", default=["the king", "the girl", "the old woman"])
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--out", default=os.path.join("samples", "lstm_samples.json"))
    args = ap.parse_args()

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    vocab = checkpoint["vocab"]
    config = checkpoint["config"]
    index_to_word = {index: word for word, index in vocab.items()}
    model = StoryLSTM(len(vocab), config["embedding"], config["hidden"], config["layers"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    prompts = [prompt for prompt in args.prompt for _ in range(args.count)]
    samples = generate(model, vocab, index_to_word, prompts, args.count, args.tokens, args.temperature, 0)
    for sample in samples:
        print("-" * 70)
        print(sample["text"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "model": "word-level LSTM trained in this repo (train_lstm.py)",
        "pretrained": False,
        "settings": {"temperature": args.temperature, "max_new_tokens": args.tokens},
        "samples": samples,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
