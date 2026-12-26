#!/usr/bin/env python3
"""Train a word-level LSTM on Grimms' Fairy Tales, from scratch.

This is the honest half of the project: a small model this repo trains itself,
with a real loss curve, real samples and real limits. It will not write a
coherent page - it learns the shape of fairy-tale English in a few minutes of
CPU training.

    python train_lstm.py --epochs 5
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn

from story_gen.data import build_vocab, detokenize, encode, load_corpus, make_sequences, tokenize

MODEL_DIR = "models"
REPORT_DIR = "reports"


class StoryLSTM(nn.Module):
    def __init__(self, vocab_size: int, embedding: int = 128, hidden: int = 256, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding)
        self.lstm = nn.LSTM(embedding, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        output, hidden = self.lstm(embedded, hidden)
        return self.head(output), hidden


def train(args) -> dict:
    torch.manual_seed(args.seed)
    text = load_corpus()
    tokens = tokenize(text)
    vocab = build_vocab(tokens, args.max_words)
    ids = encode(tokens, vocab)
    pairs = make_sequences(ids, args.length, args.stride)
    print(f"corpus: {len(tokens)} tokens, vocab {len(vocab)}, sequences {len(pairs)}")

    index_to_word = {index: word for word, index in vocab.items()}
    inputs = torch.tensor([pair[0] for pair in pairs], dtype=torch.long)
    targets = torch.tensor([pair[1] for pair in pairs], dtype=torch.long)

    model = StoryLSTM(len(vocab), args.embedding, args.hidden, args.layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(inputs.size(0))
        total_loss, batches = 0.0, 0
        for start in range(0, inputs.size(0), args.batch_size):
            batch = permutation[start:start + args.batch_size]
            x, y = inputs[batch], targets[batch]
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss)
            batches += 1
        average = total_loss / max(1, batches)
        perplexity = float(torch.exp(torch.tensor(average)))
        history.append({"epoch": epoch, "loss": round(average, 4), "perplexity": round(perplexity, 2),
                        "seconds": round(time.time() - started, 1)})
        print(f"epoch {epoch}/{args.epochs}  loss {average:.4f}  perplexity {perplexity:.2f}")

    torch.save({"state_dict": model.state_dict(), "vocab": vocab,
                "config": {"embedding": args.embedding, "hidden": args.hidden, "layers": args.layers}},
               os.path.join(MODEL_DIR, "lstm_story.pt"))

    # A short sample at the end of training, saved with the numbers.
    samples = generate(model, vocab, index_to_word, ["the king", "the girl"], args.samples, 80, 0.8, args.seed)
    with open(os.path.join(REPORT_DIR, "training.json"), "w") as fh:
        json.dump({"corpus_tokens": len(tokens), "vocab_size": len(vocab), "sequences": len(pairs),
                   "history": history, "seconds": round(time.time() - started, 1), "samples": samples}, fh, indent=2)
    plot_curve(history, os.path.join(REPORT_DIR, "training_curve.png"))
    return {"history": history, "samples": samples}


def plot_curve(history, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 3.8))
    axis.plot([row["epoch"] for row in history], [row["loss"] for row in history], marker="o")
    axis.set_xlabel("epoch")
    axis.set_ylabel("cross-entropy loss (nats/token)")
    axis.set_title("Word-level LSTM trained from scratch on Grimms' Fairy Tales")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


@torch.no_grad()
def generate(model, vocab, index_to_word, prompts, count: int, max_new_tokens: int,
             temperature: float, seed: int = 0) -> list:
    torch.manual_seed(seed)
    model.eval()
    outputs = []
    for prompt in prompts:
        tokens = tokenize(prompt) or ["the"]
        ids = [vocab.get(token, vocab["<unk>"]) for token in tokens]
        input_tensor = torch.tensor([ids], dtype=torch.long)
        hidden = None
        _, hidden = model(input_tensor[:, :-1], hidden) if len(ids) > 1 else model(input_tensor, hidden)
        next_id = ids[-1]
        produced = list(tokens)
        for _ in range(max_new_tokens):
            logits, hidden = model(torch.tensor([[next_id]]), hidden)
            scaled = logits[0, -1] / max(1e-6, temperature)
            probabilities = torch.softmax(scaled, dim=-1)
            next_id = int(torch.multinomial(probabilities, 1))
            produced.append(index_to_word.get(next_id, "<unk>"))
        outputs.append({"prompt": prompt, "text": detokenize(produced)})
    return outputs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--length", type=int, default=32)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--embedding", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-words", type=int, default=8000)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    result = train(args)
    print(json.dumps({"epochs": len(result["history"]), "final_loss": result["history"][-1]["loss"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
