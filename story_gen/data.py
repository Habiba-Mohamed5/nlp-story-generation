"""Text loading and tokenisation for the story generator.

Corpus: Grimms' Fairy Tales (Project Gutenberg #2591), public domain.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

DATA_PATH = os.path.join("data", "grimms.txt")


def load_corpus(path: str = DATA_PATH) -> str:
    with open(path, encoding="utf-8", errors="ignore") as fh:
        text = fh.read()
    start = text.find("*** START OF")
    if start != -1:
        text = text[text.find("\n", start) + 1:]
    end = text.find("*** END OF")
    if end != -1:
        text = text[:end]
    text = text.replace("_", "").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    """Words and punctuation as separate tokens, so punctuation is learnable."""
    return re.findall(r"[A-Za-z']+|[.,!?;:]", text.lower())


def build_vocab(tokens: List[str], max_words: int = 8000) -> Dict[str, int]:
    from collections import Counter

    counts = Counter(tokens)
    vocabulary = {"<pad>": 0, "<unk>": 1}
    for word, _ in counts.most_common(max_words):
        vocabulary.setdefault(word, len(vocabulary))
    return vocabulary


def encode(tokens: List[str], vocabulary: Dict[str, int]) -> List[int]:
    return [vocabulary.get(token, vocabulary["<unk>"]) for token in tokens]


def detokenize(tokens: List[str]) -> str:
    """Join tokens back into readable text: no space before punctuation."""
    text = ""
    for token in tokens:
        if token in ".,!?;:":
            text += token
        elif text:
            text += " " + token
        else:
            text = token
    return text


def make_sequences(ids: List[int], length: int = 32, stride: int = 16) -> List[Tuple[List[int], List[int]]]:
    pairs = []
    for start in range(0, len(ids) - length - 1, stride):
        chunk = ids[start:start + length + 1]
        pairs.append((chunk[:-1], chunk[1:]))
    return pairs
