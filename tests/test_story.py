import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from story_gen.data import build_vocab, detokenize, load_corpus, make_sequences, tokenize  # noqa: E402


def test_corpus_is_cleaned_of_the_gutenberg_header():
    text = load_corpus()
    assert 'START OF THE PROJECT GUTENBERG' not in text
    assert len(text) > 100000


def test_tokenizer_keeps_punctuation_separate():
    tokens = tokenize('The king said, "Go!"')
    assert 'the' in tokens
    assert ',' in tokens
    assert '!' in tokens


def test_vocabulary_is_stable_and_bounded():
    tokens = tokenize('the king the queen the king')
    vocab = build_vocab(tokens, max_words=3)
    assert vocab['the'] == 2
    assert len(vocab) <= 5
    assert build_vocab(tokens, max_words=3) == vocab


def test_sequences_have_the_requested_length():
    pairs = make_sequences(list(range(100)), length=10, stride=10)
    assert len(pairs) == 9
    assert len(pairs[0][0]) == 10


def test_detokenize_puts_no_space_before_punctuation():
    assert detokenize(['the', 'king', ',', 'said', '.']) == 'the king, said.'


def test_trained_model_generates_the_requested_length():
    path = os.path.join('models', 'lstm_story.pt')
    if not os.path.exists(path):
        pytest.skip('model not trained')
    from train_lstm import StoryLSTM, generate

    checkpoint = torch.load(path, map_location='cpu')
    vocab = checkpoint['vocab']
    config = checkpoint['config']
    index_to_word = {index: word for word, index in vocab.items()}
    model = StoryLSTM(len(vocab), config['embedding'], config['hidden'], config['layers'])
    model.load_state_dict(checkpoint['state_dict'])
    samples = generate(model, vocab, index_to_word, ['the king'], 1, 12, 0.8, 0)
    assert len(samples) == 1
    assert samples[0]['text'].startswith('the king')
