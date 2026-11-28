"""Tests for the pure parts of get_embedding_for_trial_linkage.py, with a fake bi-encoder.

    pytest clinical_trial_linkage/test_get_embedding_for_trial_linkage.py
"""

import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from get_embedding_for_trial_linkage import INFO_LIST, build_parser, embed_trial, word_segments


def test_word_segments():
    text = ' '.join(f'w{i}' for i in range(1100))
    segments = word_segments(text)
    assert [len(s.split()) for s in segments] == [512, 512, 76]
    assert segments[1].split()[0] == 'w512'
    assert word_segments('  a  b\nc ') == ['a b c']
    assert word_segments('') == []
    assert word_segments('a b c', size=2) == ['a b', 'c']


class FakeBiEncoder:
    """Encodes a text as [number of words, number of characters, 0, ...]."""

    def __init__(self, torch):
        self.torch = torch
        self.calls = []

    def encode(self, texts, convert_to_tensor=True):
        self.calls.append(list(texts))
        if not texts:
            return self.torch.empty(0)
        rows = [self.torch.zeros(768) for _ in texts]
        for row, text in zip(rows, texts):
            row[0], row[1] = len(text.split()), len(text)
        return self.torch.stack(rows)


def test_embed_trial():
    torch = pytest.importorskip('torch')
    study = {'condition_passage': 'Pain, Fever', 'intervention_passage': 'aspirin',
             'official_title': 'A Trial', 'lead_sponsor': 'ACME',
             'brief_summary': ' '.join(['word'] * 600), 'eligibility': ''}
    encoder = FakeBiEncoder(torch)
    got = embed_trial(study, encoder)

    assert list(got) == [f'{info}_embedding' for info in INFO_LIST]
    # the four short fields are lowercased and encoded together, one row each
    assert encoder.calls[0] == ['pain, fever', 'aspirin', 'a trial', 'acme']
    assert got['official_title_embedding'].shape == (768,)
    assert got['official_title_embedding'][1] == len('a trial')
    # a long field is cut into 512-word segments whose embeddings are averaged
    assert encoder.calls[1] == [' '.join(['word'] * 512), ' '.join(['word'] * 88)]
    assert got['brief_summary_embedding'].shape == (1, 768)
    assert got['brief_summary_embedding'][0, 0] == pytest.approx((512 + 88) / 2)
    # an empty long field gives an empty tensor, which the linkage step turns into zeros
    assert encoder.calls[2] == []
    assert got['eligibility_embedding'].shape[0] == 0


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert (args.save_path, args.dev, args.num_workers, args.gpu_ids) == ('', False, 2, '0,1')


def test_imports_without_torch_or_sentence_transformers():
    code = ("import sys; sys.modules['torch'] = None; sys.modules['sentence_transformers'] = None; "
            "import get_embedding_for_trial_linkage, create_trial_linkage")
    subprocess.run([sys.executable, '-c', code], cwd=HERE, check=True)
