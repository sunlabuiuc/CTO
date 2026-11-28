"""Tests for clean_and_extract_final_outcomes.py on a few synthetic LLM replies."""

import json
import os
import runpy
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import clean_and_extract_final_outcomes

SCRIPT = os.path.join(HERE, 'clean_and_extract_final_outcomes.py')


def _layout(tmp_path):
    base = tmp_path / 'llm_predictions_on_pubmed'
    responses = base / 'gpt_responses'
    responses.mkdir(parents=True)
    top2 = pd.DataFrame({
        'nct_id': ['NCT001', 'NCT002', 'NCT003', 'NCT004', 'NCT005', 'NCT006', 'NCT007'],
        'official_title': ['t1', 't2', 't3', 't4', 't5', 't6', 't7'],
        'top_1_similar_article_title': ['a1', 'a2', 'a3', 'a4', 'a5', 'a6', None],
    })
    top2.to_csv(base / 'top_2_extracted_pubmed_articles.csv', index=False)

    def reply(nct_id, outcome):
        (responses / f'{nct_id}_gpt_response.json').write_text(json.dumps({'description': 'd', 'outcome': outcome}))

    reply('NCT001', 'success')
    # Replies that were not valid JSON are stored as text and parsed by string splitting.
    (responses / 'NCT002_gpt_response.txt').write_text(
        '{"description": "no effect, sadly", "outcome": "fail", "outcome reasoning": "p = 0.4"')
    reply('NCT003', 'unsure')
    reply('NCT004', 'partial success')
    reply('NCT005', 'maybe')                # not in the mapping: becomes NaN
    # NCT006 has no reply at all.
    reply('NCT007', 'Fail')                 # dropped: no top-1 article
    return base


def _expected_rows():
    return [('NCT001', 'Success'), ('NCT002', 'Failure'), ('NCT003', 'Not sure'), ('NCT004', 'Success'),
            ('NCT005', None)]


def _rows(df):
    return [(n, None if pd.isna(o) else o) for n, o in zip(df['nctid'], df['outcome'])]


def test_main_merges_outcomes_maps_labels_and_writes_csv(tmp_path):
    base = _layout(tmp_path)
    clean_and_extract_final_outcomes.main(str(base / 'gpt_responses'),
                                          str(base / 'top_2_extracted_pubmed_articles.csv'))
    out = pd.read_csv(base / 'pubmed_gpt_outcomes.csv')
    assert list(out.columns) == ['nctid', 'official_title', 'top_1_similar_article_title', 'outcome']
    assert _rows(out) == _expected_rows()


def test_cli_reads_and_writes_under_save_path(tmp_path, monkeypatch, capsys):
    base = _layout(tmp_path)
    monkeypatch.setattr(sys, 'argv', [SCRIPT, '--save_path', str(tmp_path)])
    runpy.run_path(SCRIPT, run_name='__main__')
    assert _rows(pd.read_csv(base / 'pubmed_gpt_outcomes.csv')) == _expected_rows()
    assert 'pubmed_gpt_outcomes.csv' in capsys.readouterr().out


def test_cli_requires_save_path(monkeypatch):
    monkeypatch.setattr(sys, 'argv', [SCRIPT])
    with pytest.raises(ValueError, match='Please provide the path to save the LLM decisions'):
        runpy.run_path(SCRIPT, run_name='__main__')


@pytest.mark.parametrize('text, expected', [
    ('{"outcome": "success", "outcome reasoning": "p < 0.05"}', 'success'),
    ('{"description": "a, b", "outcome":"fail"}', 'fail'),
    # The last "outcome": key wins, and the value is cut at the first comma.
    ('"outcome": "unsure", ... "outcome": "partial success, mostly"', 'partial success'),
])
def test_outcome_from_text(text, expected):
    assert clean_and_extract_final_outcomes.outcome_from_text(text) == expected
