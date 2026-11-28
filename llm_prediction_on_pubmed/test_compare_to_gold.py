"""Tests for compare_to_gold.py on a handful of synthetic replies."""

import json
import os
import runpy
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import compare_to_gold


def _replies(tmp_path):
    d = tmp_path / 'gpt_responses'
    d.mkdir()
    (d / 'NCT1_gpt_response.json').write_text(json.dumps({'outcome': 'success'}))
    (d / 'NCT2_gpt_response.json').write_text(json.dumps({'outcome': 'fail'}))
    (d / 'NCT3_gpt_response.json').write_text(json.dumps({'outcome': 'unsure'}))
    (d / 'NCT4_gpt_response.txt').write_text('oops {"outcome": "partial success", "x": 1')
    (d / 'NCT5_gpt_response.json').write_text('{not json')
    (d / 'NCT6_gpt_response.json').write_text(json.dumps({'outcome': 'maybe'}))
    (d / 'notes.txt').write_text('ignored')
    return d


def test_read_outcomes_maps_like_the_cleanup_step(tmp_path):
    outcomes = compare_to_gold.read_outcomes(str(_replies(tmp_path)))
    assert outcomes == {'NCT1': 'Success', 'NCT2': 'Failure', 'NCT3': 'Not sure', 'NCT4': 'Success',
                        'NCT5': None, 'NCT6': None}


def test_score_counts_abstentions_and_legacy_polarity():
    outcomes = {'A': 'Success', 'B': 'Failure', 'C': 'Not sure', 'D': None, 'E': 'Success', 'X': 'Success'}
    gold = {'A': 1, 'B': 1, 'C': 0, 'D': 1, 'E': 0, 'F': 1}
    r = compare_to_gold.score(outcomes, gold)
    assert (r['gold_trials'], r['with_reply'], r['answered'], r['unparsed']) == (6, 5, 3, 1)
    assert r['outcomes'] == {'Success': 2, 'Failure': 1, 'Not sure': 1}
    assert r['coverage'] == pytest.approx(3 / 5)
    assert r['accuracy'] == pytest.approx(1 / 3)          # A right, B and E wrong
    # legacy: votes A1 B0 C0 D0 E1 against gold 1 1 0 1 0 -> A and C right
    assert r['legacy_accuracy'] == pytest.approx(2 / 5)


def test_score_with_no_overlap_reports_zero_coverage():
    r = compare_to_gold.score({'A': 'Success'}, {'B': 1})
    assert r['with_reply'] == 0 and r['coverage'] == 0.0 and 'accuracy' not in r


def test_cli_prints_and_writes_scores(tmp_path, monkeypatch, capsys):
    d = _replies(tmp_path)
    gold = tmp_path / 'gold.csv'
    gold.write_text('nct_id,labels,other\nNCT1,1,a\nNCT2,0,b\nNCT3,1,c\nNCT9,-1,d\n')
    out = tmp_path / 'scores.json'
    monkeypatch.setattr(sys, 'argv', ['compare_to_gold.py', '--responses_dir', str(d), '--gold', str(gold),
                                      '--json', str(out)])
    runpy.run_path(os.path.join(HERE, 'compare_to_gold.py'), run_name='__main__')
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out.read_text())
    assert printed['gold_trials'] == 3 and printed['answered'] == 2 and printed['accuracy'] == 1.0
