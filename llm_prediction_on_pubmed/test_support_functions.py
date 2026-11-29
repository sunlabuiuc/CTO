"""Tests for the intervention, trial-info, date-parsing, article-filtering and top-2 helpers in support_functions.py."""

import datetime
import json
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# clinical_trial_linkage/ also has a support_functions.py; drop any cached copy so this folder's is used.
sys.modules.pop('support_functions', None)

from support_functions import (drug_biologics_nct_ids, extract_similar_pubmed_articles, extract_study_basic_info,
                               filter_articles, parse_date)


# ---------- drug_biologics_nct_ids ----------

def test_drug_biologics_nct_ids_keeps_drug_and_biological_rows_in_file_order(tmp_path):
    path = tmp_path / 'interventions.txt'
    path.write_text(
        'id|nct_id|intervention_type|name\n'
        '1|NCT001|Drug|aspirin\n'
        '2|NCT002|Device|stent\n'
        '3|NCT003|Biological|vaccine\n'
        '4|NCT001|DRUG|placebo\n'
        '5|NCT004|Behavioral|diet\n'
        '6|NCT005||unknown\n'
    )
    # Case-insensitive match; duplicates are kept; missing types are dropped.
    assert drug_biologics_nct_ids(str(path)) == ['NCT001', 'NCT003', 'NCT001']


def test_drug_biologics_nct_ids_returns_empty_list_when_no_drug_or_biological(tmp_path):
    path = tmp_path / 'interventions.txt'
    path.write_text('id|nct_id|intervention_type\n1|NCT010|Procedure\n')
    assert drug_biologics_nct_ids(str(path)) == []


# ---------- extract_study_basic_info ----------

def test_extract_study_basic_info_reads_pipe_file_and_falls_back_to_brief_title(tmp_path):
    path = tmp_path / 'studies.txt'
    path.write_text(
        'nct_id|brief_title|official_title|start_date|completion_date\n'
        'NCT001|Short one|Official one|2010-01-01|2012-06-30\n'
        'NCT002|Short two||2011-02-01|\n'
    )
    info = extract_study_basic_info(str(path))
    assert info == {
        'NCT001': {'official_title': 'Official one', 'start_date': '2010-01-01', 'completion_date': '2012-06-30'},
        'NCT002': {'official_title': 'Short two', 'start_date': '2011-02-01', 'completion_date': ''},
    }


def test_extract_study_basic_info_respects_info_to_extract(tmp_path):
    path = tmp_path / 'studies.txt'
    path.write_text('nct_id|brief_title|official_title|phase\nNCT009|b|o|Phase 2\n')
    assert extract_study_basic_info(str(path), info_to_extract=['phase']) == {'NCT009': {'phase': 'Phase 2'}}


# ---------- parse_date ----------

@pytest.mark.parametrize('text, expected', [
    ('2015 Mar 3', datetime.datetime(2015, 3, 3)),
    ('2015 Mar', datetime.datetime(2015, 3, 1)),
    ('2015', datetime.datetime(2015, 1, 1)),
    ('Spring 2014', datetime.datetime(2014, 1, 1)),
    # Month ranges fall through to the year-only regex fallback, so the month is lost.
    ('2010 May-Jun', datetime.datetime(2010, 1, 1)),
    ('1999 Dec-2000 Jan', datetime.datetime(1999, 1, 1)),
])
def test_parse_date_formats(text, expected):
    assert parse_date(text) == expected


def test_parse_date_raises_without_a_year():
    with pytest.raises(ValueError):
        parse_date('unknown')


# ---------- filter_articles ----------

def _ref(ref_type, date, abstract='', title='t'):
    return {'Reference type': ref_type, 'Date of Publication': date, 'Abstract': abstract, 'Title': title}


def _write_refs(folder, nct_id, refs, stored_nct_id=None):
    path = folder / f'{nct_id}_pubmed_abs.json'
    path.write_text(json.dumps({'nct_id': stored_nct_id or nct_id, 'References': refs}))
    return str(path)


def _titles(articles):
    return [a['Title'] for a in articles]


def test_filter_articles_without_completion_date_keeps_typed_refs_mentioning_the_trial(tmp_path):
    refs = [
        _ref('Derived', '2010', 'see NCT001', 'derived-mentions'),
        _ref('RESULT', '2010', 'no id here', 'result-silent'),
        _ref('background', '2010', 'NCT001', 'background'),
        _ref('search_result', '', 'NCT001 results', 'search-mentions'),
    ]
    files = [_write_refs(tmp_path, 'NCT001', refs)]
    info = {'NCT001': {'completion_date': ''}}
    assert _titles(filter_articles('NCT001', info, files)) == ['derived-mentions', 'search-mentions']


def test_filter_articles_keeps_refs_published_within_five_years_of_completion(tmp_path):
    refs = [
        _ref('result', '2019 Dec 31', '', 'edge-in'),        # completion + 1825 days
        _ref('result', '2020 Jan', 'NCT001', 'edge-out'),     # one day too late
        _ref('derived', '2016', '', 'early'),
        _ref('result', '', 'NCT001', 'undated-mentions'),
        _ref('result', '', 'other', 'undated-silent'),
        _ref('background', '2016', 'NCT001', 'background'),
    ]
    files = [_write_refs(tmp_path, 'NCT001', refs)]
    info = {'NCT001': {'completion_date': '2015-01-01'}}
    assert _titles(filter_articles('NCT001', info, files)) == ['edge-in', 'early', 'undated-mentions']


def test_filter_articles_falls_back_to_refs_mentioning_the_trial_when_none_in_window(tmp_path):
    refs = [
        _ref('result', '2030', 'NCT001 late paper', 'late-mentions'),
        _ref('derived', '2031', 'silent', 'late-silent'),
    ]
    files = [_write_refs(tmp_path, 'NCT001', refs)]
    info = {'NCT001': {'completion_date': '2015-01-01'}}
    assert _titles(filter_articles('NCT001', info, files)) == ['late-mentions']


def test_filter_articles_ignores_other_trials_and_mismatched_files(tmp_path):
    other = _write_refs(tmp_path, 'NCT002', [_ref('result', '2016', 'NCT001')])
    mismatched = _write_refs(tmp_path, 'NCT001', [_ref('result', '2016', 'NCT001')], stored_nct_id='NCT003')
    info = {'NCT001': {'completion_date': '2015-01-01'}}
    assert filter_articles('NCT001', info, [other, mismatched]) == []


# ---------- extract_similar_pubmed_articles ----------

class _FakeEncoder:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, text):
        return self.vectors[text]


def _cos_sim(a, b):
    return np.array([[float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))]])


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    fake = types.ModuleType('sentence_transformers')
    fake.util = types.SimpleNamespace(cos_sim=_cos_sim)
    monkeypatch.setitem(sys.modules, 'sentence_transformers', fake)
    return fake


def test_extract_similar_pubmed_articles_returns_two_most_similar_titles(fake_sentence_transformers):
    encoder = _FakeEncoder({
        'trial title': np.array([1.0, 0.0]),
        'close': np.array([0.9, 0.1]),
        'far': np.array([0.0, 1.0]),
        'middle': np.array([0.5, 0.5]),
    })
    articles = [{'Title': 'far'}, {'Title': 'close'}, {'Title': 'middle'}]
    info = {'NCT001': {'official_title': 'trial title'}}
    top = extract_similar_pubmed_articles('NCT001', info, articles, encoder)
    assert _titles(top) == ['close', 'middle']
    assert top[0]['similarity'].item() == pytest.approx(0.9 / np.sqrt(0.82))
    # Every input article gets its similarity attached, not only the returned ones.
    assert 'similarity' in articles[0]


def test_extract_similar_pubmed_articles_with_a_single_article(fake_sentence_transformers):
    encoder = _FakeEncoder({'trial title': np.array([1.0, 0.0]), 'only': np.array([1.0, 1.0])})
    top = extract_similar_pubmed_articles('NCT001', {'NCT001': {'official_title': 'trial title'}},
                                          [{'Title': 'only'}], encoder)
    assert _titles(top) == ['only']
