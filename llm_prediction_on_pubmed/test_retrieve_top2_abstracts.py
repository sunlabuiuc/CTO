"""Tests for retrieve_top2_abstracts.main with a fake sentence-transformers encoder (no model download)."""

import json
import os
import runpy
import sys
import types

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# clinical_trial_linkage/ also has a support_functions.py; drop any cached copy so this folder's is used.
sys.modules.pop('support_functions', None)

import retrieve_top2_abstracts

# Title -> embedding. Trial titles point along x; article titles are placed at known angles to them.
VECTORS = {
    'alpha trial': [1.0, 0.0],
    'beta trial': [1.0, 0.0],
    'delta trial': [1.0, 0.0],
    'close': [0.9, 0.1],
    'middle': [0.5, 0.5],
    'far': [0.0, 1.0],
    'beta paper': [0.2, 0.8],
    'delta paper': [0.7, 0.3],
}


class _FakeEncoder:
    def __init__(self, modules=None):
        self.modules = modules

    def encode(self, text):
        return np.array(VECTORS[text])


def _cos_sim(a, b):
    return np.array([[float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))]])


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    fake = types.ModuleType('sentence_transformers')
    fake.SentenceTransformer = _FakeEncoder
    fake.util = types.SimpleNamespace(cos_sim=_cos_sim)
    fake.models = types.SimpleNamespace(
        Transformer=lambda name: types.SimpleNamespace(name=name, get_word_embedding_dimension=lambda: 2),
        Pooling=lambda dim: types.SimpleNamespace(dim=dim),
    )
    monkeypatch.setitem(sys.modules, 'sentence_transformers', fake)
    return fake


def _article(pmid, title, ref_type='result', date='2016', abstract=''):
    return {'PMID': pmid, 'PMC ID': f'PMC{pmid}', 'Title': title, 'Abstract': abstract, 'Date of Publication': date,
            'Reference type': ref_type, 'Journal Title': f'J{pmid}', 'Author(s) Affiliation': f'Aff{pmid}'}


def _layout(tmp_path, refs_by_trial):
    data_dir = tmp_path / 'ctti'
    data_dir.mkdir()
    (data_dir / 'studies.txt').write_text(
        'nct_id|brief_title|official_title|start_date|completion_date\n'
        'NCT001|a|alpha trial|2010-01-01|2015-01-01\n'
        'NCT002|b|beta trial|2011-01-01|\n'
        'NCT003|c|gamma trial|2012-01-01|2015-01-01\n'
        'NCT004|d|delta trial|2013-01-01|2016-01-01\n'
    )
    extracted = tmp_path / 'extracted_pubmed'
    extracted.mkdir()
    for nct_id, refs in refs_by_trial.items():
        (extracted / f'{nct_id}_pubmed_abs.json').write_text(json.dumps({'nct_id': nct_id, 'References': refs}))
    (tmp_path / 'logs').mkdir()
    save_path = tmp_path / 'llm_predictions_on_pubmed'
    save_path.mkdir()
    return data_dir, save_path


REFS = {
    'NCT001': [_article('pF', 'far'), _article('pA', 'close'), _article('pM', 'middle')],
    'NCT002': [_article('pB', 'beta paper', ref_type='derived', date='', abstract='about NCT002')],
    'NCT003': [_article('pG', 'middle', ref_type='background')],   # nothing usable: trial skipped
}


def test_main_builds_top2_table_for_new_trials(tmp_path, monkeypatch, fake_sentence_transformers):
    data_dir, save_path = _layout(tmp_path, REFS)
    monkeypatch.chdir(save_path)

    retrieve_top2_abstracts.main(str(data_dir), str(save_path))

    df = pd.read_csv(save_path / 'top_2_extracted_pubmed_articles.csv').set_index('nct_id')
    assert sorted(df.index) == ['NCT001', 'NCT002']
    one = df.loc['NCT001']
    assert one['official_title'] == 'alpha trial'
    assert one['completion_date'] == '2015-01-01'
    assert (one['top_1_similar_article_PMID'], one['top_2_similar_article_PMID']) == ('pA', 'pM')
    assert one['top_1_similar_article_similarity_score'] == pytest.approx(0.9 / np.sqrt(0.82))
    assert one['top_1_similar_article_journal'] == 'JpA'
    assert one['top_1_similar_article_PMCID'] == 'PMCpA'
    assert one['top_1_similar_article_author_affiliation'] == 'AffpA'
    assert one['top_1_similar_article_type'] == 'result'
    assert one['top_1_similar_article_pub_date'] == 2016
    two = df.loc['NCT002']
    assert two['top_1_similar_article_PMID'] == 'pB'
    assert pd.isna(two['top_2_similar_article_PMID'])

    assert sorted(np.load(save_path / 'updated_new_nct_id.npy')) == ['NCT001', 'NCT002']
    log = (tmp_path / 'logs' / 'pubmed_reference_logs.txt').read_text()
    assert 'Top 2 similar articles extracted' in log
    assert 'Numeber of nct_ids: 2' in log


def test_cli_accepts_relative_paths(tmp_path, monkeypatch, fake_sentence_transformers):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    _layout(run_dir, REFS)
    monkeypatch.chdir(tmp_path)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'retrieve_top2_abstracts.py')
    monkeypatch.setattr(sys, 'argv', [script, '--data_path', 'run/ctti', '--save_path', 'run'])

    # The script changes into <save_path>/llm_predictions_on_pubmed before reading either path.
    runpy.run_path(script, run_name='__main__')

    df = pd.read_csv(run_dir / 'llm_predictions_on_pubmed' / 'top_2_extracted_pubmed_articles.csv')
    assert sorted(df['nct_id']) == ['NCT001', 'NCT002']
    assert 'Top 2 similar articles extracted' in (run_dir / 'logs' / 'pubmed_reference_logs.txt').read_text()


def test_main_updates_only_trials_whose_top2_changed(tmp_path, monkeypatch, fake_sentence_transformers):
    refs = dict(REFS, NCT004=[_article('pD', 'delta paper')])
    data_dir, save_path = _layout(tmp_path, refs)
    monkeypatch.chdir(save_path)
    previous = pd.DataFrame([
        {'nct_id': 'NCT001', 'official_title': 'alpha trial',
         'top_1_similar_article_PMID': 'pA', 'top_2_similar_article_PMID': 'pM'},    # unchanged
        {'nct_id': 'NCT002', 'official_title': 'beta trial',
         'top_1_similar_article_PMID': 'pOld', 'top_2_similar_article_PMID': None},  # changed
    ])
    previous.to_csv(save_path / 'top_2_extracted_pubmed_articles.csv', index=False)

    retrieve_top2_abstracts.main(str(data_dir), str(save_path))

    df = pd.read_csv(save_path / 'top_2_extracted_pubmed_articles.csv').set_index('nct_id')
    assert sorted(df.index) == ['NCT001', 'NCT002', 'NCT004']
    # The unchanged row is kept as it was (no new columns were filled for it).
    assert pd.isna(df.loc['NCT001', 'top_1_similar_article_title'])
    assert df.loc['NCT002', 'top_1_similar_article_PMID'] == 'pB'
    assert df.loc['NCT004', 'top_1_similar_article_PMID'] == 'pD'

    assert list(np.load(save_path / 'updated_new_nct_id.npy')) == ['NCT004', 'NCT002']
    log = (tmp_path / 'logs' / 'pubmed_reference_logs.txt').read_text()
    assert "Updated 1 nct_id: ['NCT002']" in log
    assert "New 1 nct_id: ['NCT004']" in log
