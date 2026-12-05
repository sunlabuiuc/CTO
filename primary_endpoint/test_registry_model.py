import json

import numpy as np
import pandas as pd
import pytest

import registry_features as RF
import registry_model as RM

PHASES = ['I', 'II', 'III']


def ctgov_record(nct_id, good):
    word = 'superior response' if good else 'toxicity concern'
    return {'protocolSection': {
        'identificationModule': {'nctId': nct_id, 'officialTitle': f'Study of drugx with {word}', 'briefTitle': 'x'},
        'designModule': {'designInfo': {'allocation': 'RANDOMIZED' if good else 'NA'}},
        'outcomesModule': {'primaryOutcomes': [{'measure': f'{word} rate', 'timeFrame': '12 weeks'}],
                           'secondaryOutcomes': [{'measure': f'{word} score'}]},
        'eligibilityModule': {'eligibilityCriteria': f'adults with {word} history', 'minimumAge': '18 Years',
                              'maximumAge': '75 Years' if good else '65 Years'},
        'descriptionModule': {'briefSummary': f'This trial measures {word} in adults.'},
        'conditionsModule': {'conditions': ['Asthma'], 'keywords': [word]},
        'armsInterventionsModule': {'armGroups': [{'type': 'EXPERIMENTAL', 'description': f'drugx for {word}'}],
                                    'interventions': [{'type': 'DRUG', 'name': f'drugx {word}'}]},
    }}


def top_frame(n, start=0, phase='II'):
    labels = [(i // 2) % 2 for i in range(n)]
    return pd.DataFrame({
        'nctid': [f'NCT{start + i:08d}' for i in range(n)], 'status': 'completed', 'why_stop': '',
        'label': labels, 'phase': phase, 'diseases': "['asthma']", 'icdcodes': '["[\'J45\']"]',
        'drugs': "['drugx', 'drugy']", 'smiless': "['C']",
        'criteria': ['adults with superior response history' if y else 'adults with toxicity concern history'
                     for y in labels]})


@pytest.fixture
def hint_path(tmp_path):
    for k, phase in enumerate(PHASES):
        top_frame(40, 1000 * k, phase).to_csv(tmp_path / f'phase_{phase}_train.csv', index=False)
        top_frame(10, 1000 * k + 500, phase).to_csv(tmp_path / f'phase_{phase}_valid.csv', index=False)
        top_frame(10, 1000 * k + 800, phase).to_csv(tmp_path / f'phase_{phase}_test.csv', index=False)
    return str(tmp_path)


def test_load_top(hint_path):
    top = RM.load_top(hint_path)
    assert len(top) == 150 and top.phase.iloc[0] == 'I' and set(top.split) == {'train', 'valid'}
    assert top.hint_drugdis.iloc[0] == 'drugx ; drugy || asthma || J45'
    assert RM.top_test_ids(hint_path) == {f'NCT{1000 * k + 800 + i:08d}' for k in range(3) for i in range(10)}


def test_expand_splits_a_soft_label_into_weighted_rows():
    idx, y, w = RM._expand([1], np.array([0.0, 0.7]), np.array([1.0, 0.25]))
    assert idx.tolist() == [1, 1] and y.tolist() == [1, 0]
    assert w == pytest.approx([0.175, 0.075])


def test_vote_inputs_leave_out_votes_about_other_trials():
    votes = pd.DataFrame({'nct_id': ['NCT1'], 'cto_phase': [2], 'status': [1], 'linkage': [1], 'stock_price': [1],
                          'new_headlines': [1], 'update_more_recent': [1], 'hint_train': [1], 'pred_proba': [0.9],
                          'gpt': [1], 'results_reported': [0]})
    X = RM.vote_inputs(votes)
    assert not {'linkage', 'stock_price', 'new_headlines', 'update_more_recent', 'hint_train', 'pred_proba',
                'gpt'} & set(X.columns)
    assert X.status.iloc[0] == 1 and np.isnan(X.amendments.iloc[0]) and X.cto_phase.iloc[0] == 2


def write_cto(tmp_path, rows):
    for i in [1, 2, 3]:
        pd.DataFrame([r for r in rows if r['phase'] == i]).drop(columns='phase').to_csv(
            tmp_path / f'phase{i}_CTO_rf.csv', index=False)


def test_pool_and_soft_labels(tmp_path, hint_path):
    top = RM.load_top(hint_path)
    top_ids = set(top.nct_id) | RM.top_test_ids(hint_path)
    rows = [{'nct_id': n, 'phase': {'I': 1, 'II': 2, 'III': 3}[p], 'status': y, 'pvalues': y, 'linkage': 1 - y}
            for n, p, y in zip(top.nct_id, top.phase, top.label)]
    pool_ids = ['NCT90000001', 'NCT90000002', 'NCT90000003', 'NCT90000004']
    rows += [{'nct_id': n, 'phase': 2, 'status': 1, 'pvalues': 1, 'linkage': 0} for n in pool_ids]
    rows += [{'nct_id': 'NCT00000800', 'phase': 1, 'status': 1, 'pvalues': 1, 'linkage': 0}]  # a TOP test trial
    write_cto(tmp_path, rows)
    ids = [r['nct_id'] for r in rows]
    studies = pd.DataFrame({'nct_id': ids, 'overall_status': 'COMPLETED', 'why_stopped': None,
                            'results_first_submitted_date': pd.NaT, 'start_date': pd.Timestamp('2010-01-01')})
    studies.loc[studies.nct_id == 'NCT90000002', 'start_date'] = pd.Timestamp('2015-01-01')
    votes = RM.cto_votes(str(tmp_path), studies)
    record_ids = set(ids) - {'NCT90000003'}
    train = RM.training_rows(top, votes, record_ids, top_ids)

    pool = train[train.source == 'pool']
    assert pool.nct_id.tolist() == ['NCT90000001', 'NCT90000004']
    assert (pool.weight == RM.POOL_WEIGHT).all() and (pool.phase == 'II').all()
    assert ((pool.y > 0) & (pool.y < 1)).all()
    assert (train[train.source == 'top'].weight == 1).all() and len(train) == len(top) + 2


@pytest.fixture
def model_inputs(hint_path, tmp_path_factory):
    top = RM.load_top(hint_path)
    score = pd.DataFrame({'nct_id': [f'NCT5{i:07d}' for i in range(12)], 'phase': ['II', 'III'] * 6})
    good = dict(zip(top.nct_id, top.label)) | {n: i % 2 for i, n in enumerate(score.nct_id)}
    path = tmp_path_factory.mktemp('records') / 'records.jsonl'
    path.write_text(''.join(json.dumps(ctgov_record(n, g)) + '\n' for n, g in good.items()))
    records = RF.load_records([str(path)])
    studies = pd.DataFrame({'nct_id': list(good), 'start_date': pd.Timestamp('2010-01-01'),
                            'study_first_submitted_date': pd.Timestamp('2009-12-01'), 'number_of_arms': '2',
                            'has_dmc': 't', 'is_fda_regulated_drug': 'f', 'source_class': 'INDUSTRY'})
    train = pd.DataFrame({'nct_id': top.nct_id, 'phase': top.phase, 'y': top.label.astype(float), 'weight': 1.0,
                          'source': 'top', 'hint_criteria': top.hint_criteria, 'hint_drugdis': top.hint_drugdis})
    endpoint = pd.DataFrame({'nct_id': top.nct_id[::2], 'label': top.label[::2]})
    return train, score, endpoint, records, studies


def test_predict(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    out = RM.predict(train, score, endpoint, records, studies)
    assert out.columns.tolist() == ['nct_id', 'phase', 'top_label', 'endpoint_label']
    assert out.nct_id.tolist() == score.nct_id.tolist()
    assert out[['top_label', 'endpoint_label']].apply(lambda c: c.between(0, 1).all()).all()
    good = out.iloc[1::2]
    bad = out.iloc[::2]
    assert good.top_label.mean() > bad.top_label.mean()


def test_endpoint_model_never_sees_the_top_label(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    a = RM.predict(train, score, endpoint, records, studies)
    b = RM.predict(train.assign(y=1 - train.y), score, endpoint, records, studies)
    assert np.array_equal(a.endpoint_label.values, b.endpoint_label.values)
    assert not np.allclose(a.top_label.values, b.top_label.values)


def test_text_scores_in_parallel_match(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    channels = RF.text_channels(train, records)
    y, w = train.y.values, train.weight.values
    is_train = np.arange(len(train)) < 120
    is_score = ~is_train
    a = RM.text_scores(channels, y, w, is_train, is_score, n_jobs=1)
    b = RM.text_scores(channels, y, w, is_train, is_score, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)
    assert a.notna().all().all() and list(a.columns) == [f'txt_{k}' for k in channels]
