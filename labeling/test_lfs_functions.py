"""Tests for the file-reading labeling functions, the name dispatch, and the vote-matrix assembly.

Each labeling function reads one AACT table (pipe-separated) or one side-input CSV and returns a
frame whose first two columns are ``nct_id`` and ``lf`` (1 success, 0 failure, -1 abstain). The
fixtures below are tiny copies of those tables with only the columns the code reads.

    pytest labeling/test_lfs_functions.py
"""

import os
import sys

import pandas as pd
import pytest


import lfs
from lfs import (get_lfs, get_lfs_by_name, lf_all_ae, lf_column_names,
                 lf_death_ae, lf_news_headlines, lf_num_patients, lf_num_sponsors, lf_patient_drop,
                 lf_pvalues, lf_serious_ae, lf_sites, lf_status, lf_stock_price, lf_update_more_recent,
                 reorder_columns)

ABSTAIN, FAILURE, SUCCESS = -1, 0, 1


def _aact(dirpath, name, rows, columns):
    """Write one pipe-separated AACT table into dirpath."""
    pd.DataFrame(rows, columns=columns).to_csv(os.path.join(dirpath, name), sep='|', index=False)


def _csv(path, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return str(path)


def _votes(df):
    assert list(df.columns[:2]) == ['nct_id', 'lf']
    return df.set_index('nct_id')['lf'].to_dict()


def _ctti(tmp_path):
    """The labeling functions build file names as ``path + 'name.txt'``, so the path keeps its slash."""
    return str(tmp_path) + '/'


# --------------------------------------------------------------------------- reorder_columns

def test_reorder_columns_moves_the_named_columns_to_the_front():
    df = pd.DataFrame({'a': [1], 'lf': [2], 'b': [3], 'nct_id': ['NCT01']})
    assert list(reorder_columns(df, ['nct_id', 'lf']).columns) == ['nct_id', 'lf', 'a', 'b']


# --------------------------------------------------------------------------- sponsors / sites

def test_num_sponsors_votes_success_above_the_quantile(tmp_path):
    _aact(tmp_path, 'sponsors.txt',
          [('NCT01', 'A'), ('NCT01', 'B'), ('NCT01', 'C'), ('NCT02', 'A'),
           ('NCT03', 'A'), ('NCT03', 'B'), ('NCT04', None)],
          ['nct_id', 'name'])

    assert _votes(lf_num_sponsors(_ctti(tmp_path))) == {'NCT01': SUCCESS, 'NCT02': FAILURE, 'NCT03': FAILURE}
    # counts [3, 1, 2]: the 0.25 quantile is 1.5, so NCT03 now clears it
    assert _votes(lf_num_sponsors(_ctti(tmp_path), quantile=.25)) == {
        'NCT01': SUCCESS, 'NCT02': FAILURE, 'NCT03': SUCCESS}


def test_sites_counts_named_facilities(tmp_path):
    _aact(tmp_path, 'facilities.txt',
          [('NCT01', 'S1'), ('NCT01', 'S2'), ('NCT01', 'S3'), ('NCT01', 'S4'),
           ('NCT02', 'S1'), ('NCT03', 'S1'), ('NCT03', 'S2'), ('NCT04', None)],
          ['nct_id', 'name'])

    votes = _votes(lf_sites(str(tmp_path)))
    assert votes == {'NCT01': SUCCESS, 'NCT02': FAILURE, 'NCT03': FAILURE}


# --------------------------------------------------------------------------- results-section tables

def test_num_patients_sums_outcome_counts_per_trial(tmp_path):
    _aact(tmp_path, 'outcome_counts.txt',
          [(1, 'NCT01', 'Participants', 10), (2, 'NCT01', 'Participants', 20),
           (3, 'NCT02', 'Participants', 5), (4, 'NCT03', 'Participants', 100),
           (5, 'NCT04', 'Participants', None)],
          ['id', 'nct_id', 'units', 'count'])

    df = lf_num_patients(_ctti(tmp_path))
    assert _votes(df) == {'NCT01': FAILURE, 'NCT02': FAILURE, 'NCT03': SUCCESS}
    assert df.set_index('nct_id').loc['NCT01', 'count'] == 30


def test_patient_drop_votes_success_below_the_quantile(tmp_path):
    _aact(tmp_path, 'drop_withdrawals.txt',
          [('NCT01', 'Withdrawal by Subject', 1), ('NCT01', 'Lost to Follow-up', 2),
           ('NCT02', 'Adverse Event', 10), ('NCT03', 'Adverse Event', 0), ('NCT04', 'Death', None)],
          ['nct_id', 'reason', 'count'])

    assert _votes(lf_patient_drop(str(tmp_path))) == {'NCT01': FAILURE, 'NCT02': FAILURE, 'NCT03': SUCCESS}


def _event_totals(tmp_path):
    _aact(tmp_path, 'reported_event_totals.txt',
          [('NCT01', 'deaths', 0), ('NCT01', 'deaths', 1), ('NCT01', 'serious', 10), ('NCT01', 'other', 100),
           ('NCT02', 'deaths', 5), ('NCT02', 'serious', 2), ('NCT02', 'other', 0),
           ('NCT03', 'deaths', None), ('NCT03', 'serious', 4), ('NCT03', 'other', 50),
           ('NCT04', 'other', 7)],
          ['nct_id', 'event_type', 'subjects_affected'])
    return _ctti(tmp_path)


def test_death_ae_votes_success_at_or_below_the_quantile(tmp_path):
    # deaths per trial [1, 5, 0 (missing read as 0)]; median 1, compared with <=
    votes = _votes(lf_death_ae(_event_totals(tmp_path)))
    assert votes == {'NCT01': SUCCESS, 'NCT02': FAILURE, 'NCT03': SUCCESS}
    assert 'NCT04' not in votes, 'a trial without a deaths row is absent, so it abstains in get_lfs'


def test_serious_ae_reads_only_serious_rows(tmp_path):
    # serious per trial [10, 2, 4]; median 4
    assert _votes(lf_serious_ae(_event_totals(tmp_path))) == {'NCT01': FAILURE, 'NCT02': SUCCESS, 'NCT03': SUCCESS}


def test_all_ae_sums_every_event_type(tmp_path):
    # all events per trial [111, 7, 54, 7]; median 30.5
    votes = _votes(lf_all_ae(_event_totals(tmp_path)))
    assert votes == {'NCT01': FAILURE, 'NCT02': SUCCESS, 'NCT03': FAILURE, 'NCT04': SUCCESS}


def test_pvalues_reads_primary_outcomes_only_and_any_significant_value_wins(tmp_path):
    _aact(tmp_path, 'outcomes.txt',
          [(1, 'NCT01', 'PRIMARY'), (2, 'NCT01', 'Primary'), (3, 'NCT02', 'PRIMARY'),
           (4, 'NCT02', 'SECONDARY'), (5, 'NCT03', 'SECONDARY')],
          ['id', 'nct_id', 'outcome_type'])
    _aact(tmp_path, 'outcome_analyses.txt',
          [(1, 'NCT01', 0.01), (2, 'NCT01', 0.50), (3, 'NCT02', 0.30), (4, 'NCT02', 0.001), (5, 'NCT03', 0.001)],
          ['outcome_id', 'nct_id', 'p_value'])

    votes = _votes(lf_pvalues(str(tmp_path)))
    assert votes == {'NCT01': SUCCESS, 'NCT02': FAILURE}, 'secondary-outcome p-values are ignored'


# --------------------------------------------------------------------------- studies.txt

def test_update_more_recent_votes_failure_for_late_updates_and_abstains_without_dates(tmp_path):
    _aact(tmp_path, 'studies.txt',
          [('NCT01', '2020-01-11', '2020-01-01'), ('NCT02', '2021-02-04', '2020-01-01'),
           ('NCT03', '2020-04-10', '2020-01-01'), ('NCT04', '2020-04-10', None)],
          ['nct_id', 'last_update_submitted_date', 'completion_date'])

    df = lf_update_more_recent(str(tmp_path))
    # update gaps [10, 400, 100, missing] days; median 100, success strictly below it
    assert _votes(df) == {'NCT01': SUCCESS, 'NCT02': FAILURE, 'NCT03': FAILURE, 'NCT04': ABSTAIN}
    assert df.set_index('nct_id').loc['NCT02', 'update_days'] == 400


def test_status_normalises_case_and_underscores(tmp_path):
    _aact(tmp_path, 'studies.txt',
          [('NCT01', 'APPROVED_FOR_MARKETING'), ('NCT02', 'NO_LONGER_AVAILABLE'),
           ('NCT03', 'TEMPORARILY_NOT_AVAILABLE'), ('NCT04', 'WITHHELD'), ('NCT05', 'COMPLETED'),
           ('NCT06', None)],
          ['nct_id', 'overall_status'])

    assert _votes(lf_status(_ctti(tmp_path))) == {
        'NCT01': SUCCESS, 'NCT02': FAILURE, 'NCT03': FAILURE, 'NCT04': FAILURE,
        'NCT05': ABSTAIN, 'NCT06': ABSTAIN}


# --------------------------------------------------------------------------- side-input CSVs

def test_stock_price_votes_on_the_sign_of_the_slope(tmp_path):
    path = _csv(tmp_path / 'labels_and_tickers.csv',
                [('NCT01', 0.5), ('NCT02', -0.2), ('NCT03', 0.0), ('NCT04', None)],
                ['nct_id', 'Slope'])

    assert _votes(lf_stock_price(path)) == {'NCT01': SUCCESS, 'NCT02': FAILURE, 'NCT03': FAILURE}


def test_news_headlines_passes_the_precomputed_vote_through_as_int(tmp_path):
    path = _csv(tmp_path / 'news.csv',
                [(0.9, 1.0, 'NCT01'), (0.1, 0.0, 'NCT02'), (0.5, -1.0, 'NCT03')],
                ['top_1_sim', 'lf', 'nct_id'])

    df = lf_news_headlines(path)
    assert _votes(df) == {'NCT01': SUCCESS, 'NCT02': FAILURE, 'NCT03': ABSTAIN}
    assert df['lf'].dtype.kind == 'i'


# --------------------------------------------------------------------------- get_lfs_by_name

def _write_ctti(ctti):
    """A minimal AACT directory with every table the CTTI labeling functions read."""
    os.makedirs(ctti, exist_ok=True)
    ids = [f'NCT0{i}' for i in range(1, 7)]
    _aact(ctti, 'studies.txt',
          [(n, s, '2021-01-01', c) for n, s, c in zip(
              ids, ['Completed', 'Terminated', 'Completed', 'Withdrawn', 'Approved for marketing', 'Recruiting'],
              ['2020-01-01', '2020-06-01', '2019-01-01', None, '2020-12-01', '2018-01-01'])],
          ['nct_id', 'overall_status', 'last_update_submitted_date', 'completion_date'])
    _aact(ctti, 'calculated_values.txt', [(n, r) for n, r in zip(ids, 'tftfft')],
          ['nct_id', 'were_results_reported'])
    _aact(ctti, 'sponsors.txt', [(n, f'S{k}') for i, n in enumerate(ids) for k in range(i % 3 + 1)],
          ['nct_id', 'name'])
    _aact(ctti, 'facilities.txt', [(n, f'F{k}') for i, n in enumerate(ids) for k in range(i % 4 + 1)],
          ['nct_id', 'name'])
    _aact(ctti, 'outcome_counts.txt', [(n, 10 * (i + 1)) for i, n in enumerate(ids[:4])], ['nct_id', 'count'])
    _aact(ctti, 'drop_withdrawals.txt', [(n, i) for i, n in enumerate(ids[:4])], ['nct_id', 'count'])
    _aact(ctti, 'reported_event_totals.txt',
          [(n, et, i + j) for i, n in enumerate(ids[:4]) for j, et in enumerate(['deaths', 'serious', 'other'])],
          ['nct_id', 'event_type', 'subjects_affected'])
    _aact(ctti, 'outcomes.txt', [(i, n, 'PRIMARY') for i, n in enumerate(ids[:4])], ['id', 'nct_id', 'outcome_type'])
    _aact(ctti, 'outcome_analyses.txt', [(i, n, p) for i, (n, p) in enumerate(zip(ids[:4], [.01, .2, .04, .9]))],
          ['outcome_id', 'nct_id', 'p_value'])
    return ids


CTTI_QUANTILE_LFS = {
    'num_sponsors': lf_num_sponsors, 'num_patients': lf_num_patients, 'patient_drop': lf_patient_drop,
    'sites': lf_sites, 'update_more_recent': lf_update_more_recent, 'death_ae': lf_death_ae,
    'serious_ae': lf_serious_ae, 'all_ae': lf_all_ae,
}


@pytest.mark.parametrize('name', sorted(CTTI_QUANTILE_LFS))
def test_get_lfs_by_name_dispatches_ctti_functions_with_the_quantile(name, tmp_path):
    ctti = _ctti(tmp_path)
    _write_ctti(ctti)
    got = get_lfs_by_name(name, .3, path=ctti)
    pd.testing.assert_frame_equal(got, CTTI_QUANTILE_LFS[name](ctti, quantile=.3))


def test_get_lfs_by_name_refuses_the_removed_amendments_function():
    """A threshold table written before amendments was removed (the released one) has rows for it."""
    with pytest.raises(ValueError, match="'amendments', a labeling function that was removed"):
        get_lfs_by_name('amendments', .5, path='unused/')
    assert 'amendments' not in lfs.THRESHOLD_LFS


def test_get_lfs_by_name_reads_pvalues_without_a_quantile(tmp_path):
    ctti = _ctti(tmp_path)
    _write_ctti(ctti)
    got = get_lfs_by_name('pvalues', .3, path=ctti)
    pd.testing.assert_frame_equal(got, lf_pvalues(ctti))


def test_get_lfs_by_name_rejects_an_unknown_name():
    with pytest.raises(ValueError, match='unknown labeling function'):
        get_lfs_by_name('status', .5, path='unused/')


# --------------------------------------------------------------------------- threshold selection

THRESH_HEADER = 'lf,phase,quantile,-1.0,0.0,1.0,positive_perc,coverage,acc,ck\n'


def _thresh_csv(tmp_path, rows):
    """lf_each_thresh.csv as --get_thresholds writes it: comma-joined f-strings, so every field after
    the first carries a leading space."""
    p = tmp_path / 'lf_each_thresh.csv'
    p.write_text(THRESH_HEADER + ''.join(
        f'{lf}, {phase}, {q}, 0, 1, 1, 0.5, 0.1, {acc}, 0.1\n' for lf, phase, q, acc in rows))
    return str(p)


THRESH_ROWS = [
    ('num_sponsors', 1, 0.25, 0.7), ('num_sponsors', 1, 0.5, 0.6),   # best of two
    ('num_sponsors', 2, 0.25, 0.4), ('num_sponsors', 3, 0.5, 0.45),  # never above 0.5: dropped
    ('sites', 1, 0.75, 0.55), ('sites', 1, 0.3, 0.52),
    ('sites', 2, 0.5, 0.5), ('sites', 3, 0.5, 0.3),                  # 0.5 itself is not above chance
    ('death_ae', 1, 0.5, 0.2), ('death_ae', 2, 0.5, 0.3), ('death_ae', 3, 0.5, 0.9),
]


def test_select_best_thresholds_keeps_the_most_accurate_quantile_above_chance(tmp_path):
    best = lfs.select_best_thresholds(_thresh_csv(tmp_path, THRESH_ROWS))
    got = sorted(zip(best['lf'], best['phase'], best['quantile']))
    assert got == [('death_ae', '3', '0.5'), ('num_sponsors', '1', '0.25'), ('sites', '1', '0.75')]


def test_select_best_thresholds_skips_a_phase_with_no_rows(tmp_path):
    """--get_thresholds skips a (function, phase) pair whose votes all abstain on the TOP trials, so
    the table can lack a phase; that phase simply gets no threshold-selected function."""
    best = lfs.select_best_thresholds(_thresh_csv(tmp_path, [('death_ae', 3, 0.5, 0.9)]))
    assert sorted(zip(best['lf'], best['phase'])) == [('death_ae', '3')]


# --------------------------------------------------------------------------- get_lfs

def _get_lfs_inputs(tmp_path):
    ctti = str(tmp_path / 'CTTI') + '/'
    ids = _write_ctti(ctti)
    hint_dir = tmp_path / 'hint'
    hint_dir.mkdir()
    for split, rows in [('train', [('NCT01', 1), ('NCT02', 0)]), ('valid', [('NCT03', 1)]),
                        ('test', [('NCT04', 0)])]:
        _csv(hint_dir / f'phase_I_{split}.csv', [(n, lab, 'phase 1') for n, lab in rows],
             ['nctid', 'label', 'phase'])
    return dict(
        path=ctti,
        HINT_PATH=str(hint_dir),
        GPT_PATH=_csv(tmp_path / 'gpt.csv', [('NCT01', 'Success'), ('NCT02', 'Not sure'), ('NCT05', 'Failure')],
                      ['nctid', 'outcome']),
        LINKAGE_PATH=_csv(tmp_path / 'linkage.csv', [('NCT02', 'Success'), ('NCT03', 'Recent trial'),
                                                     ('NCT06', 'Not sure')], ['nctid', 'outcome']),
        STOCK_PATH=_csv(tmp_path / 'stock_labels.csv', [('NCT01', 0.3), ('NCT03', -0.1), ('NCT05', 1.2)],
                        ['nct_id', 'Slope']),
        STUDIES_WITH_NEWS_PATH=_csv(tmp_path / 'news.csv', [('NCT02', 1), ('NCT04', 0)], ['nct_id', 'lf']),
    ), ids


def _matrix(df):
    return df.sort_values('nct_id').set_index('nct_id')


def test_get_lfs_builds_one_vote_matrix_per_phase(tmp_path):
    inputs, ids = _get_lfs_inputs(tmp_path)
    phase_dfs = get_lfs(lf_each_thresh_path=_thresh_csv(tmp_path, THRESH_ROWS), **inputs)

    assert len(phase_dfs) == 3
    legacy = lf_column_names(dedupe_lfs=False)
    # threshold-selected functions follow the table's descending sort on the function name
    assert list(phase_dfs[0].columns) == ['nct_id'] + legacy + ['sites', 'num_sponsors']
    assert list(phase_dfs[1].columns) == ['nct_id'] + legacy
    assert list(phase_dfs[2].columns) == ['nct_id'] + legacy + ['death_ae']

    m = _matrix(phase_dfs[0])
    assert list(m.index) == ids
    assert (m['hint_train'] == m['hint_train2']).all() and (m['hint_train'] == m['hint_train3']).all()
    assert m['hint_train'].tolist() == [1, 0, 1, 0, -1, -1]
    assert m['status'].tolist() == [-1, 0, -1, 0, 1, -1]
    assert m['gpt'].tolist() == [1, 0, -1, -1, 0, -1]
    assert m['linkage'].tolist() == [-1, 1, 0, -1, -1, -1]
    assert m['stock_price'].tolist() == [1, -1, 0, -1, 1, -1]
    assert m['results_reported'].tolist() == [1, 0, 1, 0, 0, 1]
    assert m['new_headlines'].tolist() == [-1, 1, -1, 0, -1, -1]
    assert m['pvalues'].tolist() == [1, 0, 1, 0, -1, -1]
    # threshold-selected functions use the chosen quantile: sponsors per trial [1, 2, 3, 1, 2, 3]
    assert m['num_sponsors'].tolist() == [0, 1, 1, 0, 1, 1]
    assert m['sites'].tolist() == [0, 0, 1, 1, 0, 0]
    # deaths per trial [0, 1, 2, 3], median 1.5; NCT05 and NCT06 report none and abstain
    assert _matrix(phase_dfs[2])['death_ae'].tolist() == [1, 1, 0, 0, -1, -1]


def test_get_lfs_no_hint_forces_the_median_threshold(tmp_path):
    inputs, _ = _get_lfs_inputs(tmp_path)
    m = _matrix(get_lfs(lf_each_thresh_path=_thresh_csv(tmp_path, THRESH_ROWS), no_hint=True, **inputs)[0])
    assert m['num_sponsors'].tolist() == [0, 0, 1, 0, 0, 1]


def test_get_lfs_dedupe_and_skip_list_shape_the_columns(tmp_path):
    inputs, _ = _get_lfs_inputs(tmp_path)
    thresh = _thresh_csv(tmp_path, THRESH_ROWS)

    dedupe = get_lfs(lf_each_thresh_path=thresh, dedupe_lfs=True, **inputs)
    assert list(dedupe[1].columns) == ['nct_id'] + lf_column_names(dedupe_lfs=True)

    skipped = get_lfs(lf_each_thresh_path=thresh, skip_list=['hint_train2', 'hint_train3', 'new_headlines'],
                      **inputs)
    assert list(skipped[1].columns) == ['nct_id', 'hint_train', 'status', 'status2', 'gpt', 'gpt2', 'linkage',
                                        'linkage2', 'stock_price', 'results_reported', 'pvalues']


def test_get_lfs_abstain_polarity_and_heldout_hint_splits(tmp_path):
    inputs, _ = _get_lfs_inputs(tmp_path)
    m = _matrix(get_lfs(lf_each_thresh_path=_thresh_csv(tmp_path, THRESH_ROWS), lf_polarity='abstain',
                        hint_splits=('train', 'valid'), **inputs)[1])
    assert m['hint_train'].tolist() == [1, 0, 1, -1, -1, -1], 'NCT04 is only in the test split'
    assert m['gpt'].tolist() == [1, -1, -1, -1, 0, -1]
    assert m['linkage'].tolist() == [-1, 1, -1, -1, -1, -1]
    assert m['results_reported'].tolist() == [1, -1, 1, -1, -1, 1]


def test_get_lfs_names_a_repeated_function_with_a_suffix(tmp_path):
    """A threshold row for a function already in the matrix gets a numbered column, not a clash."""
    inputs, _ = _get_lfs_inputs(tmp_path)
    rows = [('pvalues', 1, 0.5, 0.1), ('pvalues', 2, 0.5, 0.8), ('pvalues', 3, 0.5, 0.1)]
    phase_dfs = get_lfs(lf_each_thresh_path=_thresh_csv(tmp_path, rows), **inputs)
    assert list(phase_dfs[1].columns)[-2:] == ['pvalues', 'pvalues2']
    m = _matrix(phase_dfs[1])
    assert (m['pvalues'] == m['pvalues2']).all()


# --------------------------------------------------------------------------- compute_lf_thresholds

def test_compute_lf_thresholds_scores_each_function_per_phase_against_top(tmp_path):
    inputs, ids = _get_lfs_inputs(tmp_path)
    hint = lfs.hint_train_lf(inputs['HINT_PATH'])
    study_df = pd.DataFrame({'nct_id': ids, 'phase': ['Phase 1'] * 4 + ['Phase 2'] * 2})

    table = lfs.compute_lf_thresholds(hint, study_df, inputs['path'], quantile_list=[.5])

    assert list(table.columns) == ['lf', 'phase', 'quantile', '-1.0', '0.0', '1.0', 'positive_perc',
                                   'coverage', 'acc', 'ck']
    # TOP holds phase-1 trials only, so phases 2 and 3 are skipped for every function
    assert table['lf'].tolist() == lfs.THRESHOLD_LFS
    assert (table['phase'] == ' 1').all() and (table['quantile'] == ' 0.5').all()
    sponsors = table.set_index('lf').loc['num_sponsors']
    # TOP trials NCT01-04 have [1, 2, 3, 1] sponsors; median 2 over all six trials -> votes [0, 0, 1, 0]
    assert [sponsors['-1.0'], sponsors['0.0'], sponsors['1.0']] == [' 0', ' 3', ' 1']
    assert float(sponsors['positive_perc']) == .25
    assert float(sponsors['coverage']) == 1.0          # four votes over four phase-1 trials
    assert float(sponsors['acc']) == .75               # TOP labels [1, 0, 1, 0]


def test_threshold_table_round_trips_through_select_best_thresholds(tmp_path):
    inputs, ids = _get_lfs_inputs(tmp_path)
    hint = lfs.hint_train_lf(inputs['HINT_PATH'])
    study_df = pd.DataFrame({'nct_id': ids, 'phase': 'Phase 1'})
    path = tmp_path / 'lf_each_thresh.csv'
    lfs.compute_lf_thresholds(hint, study_df, inputs['path'], quantile_list=[.25, .5]).to_csv(path, index=False)

    best = lfs.select_best_thresholds(str(path))
    assert set(best['phase']) == {'1'}
    assert best['lf'].is_unique
    assert (best['acc'].astype(float) > .5).all()


# --------------------------------------------------------------------------- command line

GOLD = ['--CTO_GOLD_PATH', 'gold.csv']


#: The values that reproduce the released labels, written out so a change to PROFILES['release']
#: fails here.
RELEASE_DEFAULTS = {'lf_duplication': 'legacy', 'lf_polarity': 'legacy', 'override_mode': 'legacy',
                    'hint_splits': 'train,valid,test', 'class_balance': '.4,.4,.4'}


def test_parser_defaults_are_unchanged():
    assert lfs.build_parser().parse_args([]).CTO_GOLD_PATH is None
    args = lfs.parse_args(GOLD)
    assert args.LF_EACH_THRESH_PATH == './lf_each_thresh.csv'
    assert args.data_path == '../CTTI/'
    assert args.HINT_PATH == './clinical-trial-outcome-prediction/data/'
    assert args.label_mode == 'DP'
    assert args.get_thresholds is False
    assert args.save_path == './'
    assert args.SKIP_LIST is None
    assert args.STOCK_PATH == '../stock_price/stock_labels.csv'
    assert args.profile == 'release' and args.profile_overrides == []
    assert {name: getattr(args, name) for name in RELEASE_DEFAULTS} == RELEASE_DEFAULTS


@pytest.mark.parametrize('flag, alias, dest', [('--data_path', '--CTTI_PATH', 'data_path'),
                                               ('--save_path', '--SAVE_PATH', 'save_path'),
                                               ('--STOCK_PATH', '--LABELS_AND_TICKERS_PATH', 'STOCK_PATH')])
def test_renamed_flags_keep_their_old_names_as_aliases(flag, alias, dest):
    assert getattr(lfs.parse_args(GOLD + [f'{flag}=/new/']), dest) == '/new/'
    assert getattr(lfs.parse_args(GOLD + [f'{alias}=/old/']), dest) == '/old/'
    assert getattr(lfs.parse_args(GOLD + [alias, '/old/', flag, '/new/']), dest) == '/new/'   # last one wins


def test_release_profile_resolves_to_the_released_defaults():
    assert lfs.PROFILES['release'] == RELEASE_DEFAULTS
    assert vars(lfs.parse_args(GOLD + ['--profile', 'release'])) == vars(lfs.parse_args(GOLD))


def test_v2_profile_bundles_the_opt_in_options():
    args = lfs.parse_args(GOLD + ['--profile=v2'])
    assert {name: getattr(args, name) for name in RELEASE_DEFAULTS} == {
        'lf_duplication': 'dedupe', 'lf_polarity': 'abstain', 'override_mode': 'vote',
        'hint_splits': 'train,valid', 'class_balance': '.4,.4,.4'}
    assert args.profile_overrides == []


def test_explicit_flags_override_the_profile():
    args = lfs.parse_args(GOLD + ['--profile=v2', '--lf_polarity=legacy', '--hint_splits=train,valid,test'])
    assert args.lf_polarity == 'legacy' and args.hint_splits == 'train,valid,test'
    assert args.lf_duplication == 'dedupe' and args.override_mode == 'vote'
    assert args.profile_overrides == ['lf_polarity', 'hint_splits']   # in PROFILES order

    args = lfs.parse_args(GOLD + ['--override_mode=vote', '--class_balance=.3'])
    assert args.profile == 'release' and args.override_mode == 'vote' and args.class_balance == '.3'
    assert args.lf_polarity == 'legacy' and args.profile_overrides == ['override_mode', 'class_balance']


def test_unknown_profile_is_rejected():
    with pytest.raises(SystemExit):
        lfs.parse_args(GOLD + ['--profile=v3'])


@pytest.mark.parametrize('profile', sorted(lfs.PROFILES))
def test_every_profile_value_is_one_its_flag_accepts(profile):
    values = lfs.PROFILES[profile]
    assert set(values) == set(RELEASE_DEFAULTS)
    args = lfs.parse_args(GOLD + [f'--{name}={value}' for name, value in values.items()])   # checks choices
    assert lfs.parse_hint_splits(args.hint_splits) and lfs.parse_class_balance(args.class_balance)


def test_cto_gold_path_is_required():
    with pytest.raises(SystemExit):
        lfs.parse_args([])
    assert lfs.parse_args(GOLD).CTO_GOLD_PATH == 'gold.csv'


@pytest.mark.parametrize('value, expected', [('True', True), ('true', True), ('1', True),
                                             ('False', False), ('false', False), ('0', False)])
def test_get_thresholds_parses_true_and_false(value, expected):
    assert lfs.parse_args(GOLD + [f'--get_thresholds={value}']).get_thresholds is expected


def test_get_thresholds_rejects_other_strings():
    with pytest.raises(SystemExit):
        lfs.parse_args(GOLD + ['--get_thresholds=maybe'])


def test_label_mode_rejects_an_unknown_mode():
    with pytest.raises(SystemExit):
        lfs.parse_args(GOLD + ['--label_mode=XGB'])


def test_parse_skip_list():
    assert lfs.parse_skip_list(None) is None
    assert lfs.parse_skip_list("['hint_train2', 'hint_train3','stock_price']") == [
        'hint_train2', 'hint_train3', 'stock_price']
    with pytest.raises(AssertionError, match='list of strings'):
        lfs.parse_skip_list("'status'")
    with pytest.raises(AssertionError, match='only strings'):
        lfs.parse_skip_list('[1]')
    with pytest.raises(ValueError):
        lfs.parse_skip_list("__import__('os')")   # a literal, never evaluated code


def test_parse_hint_splits():
    assert lfs.parse_hint_splits('train,valid,test') == ('train', 'valid', 'test')
    assert lfs.parse_hint_splits(' train , valid ,') == ('train', 'valid')
    with pytest.raises(AssertionError, match='unknown hint split'):
        lfs.parse_hint_splits('train,dev')


def test_parse_class_balance():
    assert lfs.parse_class_balance('.4,.4,.4') == [.4, .4, .4]
    assert lfs.parse_class_balance('.45') == [.45, .45, .45]
    assert lfs.parse_class_balance('.3,.4,.5') == [.3, .4, .5]
    with pytest.raises(AssertionError, match='one value or one per phase'):
        lfs.parse_class_balance('.3,.4')
    with pytest.raises(AssertionError, match=r'lie in \(0, 1\)'):
        lfs.parse_class_balance('0,.4,.5')


# --------------------------------------------------------------------------- end to end

def _write_pipeline_inputs(tmp_path):
    """Sixty drug trials over three phases: TOP labels for half, CTO gold labels for the rest."""
    ctti = tmp_path / 'CTTI'
    ctti.mkdir()
    ids = [f'NCT{i:03d}' for i in range(60)]
    phases = ['Phase 1', 'Phase 2', 'Phase 3']
    _aact(ctti, 'studies.txt',
          [(n, phases[i % 3], ['Completed', 'Terminated', 'Completed', 'Withdrawn'][i % 4],
            '2021-01-01', f'2020-0{1 + i % 9}-01') for i, n in enumerate(ids)],
          ['nct_id', 'phase', 'overall_status', 'last_update_submitted_date', 'completion_date'])
    _aact(ctti, 'interventions.txt', [(n, 'Drug') for n in ids], ['nct_id', 'intervention_type'])
    _aact(ctti, 'calculated_values.txt', [(n, 'tf'[i % 2]) for i, n in enumerate(ids)],
          ['nct_id', 'were_results_reported'])
    _aact(ctti, 'sponsors.txt', [(n, f'S{k}') for i, n in enumerate(ids) for k in range(i % 3 + 1)],
          ['nct_id', 'name'])
    _aact(ctti, 'facilities.txt', [(n, f'F{k}') for i, n in enumerate(ids) for k in range(i % 5 + 1)],
          ['nct_id', 'name'])
    _aact(ctti, 'outcome_counts.txt', [(n, 10 + i) for i, n in enumerate(ids)], ['nct_id', 'count'])
    _aact(ctti, 'drop_withdrawals.txt', [(n, i % 7) for i, n in enumerate(ids)], ['nct_id', 'count'])
    _aact(ctti, 'reported_event_totals.txt',
          [(n, et, (i * (j + 1)) % 11) for i, n in enumerate(ids) for j, et in enumerate(['deaths', 'serious'])],
          ['nct_id', 'event_type', 'subjects_affected'])
    _aact(ctti, 'outcomes.txt', [(i, n, 'PRIMARY') for i, n in enumerate(ids)], ['id', 'nct_id', 'outcome_type'])
    _aact(ctti, 'outcome_analyses.txt', [(i, n, (i % 10) / 50) for i, n in enumerate(ids)],
          ['outcome_id', 'nct_id', 'p_value'])

    hint_dir = tmp_path / 'hint'
    hint_dir.mkdir()
    for k, roman in enumerate(['I', 'II', 'III']):
        top = [n for i, n in enumerate(ids[:30]) if i % 3 == k]
        _csv(hint_dir / f'phase_{roman}_train.csv', [(n, j % 2, f'phase {k + 1}') for j, n in enumerate(top)],
             ['nctid', 'label', 'phase'])
    gold = [(n, i % 2, phases[(30 + i) % 3]) for i, n in enumerate(ids[30:])]
    return [
        f'--CTTI_PATH={ctti}/', f'--HINT_PATH={hint_dir}/',
        '--GPT_PATH=' + _csv(tmp_path / 'gpt.csv', [(n, ['Success', 'Not sure'][i % 2]) for i, n in enumerate(ids)],
                             ['nctid', 'outcome']),
        '--LINKAGE_PATH=' + _csv(tmp_path / 'linkage.csv',
                                 [(n, ['Success', 'Failure', 'Not sure'][i % 3]) for i, n in enumerate(ids)],
                                 ['nctid', 'outcome']),
        '--STOCK_PATH=' + _csv(tmp_path / 'stock_labels.csv', [(n, (i % 5) - 2) for i, n in enumerate(ids)],
                               ['nct_id', 'Slope']),
        '--STUDIES_WITH_NEWS_PATH=' + _csv(tmp_path / 'news.csv', [(n, i % 3 - 1) for i, n in enumerate(ids)],
                                           ['nct_id', 'lf']),
        '--CTO_GOLD_PATH=' + _csv(tmp_path / 'gold.csv', gold, ['nct_id', 'labels', 'phase']),
        f'--LF_EACH_THRESH_PATH={tmp_path / "lf_each_thresh.csv"}',
    ]


def _run_lfs(tmp_path, args):
    """Run lfs.py as a script with a fixed PYTHONHASHSEED, so the vote-matrix row order repeats."""
    import subprocess

    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lfs.py')] + args
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path,
                            env=dict(os.environ, PYTHONHASHSEED='0'))
    assert result.returncode == 0, result.stderr[-2000:]


def test_script_writes_thresholds_labels_and_run_config(tmp_path):
    """Run lfs.py as the shell scripts do (--get_thresholds=True), in LR mode to keep it quick.
    This run uses the old flag names (--CTTI_PATH, --SAVE_PATH, --LABELS_AND_TICKERS_PATH)."""
    import json

    save = tmp_path / 'out'
    inputs = [a.replace('--STOCK_PATH=', '--LABELS_AND_TICKERS_PATH=') for a in _write_pipeline_inputs(tmp_path)]
    _run_lfs(tmp_path, ['--get_thresholds=True', '--label_mode=LR', f'--SAVE_PATH={save}/'] + inputs)

    table = pd.read_csv(tmp_path / 'lf_each_thresh.csv')
    assert set(table['lf']) <= set(lfs.THRESHOLD_LFS) and set(table['phase']) <= {1, 2, 3}
    assert 'amendments' not in set(table['lf'])

    legacy = lf_column_names(dedupe_lfs=False)
    for phase in '123':
        df = pd.read_csv(save / f'phase{phase}_lr.csv')
        assert list(df.columns[:1 + len(legacy)]) == ['nct_id'] + legacy
        assert list(df.columns[-2:]) == ['pred', 'pred_proba']
        assert len(df) == 20 and set(df['pred']) <= {0, 1}
    combined = pd.read_csv(save / 'combined_eval_lr.csv')
    assert len(combined) == 30 and set(combined['label']) == {0, 1}

    config = json.loads((save / 'run_config_lr.json').read_text())
    assert config['label_mode'] == 'LR' and config['n_hint_cols'] == 3
    assert config['hint_splits'] == ['train', 'valid', 'test'] and config['class_balance'] == [.4, .4, .4]
    assert config['profile'] == 'release' and config['profile_overrides'] == []
    assert (config['lf_duplication'], config['lf_polarity'], config['override_mode']) == ('legacy',) * 3
    assert config['stock_path'] == str(tmp_path / 'stock_labels.csv')
    assert not {'amendments_path', 'labels_and_tickers_path'} & set(config)


def test_script_records_the_profile_and_its_resolved_values(tmp_path):
    """--profile v2 with one flag overridden: run_config holds the profile, the resolved values and
    the overridden flag, and the vote matrix follows the profile (one hint column under dedupe).
    This run uses the new flag names; the run above uses the old ones."""
    import json

    save = tmp_path / 'out'
    inputs = [a.replace('--CTTI_PATH=', '--data_path=') for a in _write_pipeline_inputs(tmp_path)]
    _run_lfs(tmp_path, ['--get_thresholds=True', '--label_mode=LR', f'--save_path={save}/', '--profile=v2',
                        '--class_balance=.3'] + inputs)

    config = json.loads((save / 'run_config_lr.json').read_text())
    assert config['profile'] == 'v2' and config['profile_overrides'] == ['class_balance']
    assert (config['lf_duplication'], config['lf_polarity'], config['override_mode']) == ('dedupe', 'abstain', 'vote')
    assert config['hint_splits'] == ['train', 'valid'] and config['class_balance'] == [.3, .3, .3]
    assert config['n_hint_cols'] == 1
    dedupe = lf_column_names(dedupe_lfs=True)
    assert list(pd.read_csv(save / 'phase1_lr.csv').columns[1:1 + len(dedupe)]) == dedupe
