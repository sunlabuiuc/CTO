"""End-to-end test of get_trial_linkage_weak_outcome_labels on a tiny linkage folder.

Pins the files it writes, their columns and column order, and every label, so the cleanup of
extract_outcome_from_trial_linkage.py can be checked to leave the released outputs unchanged.
test_linkage_censoring.py covers the per-trial censoring rule on its own.

    pytest clinical_trial_linkage/test_extract_outcome_from_trial_linkage.py
"""

import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extract_outcome_from_trial_linkage import build_parser, get_trial_linkage_weak_outcome_labels

AS_OF = datetime(2024, 1, 1)

TRIALS = {
    'E1': ('early_phase1', '2015-01-01'),
    'P1a': ('phase1', '2015-01-01'),
    'P1b': ('phase1', '2015-01-01'),
    'P1c': ('phase1', '2023-12-01'),     # completed a month before the as-of date
    'P1d': ('phase1', '2015-01-01'),
    'P1e': ('phase1', '2015-01-01'),
    'P12': ('phase1/phase2', '2016-01-01'),
    'P2a': ('phase2', '2016-06-01'),
    'P2b': ('phase2', '2016-06-01'),
    'P23': ('phase2/phase3', '2017-01-01'),
    'P3a': ('phase3', '2018-01-01'),
    'P3b': ('phase3', '2018-01-01'),
    'P4': ('phase4', '2020-01-01'),
}

# target trial -> {ancestor: cross-encoder score}, as create_trial_linkage.py writes them
LINKS = {
    'phase4': {'P4': {'P3a': 1.5, 'P23': -0.2}},
    'phase3': {'P3a': {'P2a': 2.0, 'P12': -1.0}, 'P3b': {'P2a': 0.5}},
    'phase2_phase3': {'P23': {'P1a': 1.0, 'P1d': -0.2, 'P1e': 0.3}},
    'phase2': {'P2a': {'P1b': -0.5, 'E1': 0.7, 'P1e': 0.4}, 'P2b': {}},
}

PHASE_COLUMNS = ['nctid', 'outcome', 'phase', 'connected next phase', 'as_of_date',
                 'censoring_window', 'weakly connected next phase']
MERGED_PHASE1_COLUMNS = ['nctid', 'phase', 'as_of_date', 'censoring_window', 'outcome',
                         'connected next phase', 'weakly connected next phase']


def _write_fixture(root):
    trial_info = {nct: {'phase': phase, 'completion_date': done}
                  for nct, (phase, done) in TRIALS.items()}
    (root / 'trial_info.json').write_text(json.dumps(trial_info))
    linkage = root / 'trial_linkages'
    for phase_dir, targets in LINKS.items():
        (linkage / phase_dir).mkdir(parents=True)
        for target, ancestors in targets.items():
            data = {target: {a: {'nct_id': a, 'similarity_score': 0.9, 'cross_encoder_scores': s}
                             for a, s in ancestors.items()}}
            (linkage / phase_dir / f'{target}.json').write_text(json.dumps(data))
    return linkage


def _run(tmp_path, **kwargs):
    linkage = _write_fixture(tmp_path)
    save_path = linkage / 'outcome_labels'
    get_trial_linkage_weak_outcome_labels(str(save_path), str(linkage), as_of_date=AS_OF, **kwargs)
    return save_path


def _cell(value):
    """The list cells are written with str(); numpy 2 spells scores as np.float64(...)."""
    return eval(value, {'np': np, '__builtins__': {}})


def _rows(df):
    out = {}
    for _, row in df.iterrows():
        out[row['nctid']] = (row['outcome'], row['phase'],
                             [(d['trial'], float(d['cross_encoder_score'])) for d in _cell(row['connected next phase'])],
                             [(d['trial'], float(d['cross_encoder_score'])) for d in _cell(row['weakly connected next phase'])])
    return out


def test_writes_the_released_file_set(tmp_path):
    save_path = _run(tmp_path)
    assert sorted(os.listdir(save_path)) == sorted([
        'trial_to_index_map.json', 'index_to_trial_map.json',
        'phase4_adj_matrix.pkl', 'phase4_edge_values.pkl',
        'phase3_adj_matrix.pkl', 'phase3_edge_values.pkl',
        'phase2_phase3_adj_matrix.pkl', 'phase2_phase3_edge_values.pkl',
        'phase2_adj_matrix.pkl', 'phase2_edge_values.pkl',
        '(phase3 phase2_phase3)_trial_linkage_outcome_df.csv',
        '(phase2 phase1_phase2)_trial_linkage_outcome_df.csv',
        'Merged_(Early Phase 1 Phase 1)_trial_linkage_outcome_df.csv',
        'Merged_(ALL)_trial_linkage_outcome_df.csv',
    ])


def test_index_maps_and_matrices(tmp_path):
    save_path = _run(tmp_path)
    t2i = json.loads((save_path / 'trial_to_index_map.json').read_text())
    assert list(t2i) == ['phase4', 'phase4 connected', 'phase3', 'phase3 connected',
                         'phase2/phase3', 'phase2/phase3 connected', 'phase2', 'phase2 connected']
    assert t2i['phase4 connected'] == {'P3a': 0, 'P3b': 1, 'P23': 2}
    assert t2i['phase2 connected'] == {'E1': 0, 'P1a': 1, 'P1b': 2, 'P1c': 3, 'P1d': 4, 'P1e': 5}
    assert t2i['phase2/phase3 connected'] == {'P1a': 0, 'P1b': 1, 'P1c': 2, 'P1d': 3, 'P1e': 4, 'E1': 5}
    i2t = json.loads((save_path / 'index_to_trial_map.json').read_text())
    assert i2t['phase3'] == {'0': 'P3a', '1': 'P3b'}

    with open(save_path / 'phase3_adj_matrix.pkl', 'rb') as f:
        adj = pickle.load(f)
    with open(save_path / 'phase3_edge_values.pkl', 'rb') as f:
        edges = pickle.load(f)
    # rows: P3a, P3b; columns: P2a, P2b, P12
    np.testing.assert_array_equal(adj, [[1, 0, 1], [1, 0, 0]])
    np.testing.assert_array_equal(edges, [[2.0, 0, -1.0], [0.5, 0, 0]])


def test_per_phase_labels(tmp_path):
    save_path = _run(tmp_path)
    p3 = pd.read_csv(save_path / '(phase3 phase2_phase3)_trial_linkage_outcome_df.csv')
    assert list(p3.columns) == PHASE_COLUMNS
    assert list(p3['nctid']) == ['P3a', 'P3b', 'P23']
    assert _rows(p3) == {
        'P3a': ('Success', 'phase3', [('P4', 1.5)], []),
        'P3b': ('Failure', 'phase3', [], []),
        'P23': ('Not sure', 'phase2/phase3', [], [('P4', -0.2)]),
    }
    assert set(p3['as_of_date']) == {'2024-01-01'}
    assert set(p3['censoring_window']) == {'6 months'}

    p2 = pd.read_csv(save_path / '(phase2 phase1_phase2)_trial_linkage_outcome_df.csv')
    assert list(p2.columns) == PHASE_COLUMNS
    assert list(p2['nctid']) == ['P2a', 'P2b', 'P12']
    assert _rows(p2) == {
        'P2a': ('Success', 'phase2', [('P3a', 2.0), ('P3b', 0.5)], []),
        'P2b': ('Failure', 'phase2', [], []),
        'P12': ('Not sure', 'phase1/phase2', [], [('P3a', -1.0)]),
    }


def test_phase1_merge(tmp_path):
    save_path = _run(tmp_path)
    merged = pd.read_csv(save_path / 'Merged_(Early Phase 1 Phase 1)_trial_linkage_outcome_df.csv')
    assert list(merged.columns) == MERGED_PHASE1_COLUMNS
    assert _rows(merged) == {
        # Success from phase2/phase3 beats Failure from phase2
        'P1a': ('Success', 'phase1', [('P23', 1.0)], []),
        # Not sure from phase2 beats Failure from phase2/phase3
        'P1b': ('Not sure', 'phase1', [], [('P2a', -0.5)]),
        'P1d': ('Not sure', 'phase1', [], [('P23', -0.2)]),
        # Success from phase2 beats Failure from phase2/phase3
        'E1': ('Success', 'early_phase1', [('P2a', 0.7)], []),
        # equal outcomes: the two lists are concatenated, phase2/phase3 first
        'P1e': ('Success', 'phase1', [('P23', 0.3), ('P2a', 0.4)], []),
        'P1c': ('Recent trial', 'phase1', [], []),
    }


def test_all_merge_is_the_concatenation_of_the_three_label_files(tmp_path):
    save_path = _run(tmp_path)
    all_df = pd.read_csv(save_path / 'Merged_(ALL)_trial_linkage_outcome_df.csv')
    assert set(all_df.columns) == set(PHASE_COLUMNS)
    assert len(all_df) == 3 + 3 + 6
    got = {nct: row[0] for nct, row in _rows(all_df).items()}
    assert got == {'P3a': 'Success', 'P3b': 'Failure', 'P23': 'Not sure',
                   'P2a': 'Success', 'P2b': 'Failure', 'P12': 'Not sure',
                   'P1a': 'Success', 'P1b': 'Not sure', 'P1c': 'Recent trial', 'P1d': 'Not sure',
                   'P1e': 'Success', 'E1': 'Success'}


def test_per_phase_window_is_recorded_per_trial(tmp_path):
    save_path = _run(tmp_path, censoring_window='per_phase')
    all_df = pd.read_csv(save_path / 'Merged_(ALL)_trial_linkage_outcome_df.csv')
    windows = dict(zip(all_df['nctid'], all_df['censoring_window']))
    assert windows['P3a'] == '720 days'
    assert windows['P23'] == '648 days'
    assert windows['P2a'] == '648 days'
    assert windows['P12'] == '469 days'
    assert windows['E1'] == '469 days'


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert (args.save_path, args.as_of_date, args.censoring_window) == ('', None, 'legacy')
