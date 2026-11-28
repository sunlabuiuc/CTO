"""Test eval_TOP against hand-computed metrics on tiny TOP splits.

    pytest clinical_trial_linkage/test_evaluate_top.py
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluate_top import build_parser, eval_TOP

LINKAGE = pd.DataFrame({
    'nctid': ['N1', 'N2', 'N3', 'N4', 'N5', 'N6', 'N7', 'N8', 'N9'],
    'outcome': ['Success', 'Failure', 'Not sure', 'Success', None, 'Recent trial', 'Success',
                'Failure', 'Success'],
})


def _write_top(root):
    def split(name, rows):
        pd.DataFrame(rows, columns=['nctid', 'label', 'phase']).to_csv(root / name, index=False)
    split('phase_I_test.csv', [('N1', 1, 'I'), ('N2', 0, 'I'), ('N3', 1, 'I'), ('N4', 0, 'I'),
                               ('N5', 1, 'I'), ('N6', 0, 'I')])
    split('phase_I_train.csv', [('N8', 1, 'I')])
    split('phase_I_valid.csv', [('N1', 1, 'I')])            # duplicate of a test row, dropped
    split('phase_II_test.csv', [('N7', 1, 'II')])
    return str(root)


def test_phase_test_split(tmp_path):
    # Only 'Success' counts as positive. N5 has no outcome and is dropped.
    # y_true N1..N6 = 1 0 1 0 0, y_pred = 1 0 0 1 0: TP 1, FN 1, FP 1, TN 2.
    got = eval_TOP(LINKAGE, _write_top(tmp_path), 'phase_I', test_only=True)
    assert list(got) == ['accuracy', 'precision', 'recall', 'f1', 'Number of trials', 'Cohen Kappa']
    assert got['Number of trials'] == 5
    assert got['accuracy'] == pytest.approx(0.6)
    assert got['precision'] == pytest.approx(0.5)
    assert got['recall'] == pytest.approx(0.5)
    assert got['f1'] == pytest.approx(0.5)
    assert got['Cohen Kappa'] == pytest.approx((0.6 - 0.52) / 0.48)


def test_phase_all_splits(tmp_path):
    # Adds N8 (label 1, predicted 0): TP 1, FN 2, FP 1, TN 2.
    got = eval_TOP(LINKAGE, _write_top(tmp_path), 'phase_I', test_only=False)
    assert got['Number of trials'] == 6
    assert got['accuracy'] == pytest.approx(3 / 6)
    assert got['precision'] == pytest.approx(1 / 2)
    assert got['recall'] == pytest.approx(1 / 3)
    assert got['f1'] == pytest.approx(0.4)


def test_all_phases_test_split(tmp_path):
    # Every *test.csv: phase_I_test plus N7 (label 1, predicted 1).
    got = eval_TOP(LINKAGE, _write_top(tmp_path), 'all', test_only=True)
    assert got['Number of trials'] == 6
    assert got['accuracy'] == pytest.approx(4 / 6)
    assert got['precision'] == pytest.approx(2 / 3)
    assert got['recall'] == pytest.approx(2 / 3)


def test_all_phases_all_splits(tmp_path):
    got = eval_TOP(LINKAGE, _write_top(tmp_path), 'all', test_only=False)
    assert got['Number of trials'] == 7
    assert got['recall'] == pytest.approx(2 / 4)


def test_input_frame_is_not_modified(tmp_path):
    before = LINKAGE.copy()
    eval_TOP(LINKAGE, _write_top(tmp_path), 'phase_I', test_only=True)
    pd.testing.assert_frame_equal(LINKAGE, before)


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert (args.trial_outcome_path, args.top_data_path) == (None, None)
