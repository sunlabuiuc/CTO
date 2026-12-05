import numpy as np
import pandas as pd
import pytest

import evaluate_endpoint as EV


def test_paired_delta_of_identical_models_is_zero():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    assert EV.paired_delta(y, p, p, resamples=200) == (0.0, 0.0, 0.0)


def test_paired_delta_brackets_a_real_gain():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    weak, strong = y + rng.normal(0, 2, 400), y + rng.normal(0, 0.5, 400)
    delta, low, high = EV.paired_delta(y, weak, strong, resamples=300)
    assert 0 < low < delta < high


def test_average_seeds(tmp_path):
    for seed, probs in enumerate([[0.2, 0.6], [0.4, 0.8]]):
        pd.DataFrame({'nct_id': ['NCT1', 'NCT2'], 'phase': ['II', 'III'], 'file': 'x', 'prob': probs}).to_csv(
            tmp_path / f'hint_s{seed}.csv', index=False)
    avg = EV.average_seeds(str(tmp_path / 'hint_s*.csv'), 'hint')
    assert avg.hint.tolist() == pytest.approx([0.3, 0.7])
    with pytest.raises(FileNotFoundError):
        EV.average_seeds(str(tmp_path / 'none_*.csv'), 'x')


def frame(n=120, seed=3):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({'nct_id': [f'NCT{i:08d}' for i in range(n)], 'phase': ['II', 'III', 'I'] * (n // 3),
                         'label': y, 'a': y + rng.normal(0, 1, n), 'b': y + rng.normal(0, 0.5, n)})


def test_compare_skips_small_groups_and_missing_predictions():
    df = frame()
    df.loc[:9, 'b'] = np.nan
    rows = EV.compare(df, 'a', 'b', resamples=100)
    assert [r['phase'] for r in rows] == ['all', 'I', 'II', 'III']
    assert rows[0]['n'] == 110
    rows = EV.compare(df[df.phase != 'I'].iloc[:50], 'a', 'b', resamples=100)
    assert [r['phase'] for r in rows] == ['all']


def test_compare_does_not_depend_on_row_order():
    df = frame()
    a = EV.compare(df, 'a', 'b', resamples=200)
    b = EV.compare(df.sample(frac=1, random_state=0), 'a', 'b', resamples=200)
    assert a == b
