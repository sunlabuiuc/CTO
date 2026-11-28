import importlib.util
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

# Load baselines.py by path: under pytest's importlib import mode the name 'baselines' belongs to this folder.
_spec = importlib.util.spec_from_file_location(
    'baselines_script', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baselines.py'))
baselines = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baselines)

Y_TRUE = np.array([0, 1] * 15)
Y_PROB = np.array([0.225, 0.87, 0.439, 0.659, 0.094, 0.394, 0.035, 0.82, 0.361, 0.725, 0.012, 0.882, 0.499, 0.427,
                   0.109, 0.41, 0.183, 0.615, 0.259, 0.475, 0.367, 0.384, 0.175, 0.52, 0.274, 0.771, 0.12, 0.609,
                   0.355, 0.328])


def trials(n, start=0, separable=True):
    """Tiny trial table with the columns the baselines read; the criteria text gives the label away."""
    labels = [(i // 4) % 2 for i in range(n)]  # both labels in every phase
    return pd.DataFrame({
        'nctid': [f'NCT{start + i:08d}' for i in range(n)],
        'label': labels,
        'phase': [['phase 1', 'Phase 2', 'phase 3', 'phase 1/phase 2'][i % 4] for i in range(n)],
        'diseases': ['asthma'] * n,
        'icdcodes': [np.nan if i % 3 == 0 else "['J45']" for i in range(n)],
        'drugs': ['drugx'] * n,
        'criteria': [('approved efficacy' if lab else 'halted toxicity') if separable else 'adults' for lab in labels],
    })


def write_zip(path, members):
    with zipfile.ZipFile(path, 'w') as zf:
        for name, df in members.items():
            zf.writestr(name, df.to_csv(index=False))
    return str(path)


def test_bootstrap_eval_matches_recorded_values():
    # Recorded from the original implementation with np.random.seed(0).
    np.random.seed(0)
    result = baselines.bootstrap_eval(Y_TRUE, (Y_PROB >= 0.5).astype(int), Y_PROB)
    assert result == pytest.approx(
        [0.743358993856, 0.090932998334, 0.947196534236, 0.041216565316, 0.940577621037, 0.042712724868], rel=1e-9)


def test_bootstrap_eval_perfect_predictions_score_one():
    y_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    np.random.seed(0)
    f1_mean, f1_std, ap_mean, ap_std, roc_mean, roc_std = baselines.bootstrap_eval(
        y_true, y_true, y_true * 0.8 + 0.1, num_samples=10)
    assert (f1_mean, ap_mean, roc_mean) == (1.0, 1.0, 1.0)
    assert (f1_std, ap_std, roc_std) == (0.0, 0.0, 0.0)


def test_load_split_comparison_with_top_reads_the_named_zip_members(tmp_path):
    train, valid, test = trials(4), trials(3, 100), trials(2, 200)
    zip_path = write_zip(tmp_path / 'cmp.zip', {
        'test_train_spit_comparison_with_TOP/CTOD_train_2014.csv': train,
        'test_train_spit_comparison_with_TOP/CTOD_valid_2014.csv': valid,
        'test_train_spit_comparison_with_TOP/TOP_test.csv': test,
    })

    got = baselines.load_split('comparison_with_TOP', None, zip_path, None)

    assert [df['nctid'].tolist() for df in got] == [train['nctid'].tolist(), valid['nctid'].tolist(),
                                                     test['nctid'].tolist()]


@pytest.mark.parametrize('run', ['pre2020', 'post2020'])
def test_load_split_period_runs_read_their_own_files(tmp_path, run):
    members = {}
    for period, start in (('pre2020', 0), ('post2020', 500)):
        for split, offset in (('train', 0), ('valid', 100), ('test', 200)):
            members[f'CTOD_splits/{split}_{period}.csv'] = trials(2, start + offset)
    zip_path = write_zip(tmp_path / 'splits.zip', members)

    train, valid, test = baselines.load_split(run, None, None, zip_path)

    start = 0 if run == 'pre2020' else 500
    assert train['nctid'].iloc[0] == f'NCT{start:08d}'
    assert valid['nctid'].iloc[0] == f'NCT{start + 100:08d}'
    assert test['nctid'].iloc[0] == f'NCT{start + 200:08d}'


def test_load_split_top_concatenates_every_phase_file(tmp_path):
    for phase, start in (('I', 0), ('II', 10)):
        for split, offset in (('train', 0), ('valid', 100), ('test', 200)):
            trials(2, start + offset).to_csv(tmp_path / f'phase_{phase}_{split}.csv', index=False)
    (tmp_path / 'other_train.csv').write_text('nctid,label\nNCT99999999,1\n')

    train, valid, test = baselines.load_split('TOP', str(tmp_path), None, None)

    assert sorted(train['nctid']) == ['NCT00000000', 'NCT00000001', 'NCT00000010', 'NCT00000011']
    assert len(valid) == 4 and len(test) == 4


def test_load_split_rejects_unknown_runs():
    with pytest.raises(ValueError):
        baselines.load_split('train', None, None, None)


def test_build_features_joins_text_columns_in_order():
    df = pd.DataFrame({'phase': ['phase 2'], 'diseases': ['asthma'], 'icdcodes': ["['J45']"],
                       'drugs': ['drugx'], 'criteria': ['adults only']})
    assert baselines.build_features(df).tolist() == ["phase 2 asthma ['J45'] drugx adults only"]


def test_prepare_frames_merges_fills_and_deduplicates_without_touching_inputs():
    train, valid, test = trials(4), trials(3, 2), trials(3)
    test = pd.concat([test, test.iloc[[0]]])
    originals = [df.copy() for df in (train, valid, test)]

    train_out, test_out = baselines.prepare_frames(train, valid, test)

    # NCT00000002 and NCT00000003 appear in both train and valid; the train copy is kept.
    assert train_out['nctid'].tolist() == ['NCT00000000', 'NCT00000001', 'NCT00000002', 'NCT00000003', 'NCT00000004']
    assert test_out['nctid'].tolist() == ['NCT00000000', 'NCT00000001', 'NCT00000002']
    assert test_out['features'].iloc[0] == 'phase 1 asthma  drugx halted toxicity'
    assert test_out['features'].iloc[1] == "Phase 2 asthma ['J45'] drugx halted toxicity"
    for before, after in zip(originals, (train, valid, test)):
        pd.testing.assert_frame_equal(before, after)


@pytest.mark.parametrize('name, cls', [('rf', RandomForestClassifier), ('lr', LogisticRegression),
                                       ('svm', CalibratedClassifierCV), ('mlp', MLPClassifier)])
def test_make_model_returns_the_configured_estimator(name, cls):
    model = baselines.make_model(name)
    assert isinstance(model, cls)
    assert hasattr(model, 'predict_proba')


def test_make_model_xgboost():
    pytest.importorskip('xgboost')
    assert type(baselines.make_model('xgboost')).__name__ == 'XGBClassifier'


def test_make_model_rejects_unknown_names():
    with pytest.raises(ValueError):
        baselines.make_model('knn')


def test_run_baselines_prints_one_row_per_phase(capsys):
    train_df, test_df = baselines.prepare_frames(trials(40), trials(8, 100), trials(80, 200))

    np.random.seed(0)
    baselines.run_baselines(train_df, test_df, model_names=['lr'])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == 'Model, Phase, F1, AP, ROC'
    # Separable text, so every bootstrap sample scores perfectly.
    assert lines[1:] == [f'{phase}, lr, 1.000, 0.000, 1.000, 0.000, 1.000, 0.000'
                         for phase in ('phase 1', 'phase 2', 'phase 3')]


def test_main_defaults_to_the_comparison_with_top_zip(tmp_path, monkeypatch, capsys):
    write_zip(tmp_path / 'test_train_spit_comparison_with_TOP.zip', {
        'test_train_spit_comparison_with_TOP/CTOD_train_2014.csv': trials(40),
        'test_train_spit_comparison_with_TOP/CTOD_valid_2014.csv': trials(8, 100),
        'test_train_spit_comparison_with_TOP/TOP_test.csv': trials(80, 200),
    })
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['baselines.py'])
    calls = []
    real_run_baselines = baselines.run_baselines

    def run_lr_only(train_df, test_df):
        calls.append((len(train_df), len(test_df)))
        real_run_baselines(train_df, test_df, model_names=['lr'])

    monkeypatch.setattr(baselines, 'run_baselines', run_lr_only)

    baselines.main()

    assert calls == [(48, 80)]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == '(40, 7) (8, 7) (80, 7)'
    assert lines[1] == 'Train (array([0, 1]), array([20, 20]))'
    assert lines[4] == 'Model, Phase, F1, AP, ROC'
    assert len(lines) == 8


def test_main_rejects_unknown_runs(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['baselines.py', '--run', 'train'])
    with pytest.raises(SystemExit):
        baselines.main()
