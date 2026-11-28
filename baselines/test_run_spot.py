import os
import random
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import run_spot  # noqa: E402


def lookup(nct_ids, column, value):
    return pd.DataFrame({'nctid': nct_ids, column: value})


def test_load_trials_keeps_trials_with_dates_and_titles(tmp_path):
    split = pd.DataFrame({'nctid': ['N1', 'N2', 'N3', 'N4'], 'label': [1, 0, 1, 0],
                          'criteria': ['adults', np.nan, 'children', 'adults']})
    split.to_csv(tmp_path / 'split.csv', index=False)
    dates = lookup(['N1', 'N2', 'N3'], 'submitted_date', '2015-01-01')
    titles = lookup(['N2', 'N3', 'N4'], 'brief_title', 'A trial')

    df = run_spot.load_trials(str(tmp_path / 'split.csv'), dates, titles)

    assert df['nctid'].tolist() == ['N2', 'N3']
    assert df['criteria'].tolist() == ['', 'children']
    assert list(df.columns) == ['nctid', 'label', 'criteria', 'submitted_date', 'brief_title']


def test_print_metrics_reports_f1_ap_and_roc(capsys):
    df = pd.DataFrame({'label': [0, 0, 1, 1], 'prediction': [0.1, 0.6, 0.4, 0.9]})

    run_spot.print_metrics(df)

    assert capsys.readouterr().out.splitlines() == ['F1:  0.5', 'AP:  0.8333333333333333', 'ROC-AUC:  0.75']


def test_get_random_seed_is_a_uint32():
    random.seed(0)
    seeds = [run_spot.get_random_seed() for _ in range(100)]
    assert all(0 <= s <= np.iinfo(np.uint32).max for s in seeds)
    random.seed(0)
    assert run_spot.get_random_seed() == seeds[0]


def test_paths_are_required_flags(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['run_spot.py', '--train_csv', 'a.csv'])
    with pytest.raises(SystemExit):
        run_spot.main()
    assert '--output_dir' in capsys.readouterr().err


def test_module_imports_without_torch_or_pytrial(monkeypatch):
    for name in ('torch', 'torchmetrics', 'lightning', 'pytrial'):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, 'run_spot', raising=False)
    import run_spot as fresh

    assert fresh.PHASES == ['phase 1', 'phase 2', 'phase 3']


def test_bootstrap_testing_summarises_each_metric():
    torch = pytest.importorskip('torch')
    torchmetrics = pytest.importorskip('torchmetrics')
    metrics = torchmetrics.MetricCollection({'F1': torchmetrics.F1Score('binary'),
                                             'ROC-AUC': torchmetrics.AUROC('binary')})
    target = torch.tensor([0, 1] * 20)

    torch.manual_seed(0)
    result = run_spot.bootstrap_testing(target * 0.8 + 0.1, target, metrics, bootstrap_num=5)

    assert result == {'F1_mean': 1.0, 'F1_std': 0.0, 'ROC-AUC_mean': 1.0, 'ROC-AUC_std': 0.0}


class FakeDataset:
    def __init__(self, df):
        self.df = df


class FakeSPOT:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeSPOT.instances.append(self)

    def fit(self, train, valid):
        self.fit_sizes = (len(train.df), len(valid.df))

    def predict(self, test, target_trials=None):
        df = test.df[test.df['nctid'].isin(target_trials)]
        pred = 0.2 + 0.6 * df['label'].to_numpy()
        return {'nctid': df['nctid'].tolist(), 'label': df['label'].tolist(), 'pred': pred.reshape(-1, 1).tolist()}


def install_fake_pytrial(monkeypatch):
    FakeSPOT.instances = []
    modules = {name: types.ModuleType(name) for name in
               ('pytrial', 'pytrial.tasks', 'pytrial.tasks.trial_outcome', 'pytrial.tasks.trial_outcome.data')}
    modules['pytrial.tasks.trial_outcome'].SPOT = FakeSPOT
    modules['pytrial.tasks.trial_outcome.data'].TrialOutcomeDataset = FakeDataset
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_main_trains_spot_and_reports_every_phase(tmp_path, monkeypatch, capsys):
    pytest.importorskip('torch')
    pytest.importorskip('torchmetrics')
    pytest.importorskip('lightning')
    install_fake_pytrial(monkeypatch)

    def split(n, start):
        return pd.DataFrame({'nctid': [f'N{start + i}' for i in range(n)],
                             'label': [(i // 4) % 2 for i in range(n)],
                             'phase': [['phase 1', 'Phase 2', 'phase 3', 'phase 1/phase 2'][i % 4] for i in range(n)],
                             'criteria': [np.nan if i % 5 == 0 else 'adults' for i in range(n)]})

    paths = {}
    for name, df in (('train', split(12, 0)), ('valid', split(8, 100)), ('test', split(48, 200))):
        paths[name] = str(tmp_path / f'{name}.csv')
        df.to_csv(paths[name], index=False)
    ids = [f'N{i}' for i in list(range(12)) + list(range(100, 108)) + list(range(200, 248)) if i != 201]
    lookup(ids, 'submitted_date', '2015').rename(columns={'nctid': 'nct_id'}).to_csv(tmp_path / 'dates.csv', index=False)
    lookup(ids, 'brief_title', 'T').rename(columns={'nctid': 'nct_id'}).to_csv(tmp_path / 'titles.csv', index=False)
    monkeypatch.setattr(sys, 'argv', [
        'run_spot.py', '--train_csv', paths['train'], '--valid_csv', paths['valid'], '--test_csv', paths['test'],
        '--dates_csv', str(tmp_path / 'dates.csv'), '--titles_csv', str(tmp_path / 'titles.csv'),
        '--output_dir', str(tmp_path / 'spot')])

    run_spot.main()

    (spot,) = FakeSPOT.instances
    assert spot.kwargs['output_dir'] == str(tmp_path / 'spot')
    assert (spot.kwargs['learning_rate'], spot.kwargs['weight_decay']) == (1e-3, 0)
    assert spot.fit_sizes == (12, 8)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == '(12, 6) (8, 6) (47, 6)'
    assert lines[1] == 'length of target_trials:  47'
    # Perfect predictions, and each phase subset (a non-contiguous index) is bootstrapped without error.
    for phase in run_spot.PHASES:
        i = lines.index(phase)
        assert lines[i + 1:i + 4] == ['F1:  1.0', 'AP:  1.0', 'ROC-AUC:  1.0']
        assert lines[i + 4].startswith("{'F1_mean': 1.0, 'F1_std': 0.0,")
