import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import biobert_trial_outcome as bt  # noqa: E402

Y_TRUE = np.array([0, 1] * 15, dtype=float)
Y_PROB = np.array([0.225, 0.87, 0.439, 0.659, 0.094, 0.394, 0.035, 0.82, 0.361, 0.725, 0.012, 0.882, 0.499, 0.427,
                   0.109, 0.41, 0.183, 0.615, 0.259, 0.475, 0.367, 0.384, 0.175, 0.52, 0.274, 0.771, 0.12, 0.609,
                   0.355, 0.328])


def test_bootstrap_testing_matches_recorded_values():
    # Recorded from the original implementation with np.random.seed(0).
    np.random.seed(0)
    result = bt.bootstrap_testing(Y_PROB, Y_TRUE)
    assert result == pytest.approx(
        [0.783319411679, 0.071724325691, 0.723695895203, 0.061088463126, 0.799830788922, 0.05633619728], rel=1e-9)


def test_bootstrap_testing_perfect_predictions_score_one():
    y_true = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=float)
    y_prob = np.where(y_true == 1, 0.9, 0.1)
    np.random.seed(0)
    f1_mean, f1_std, ap_mean, ap_std, roc_mean, roc_std = bt.bootstrap_testing(y_prob, y_true, num_samples=10)
    assert (f1_mean, ap_mean, roc_mean) == (1.0, 1.0, 1.0)
    assert (f1_std, ap_std, roc_std) == (0.0, 0.0, 0.0)


def test_bootstrap_testing_does_not_modify_inputs():
    y_prob, y_true = Y_PROB.copy(), Y_TRUE.copy()
    np.random.seed(0)
    bt.bootstrap_testing(y_prob, y_true, num_samples=3)
    np.testing.assert_array_equal(y_prob, Y_PROB)
    np.testing.assert_array_equal(y_true, Y_TRUE)


# --- Stand-ins for a Hugging Face tokenizer and encoder, backed by numpy -------------------------

class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    @property
    def shape(self):
        return self.array.shape

    def __getitem__(self, index):
        return FakeTensor(self.array[index])

    def mean(self, dim):
        return FakeTensor(self.array.mean(axis=dim))

    def squeeze(self):
        return FakeTensor(self.array.squeeze())

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    """Token i of a text gets id i, so the encoder output reveals which tokens each chunk saw."""

    def __call__(self, text, return_tensors=None, padding=None):
        n = len(text.split())
        return FakeBatch(input_ids=FakeTensor(np.arange(n)[None, :]), attention_mask=FakeTensor(np.ones((1, n))))


class FakeEncoder:
    def __init__(self):
        self.chunk_lengths = []

    def __call__(self, input_ids, attention_mask):
        ids = input_ids.array[0].astype(float)
        self.chunk_lengths.append(len(ids))
        hidden = np.stack([ids, 2 * ids, np.ones_like(ids)], axis=-1)[None]  # (1, tokens, 3)
        return type('Output', (), {'last_hidden_state': FakeTensor(hidden)})()


def test_get_bert_embeddings_mean_pools_short_texts():
    encoder = FakeEncoder()
    embedding = bt.get_bert_embeddings('a b c d', FakeTokenizer(), encoder, 'cpu')
    np.testing.assert_allclose(embedding, [1.5, 3.0, 1.0])
    assert encoder.chunk_lengths == [4]


def test_get_bert_embeddings_averages_512_token_chunks_of_long_texts():
    encoder = FakeEncoder()
    embedding = bt.get_bert_embeddings(' '.join(['w'] * 1100), FakeTokenizer(), encoder, 'cpu')
    assert encoder.chunk_lengths == [512, 512, 76]
    chunk_means = [np.arange(0, 512).mean(), np.arange(512, 1024).mean(), np.arange(1024, 1100).mean()]
    np.testing.assert_allclose(embedding, [np.mean(chunk_means), 2 * np.mean(chunk_means), 1.0])


def test_get_bert_embeddings_keeps_exactly_512_tokens_in_one_pass():
    encoder = FakeEncoder()
    bt.get_bert_embeddings(' '.join(['w'] * 512), FakeTokenizer(), encoder, 'cpu')
    assert encoder.chunk_lengths == [512]


def studies_frame():
    return pd.DataFrame({
        'nct_id': ['N1', 'N2', 'N3', 'N4'],
        'year': [2019, 2021, 2022, 2024],
        'features': ['a b', 'a b c d', 'a', 'a b c'],
        'label': [0, 1, 1, 0],
        'phase': ['Phase 1', 'Phase 2', 'Phase 3', 'Phase 1/Phase 2'],
    })


def test_compute_embeddings_splits_by_year_and_caches_pickles(tmp_path):
    studies_csv = tmp_path / 'studies.csv'
    studies_frame().to_csv(studies_csv, index=False)
    data_dir = str(tmp_path / 'data')

    bt.compute_embeddings(str(studies_csv), 'tiny-bert', FakeTokenizer(), FakeEncoder(), 'cpu', data_dir=data_dir)

    assert sorted(os.listdir(data_dir)) == ['tiny-bert_test_embeddings.pkl', 'tiny-bert_train_embeddings.pkl',
                                            'tiny-bert_valid_embeddings.pkl']
    train, valid, test = bt.load_embeddings('tiny-bert', data_dir=data_dir)
    assert train['nct_id'].tolist() == ['N1', 'N2'] and test['nct_id'].tolist() == ['N3', 'N4']
    pd.testing.assert_frame_equal(train, valid)
    np.testing.assert_allclose(train['combined_embeddings'].iloc[1], [1.5, 3.0, 1.0])


def test_load_embeddings_keeps_the_first_row_per_trial(tmp_path):
    for split in ('train', 'valid', 'test'):
        pd.DataFrame({'nct_id': ['N1', 'N1', 'N2'], 'label': [1, 0, 0]}).to_pickle(
            tmp_path / f'm_{split}_embeddings.pkl')

    frames = bt.load_embeddings('m', data_dir=str(tmp_path))

    for df in frames:
        assert df['nct_id'].tolist() == ['N1', 'N2'] and df['label'].tolist() == [1, 0]


def test_report_by_phase_counts_combined_phases_in_both(capsys):
    labels = np.array([(i // 4) % 2 for i in range(40)])  # both labels in every phase
    test_data = pd.DataFrame({
        'label': labels,
        'pred': np.where(labels == 1, 0.9, 0.1),
        'phase': ['Phase 1', 'PHASE2', 'phase 3', 'Phase 1/Phase 2'] * 10,
    })

    np.random.seed(0)
    bt.report_by_phase(test_data)

    assert capsys.readouterr().out.splitlines() == [
        f'{phase}, 1.000, 0.000, 1.000, 0.000, 1.000, 0.000' for phase in ('1', '2', '3')]


def test_module_imports_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', None)
    monkeypatch.setitem(sys.modules, 'transformers', None)
    monkeypatch.delitem(sys.modules, 'biobert_trial_outcome', raising=False)
    import biobert_trial_outcome

    assert biobert_trial_outcome.MAX_TOKENS == 512


# --- Paths that need torch (skipped when it is not installed) ------------------------------------

def separable_embeddings(n, start=0, dim=8):
    rng = np.random.default_rng(start)
    labels = np.array([(i // 4) % 2 for i in range(n)])
    return pd.DataFrame({
        'nct_id': [f'N{start + i}' for i in range(n)],
        'label': labels,
        'phase': ['Phase 1', 'PHASE2', 'phase 3', 'Phase 1/Phase 2'] * (n // 4),
        'combined_embeddings': [rng.normal(size=dim) + 3 * lab for lab in labels],
    })


def test_make_mlp_outputs_probabilities():
    torch = pytest.importorskip('torch')
    model = bt.make_mlp(8, 16)
    out = model(torch.randn(5, 8))
    assert out.shape == (5, 1)
    assert bool(((out > 0) & (out < 1)).all())


def test_set_seed_makes_mlp_initialization_repeatable():
    torch = pytest.importorskip('torch')
    bt.set_seed(42)
    first = bt.make_mlp(8, 16).fc1.weight.detach().clone()
    bt.set_seed(42)
    assert torch.equal(first, bt.make_mlp(8, 16).fc1.weight)


def test_train_mlp_returns_the_lowest_validation_loss_model(capsys):
    torch = pytest.importorskip('torch')
    bt.set_seed(0)
    df = separable_embeddings(64)
    X = torch.tensor(np.stack(df['combined_embeddings'].values)).float()
    y = torch.tensor(df['label'].values).float()

    # Flipped validation labels: the better the fit, the worse the validation loss.
    model = bt.train_mlp(X, y, X, 1 - y, 'cpu', epochs=3)
    preds = bt.predict(model, X)

    lines = capsys.readouterr().out.splitlines()
    assert [line.split(',')[0] for line in lines] == ['Epoch 0', 'Epoch 1', 'Epoch 2']
    valid_losses = [float(line.rsplit(': ', 1)[1]) for line in lines]
    assert valid_losses[0] < valid_losses[-1]
    # Two equal batches of 32, so the mean of the batch losses is the full-set loss.
    best_loss = torch.nn.BCELoss()(torch.tensor(preds), (1 - y).view(-1, 1)).item()
    assert best_loss == pytest.approx(valid_losses[0], abs=1e-4)
    assert preds.shape == (64, 1)
    assert ((preds > 0) & (preds < 1)).all()


def install_fake_transformers(monkeypatch):
    fake = types.ModuleType('transformers')
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: FakeTokenizer())
    fake.AutoModel = types.SimpleNamespace(from_pretrained=lambda name: types.SimpleNamespace(to=lambda device: FakeEncoder()))
    monkeypatch.setitem(sys.modules, 'transformers', fake)


def test_main_trains_on_cached_embeddings_and_writes_predictions(tmp_path, monkeypatch, capsys):
    pytest.importorskip('torch')
    install_fake_transformers(monkeypatch)
    monkeypatch.setattr(bt.train_mlp, '__defaults__', (5,))  # epochs
    (tmp_path / 'data').mkdir()
    train = separable_embeddings(48)
    for split, df in (('train', train), ('valid', train), ('test', pd.concat([separable_embeddings(40, 100)] * 2))):
        df.to_pickle(tmp_path / 'data' / f'tiny-bert_{split}_embeddings.pkl')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['biobert_trial_outcome.py', '--model', 'org/tiny-bert'])

    bt.main()

    lines = capsys.readouterr().out.splitlines()
    assert [line.split(',')[0] for line in lines] == [f'Epoch {i}' for i in range(5)] + ['1', '2', '3']
    preds = pd.read_csv(tmp_path / 'data' / 'tiny-bert_test_predictions.csv')
    assert len(preds) == 40 and preds['pred'].between(0, 1).all()


def test_main_compute_embeddings_builds_the_cache_first(tmp_path, monkeypatch, capsys):
    pytest.importorskip('torch')
    install_fake_transformers(monkeypatch)
    monkeypatch.setattr(bt.train_mlp, '__defaults__', (2,))  # epochs
    studies = pd.concat([studies_frame()] * 20, ignore_index=True)
    studies['nct_id'] = [f'N{i}' for i in range(len(studies))]
    studies['label'] = [(i // 4) % 2 for i in range(len(studies))]  # both labels in every phase and year
    studies.to_csv(tmp_path / 'studies.csv', index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['biobert_trial_outcome.py', '--model', 'org/tiny-bert',
                                      '--compute_embeddings', '--studies_csv', 'studies.csv'])

    bt.main()

    assert (tmp_path / 'data' / 'tiny-bert_train_embeddings.pkl').exists()
    preds = pd.read_csv(tmp_path / 'data' / 'tiny-bert_test_predictions.csv')
    assert sorted(preds['year'].unique()) == [2022, 2024]
    assert capsys.readouterr().out.startswith('train\ntest\nEpoch 0')
