"""Train PyTrial's SPOT on the HINT train/valid splits and evaluate it on the TOP test split.

Prints F1, PR-AUC and ROC-AUC overall and per phase, plus bootstrapped torchmetrics scores per phase.
PyTrial is not installed from pip here: clone it into baselines/PyTrial before running.
"""
import argparse
import os
import random
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score

PYTRIAL_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'PyTrial')
PHASES = ['phase 1', 'phase 2', 'phase 3']
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0


def bootstrap_testing(preds, target, metrics, bootstrap_num=20):
    """Score bootstrap_num resamples of (preds, target) with a torchmetrics collection; return mean and std per metric."""
    import torch

    results = []
    for _ in range(bootstrap_num):
        cur_result = {}
        idx = torch.randint_like(target, 0, len(target))
        cur_result["preds"] = preds[idx]
        cur_result["target"] = target[idx]

        metrics.update(**cur_result)
        results.append(metrics.compute())
        metrics.reset()

    result = {}
    if len(results) == 1:
        result = results[0]
    elif len(results) > 1:
        for key in results[0]:
            data = torch.stack([r[key] for r in results], dim=0).to(torch.float32)
            if "statscores" in key:
                result[f"{key}_min"] = data.min()
                result[f"{key}_max"] = data.max()
            result[f"{key}_mean"] = data.mean()
            result[f"{key}_std"] = data.std()
        for key in result:
            result[key] = result[key].item()
    return result


def get_random_seed():
    return random.randint(np.iinfo(np.uint32).min, np.iinfo(np.uint32).max)


def load_trials(csv_path, dates, titles):
    """Read one split, keep the trials that have a submission date and a title, and fill missing criteria with ''."""
    df = pd.read_csv(csv_path)
    df = pd.merge(df, dates, on='nctid', how='inner')
    df = pd.merge(df, titles, on='nctid', how='inner')
    df['criteria'] = df['criteria'].fillna('')
    return df


def print_metrics(df):
    """Print F1 (at 0.5), average precision and ROC-AUC of df['prediction'] against df['label']."""
    print('F1: ', f1_score(df['label'], (df['prediction'] >= 0.5).astype(int)))
    print('AP: ', average_precision_score(df['label'], df['prediction']))
    print('ROC-AUC: ', roc_auc_score(df['label'], df['prediction']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train_csv', required=True, help='HINT training split (HINT_train.csv from TOP)')
    parser.add_argument('--valid_csv', required=True, help='HINT validation split (HINT_valid.csv from TOP)')
    parser.add_argument('--test_csv', required=True, help='TOP test split (TOP_test.csv)')
    parser.add_argument('--dates_csv', required=True, help='CSV with nct_id and submission date columns')
    parser.add_argument('--titles_csv', required=True, help='CSV with nct_id and title columns')
    parser.add_argument('--output_dir', required=True, help='folder SPOT writes its checkpoints to')
    args = parser.parse_args()

    import torch
    from lightning import seed_everything
    from torchmetrics import AUROC, AveragePrecision, F1Score, MetricCollection, StatScores
    sys.path.append(PYTRIAL_DIR)
    from pytrial.tasks.trial_outcome import SPOT
    from pytrial.tasks.trial_outcome.data import TrialOutcomeDataset

    dates = pd.read_csv(args.dates_csv).rename(columns={'nct_id': 'nctid'})
    titles = pd.read_csv(args.titles_csv).rename(columns={'nct_id': 'nctid'})
    df1 = load_trials(args.train_csv, dates, titles)
    df2 = load_trials(args.valid_csv, dates, titles)
    df3 = load_trials(args.test_csv, dates, titles)
    print(df1.shape, df2.shape, df3.shape)

    train_df = TrialOutcomeDataset(df1)
    valid_df = TrialOutcomeDataset(df2)
    test_df = TrialOutcomeDataset(df3)

    target_trials = df3["nctid"].tolist()
    print('length of target_trials: ',len(target_trials))

    metrics = MetricCollection(
        {
            "F1": F1Score("binary"),
            "ROC-AUC": AUROC("binary"),
            "PR-AUC": AveragePrecision("binary"),
            "STAT": StatScores("binary"),
        }
    )

    seed = get_random_seed()
    seed_everything(seed)
    model = SPOT(seed=seed, output_dir=args.output_dir, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    model.fit(train_df, valid_df)

    print('Predicting on test set')
    preds = model.predict(test_df, target_trials=target_trials)
    nctids = preds["nctid"]
    target = torch.tensor(preds["label"])
    predictions = torch.tensor(preds["pred"])

    print(predictions, len(predictions))
    print(target)

    df4 = pd.DataFrame({'nctid': nctids, 'label': target, 'prediction': predictions.flatten()})
    print(df4.head())
    print(df4.shape)
    df4 = pd.merge(df4, df3[['nctid', 'phase']], on='nctid', how='inner')

    print_metrics(df4)
    for phase in PHASES:
        test_df_subset = df4[df4['phase'].str.lower().str.contains(phase)]
        print(phase)
        print_metrics(test_df_subset)
        predictions = torch.tensor(test_df_subset['prediction'].values)
        labels = torch.tensor(test_df_subset['label'].values)
        print(bootstrap_testing(predictions, labels, metrics))


if __name__ == '__main__':
    main()
