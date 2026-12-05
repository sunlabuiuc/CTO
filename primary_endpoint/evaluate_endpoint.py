"""ROC-AUC of trial-outcome predictions against primary-endpoint labels, with paired bootstrap intervals.

    python primary_endpoint/evaluate_endpoint.py --labels primary_endpoint/trials/endpoint_fresh.csv \\
        --predictions registry_predictions.csv \\
        --hint hint_endpoint='hint_preds/endpoint_s*.csv' hint_top='hint_preds/top_s*.csv' \\
        --compare top_label:endpoint_label hint_endpoint:endpoint_label hint_top:endpoint_label

--predictions takes CSVs with nct_id, phase and one column per model (registry_model.py writes top_label and
endpoint_label). --hint takes name=glob pairs of train_hint.py outputs; the seeds a glob matches are averaged per trial
and phase. --compare a:b reports AUC(b) - AUC(a) with a 95% interval from 2,000 paired resamples of trials, on the
trials both models scored, pooled and per phase. Rows are ordered by nct_id and phase before resampling, so the
intervals do not depend on file order.
"""
import argparse
import glob

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MIN_TRIALS = 30


def paired_delta(y, a, b, resamples=2000, seed=0):
    """AUC(b) - AUC(a) and its 95% paired bootstrap interval."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    deltas = []
    for _ in range(resamples):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        deltas.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return (float(roc_auc_score(y, b) - roc_auc_score(y, a)), float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)))


def average_seeds(pattern, name):
    """Mean HINT probability per (nct_id, phase) over the seed files matching pattern."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    preds = pd.concat([pd.read_csv(f) for f in files])
    return preds.groupby(['nct_id', 'phase']).prob.mean().rename(name).reset_index()


def compare(df, a, b, resamples=2000):
    """One row per group (all trials, then each phase with enough trials of both classes)."""
    d = df.dropna(subset=[a, b]).sort_values(['nct_id', 'phase'])
    rows = []
    for group, q in [('all', d)] + [(p, d[d.phase == p]) for p in ['I', 'II', 'III']]:
        if len(q) < MIN_TRIALS or q.label.nunique() < 2:
            continue
        delta, low, high = paired_delta(q.label.values, q[a].values, q[b].values, resamples)
        rows.append({'model': b, 'baseline': a, 'phase': group, 'n': len(q), 'auc_model': roc_auc_score(q.label, q[b]),
                     'auc_baseline': roc_auc_score(q.label, q[a]), 'delta': delta, 'ci_low': low, 'ci_high': high})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--labels', required=True, help='CSV with nct_id and label')
    parser.add_argument('--predictions', nargs='*', default=[], help='CSVs with nct_id, phase and model columns')
    parser.add_argument('--hint', nargs='*', default=[], help='name=glob of train_hint.py outputs')
    parser.add_argument('--compare', nargs='+', required=True, help='a:b pairs, reported as AUC(b) - AUC(a)')
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--save_path')
    args = parser.parse_args()

    labels = pd.read_csv(args.labels)[['nct_id', 'label']].drop_duplicates('nct_id')
    df = None
    tables = [pd.read_csv(p) for p in args.predictions]
    tables += [average_seeds(pattern, name) for name, pattern in (h.split('=', 1) for h in args.hint)]
    for t in tables:
        df = t if df is None else df.merge(t, on=['nct_id', 'phase'], how='outer')
    df = df.merge(labels, on='nct_id')

    rows = []
    for pair in args.compare:
        a, b = pair.split(':')
        rows += compare(df, a, b, args.resamples)
    out = pd.DataFrame(rows)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(out.round(3).to_string(index=False))
    if args.save_path:
        out.to_csv(args.save_path, index=False)


if __name__ == '__main__':
    main()
