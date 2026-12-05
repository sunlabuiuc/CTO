"""Registry model for trial outcome, trained on TOP's label or on the primary-endpoint label.

Features come from each trial's registration (registry_features.py): numeric fields, plus one score per free-text field
from a TF-IDF logistic regression fit out-of-fold on the training rows. Gradient-boosted trees
(HistGradientBoostingClassifier, 5 seeds averaged) take both. The two models share features and code and differ only
in the training label:

- top_label: TOP's training and validation trials with TOP's label, plus CTO trials outside TOP that started before
  2014 with a soft label (weight 0.25). The soft label maps CTO's trial-level votes (status, p-values, results
  reported, adverse events, ...) to TOP's label; the map is fit on TOP's training and validation trials only, and votes
  about other trials or the market (linkage, stock price, news, more recent update) are left out.
- endpoint_label: the same trials, restricted to those with a primary-endpoint label (endpoint_labels.py), one row per
  trial.

TOP's test trials are never used. For TOP trials, two extra text fields hold TOP's own inputs (its criteria text, and
its drug, disease and ICD code strings); for every other trial they hold the registry's criteria and its intervention
and condition terms.

    python primary_endpoint/registry_model.py --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \\
        --cto_path cto/ --records records.jsonl --endpoint_labels primary_endpoint/trials/endpoint_train.csv \\
        --score primary_endpoint/trials/endpoint_fresh.csv --save_path predictions.csv

--records takes JSONL files of ClinicalTrials.gov v2 records; --fetch_records first adds any training or scored trial
that is missing from the first file.
"""
import argparse
import ast

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

import registry_features as RF

POOL_BEFORE = pd.Timestamp('2014-01-01')
POOL_WEIGHT = 0.25
HGB = dict(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)
TFIDF = dict(min_df=3, ngram_range=(1, 2), max_features=80000, sublinear_tf=True, stop_words='english',
             dtype=np.float32)

# CTO votes that describe the trial itself. Linkage, stock price, news and update_more_recent describe later trials
# or the market, and the hint_train columns and pred_proba carry TOP's label, so none of those are used.
TRIAL_LFS = ['status', 'results_reported', 'pvalues', 'sites', 'serious_ae', 'patient_drop', 'num_patients',
             'death_ae', 'amendments', 'all_ae', 'num_sponsors']
STATUSES = ['COMPLETED', 'TERMINATED', 'WITHDRAWN', 'SUSPENDED', 'ACTIVE_NOT_RECRUITING', 'UNKNOWN', 'RECRUITING']
WHY_STOPPED = {'accrual': r'accru|enrol|recruit', 'efficacy': r'efficacy|futil|benefit|endpoint',
               'safety': r'safety|toxic|adverse', 'business': r'business|sponsor|funding|strateg|commercial|portfolio',
               'other': '.'}
PHASE_NAME = {1: 'I', 2: 'II', 3: 'III'}


def _list(s):
    try:
        return ast.literal_eval(s) if isinstance(s, str) else []
    except (ValueError, SyntaxError):
        return []


def load_top(hint_path):
    """TOP's training and validation rows, in TOP's file order."""
    parts = []
    for phase in ['I', 'II', 'III']:
        for split in ['train', 'valid']:
            d = pd.read_csv(f"{hint_path.rstrip('/')}/phase_{phase}_{split}.csv")
            parts.append(d.assign(phase=phase, split=split))
    top = pd.concat(parts, ignore_index=True).rename(columns={'nctid': 'nct_id'})
    drugs, diseases = top.drugs.map(_list), top.diseases.map(_list)
    icd = top.icdcodes.map(lambda s: [c for g in _list(s) for c in _list(g)])
    top['hint_drugdis'] = drugs.map(' ; '.join) + ' || ' + diseases.map(' ; '.join) + ' || ' + icd.map(' '.join)
    top['hint_criteria'] = top.criteria.fillna('')
    return top


def top_test_ids(hint_path):
    return set(pd.concat(pd.read_csv(f"{hint_path.rstrip('/')}/phase_{p}_test.csv", usecols=['nctid'])
                         for p in ['I', 'II', 'III']).nctid)


def cto_votes(cto_path, studies, pattern='phase{}_CTO_rf.csv'):
    """CTO's released votes per (trial, phase), with status, why-stopped and results-posted indicators."""
    cto = pd.concat([pd.read_csv(f"{cto_path.rstrip('/')}/{pattern.format(i)}").assign(cto_phase=i) for i in [1, 2, 3]])
    cto = cto.drop_duplicates(['nct_id', 'cto_phase'])
    e = cto.merge(studies[['nct_id', 'overall_status', 'why_stopped', 'results_first_submitted_date', 'start_date']],
                  on='nct_id', how='left')
    status = e.overall_status.fillna('').str.upper()
    for k in STATUSES:
        e[f'st_{k}'] = status.eq(k).astype(float)
    why = e.why_stopped.fillna('').str.lower()
    done = np.zeros(len(e), bool)
    for k, pattern in WHY_STOPPED.items():
        hit = why.str.contains(pattern) & (why != '') & ~done
        e[f'why_{k}'] = hit.astype(float)
        done |= hit.values
    e['has_results'] = e.results_first_submitted_date.notna().astype(float)
    return e


def vote_inputs(e):
    cols = TRIAL_LFS + [f'st_{k}' for k in STATUSES] + [f'why_{k}' for k in WHY_STOPPED] + ['has_results']
    X = e.reindex(columns=cols).astype(float)
    X['cto_phase'] = e.cto_phase.astype(float)
    return X


def soft_labels(top, votes, pool, seeds=3):
    """TOP-label probability for pool trials from their CTO votes, fit on TOP training and validation trials."""
    fit = (top[['nct_id', 'phase', 'label']].assign(cto_phase=top.phase.map({'I': 1, 'II': 2, 'III': 3}))
           .merge(votes, on=['nct_id', 'cto_phase']))
    X, y = vote_inputs(fit), fit.label.values.astype(float)
    X = X.loc[:, X.notna().any()]  # skip votes the CTO files lack, such as amendments in newer pipeline runs
    models = [HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
                                             l2_regularization=1.0, random_state=s).fit(X, y) for s in range(seeds)]
    return np.mean([m.predict_proba(vote_inputs(pool)[X.columns])[:, 1] for m in models], 0)


def pool_votes(votes, record_ids, top_ids):
    """CTO trials outside TOP that started before 2014 and have a registry record, one row per CTO phase."""
    return votes[~votes.nct_id.isin(top_ids) & (votes.start_date < POOL_BEFORE)
                 & votes.nct_id.isin(record_ids)].reset_index(drop=True)


def training_rows(top, votes, record_ids, top_ids):
    """TOP training and validation rows, then the soft-labeled pool of earlier CTO trials outside TOP."""
    pool = pool_votes(votes, record_ids, top_ids)
    top_rows = pd.DataFrame({'nct_id': top.nct_id, 'phase': top.phase, 'y': top.label.astype(float), 'weight': 1.0,
                             'source': 'top', 'hint_criteria': top.hint_criteria, 'hint_drugdis': top.hint_drugdis})
    pool_rows = pd.DataFrame({'nct_id': pool.nct_id, 'phase': pool.cto_phase.map(PHASE_NAME),
                              'y': soft_labels(top, votes, pool), 'weight': POOL_WEIGHT, 'source': 'pool',
                              'hint_criteria': np.nan, 'hint_drugdis': np.nan})
    return pd.concat([top_rows, pool_rows], ignore_index=True)


def _expand(idx, soft, weight):
    """A soft label as two weighted hard rows."""
    idx = np.asarray(idx)
    return (np.r_[idx, idx], np.r_[np.ones(len(idx)), np.zeros(len(idx))],
            np.r_[weight[idx] * soft[idx], weight[idx] * (1 - soft[idx])])


def _channel_scores(name, text, soft, weight, train_idx, score_idx, folds=5, seed=0):
    t = text.fillna('').values
    s = np.full(len(soft), np.nan)

    def fit(rows):
        v = TfidfVectorizer(**TFIDF)
        _, y, w = _expand(rows, soft, weight)
        A = v.fit_transform(t[rows])
        return v, LogisticRegression(C=1.0, max_iter=3000).fit(sparse.vstack([A, A]), y, sample_weight=w)

    for a, b in KFold(folds, shuffle=True, random_state=seed).split(train_idx):
        v, lr = fit(train_idx[a])
        s[train_idx[b]] = lr.decision_function(v.transform(t[train_idx[b]]))
    v, lr = fit(train_idx)
    s[score_idx] = lr.decision_function(v.transform(t[score_idx]))
    return f'txt_{name}', s


def text_scores(channels, soft, weight, train_mask, score_mask, n_jobs=1):
    """Out-of-fold scores for training rows and full-fit scores for scored rows, one column per text field."""
    from joblib import Parallel, delayed
    train_idx = np.where(train_mask)[0]
    score_idx = np.where(score_mask & ~train_mask)[0]
    cols = Parallel(n_jobs=n_jobs)(delayed(_channel_scores)(k, v, soft, weight, train_idx, score_idx)
                                   for k, v in channels.items())
    return pd.DataFrame(dict(cols))


def hgb_predict(X, soft, weight, train_mask, score_mask, seeds=5):
    rows, y, w = _expand(np.where(train_mask)[0], soft, weight)
    return np.mean([HistGradientBoostingClassifier(random_state=s, **HGB).fit(X.iloc[rows], y, sample_weight=w)
                    .predict_proba(X[score_mask])[:, 1] for s in range(seeds)], 0)


def predict(train, score, endpoint, records, studies, n_jobs=1):
    """Scores for the trials in score (nct_id, phase) from the top_label and endpoint_label models."""
    rows = pd.concat([train, score.assign(y=np.nan, weight=1.0, source='score', hint_criteria=np.nan,
                                          hint_drugdis=np.nan)[train.columns]], ignore_index=True)
    X = RF.structured(rows, records, studies)
    channels = RF.text_channels(rows, records)
    has_hint = rows.source.eq('top').values
    channels['hint_criteria'] = pd.Series(np.where(has_hint, rows.hint_criteria, channels['criteria'].values),
                                          index=rows.index)
    channels['hint_drugdis'] = pd.Series(np.where(has_hint, rows.hint_drugdis,
                                                  (channels['drug'] + ' || ' + channels['cond']).values),
                                         index=rows.index)

    is_train = rows.source.isin(['top', 'pool']).values
    is_score = rows.source.eq('score').values
    y_top, w_top = rows.y.values, rows.weight.values
    y_end = endpoint.drop_duplicates('nct_id').set_index('nct_id').label.reindex(rows.nct_id).values.astype(float)
    is_train_end = is_train & ~np.isnan(y_end) & ~rows.nct_id.duplicated().values
    ones = np.ones(len(rows))
    print(f'{is_train.sum()} training rows for top_label, {is_train_end.sum()} for endpoint_label, '
          f'{is_score.sum()} to score', flush=True)

    out = score[['nct_id', 'phase']].reset_index(drop=True)
    T = text_scores(channels, y_top, w_top, is_train, is_score, n_jobs).set_index(X.index)
    out['top_label'] = hgb_predict(pd.concat([X, T], axis=1), y_top, w_top, is_train, is_score)
    T = text_scores(channels, y_end, ones, is_train_end, is_score, n_jobs).set_index(X.index)
    out['endpoint_label'] = hgb_predict(pd.concat([X, T], axis=1), y_end, ones, is_train_end, is_score)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hint_path', required=True, help='data/ folder of the TOP repository')
    parser.add_argument('--data_path', required=True, help='CTTI (AACT) pipe-delimited tables')
    parser.add_argument('--cto_path', required=True, help='folder with the released phase{1,2,3}_CTO_rf.csv')
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv', help='file name of the CTO labels per phase')
    parser.add_argument('--records', nargs='+', required=True, help='JSONL files of ClinicalTrials.gov v2 records')
    parser.add_argument('--fetch_records', action='store_true', help='fetch missing records into the first file')
    parser.add_argument('--endpoint_labels', required=True, help='CSV with nct_id and label (endpoint_labels.py); '
                                                                 'labels of trials outside the training rows are unused')
    parser.add_argument('--score', nargs='+', required=True, help='CSVs with nct_id and phase (I, II or III)')
    parser.add_argument('--save_path', required=True)
    parser.add_argument('--n_jobs', type=int, default=1, help='text fields fit in parallel')
    args = parser.parse_args()

    studies = RF.load_studies(args.data_path)
    top = load_top(args.hint_path)
    top_ids = set(top.nct_id) | top_test_ids(args.hint_path)
    votes = cto_votes(args.cto_path, studies, args.cto_pattern)
    score = pd.concat([pd.read_csv(p, usecols=['nct_id', 'phase']) for p in args.score], ignore_index=True)
    if args.fetch_records:
        pool = votes.nct_id[~votes.nct_id.isin(top_ids) & (votes.start_date < POOL_BEFORE)]
        n = RF.fetch_records(set(top.nct_id) | set(pool) | set(score.nct_id), args.records[0])
        print(f'requested {n} missing records from ClinicalTrials.gov', flush=True)
    records = RF.load_records(args.records)
    train = training_rows(top, votes, set(records.index), top_ids)
    endpoint = pd.read_csv(args.endpoint_labels)
    predict(train, score, endpoint, records, studies, args.n_jobs).to_csv(args.save_path, index=False)


if __name__ == '__main__':
    main()
