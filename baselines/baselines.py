"""TF-IDF baselines (SVM, XGBoost, MLP, RF, LR) for trial outcome prediction, as in TOP.

Trains each model on train+valid TF-IDF features and prints bootstrapped F1, PR-AUC and ROC-AUC
(mean and std) for each phase of the test split.
"""
import argparse
import glob
import os
import zipfile

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

RUNS = ['TOP', 'comparison_with_TOP', 'pre2020', 'post2020']
MODEL_NAMES = ['svm', 'xgboost', 'mlp', 'rf', 'lr']
PHASES = ['phase 1', 'phase 2', 'phase 3']


def bootstrap_eval(y_true, y_pred, y_prob, num_samples=100):
    f1s = []
    aps = []
    rocs = []
    for _ in range(num_samples):
        indices = np.random.choice(len(y_true), len(y_true), replace=True)
        f1s.append(f1_score(y_true[indices], y_pred[indices]))
        aps.append(average_precision_score(y_true[indices], y_prob[indices]))
        rocs.append(roc_auc_score(y_true[indices], y_prob[indices]))
    return np.mean(f1s), np.std(f1s), np.mean(aps), np.std(aps), np.mean(rocs), np.std(rocs)


def load_split(run, top_data_path, comparison_zip, splits_zip):
    """Return (train_df, valid_df, test_df) for one of RUNS."""
    if run == 'TOP':
        train_df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(top_data_path, "phase*train.csv"))])
        valid_df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(top_data_path, "phase*valid.csv"))])
        test_df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(top_data_path, "phase*test.csv"))])
    elif run == 'comparison_with_TOP':
        with zipfile.ZipFile(comparison_zip) as zf:
            train_df = pd.read_csv(zf.open('test_train_spit_comparison_with_TOP/CTOD_train_2014.csv'))
            valid_df = pd.read_csv(zf.open('test_train_spit_comparison_with_TOP/CTOD_valid_2014.csv'))
            test_df = pd.read_csv(zf.open('test_train_spit_comparison_with_TOP/TOP_test.csv'))
    elif run in ('pre2020', 'post2020'):
        with zipfile.ZipFile(splits_zip) as zf:
            train_df = pd.read_csv(zf.open(f'CTOD_splits/train_{run}.csv'))
            valid_df = pd.read_csv(zf.open(f'CTOD_splits/valid_{run}.csv'))
            test_df = pd.read_csv(zf.open(f'CTOD_splits/test_{run}.csv'))
    else:
        raise ValueError(f'Unknown run: {run}')
    return train_df, valid_df, test_df


def build_features(df):
    """One text string per trial: phase, diseases, ICD codes, drugs and eligibility criteria."""
    return df['phase'] + ' '  + df['diseases'] + ' '  + df['icdcodes'] + ' ' + df['drugs'] + ' ' + df['criteria']


def prepare_frames(train_df, valid_df, test_df):
    """Merge train and valid, fill missing values with '', drop duplicate trials and add a 'features' column."""
    train_df = pd.concat([train_df, valid_df]).fillna('').drop_duplicates(subset=['nctid'])
    test_df = test_df.fillna('').drop_duplicates(subset=['nctid'])
    train_df['features'] = build_features(train_df)
    test_df['features'] = build_features(test_df)
    return train_df, test_df


def make_model(model_name):
    if model_name == 'rf':
        return RandomForestClassifier(n_estimators=300, random_state=0, max_depth=10, n_jobs=4)
    if model_name == 'lr':
        return LogisticRegression(max_iter=1000, random_state=0)
    if model_name == 'svm':
        # LinearSVC has no predict_proba; calibration supplies probabilities for PR-AUC and ROC-AUC.
        return CalibratedClassifierCV(LinearSVC(dual="auto", max_iter=10000, random_state=0))
    if model_name == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, random_state=0, max_depth=10, n_jobs=4)
    if model_name == 'mlp':
        return MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=2000, random_state=0)
    raise ValueError('Unknown model name')


def run_baselines(train_df, test_df, model_names=MODEL_NAMES):
    """Fit each model on TF-IDF features and print one bootstrapped result row per phase."""
    tfidf = TfidfVectorizer(max_features=2048, stop_words='english')
    X_train = tfidf.fit_transform(train_df['features'])
    X_test = tfidf.transform(test_df['features'])

    print('Model, Phase, F1, AP, ROC')
    for model_name in model_names:
        model = make_model(model_name)
        model.fit(X_train, train_df['label'])
        test_df['pred'] = model.predict(X_test)
        test_df['prob'] = model.predict_proba(X_test)[:, 1]

        for phase in PHASES:
            test_df_subset = test_df[test_df['phase'].str.lower().str.contains(phase)]
            f1_mean, f1_std, ap_mean, ap_std, roc_mean, roc_std = bootstrap_eval(test_df_subset['label'].values, test_df_subset['pred'].values, test_df_subset['prob'].values)
            print(f"{phase}, {model_name}, {f1_mean:.3f}, {f1_std:.3f}, {ap_mean:.3f}, {ap_std:.3f}, {roc_mean:.3f}, {roc_std:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', choices=RUNS, default='comparison_with_TOP',
                        help='which train/valid/test split to evaluate on')
    parser.add_argument('--top_data_path', default='./clinical-trial-outcome-prediction/data/',
                        help='TOP data folder with phase*_{train,valid,test}.csv (for --run TOP)')
    parser.add_argument('--comparison_zip', default='./test_train_spit_comparison_with_TOP.zip',
                        help='zip with the CTO 2014 train/valid splits and the TOP test split (for --run comparison_with_TOP)')
    parser.add_argument('--splits_zip', default='./CTOD_splits.zip',
                        help='zip with the pre/post-2020 CTO splits (for --run pre2020 or post2020)')
    args = parser.parse_args()

    train_df, valid_df, test_df = load_split(args.run, args.top_data_path, args.comparison_zip, args.splits_zip)
    print(train_df.shape, valid_df.shape, test_df.shape)
    print('Train', np.unique(train_df['label'], return_counts=True))
    print('Valid', np.unique(valid_df['label'], return_counts=True))
    print('Test', np.unique(test_df['label'], return_counts=True))

    train_df, test_df = prepare_frames(train_df, valid_df, test_df)
    run_baselines(train_df, test_df)


if __name__ == '__main__':
    main()
