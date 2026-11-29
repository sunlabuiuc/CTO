"""CTO labeling functions, and the script that combines them into trial outcome labels.

Each ``lf_*`` function reads one AACT table (pipe-separated, under --data_path) or one side-input CSV
and returns a frame whose first two columns are ``nct_id`` and ``lf``: 1 success, 0 failure, -1
abstain. Run as a script, it optionally tunes per-phase quantile thresholds against TOP labels
(--get_thresholds), builds one vote matrix per phase (get_lfs), fits a label model (--label_mode),
scores it against the CTO gold labels and writes the labels to --save_path. See README.md.
"""
import argparse
import ast
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score, cohen_kappa_score, accuracy_score
from snorkel.labeling.model import LabelModel, MajorityLabelVoter
from tqdm import tqdm

#: Candidate quantiles that --get_thresholds scores for every threshold labeling function.
QUANTILE_GRID = np.linspace(.05, .95, 19)

#: Snorkel LabelModel settings for --label_mode DP / DP_nohint (the same for all three phases).
DP_LR = .01
DP_EPOCHS = 300

LABEL_MODES = ['DP', 'DP_nohint', 'MV', 'RF', 'SVM', 'LR']


def reorder_columns(df, cols_in_front):
    """Reorder columns in a pandas dataframe so that the columns in cols_in_front are in front.
    """
    columns = list(df.columns)
    for col in cols_in_front:
        columns.remove(col)
    columns = cols_in_front + columns
    return df[columns]

#: Vote polarity for the three labeling functions whose "no evidence" case used to vote failure
#: (lf_results_reported, lf_linkage, lf_gpt). 'legacy' reproduces the released labels exactly and is
#: the default; 'abstain' makes those cases abstain. Selected with --lf_polarity and recorded in
#: run_config, so every output file says which polarity produced it.
LF_POLARITIES = ('legacy', 'abstain')


def _check_polarity(polarity):
    assert polarity in LF_POLARITIES, f'polarity must be one of {LF_POLARITIES}, got {polarity!r}'


def lf_results_reported(path, polarity='legacy'):
    # Posted results are weak evidence of success; the ABSENCE of posted results is not evidence of
    # failure. Under 'legacy', `were_results_reported == 'f'` produces a failure vote, and since the
    # flag is populated for essentially every study the function never abstains, so every trial that
    # has not yet posted carries a failure vote. Results posting is due ~12 months after completion,
    # is widely non-compliant, and is mechanically unavailable for recent trials. 'abstain' votes
    # -1 for unposted trials instead.
    _check_polarity(polarity)
    df = pd.read_csv(path + 'calculated_values.txt', sep='|', low_memory=False)
    df.dropna(subset=['were_results_reported'], inplace=True)
    posted = df['were_results_reported'] == 't'
    df['lf'] = np.where(posted, 1, -1 if polarity == 'abstain' else 0).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_num_sponsors(path, quantile=.5):
    """Success when a trial lists more sponsors than the `quantile` of sponsors per trial."""
    df = pd.read_csv(path + 'sponsors.txt', sep='|',low_memory=False)
    df.dropna(subset=['name'], inplace=True)
    df = df.groupby('nct_id')['name'].count().reset_index()
    df['lf'] = df['name'] > df['name'].quantile(quantile)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

# The five labeling functions below -- num_patients, patient_drop, death_ae, serious_ae, all_ae --
# read the AACT *results* section (outcome_counts.txt, drop_withdrawals.txt,
# reported_event_totals.txt). Those tables exist only for trials that posted results.
#
# They abstain correctly on everything else: an unposted trial is simply absent from the frame and
# picks up -1 from `all_df.fillna(-1)` in get_lfs. So this is not the fail-open that
# lf_results_reported was -- calculated_values.txt is populated for essentially every study, which is
# why an unposted trial was IN that frame and could be voted failure.
#
# What these five do carry is a selection effect in the same direction. Results posting is due about
# twelve months after completion and compliance is far from universal, so the subpopulation they can
# see is strongly correlated with how long ago the trial completed. Two consequences worth being
# explicit about:
#
#   1. Coverage on recent cohorts is structurally lower, so the aggregate leans on the channels that
#      remain -- and among those, the ones that can still fire on a recent trial are the ones that
#      read contemporaneous registry state.
#   2. The threshold is `df['count'].quantile(q)` over the whole pooled frame, so a recent trial is
#      being compared against a pool dominated by older trials, and the realised absolute threshold
#      moves between releases as the frame grows. The value actually used is not currently recorded
#      anywhere in the outputs, which is why the same code over the same registry snapshot can
#      produce different labels at different times.
def lf_num_patients(path, quantile=.5):
    """Success when a trial's summed outcome counts exceed the `quantile` across trials."""
    df = pd.read_csv(path + 'outcome_counts.txt', sep='|', low_memory=False)
    df.dropna(subset=['count'], inplace=True)
    df = df.groupby('nct_id').sum().reset_index() # one row per trial; 'count' is the summed patient count
    df['lf'] = df['count'] > df['count'].quantile(quantile)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_patient_drop(path, quantile=.5):
    """Success when a trial's summed dropouts/withdrawals fall below the `quantile` across trials."""
    df = pd.read_csv(os.path.join(path, 'drop_withdrawals.txt'), sep='|',low_memory=False)
    df.dropna(subset=['count'], inplace=True)
    df = df.groupby('nct_id').sum().reset_index() # one row per trial; 'count' is the summed dropout count
    df['lf'] = df['count'] < df['count'].quantile(quantile)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_sites(path, quantile=.5):
    """Success when a trial lists more facilities than the `quantile` of facilities per trial."""
    df = pd.read_csv(os.path.join(path, 'facilities.txt'), sep='|',low_memory=False)
    df.dropna(subset=['name'], inplace=True)
    df = df.groupby('nct_id')['name'].count().sort_values(ascending=False).reset_index()
    df = df.groupby('nct_id').mean().reset_index() # one row per trial; 'name' is the site count
    df['lf'] = df['name'] > df['name'].quantile(quantile)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_pvalues(path):
    """Success when any primary-outcome p-value is below 0.05, failure when none is. Trials with no
    primary-outcome p-value are absent from the frame."""
    df = pd.read_csv(os.path.join(path, 'outcome_analyses.txt'), sep='|', low_memory=False)
    outcomes_df = pd.read_csv(os.path.join(path, 'outcomes.txt'), sep='|')
    primary_outcomes = outcomes_df[outcomes_df['outcome_type'].str.lower()=='primary']
    df = df[df['outcome_id'].isin(primary_outcomes['id'])]
    df.dropna(subset=['p_value'], inplace=True)

    df['lf'] = df['p_value'] < .05
    df = df.groupby('nct_id')[['lf', 'p_value']].mean().reset_index() # multiple pvalues per nct_id
    df['lf'] = df['lf'] > 0 # any p-value sig is good
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_update_more_recent(path, quantile=.5):
    """Success when the last update came less than the `quantile` of update-minus-completion days
    after completion, failure otherwise (a late update is a bad sign); abstains without both dates."""
    df = pd.read_csv(os.path.join(path, 'studies.txt'), sep='|', low_memory=False)
    df['last_update_submitted_date'] = pd.to_datetime(df['last_update_submitted_date'])
    df['completion_date'] = pd.to_datetime(df['completion_date'])
    df['update_days'] = (df['last_update_submitted_date'] - df['completion_date']).dt.days
    threshold = df['update_days'].quantile(quantile)
    df['lf'] = df['update_days'].apply(lambda x: x < threshold if pd.notna(x) else x)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_death_ae(path, quantile=.5):
    """Success when a trial's reported deaths are at or below the `quantile` across trials."""
    df = pd.read_csv(path+'reported_event_totals.txt', sep = '|', low_memory=False)
    df = df[df['event_type'] == 'deaths'].fillna(0)
    df = df.groupby('nct_id')['subjects_affected'].sum().reset_index()
    df['lf'] = df['subjects_affected'] <= df['subjects_affected'].quantile(quantile)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_serious_ae(path, quantile=.5):
    """Success when a trial's serious adverse events are at or below the `quantile` across trials."""
    df = pd.read_csv(path+'reported_event_totals.txt', sep = '|', low_memory=False)
    df = df[df['event_type'] == 'serious'].fillna(0)
    df = df.groupby('nct_id')['subjects_affected'].sum().reset_index()
    df['lf'] = df['subjects_affected'] <= df['subjects_affected'].quantile(quantile)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_all_ae(path, quantile=.5):
    """Success when a trial's adverse events of every type are at or below the `quantile` across trials."""
    df = pd.read_csv(path+'reported_event_totals.txt', sep = '|', low_memory=False).fillna(0)
    df = df.groupby('nct_id')['subjects_affected'].sum().reset_index()
    df['lf'] = df['subjects_affected'] <= df['subjects_affected'].quantile(quantile)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_status(path):
    """Failure for stopped or unavailable trials, success for 'approved for marketing', else abstain."""
    df = pd.read_csv(path+'studies.txt', sep='|', low_memory=False)
    df['lf'] = -1
    # lower case all status and replace '_' with ' '
    df['overall_status'] = df['overall_status'].str.lower().str.replace('_', ' ')
    df.loc[df['overall_status'].isin(['terminated', 'withdrawn', 'suspended', 'withheld', 'no longer available', 'temporarily not available']),['lf']] = 0
    df.loc[df['overall_status'].isin(['approved for marketing']),['lf']] = 1
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

#: Count columns lf_amendments accepts: the hand-merged labels_and_tickers.csv calls it
#: amendment_counts, the amendments stage (stock_price/scrape_amendments.py) amendment_count.
AMENDMENT_COUNT_COLUMNS = ('amendment_counts', 'amendment_count')


def lf_amendments(path, quantile=.5):
    """Success when a trial has more amendments than the `quantile`. `path` is a CSV with nct_id and
    one of AMENDMENT_COUNT_COLUMNS: the amendments stage output (--AMENDMENTS_PATH) or the
    hand-merged file (--LABELS_AND_TICKERS_PATH).

    The threshold is a quantile over the rows of `path`, not over trials. The hand-merged file has
    one row per (trial, sponsor with a ticker), so a trial with two such sponsors counts twice there
    and once in the stage output, and the two files can give different thresholds."""
    df = pd.read_csv(path, low_memory=False)
    present = [c for c in AMENDMENT_COUNT_COLUMNS if c in df.columns]
    if len(present) != 1:
        raise ValueError(f'{path} needs exactly one of the columns {AMENDMENT_COUNT_COLUMNS}, found {present}')
    col = present[0]
    df.dropna(subset=[col], inplace=True)
    df['lf'] = df[col] > df[col].quantile(quantile)
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_stock_price(path):
    """Success when the sponsor's stock-price trend (moving-average slope, Slope column) is positive.
    `path` is the stocks stage output (--STOCK_PATH, stock_labels.csv from stock_price/get_stocks.py)
    or the hand-merged file (--LABELS_AND_TICKERS_PATH)."""
    df = pd.read_csv(path, low_memory=False)
    df.dropna(subset=['Slope'], inplace=True)
    df['lf'] = df['Slope'] > 0
    df['lf'] = df['lf'].fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

#: The released linkage censoring window (extract_outcome_from_trial_linkage.py --censoring_window legacy).
LEGACY_LINKAGE_WINDOW = '6 months'


def check_linkage_window_polarity(df, polarity):
    """Refuse a linkage file cut with a wider-than-released window under legacy polarity.

    A wider window (extract_outcome_from_trial_linkage.py --censoring_window per_phase) moves linked
    trials without a positive edge from 'Not sure' (abstain) to 'Recent trial'. Under 'legacy'
    polarity 'Recent trial' votes failure, so that pairing turns abstentions into failure votes, the
    opposite of what the wider window is for. Files without the provenance column (every released
    file) were cut with the legacy window and pass."""
    if polarity != 'legacy' or 'censoring_window' not in df.columns:
        return
    wider = sorted(set(df['censoring_window'].dropna().astype(str)) - {LEGACY_LINKAGE_WINDOW})
    if wider:
        raise ValueError(
            f'linkage file was cut with censoring window(s) {wider}, not the released '
            f'{LEGACY_LINKAGE_WINDOW!r}. Under --lf_polarity legacy its "Recent trial" rows vote failure, '
            f'which turns abstentions into failure votes. Use --lf_polarity abstain with this file, or '
            f're-extract the linkage labels with --censoring_window legacy.')


def linkage_provenance(link_df):
    """(as_of_date, {phase: censoring window}) recorded in a linkage file, or (None, None) for a file
    without provenance columns. Asserts one as-of date per file and one window per phase."""
    if not {'as_of_date', 'censoring_window'} <= set(link_df.columns):
        return None, None
    as_of_vals = link_df['as_of_date'].dropna().unique()
    assert len(as_of_vals) == 1, f'linkage file mixes as-of dates: {as_of_vals}'
    per_phase = link_df.dropna(subset=['censoring_window']).groupby('phase')['censoring_window'].unique()
    assert all(len(v) == 1 for v in per_phase), f'more than one censoring window within a phase: {per_phase.to_dict()}'
    return str(as_of_vals[0]), {str(ph): str(v[0]) for ph, v in per_phase.items()}


def lf_linkage(path, polarity='legacy'):
    # extract_outcome_from_trial_linkage.py emits four outcome values. Under 'legacy' every value not
    # listed (including 'Recent trial', the category it creates for trials that have not yet had time
    # to link) votes 0, as in the release. Under 'abstain' every value is mapped explicitly, 'Recent
    # trial' abstains, and an unhandled value fails loudly rather than silently becoming a failure.
    _check_polarity(polarity)
    df = pd.read_csv(path, low_memory=False)
    check_linkage_window_polarity(df, polarity)
    df.rename(columns={'nctid': 'nct_id'}, inplace=True)
    if polarity == 'legacy':
        df['lf'] = 0
        df.loc[df['outcome']=='Failure',['lf']] = 0
        df.loc[df['outcome']=='Not sure',['lf']] = -1
        df.loc[df['outcome']=='Success', ['lf']] = 1
        df = reorder_columns(df, ['nct_id', 'lf'])
        return df
    outcome_to_vote = {
        'Success': 1,
        'Failure': 0,
        'Not sure': -1,
        'Recent trial': -1,   # censored: too recent to judge, not evidence of failure
    }
    unknown = set(df['outcome'].dropna().unique()) - set(outcome_to_vote)
    assert not unknown, f'unmapped linkage outcome(s) {unknown}; add them to outcome_to_vote'
    df['lf'] = df['outcome'].map(outcome_to_vote).fillna(-1).astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_news_headlines(path):
    """Pass through the news-sentiment vote precomputed in the CSV's lf column (--STUDIES_WITH_NEWS_PATH)."""
    df = pd.read_csv(path, low_memory=False)
    df['lf'] = df['lf'].astype('int')
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

def lf_gpt(path, polarity='legacy'):
    # 'Not sure' is the model declining to call the outcome. Under 'legacy' it votes failure, as in the
    # release; under 'abstain' it votes -1. This matters more than it looks. Checked against the
    # release input on HuggingFace, `pubmed_gpt_outcomes/pubmed_gpt_outcomes.csv` (56,737 rows):
    # 'Success' 32,980, 'Not sure' 23,756, one row with no outcome, and no 'Failure' at all. So under
    # the legacy mapping every failure vote this channel casts is the model saying it could not tell.
    _check_polarity(polarity)
    df = pd.read_csv(path, low_memory=False)
    df['lf'] = -1
    df.loc[df['outcome']=='Success', ['lf']] = 1
    df.loc[df['outcome']=='Not sure',['lf']] = -1 if polarity == 'abstain' else 0
    df.loc[df['outcome']=='Failure', ['lf']] = 0
    df.rename(columns={'nctid': 'nct_id'}, inplace=True)
    df = reorder_columns(df, ['nct_id', 'lf'])
    return df

#: Which TOP/HINT splits the hint labeling function is allowed to read.
#:
#: The default includes ``test``, which means TOP's held-out test labels enter this label model --
#: and in RF/SVM/LR mode they are also the supervision target, since ``L[:, 0]`` is this labeling
#: function. Any later evaluation of a HINT-family model against these labels is then partly
#: circular: the test rows helped fit the labeler that produced the labels it is scored against.
#: ``--hint_splits train,valid`` excludes them. Kept as the default so existing releases reproduce.
HINT_SPLITS_LEGACY = ('train', 'valid', 'test')
HINT_SPLITS_HELDOUT = ('train', 'valid')


def hint_train_lf(path, splits=HINT_SPLITS_LEGACY):
    """TOP/HINT labels as votes, read from the phase*{split}.csv files under `path`."""
    all_files = []
    for split in splits:
        all_files += glob.glob(os.path.join(path, f"phase*{split}.csv"))
    assert all_files, f'no TOP/HINT files matched phase*{{{",".join(splits)}}}.csv under {path}'
    hint = pd.concat((pd.read_csv(f, low_memory=False) for f in all_files))
    hint.rename(columns={'nctid': 'nct_id'}, inplace=True)
    hint['lf'] = -1
    hint.loc[hint['label']==1, ['lf']] = 1
    hint.loc[hint['label']==0, ['lf']] = 0
    hint = reorder_columns(hint, ['nct_id', 'lf'])
    return hint

#: Quantile-thresholded labeling functions that read an AACT table under --data_path.
CTTI_QUANTILE_LFS = {
    'num_sponsors': lf_num_sponsors,
    'num_patients': lf_num_patients,
    'patient_drop': lf_patient_drop,
    'sites': lf_sites,
    'update_more_recent': lf_update_more_recent,
    'death_ae': lf_death_ae,
    'serious_ae': lf_serious_ae,
    'all_ae': lf_all_ae,
}

#: The functions --get_thresholds tunes, in the row order of the lf_each_thresh table it writes.
THRESHOLD_LFS = list(CTTI_QUANTILE_LFS) + ['amendments']


def side_input_paths(labels_and_tickers_path, stock_path=None, amendments_path=None):
    """(file lf_stock_price reads, file lf_amendments reads). A stage output that is given
    (--STOCK_PATH, --AMENDMENTS_PATH) replaces the hand-merged --LABELS_AND_TICKERS_PATH for its
    function; without them both functions read the hand-merged file, as in the release."""
    return stock_path or labels_and_tickers_path, amendments_path or labels_and_tickers_path


def get_lfs_by_name(func_name, quantile,
                    path,
                    amendments_path):
    """Run the labeling function named in the threshold table at `quantile`. CTTI functions read
    `path`; amendments reads `amendments_path`; pvalues has no threshold and ignores `quantile`."""
    if func_name in CTTI_QUANTILE_LFS:
        return CTTI_QUANTILE_LFS[func_name](path=path, quantile=quantile)
    if func_name == 'amendments':
        return lf_amendments(quantile=quantile, path=amendments_path)
    if func_name == 'pvalues':
        return lf_pvalues(path=path)
    raise ValueError(f'unknown labeling function {func_name!r} in the threshold table; '
                     f'expected one of {THRESHOLD_LFS + ["pvalues"]}')

def lf_column_names(dedupe_lfs=False):
    """Column layout of the vote matrix. The legacy layout repeats hint/status/gpt/linkage as
    byte-identical columns, in the released order; dedupe emits one column per distinct function."""
    if dedupe_lfs:
        return ['hint_train', 'status', 'gpt', 'linkage', 'stock_price',
                'results_reported', 'new_headlines', 'pvalues']
    return ['hint_train', 'hint_train2', 'hint_train3', 'status', 'status2', 'gpt', 'gpt2', 'linkage', 'linkage2',
            'stock_price', 'results_reported', 'new_headlines', 'pvalues']


def count_hint_cols(columns):
    """Number of leading hint_train columns; follows --lf_duplication and --SKIP_LIST, never hardcoded."""
    return sum(1 for c in columns if str(c).startswith('hint_train'))


def split_hint_supervision(L, columns):
    """RF/SVM/LR take their supervision from the leading hint_train column(s) and their features from
    everything after them. Returns (n_hint_cols, X_train, Y_train, X_all)."""
    n_hint_cols = count_hint_cols(columns)
    valid = L[:, 0] != -1
    return n_hint_cols, L[valid, n_hint_cols:], L[valid, 0], L[:, n_hint_cols:]


def select_best_thresholds(lf_each_thresh_path):
    """Read the lf_each_thresh table that --get_thresholds writes and keep, for each (labeling
    function, phase), the row with the highest TOP accuracy, provided it is above 0.5.

    Every column comes back as a string, and the maximum is taken over the string column, as in the
    release. A (function, phase) pair with no rows gets no threshold."""
    lf_thresh_df = pd.read_csv(lf_each_thresh_path, low_memory=False).sort_values(['lf', 'phase','acc'], ascending=False).astype(str)
    lf_thresh_df['best_thresh'] = 0
    for lf in lf_thresh_df['lf'].unique():
        for phase in ['1', '2', '3']:
            best_acc = lf_thresh_df[(lf_thresh_df['phase']==phase) & (lf_thresh_df['lf']==lf)]['acc'].max()
            if float(best_acc) > .5:   # NaN when the pair has no rows
                lf_thresh_df.loc[(lf_thresh_df['phase']==phase) & (lf_thresh_df['lf']==lf) & (lf_thresh_df['acc']==best_acc), 'best_thresh'] = 1
    lf_thresh_df = lf_thresh_df[lf_thresh_df['best_thresh']==1]
    return lf_thresh_df.drop_duplicates(subset=['lf', 'phase']).reset_index(drop=True)


def get_lfs(lf_each_thresh_path,
            path,
            HINT_PATH,
            GPT_PATH,
            LINKAGE_PATH,
            LABELS_AND_TICKERS_PATH,
            STUDIES_WITH_NEWS_PATH,
            no_hint=False,
            skip_list=None,
            dedupe_lfs=False,
            hint_splits=HINT_SPLITS_LEGACY,
            lf_polarity='legacy',
            STOCK_PATH=None,
            AMENDMENTS_PATH=None):
    """One vote matrix per phase: nct_id, then one column per labeling function (-1 where a function
    has no vote on a trial). The fixed functions come first (lf_column_names), then the
    threshold-selected ones for that phase. no_hint=True uses the median for every threshold-selected
    function instead of its tuned quantile. STOCK_PATH and AMENDMENTS_PATH, when given, replace
    LABELS_AND_TICKERS_PATH for the stock price and amendments functions (side_input_paths)."""
    lf_thresh_df = select_best_thresholds(lf_each_thresh_path)
    stock_path, amendments_path = side_input_paths(LABELS_AND_TICKERS_PATH, STOCK_PATH, AMENDMENTS_PATH)

    status_lf = lf_status(path=path).iloc[:,:2] # only keep nct_id and lf
    hint_lf = hint_train_lf(path=HINT_PATH, splits=hint_splits).iloc[:,:2] # only keep nct_id and lf
    gpt_lf = lf_gpt(path=GPT_PATH, polarity=lf_polarity).iloc[:,:2] # only keep nct_id and lf
    linkage_lf = lf_linkage(path=LINKAGE_PATH, polarity=lf_polarity).iloc[:,:2] # only keep nct_id and lf
    stock_price_lf = lf_stock_price(path=stock_path).iloc[:,:2] # only keep nct_id and lf
    results_reported_lf = lf_results_reported(path=path, polarity=lf_polarity).iloc[:,:2] # only keep nct_id and lf
    new_headlines_lf = lf_news_headlines(path=STUDIES_WITH_NEWS_PATH).iloc[:,:2]
    pvalues_lf = lf_pvalues(path=path).iloc[:,:2]

    # hint/status/gpt/linkage appear more than once, and the copies are byte-identical rather than
    # independent readings -- `hint_train == hint_train2 == hint_train3` in the released matrices.
    #
    # Snorkel's LabelModel assumes the labeling functions are conditionally independent given the
    # true label. A perfectly correlated duplicate violates that assumption maximally: the model has
    # no way to tell "three sources agree" from "one source counted three times", so it infers an
    # inflated accuracy for the duplicated function and deflates the others to compensate. The RF/
    # SVM/LR modes are less badly affected but not unaffected, since duplicated columns distort
    # split selection and feature importance.
    #
    # If the intent was to weight these channels more heavily, that is a weight, not a copied
    # column. `--lf_duplication dedupe` emits one column per distinct labeling function. The legacy
    # layout stays the default so existing releases reproduce byte-for-byte.
    by_name = {'hint_train': hint_lf, 'status': status_lf, 'gpt': gpt_lf, 'linkage': linkage_lf,
               'stock_price': stock_price_lf, 'results_reported': results_reported_lf,
               'new_headlines': new_headlines_lf, 'pvalues': pvalues_lf}
    df_names = lf_column_names(dedupe_lfs)
    known_lfs_list = [by_name[n.rstrip('23')] for n in df_names]
    if skip_list is not None:
        inds = []
        for i, name in enumerate(df_names):
            if name not in skip_list:
                inds.append(i)
        df_names = [df_names[i] for i in inds]
        known_lfs_list = [known_lfs_list[i] for i in inds]
    phase_dfs = []
    for phase in ['1', '2', '3']:
        phase_lfs = known_lfs_list.copy()
        phase_df_names = df_names.copy()
        for _, row in lf_thresh_df[lf_thresh_df['phase']==phase].iterrows():
            if no_hint:
                quantile = .5
            else:
                quantile = float(row['quantile'])
            print("lf", row['lf'], "phase", row['phase'], "quantile", quantile)
            lf = get_lfs_by_name(row['lf'], quantile, path=path, amendments_path=amendments_path)
            phase_lfs.append(lf.iloc[:,:2]) # only keep nct_id and lf

            # a name already present (as a substring) gets a numeric suffix, e.g. pvalues -> pvalues2
            lf_name = str(row['lf'])
            occurrence = len([x for x in phase_df_names if lf_name in x])
            if occurrence > 0:
                lf_name = lf_name + str(occurrence+1)
            phase_df_names.append(lf_name)

        # NOTE: rows follow the iteration order of this set, which depends on string hashing, so the
        # row order of the vote matrix (and anything fit on it with a fixed seed, e.g. RF) is only
        # reproducible across runs with a fixed PYTHONHASHSEED.
        all_ids = set() # set of all nct_ids
        for df in phase_lfs:
            all_ids = all_ids | set(df['nct_id'])
        all_df = pd.DataFrame(all_ids, columns=['nct_id']) # combine all dfs

        for i, df in enumerate(phase_lfs):
            all_df = pd.merge(all_df, df.rename(columns={'lf':phase_df_names[i]}), on='nct_id', how='left')
        all_df = all_df.fillna(-1)
        phase_dfs.append(all_df)

    return phase_dfs


def compute_lf_thresholds(hint, study_df, ctti_path, amendments_path, quantile_list=QUANTILE_GRID):
    """The lf_each_thresh table: every threshold labeling function (THRESHOLD_LFS) at every candidate
    quantile, scored per phase against the TOP labels in `hint`. The CTTI functions read `ctti_path`
    and amendments reads `amendments_path`.

    Each row holds the vote counts on the TOP trials of the phase, the share of success votes, the
    coverage over all `study_df` trials of the phase, and accuracy and Cohen's kappa against TOP. A
    (function, phase) pair with no success or failure vote on the TOP trials is skipped. Values are
    the strings of the comma-joined row, as released, so every field after the first carries a
    leading space."""
    output = []
    for quantile in tqdm(quantile_list):
        funcs_all = [get_lfs_by_name(name, quantile, path=ctti_path, amendments_path=amendments_path)
                     for name in THRESHOLD_LFS]

        for name, lf_df in zip(THRESHOLD_LFS, funcs_all):
            for phase in ['1', '2', '3']:
                hint_phase_df = hint[hint['phase'].str.contains(phase)]
                funcs = lf_df[lf_df['nct_id'].isin(hint_phase_df['nct_id'])]
                value_dict = funcs['lf'].value_counts().to_dict()

                for key in [-1.0, 0.0, 1.0]:
                    if key not in value_dict:
                        value_dict[key] = 0
                if value_dict[1.0] + value_dict[0.0] == 0:
                    print(f"no positive or negative labels for {name} in phase {phase}")
                    continue
                positive_perc = value_dict[1.0] / (value_dict[1.0] + value_dict[0.0])

                len_all_trials = study_df[study_df['phase'].str.contains(phase)].shape[0]
                coverage = sum([value_dict[k] for k in value_dict.keys() if k!=-1.0]) / len_all_trials

                combined = pd.merge(hint_phase_df.drop(columns=['lf']), funcs, on='nct_id', how='left')
                combined = combined[combined['lf'] != -1].dropna(subset=['lf'])

                output.append(f"{name}, {phase}, {quantile}, {value_dict[-1.0]}, {value_dict[0.0]}, {value_dict[1.0]}, {positive_perc}, {coverage}, {accuracy_score(combined['label'], combined['lf'])}, {cohen_kappa_score(combined['label'], combined['lf'])}")
    return pd.DataFrame([x.split(',') for x in output], columns=['lf', 'phase', 'quantile', '-1.0', '0.0', '1.0', 'positive_perc', 'coverage', 'acc', 'ck'])


def print_scores(tag, combined):
    """Print accuracy, F1, PR-AUC, ROC-AUC and Cohen's kappa of combined['pred'] against combined['label']."""
    print(tag,',', accuracy_score(combined['label'], combined['pred']), ',',
        f1_score(combined['label'], combined['pred']), ',',
        average_precision_score(combined['label'], combined['pred']), ',',
        roc_auc_score(combined['label'], combined['pred']), ',',
        cohen_kappa_score(combined['label'], combined['pred']))


def parse_bool(value):
    """argparse type for True/False flags. `type=bool` reads any non-empty string, 'False' included, as True."""
    lowered = str(value).strip().lower()
    if lowered in ('true', 't', 'yes', 'y', '1'):
        return True
    if lowered in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f'expected True or False, got {value!r}')


def parse_skip_list(text):
    """--SKIP_LIST is a Python list literal of vote-matrix column names, e.g. "['new_headlines']"."""
    if text is None:
        return None
    skip_list = ast.literal_eval(text)
    assert isinstance(skip_list, list), "SKIP_LIST should be a list of strings"
    assert all(isinstance(x, str) for x in skip_list), "SKIP_LIST should contain only strings"
    return skip_list


def parse_hint_splits(text):
    """--hint_splits 'train,valid,test' -> ('train', 'valid', 'test')."""
    hint_splits = tuple(s.strip() for s in text.split(',') if s.strip())
    assert set(hint_splits) <= {'train', 'valid', 'test'}, f'unknown hint split in {hint_splits}'
    return hint_splits


def parse_class_balance(text):
    """--class_balance: one success prior for all three phases, or one per phase."""
    class_balance = [float(x) for x in text.split(',')]
    if len(class_balance) == 1:
        class_balance = class_balance * 3
    assert len(class_balance) == 3, '--class_balance takes one value or one per phase'
    assert all(0 < p < 1 for p in class_balance), '--class_balance values must lie in (0, 1)'
    return class_balance


#: --profile bundles of the options that change labels, as the strings their flags take.
#:
#: 'release', the default, is the set of defaults that reproduces the released labels. 'v2' is a
#: convenience bundle of the opt-in options the code already offers: one column per labeling
#: function, abstain instead of failure for missing evidence, the status and p-value channels as
#: votes, and TOP's test split held out. It is not a validated label definition. Neither the code
#: nor its comments define another success prior, so v2 keeps the released class_balance.
#: A flag passed explicitly overrides its profile value (resolve_profile).
PROFILES = {
    'release': {
        'lf_duplication': 'legacy',
        'lf_polarity': 'legacy',
        'override_mode': 'legacy',
        'hint_splits': ','.join(HINT_SPLITS_LEGACY),
        'class_balance': '.4,.4,.4',
    },
    'v2': {
        'lf_duplication': 'dedupe',
        'lf_polarity': 'abstain',
        'override_mode': 'vote',
        'hint_splits': ','.join(HINT_SPLITS_HELDOUT),
        'class_balance': '.4,.4,.4',
    },
}


def resolve_profile(args):
    """Fill each profile option left unset on the command line (None) from PROFILES[args.profile].
    Returns the names of the options that were passed explicitly, which keep their own value."""
    passed = []
    for name, value in PROFILES[args.profile].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
        else:
            passed.append(name)
    return passed


def build_parser():
    parser = argparse.ArgumentParser(description='Combine the CTO labeling functions into trial outcome labels.')
    parser.add_argument('--LF_EACH_THRESH_PATH', type=str, default='./lf_each_thresh.csv',
                        help='Per-phase threshold table: written by --get_thresholds=True, read by every run.')
    parser.add_argument('--data_path', '--CTTI_PATH', type=str, default='../CTTI/',
                        help='Directory of AACT pipe-delimited tables (CTTI flat files). Keep the trailing '
                             'slash. --CTTI_PATH is the older name and still works.')
    parser.add_argument('--HINT_PATH', type=str, default='./clinical-trial-outcome-prediction/data/',
                        help='TOP/HINT data directory holding phase*_{train,valid,test}.csv.')
    parser.add_argument('--GPT_PATH', type=str, default='../llm_prediction_on_pubmed/pubmed_gpt_outcomes.csv')
    parser.add_argument('--LINKAGE_PATH', type=str, default='../clinical_trial_linkage/Merged_(ALL)_trial_linkage_outcome_df_FDA_updated.csv')
    parser.add_argument('--LABELS_AND_TICKERS_PATH', type=str, default='../stock_price/labels_and_tickers.csv',
                        help='Release route: the hand-merged CSV with nct_id, Slope (stock price) and '
                             'amendment_counts columns. The stock price and amendments functions read it '
                             'unless --STOCK_PATH or --AMENDMENTS_PATH is given.')
    parser.add_argument('--STOCK_PATH', type=str, default=None,
                        help='Stocks stage output (stock_labels.csv with nct_id and Slope). When given, the '
                             'stock price function reads it instead of --LABELS_AND_TICKERS_PATH.')
    parser.add_argument('--AMENDMENTS_PATH', type=str, default=None,
                        help='Amendments stage output (amendment_counts.csv with nct_id and amendment_count). '
                             'When given, the amendments function reads it instead of '
                             '--LABELS_AND_TICKERS_PATH. Its threshold is a quantile over the rows of the file '
                             'it reads, so the two routes can give different labels.')
    parser.add_argument('--STUDIES_WITH_NEWS_PATH', type=str, default='../news_headlines/studies_with_news.csv')
    parser.add_argument('--CTO_GOLD_PATH', type=str, default=None,
                        help='Required. CTO gold labels (nct_id, labels, phase): held out of threshold '
                             'tuning and used to score the produced labels.')
    parser.add_argument('--label_mode', type=str, default='DP', choices=LABEL_MODES,
                        help="DP: Snorkel LabelModel; DP_nohint: the same without the hint columns; "
                             "MV: majority vote; RF/SVM/LR: classifier on the other votes, supervised by "
                             "the hint labeling function.")
    parser.add_argument('--get_thresholds', type=parse_bool, default=False,
                        help='True: recompute --LF_EACH_THRESH_PATH before labeling.')
    parser.add_argument('--save_path', '--SAVE_PATH', type=str, default="./",
                        help='Output folder for the labels and run_config. --SAVE_PATH is the older name '
                             'and still works.')
    parser.add_argument('--SKIP_LIST', type=str, default=None,
                        help="Python list literal of vote-matrix columns to leave out, e.g. \"['new_headlines']\".")
    parser.add_argument('--profile', type=str, default='release', choices=list(PROFILES),
                        help="Defaults for the five options below. 'release' reproduces the released "
                             "labels; 'v2' bundles the opt-in options (dedupe, abstain, vote, "
                             "train,valid) for convenience and is not a validated label definition. "
                             "Each of the five flags, when passed, overrides its profile value.")
    # The five options below default to None so that resolve_profile can tell a passed flag from
    # an unset one; parse_args fills the unset ones from --profile.
    parser.add_argument('--lf_duplication', type=str, default=None, choices=['legacy', 'dedupe'],
                        help="'legacy' repeats hint/status/gpt/linkage as byte-identical columns, as "
                             "released. 'dedupe' emits one column per distinct labeling function, "
                             "which is what Snorkel's conditional-independence assumption requires. "
                             "Default from --profile (release: legacy, v2: dedupe).")
    parser.add_argument('--hint_splits', type=str, default=None,
                        help="TOP/HINT splits the hint labeling function may read. The release "
                             "default includes 'test', so TOP's held-out labels enter this label model "
                             "(and supervise it in RF/SVM/LR mode). Pass 'train,valid' to hold them out. "
                             "Default from --profile (release: train,valid,test, v2: train,valid).")
    parser.add_argument('--lf_polarity', type=str, default=None, choices=list(LF_POLARITIES),
                        help="'legacy' reproduces the released labels (unposted results, linkage 'Recent "
                             "trial' and GPT 'Not sure' vote failure); 'abstain' makes those cases abstain. "
                             "Default from --profile (release: legacy, v2: abstain).")
    parser.add_argument('--override_mode', type=str, default=None, choices=['legacy', 'vote'],
                        help="'legacy' applies the status and p-value overrides on top of the fitted "
                             "label model, as released. 'vote' lets both channels enter the model as "
                             "votes and be weighted with everything else. "
                             "Default from --profile (release: legacy, v2: vote).")
    parser.add_argument('--class_balance', type=str, default=None,
                        help="DP-mode success prior, per phase, comma-separated. The released value "
                             "is a single number reused for all three phases and all years; the "
                             "observed success share moves by more than 0.25 over the covered decade. "
                             "Default from --profile (.4,.4,.4 in both).")
    return parser


def parse_args(argv=None):
    """Parse the command line and fill the profile options from --profile. args.profile_overrides
    lists the profile options that were passed explicitly."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.CTO_GOLD_PATH is None:
        parser.error('--CTO_GOLD_PATH is required: the CTO gold labels are held out of threshold tuning '
                     'and used to score the labels.')
    args.profile_overrides = resolve_profile(args)
    return args


if __name__=='__main__':
    args = parse_args()
    print(args)
    args.SKIP_LIST = parse_skip_list(args.SKIP_LIST)
    if args.SKIP_LIST is not None:
        print('SKIP_LIST', args.SKIP_LIST)
    hint_splits = parse_hint_splits(args.hint_splits)
    class_balance = parse_class_balance(args.class_balance)

    cto_gold = pd.read_csv(args.CTO_GOLD_PATH)
    cto_gold.rename(columns={'labels': 'label'}, inplace=True)
    cto_gold = cto_gold[cto_gold['label'] != -1]
    print('cto_gold', cto_gold['label'].value_counts())

    study_df = pd.read_csv(os.path.join(args.data_path, 'studies.txt'), sep='|', low_memory=False)
    study_df.dropna(subset=['phase'], inplace=True)
    # only keep drug and biological interventions
    intervention_df = pd.read_csv(os.path.join(args.data_path, 'interventions.txt'), sep='|', low_memory=False)
    intervention_df = intervention_df[intervention_df['intervention_type'].str.lower().isin(['drug', 'biological'])]
    study_df = study_df[study_df['nct_id'].isin(set(intervention_df['nct_id']))]
    # only keep completed studies
    study_df = study_df[study_df['overall_status'].str.lower().isin(['terminated', 'withdrawn', 'suspended', 'withheld', 'no longer available', 'temporarily not available', 'approved for marketing', 'completed'])]
    print(f"studies phase 1: {study_df[study_df['phase'].str.contains('1')].shape[0]}, phase 2: {study_df[study_df['phase'].str.contains('2')].shape[0]}, phase 3: {study_df[study_df['phase'].str.contains('3')].shape[0]}")

    # Threshold tuning below scores each candidate quantile against these HINT/TOP labels, so the
    # chosen thresholds inherit whatever era bias those labels carry. Holding the test split out
    # here (--hint_splits train,valid) at least keeps the tuning set disjoint from the split any
    # HINT-family model is later scored on.
    hint = hint_train_lf(args.HINT_PATH, splits=hint_splits)
    hint = hint[hint['nct_id'].isin(set(study_df['nct_id']))]
    hint = hint[~hint['nct_id'].isin(set(cto_gold['nct_id']))]
    print('hint', hint['lf'].value_counts())

    stock_path, amendments_path = side_input_paths(args.LABELS_AND_TICKERS_PATH, args.STOCK_PATH, args.AMENDMENTS_PATH)
    if args.get_thresholds:
        lf_each_thresh = compute_lf_thresholds(hint, study_df, args.data_path, amendments_path)
        lf_each_thresh.to_csv(args.LF_EACH_THRESH_PATH, index=False)

    # ==== load best thresholds ====
    no_hint = args.label_mode != 'DP' # outside DP mode every threshold function uses the median
    df_list = get_lfs(lf_each_thresh_path=args.LF_EACH_THRESH_PATH,
                                 path=args.data_path,
                                 HINT_PATH=args.HINT_PATH,
                                 GPT_PATH=args.GPT_PATH,
                                 LINKAGE_PATH=args.LINKAGE_PATH,
                                 LABELS_AND_TICKERS_PATH=args.LABELS_AND_TICKERS_PATH,
                                 STUDIES_WITH_NEWS_PATH=args.STUDIES_WITH_NEWS_PATH,
                                 no_hint=no_hint,
                                 skip_list=args.SKIP_LIST,
                                 dedupe_lfs=(args.lf_duplication == 'dedupe'),
                                 hint_splits=hint_splits,
                                 lf_polarity=args.lf_polarity,
                                 STOCK_PATH=args.STOCK_PATH,
                                 AMENDMENTS_PATH=args.AMENDMENTS_PATH)

    # How many leading columns are the hint labeling function. RF/SVM/LR slice these off to build the
    # feature matrix and use the first of them as the supervision target, so the count has to follow
    # --lf_duplication rather than being hardcoded to 3.
    n_hint_cols = count_hint_cols(df_list[0].columns[1:])
    if args.label_mode in ['RF', 'SVM', 'LR', 'DP_nohint']:
        assert n_hint_cols > 0, (
            f'--label_mode {args.label_mode} takes its supervision from the hint labeling function, '
            'but no hint_train column is present. Do not skip it in this mode.')

    # ==== fit the label model, per phase ====
    all_combineds = []
    all_combined_full = []

    print("phase, acc, f1, prauc, rocauc, kappa")
    for i, phase in enumerate(['1', '2', '3']):
        df2 = df_list[i].copy()
        df2 = df2[df2['nct_id'].isin(study_df[study_df['phase'].str.contains(phase)]['nct_id'])] # trials of this phase
        df2['pred'] = -1
        # L is every column after nct_id, so its last column is the all -1 'pred' placeholder just
        # added: an always-abstaining vote, as released.
        L = df2.iloc[:,1:].values.astype('int')
        if args.label_mode in ['RF', 'SVM', 'LR']:
            # Y is the hint labeling function itself, so in these modes the "weak supervision" is
            # supervised by TOP/HINT labels. With --hint_splits left at the default, which includes
            # TOP's test split, those held-out rows supervise this model, which makes a later
            # HINT-vs-CTO comparison partly circular. n_hint_cols follows --lf_duplication rather
            # than assuming the first three columns are the three hint copies.
            _, X1, Y, X2 = split_hint_supervision(L, df2.columns[1:])   # fit where hint is valid, predict on all
            if args.label_mode == 'RF':
                model = RandomForestClassifier(n_estimators=1000, max_depth=4, random_state=0)
            elif args.label_mode == 'SVM':
                model = CalibratedClassifierCV()   # calibrates its default estimator, a LinearSVC
            elif args.label_mode == 'LR':
                model = LogisticRegression(random_state=0, max_iter=2000)
            label_model_pred_proba = model.fit(X1,Y).predict_proba(X2)[:,1]
            label_model_pred = model.predict(X2)
        elif args.label_mode in ['DP', 'DP_nohint']:
            L_fit = L if args.label_mode == 'DP' else L[:,n_hint_cols:] # DP_nohint drops the hint columns
            positive_prop = class_balance[i]
            label_model = LabelModel(verbose=False, cardinality=2)
            label_model.fit(L_fit, class_balance=[1-positive_prop, positive_prop], seed=0, lr=DP_LR, n_epochs=DP_EPOCHS)
            label_model_pred_proba = label_model.predict_proba(L_fit)[:,1]
            label_model_pred = label_model.predict(L_fit)
        elif args.label_mode == 'MV':
            label_model = MajorityLabelVoter(cardinality=2)
            label_model_pred_proba = label_model.predict_proba(L)[:,1]
            label_model_pred = label_model.predict(L)

        # Two channels are applied as post-hoc overrides rather than as votes into the model above.
        # Both are already columns in L, so in --override_mode vote they are simply left to the
        # label model, which weights them against everything else instead of letting them win
        # outright. The overrides point in opposite directions and both are worth naming:
        #
        #   status  can only assert failure. Its success branch is 'approved for marketing', which
        #           is essentially never set on a trial record, so its measured success-vote rate is
        #           0.000 in every phase and every year 2014-2023. As an override it therefore forces
        #           every terminated, withdrawn, suspended or withheld trial to failure whatever the
        #           other channels say -- including stops for enrolment, funding or portfolio
        #           reasons, which are not outcome evidence. Its coverage also rises on recent
        #           cohorts, so a pure failure detector fires more often on exactly the cohorts whose
        #           success rate is in question.
        #
        #   pvalues can only assert success here, since the frame is filtered to lf == 1. It forces
        #           any trial with a significant primary-endpoint p-value to success. That pushes the
        #           other way, and it is suppressed on recent cohorts for the same reason
        #           results_reported is: it requires posted results.
        #
        # Neither is a claim about which override is larger. Both are removed together in vote mode
        # so the comparison is like-for-like.
        if args.override_mode == 'legacy':
            # apply status lf
            status_lf = lf_status(path=args.data_path)
            status_lf = status_lf[status_lf['lf']!=-1]
            status_mapping = status_lf[['nct_id', 'lf']].set_index('nct_id').to_dict()['lf']
            df2['pred'] = df2.apply(lambda x: status_mapping[x['nct_id']] if x['nct_id'] in status_mapping else x['pred'], axis=1)
            print(df2['pred'].value_counts())

            # apply pvalue mapping where pvalue < 0.05 (conservative, some studies may not have pvalues but are still positive)
            pvalue_lf = lf_pvalues(path=args.data_path)
            pvalue_lf = pvalue_lf[pvalue_lf['lf']==1]
            pvalue_mapping = pvalue_lf[['nct_id', 'lf']].set_index('nct_id').to_dict()['lf']
            # map lf == -1 to pvalue lf
            df2.loc[df2['pred']==-1, 'pred'] = df2.loc[df2['pred']==-1].apply(lambda x: pvalue_mapping[x['nct_id']] if x['nct_id'] in pvalue_mapping else x['pred'], axis=1)
            print(df2['pred'].value_counts())
        else:
            print(f'override_mode=vote: status and pvalues left to the label model for phase {phase}')

        df2['pred_proba'] = df2['pred'].astype(float)
        mask = df2['pred'] == -1

        # apply labelmodel pred where pred == -1
        df2.loc[mask, 'pred_proba'] = label_model_pred_proba[mask]
        df2.loc[mask, 'pred'] = label_model_pred[mask]
        print(df2['pred'].value_counts())

        # append specific phase dfs
        all_combined_full.append(df2)

        gold_df = cto_gold[cto_gold['phase'].str.contains(phase)]
        combined = pd.merge(gold_df, df2, on='nct_id', how='left')
        combined = combined.dropna(subset=['pred'])
        combined = combined[combined['pred'] != -1]
        print_scores(phase, combined)

        all_combineds.append(combined)

    combined = pd.concat(all_combineds)
    print_scores('all', combined)

    # save results
    os.makedirs(args.save_path, exist_ok=True)

    # Provenance. Without this, a released label cannot be traced to the configuration that produced
    # it: the label depends on the as-of date, the censoring window, the class-balance prior, whether
    # TOP's test split was in the label model, and whether the two overrides were applied -- and none
    # of that is currently recoverable from the artifacts. Written next to the labels rather than
    # into them so the CSV schema is unchanged for existing consumers.
    # The linkage side of the label: one as-of date per run, one censoring window per phase.
    linkage_as_of, linkage_windows = linkage_provenance(pd.read_csv(args.LINKAGE_PATH, low_memory=False))
    run_config = {
        'label_mode': args.label_mode,
        # the five profile options are recorded below as resolved; profile_overrides names the ones
        # passed explicitly, so a run is the plain profile only when that list is empty
        'profile': args.profile,
        'profile_overrides': args.profile_overrides,
        'lf_polarity': args.lf_polarity,
        'linkage_as_of_date': linkage_as_of,
        'linkage_censoring_window_by_phase': linkage_windows,
        'lf_duplication': args.lf_duplication,
        'hint_splits': list(hint_splits),
        'override_mode': args.override_mode,
        'class_balance': class_balance,
        'skip_list': args.SKIP_LIST,
        'n_hint_cols': int(n_hint_cols),
        'ctti_path': args.data_path,
        'linkage_path': args.LINKAGE_PATH,
        'cto_gold_path': args.CTO_GOLD_PATH,
        'hint_path': args.HINT_PATH,
        'gpt_path': args.GPT_PATH,
        # None when --STOCK_PATH and --AMENDMENTS_PATH together replaced the hand-merged file.
        'labels_and_tickers_path': (args.LABELS_AND_TICKERS_PATH
                                    if args.LABELS_AND_TICKERS_PATH in (stock_path, amendments_path) else None),
        'stock_path': stock_path,
        'amendments_path': amendments_path,
        'studies_with_news_path': args.STUDIES_WITH_NEWS_PATH,
        'lf_each_thresh_path': args.LF_EACH_THRESH_PATH,
        'written_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    mode = args.label_mode.lower()
    with open(os.path.join(args.save_path, f'run_config_{mode}.json'), 'w') as f:
        json.dump(run_config, f, indent=2)
    print('run config ->', run_config)

    combined.to_csv(os.path.join(args.save_path, f'combined_eval_{mode}.csv'), index=False)
    for phase_num, phase_df in enumerate(all_combined_full, start=1):
        phase_df.to_csv(os.path.join(args.save_path, f'phase{phase_num}_{mode}.csv'), index=False)
