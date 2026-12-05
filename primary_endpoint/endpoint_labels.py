"""Primary-endpoint labels from the results trials post on ClinicalTrials.gov.

For each trial, take the first outcome listed as PRIMARY in resultsSection.outcomeMeasuresModule that reports at least
one analysis with a parseable p-value. The label is 1 if the smallest p-value among that outcome's analyses is below
0.05 and 0 otherwise. A p-value written as "<0.001" is read as just under 0.001. Trials that post no primary p-value
(many single-arm trials, for example) get no label.

Label a list of trials (a CSV with an nct_id column):

    python primary_endpoint/endpoint_labels.py --trials trials.csv --cache_dir ctgov_results/ --save_path labels.csv

Build a fresh evaluation set: every Phase 1, 2 or 3 interventional drug or biologic trial whose results were first
posted after a date, keeping trials with a single phase that started on or after --min_start and are not listed in
--exclude. Records are written with the results section removed, so features built from them cannot see the outcome:

    python primary_endpoint/endpoint_labels.py --results_posted_after 2024-10-02 --exclude used_trials.csv \\
        --records_path fresh_records.jsonl --save_path fresh_trials.csv
"""
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

API = 'https://clinicaltrials.gov/api/v2/studies'
ALPHA = 0.05
PHASES = {'PHASE1': 'I', 'PHASE2': 'II', 'PHASE3': 'III'}


def parse_p_value(value):
    """The number in a reported p-value string, or None. '<x' gives a value just under x."""
    if value is None:
        return None
    m = re.search(r'(\d*\.?\d+(?:[eE]-?\d+)?)', str(value))
    if not m:
        return None
    x = float(m.group(1))
    return x - 1e-12 if '<' in str(value) else x


def primary_endpoint_p(study):
    """Smallest p-value of the first PRIMARY outcome that reports one, or None."""
    module = ((study or {}).get('resultsSection', {}).get('outcomeMeasuresModule', {}) or {})
    for outcome in module.get('outcomeMeasures', []) or []:
        if outcome.get('type') != 'PRIMARY':
            continue
        ps = [p for p in (parse_p_value(a.get('pValue')) for a in outcome.get('analyses', []) or []) if p is not None]
        if ps:
            return min(ps)
    return None


def endpoint_label(p, alpha=ALPHA):
    """1 if the primary endpoint was met (p < alpha), 0 if not, None without a p-value."""
    return None if p is None else int(p < alpha)


def _get(params, url=API, tries=5, timeout=120):
    import requests
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def fetch_results(nct_id, cache_dir):
    """The outcome-measures part of a trial's record, cached as <cache_dir>/<nct_id>.json."""
    path = os.path.join(cache_dir, f'{nct_id}.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    study = _get({'fields': 'NCTId,OutcomeMeasuresModule'}, url=f'{API}/{nct_id}', tries=4, timeout=30)
    if study is not None:
        with open(path, 'w') as f:
            json.dump(study, f)
    return study


def label_trials(nct_ids, cache_dir, workers=6):
    """nct_id, p_value and label for every trial in nct_ids that reports a primary p-value."""
    os.makedirs(cache_dir, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        studies = list(ex.map(lambda n: fetch_results(n, cache_dir), nct_ids))
    rows = [{'nct_id': n, 'p_value': primary_endpoint_p(s)} for n, s in zip(nct_ids, studies)]
    df = pd.DataFrame(rows, columns=['nct_id', 'p_value']).dropna()
    df['label'] = (df['p_value'] < ALPHA).astype(int)
    return df.reset_index(drop=True)


def fresh_query(results_posted_after):
    day_after = (pd.Timestamp(results_posted_after) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    return (f'AREA[ResultsFirstPostDate]RANGE[{day_after},MAX] AND AREA[Phase](PHASE1 OR PHASE2 OR PHASE3) AND '
            'AREA[InterventionType](DRUG OR BIOLOGICAL) AND AREA[StudyType]INTERVENTIONAL')


def search_studies(query):
    """Every full record matching a ClinicalTrials.gov advanced-search query."""
    studies, token = [], None
    while True:
        params = {'filter.advanced': query, 'pageSize': 1000, 'format': 'json'}
        if token:
            params['pageToken'] = token
        page = _get(params)
        if page is None:
            raise RuntimeError('ClinicalTrials.gov search failed; nothing was written')
        studies += page.get('studies', [])
        token = page.get('nextPageToken')
        if not token:
            return studies


def fresh_set(studies, exclude=(), min_start='2014-01-01'):
    """Labeled trials from search results, and their records without the results section."""
    exclude, min_start = set(exclude), pd.Timestamp(min_start)
    rows, records = [], []
    for s in studies:
        ps = s['protocolSection']
        nct_id = ps['identificationModule']['nctId']
        phases = ps.get('designModule', {}).get('phases', []) or []
        start = pd.to_datetime(ps.get('statusModule', {}).get('startDateStruct', {}).get('date'), errors='coerce')
        if nct_id in exclude or len(phases) != 1 or phases[0] not in PHASES or pd.isna(start) or start < min_start:
            continue
        p = primary_endpoint_p(s)
        if p is None:
            continue
        rows.append({'nct_id': nct_id, 'phase': PHASES[phases[0]], 'start': start.date(), 'label': endpoint_label(p)})
        records.append({k: v for k, v in s.items() if k != 'resultsSection'})
    return pd.DataFrame(rows, columns=['nct_id', 'phase', 'start', 'label']), records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trials', help='CSV with an nct_id column: label these trials')
    parser.add_argument('--cache_dir', default='ctgov_results', help='per-trial cache of fetched results')
    parser.add_argument('--results_posted_after', help='build a fresh set of trials whose results were first posted '
                                                       'after this date (YYYY-MM-DD)')
    parser.add_argument('--exclude', nargs='*', default=[], help='CSVs with an nct_id column to leave out of the '
                                                                 'fresh set')
    parser.add_argument('--min_start', default='2014-01-01', help='earliest start date in the fresh set')
    parser.add_argument('--records_path', help='JSONL to write the fresh set\'s records to, results removed')
    parser.add_argument('--save_path', required=True)
    args = parser.parse_args()
    if bool(args.trials) == bool(args.results_posted_after):
        parser.error('give exactly one of --trials and --results_posted_after')

    if args.trials:
        ids = pd.read_csv(args.trials)['nct_id'].drop_duplicates().tolist()
        df = label_trials(ids, args.cache_dir)
        print(f'{len(df)} of {len(ids)} trials report a primary p-value; {df.label.mean():.3f} have p < {ALPHA}')
    else:
        exclude = set()
        for path in args.exclude:
            exclude |= set(pd.read_csv(path)['nct_id'])
        studies = search_studies(fresh_query(args.results_posted_after))
        df, records = fresh_set(studies, exclude, args.min_start)
        if args.records_path:
            with open(args.records_path, 'w') as f:
                for r in records:
                    f.write(json.dumps(r) + '\n')
        print(f'{len(studies)} trials found, {len(df)} kept with a primary p-value: '
              f'{df.phase.value_counts().to_dict()}')
    df.to_csv(args.save_path, index=False)


if __name__ == '__main__':
    main()
