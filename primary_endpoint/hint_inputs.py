"""HINT input files (TOP's CSV format) for trials with a primary-endpoint label.

HINT reads drug SMILES strings, ICD-10 codes and eligibility criteria. TOP trials keep the rows from TOP's own files.
Any other trial is built from its ClinicalTrials.gov v2 record the same way: drugs are its DRUG and BIOLOGICAL
interventions other than placebo, saline or vehicle, each looked up on PubChem for a SMILES string; diseases are its
conditions, mapped to ICD codes by exact name match against the disease and ICD pairs in TOP's files; criteria are its
eligibility text. A trial needs at least one SMILES string and one ICD code, as in TOP.

Training files, one per phase, with the label set to the primary-endpoint label (TOP's training and validation trials
first, then CTO trials outside TOP that started before 2014, in registry_model.py's order):

    python primary_endpoint/hint_inputs.py train --hint_path clinical-trial-outcome-prediction/data/ \\
        --data_path CTTI/ --cto_path cto/ --records records.jsonl \\
        --endpoint_labels primary_endpoint/trials/endpoint_train.csv --save_dir hint_endpoint/

Files to score, one per phase (label from the trial list if it has one, otherwise 0):

    python primary_endpoint/hint_inputs.py score --hint_path clinical-trial-outcome-prediction/data/ \\
        --records records.jsonl --trials primary_endpoint/trials/endpoint_fresh.csv --name fresh \\
        --save_dir hint_endpoint/
"""
import argparse
import ast
import json
import os
import re
import time
import urllib.parse

import pandas as pd

COLUMNS = ['nctid', 'status', 'why_stop', 'label', 'phase', 'diseases', 'icdcodes', 'drugs', 'smiless', 'criteria']
NOT_A_DRUG = re.compile(r'placebo|saline|vehicle', re.I)


def disease_to_icd(hint_path):
    """Disease name (lower case) to its ICD code list, from every TOP file; the first pairing seen wins."""
    d2i = {}
    for phase in ['I', 'II', 'III']:
        for split in ['train', 'valid', 'test']:
            df = pd.read_csv(f"{hint_path.rstrip('/')}/phase_{phase}_{split}.csv")
            for diseases, icds in zip(df.diseases, df.icdcodes):
                try:
                    diseases, icds = ast.literal_eval(diseases), ast.literal_eval(icds)
                except (ValueError, SyntaxError):
                    continue
                if len(diseases) == len(icds):
                    for d, i in zip(diseases, icds):
                        d2i.setdefault(d.lower().strip(), i)
    return d2i


class PubChem:
    """SMILES lookups by drug name, cached in a JSON file (unknown names are cached as null)."""

    def __init__(self, cache_path):
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                self.cache = json.load(f)

    def save(self):
        if self.cache_path:
            with open(self.cache_path, 'w') as f:
                json.dump(self.cache, f)

    def __call__(self, name):
        key = name.lower().strip()
        if key in self.cache:
            return self.cache[key]
        import requests
        url = ('https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/' + urllib.parse.quote(key)
               + '/property/IsomericSMILES/JSON')
        smiles = None
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=20)
                if r.status_code == 404:
                    break
                if r.status_code == 200:
                    props = r.json()['PropertyTable']['Properties'][0]
                    smiles = props.get('IsomericSMILES') or props.get('SMILES')
                    break
            except (requests.RequestException, ValueError, KeyError, IndexError):
                pass
            time.sleep(1 + attempt)
        self.cache[key] = smiles
        time.sleep(0.22)  # PubChem allows 5 requests a second
        return smiles


def record_row(study, label, phase, d2i, smiles_of):
    """A HINT row from a v2 record, or None if the trial has no SMILES string or no ICD code."""
    p = study['protocolSection']
    interventions = p.get('armsInterventionsModule', {}).get('interventions', []) or []
    names = [i.get('name', '') for i in interventions if i.get('type') in ('DRUG', 'BIOLOGICAL')]
    drugs = [d for d in names if not NOT_A_DRUG.search(d)]
    smiles = [s for s in (smiles_of(d) for d in drugs) if s]
    diseases = [c.lower().strip() for c in p.get('conditionsModule', {}).get('conditions', []) or []]
    icds = [d2i[d] for d in diseases if d in d2i]
    if not smiles or not icds:
        return None
    return {'nctid': p['identificationModule']['nctId'], 'status': '', 'why_stop': '', 'label': int(label),
            'phase': phase, 'diseases': str(diseases), 'icdcodes': str([str(x) for x in icds]), 'drugs': str(drugs),
            'smiless': str(smiles), 'criteria': p.get('eligibilityModule', {}).get('eligibilityCriteria', '')}


def read_records(paths, wanted):
    """Raw v2 records of the wanted trials; the first file that has a trial wins."""
    found = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                s = json.loads(line)
                n = s['protocolSection']['identificationModule']['nctId']
                if n in wanted and n not in found:
                    found[n] = s
    return found


def top_rows(hint_path):
    """TOP's training and validation rows as they are in TOP's files, with phase_name I, II or III."""
    return pd.concat([pd.read_csv(f"{hint_path.rstrip('/')}/phase_{phase}_{split}.csv").assign(phase_name=phase)
                      for phase in ['I', 'II', 'III'] for split in ['train', 'valid']], ignore_index=True)


def training_files(top, pool, endpoint, records, d2i, smiles_of):
    """Per-phase HINT training rows labeled with the primary endpoint.

    top: top_rows(). pool: CTO trials outside TOP (nct_id and phase), in registry_model.py's order. A trial in more
    than one phase is kept once, in the first phase it appears in.
    """
    label = endpoint.drop_duplicates('nct_id').set_index('nct_id').label
    order = pd.concat([pd.DataFrame({'nct_id': top.nctid, 'phase': top.phase_name, 'source': 'top'}),
                       pd.DataFrame({'nct_id': pool.nct_id, 'phase': pool.phase, 'source': 'pool'})],
                      ignore_index=True)
    order = order[~order.nct_id.duplicated()]
    order = order[order.nct_id.isin(label.index)]
    top_by_key = top.drop_duplicates(['nctid', 'phase_name']).set_index(['nctid', 'phase_name'])
    files = {}
    for phase in ['I', 'II', 'III']:
        rows = []
        for n in order.nct_id[(order.phase == phase) & (order.source == 'top')]:
            r = top_by_key.loc[(n, phase)]
            rows.append({'nctid': n, **{c: r[c] for c in COLUMNS[1:]}, 'label': int(label[n])})
        for n in order.nct_id[(order.phase == phase) & (order.source == 'pool')]:
            r = record_row(records[n], label[n], phase, d2i, smiles_of) if n in records else None
            if r is not None:
                rows.append(r)
        files[phase] = pd.DataFrame(rows, columns=COLUMNS)
    return files


def score_files(trials, records, d2i, smiles_of):
    """Per-phase HINT rows for the trials (nct_id, phase, and label if known) that HINT can read."""
    labels = trials['label'] if 'label' in trials else pd.Series(0, index=trials.index)
    rows = {phase: [] for phase in ['I', 'II', 'III']}
    for n, phase, y in zip(trials.nct_id, trials.phase, labels):
        r = record_row(records[n], y, phase, d2i, smiles_of) if n in records else None
        if r is not None:
            rows[phase].append(r)
    return {phase: pd.DataFrame(r, columns=COLUMNS) for phase, r in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['train', 'score'])
    parser.add_argument('--hint_path', required=True, help='data/ folder of the TOP repository')
    parser.add_argument('--records', nargs='+', required=True, help='JSONL files of ClinicalTrials.gov v2 records')
    parser.add_argument('--save_dir', required=True)
    parser.add_argument('--pubchem_cache', default='pubchem_smiles.json')
    parser.add_argument('--data_path', help='CTTI tables (train)')
    parser.add_argument('--cto_path', help='folder with the released phase{1,2,3}_CTO_rf.csv (train)')
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv')
    parser.add_argument('--endpoint_labels', help='CSV with nct_id and label (train)')
    parser.add_argument('--trials', help='CSV with nct_id, phase and optionally label (score)')
    parser.add_argument('--name', default='score', help='file name prefix (score)')
    args = parser.parse_args()

    d2i = disease_to_icd(args.hint_path)
    smiles_of = PubChem(args.pubchem_cache)
    os.makedirs(args.save_dir, exist_ok=True)
    if args.mode == 'train':
        if not (args.data_path and args.cto_path and args.endpoint_labels):
            parser.error('train needs --data_path, --cto_path and --endpoint_labels')
        import registry_features as RF
        import registry_model as RM
        top = top_rows(args.hint_path)
        votes = RM.cto_votes(args.cto_path, RF.load_studies(args.data_path), args.cto_pattern)
        top_ids = set(top.nctid) | RM.top_test_ids(args.hint_path)
        pool = RM.pool_votes(votes, RF.record_ids(args.records), top_ids)
        pool = pool.assign(phase=pool.cto_phase.map(RM.PHASE_NAME))
        endpoint = pd.read_csv(args.endpoint_labels)
        records = read_records(args.records, set(pool.nct_id) & set(endpoint.nct_id))
        files = training_files(top, pool, endpoint, records, d2i, smiles_of)
        names = {phase: f'phase_{phase}_train.csv' for phase in files}
    else:
        if not args.trials:
            parser.error('score needs --trials')
        trials = pd.read_csv(args.trials)
        files = score_files(trials, read_records(args.records, set(trials.nct_id)), d2i, smiles_of)
        names = {phase: f'{args.name}_phase_{phase}.csv' for phase in files}
    smiles_of.save()
    for phase, df in files.items():
        df.to_csv(os.path.join(args.save_dir, names[phase]), index=False)
        print(phase, len(df), 'rows')


if __name__ == '__main__':
    main()
