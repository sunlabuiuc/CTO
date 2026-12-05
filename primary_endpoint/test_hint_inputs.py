import json

import pandas as pd

import criteria_embeddings as CE
import hint_inputs as HI

SMILES = {'drugx': 'CCO', 'drugy': 'CCN'}


def smiles_of(name):
    return SMILES.get(name.lower())


def top_row(nct_id, diseases, icds, label=1):
    return {'nctid': nct_id, 'status': 'completed', 'why_stop': '', 'label': label, 'phase': 'phase 2',
            'diseases': str(diseases), 'icdcodes': str([str(i) for i in icds]), 'drugs': "['drugx']",
            'smiless': "['CCO']", 'criteria': 'adults'}


def write_top(tmp_path, files):
    for phase in ['I', 'II', 'III']:
        for split in ['train', 'valid', 'test']:
            rows = files.get((phase, split), [])
            pd.DataFrame(rows, columns=HI.COLUMNS).to_csv(tmp_path / f'phase_{phase}_{split}.csv', index=False)
    return str(tmp_path)


def record(nct_id, drugs, conditions):
    return {'protocolSection': {
        'identificationModule': {'nctId': nct_id},
        'armsInterventionsModule': {'interventions': [{'type': t, 'name': n} for t, n in drugs]},
        'conditionsModule': {'conditions': conditions},
        'eligibilityModule': {'eligibilityCriteria': 'Inclusion Criteria: adults'}}}


def test_disease_to_icd_first_pairing_wins(tmp_path):
    path = write_top(tmp_path, {
        ('I', 'train'): [top_row('NCT1', ['Asthma'], [['J45']]), top_row('NCT2', ['asthma ', 'copd'], [['J44']])],
        ('II', 'test'): [top_row('NCT3', ['asthma'], [['J99']]), top_row('NCT4', ['copd'], [['J44.9']])],
    })
    assert HI.disease_to_icd(path) == {'asthma': "['J45']", 'copd': "['J44.9']"}


def test_record_row():
    d2i = {'asthma': "['J45']"}
    r = HI.record_row(record('NCT1', [('DRUG', 'Drugx'), ('DRUG', 'Placebo'), ('DEVICE', 'drugy')], ['Asthma']),
                      1, 'II', d2i, smiles_of)
    assert r['drugs'] == "['Drugx']" and r['smiless'] == "['CCO']"
    assert r['diseases'] == "['asthma']" and r['icdcodes'] == '["[\'J45\']"]'
    assert r['label'] == 1 and r['phase'] == 'II' and r['criteria'] == 'Inclusion Criteria: adults'
    assert list(r) == HI.COLUMNS
    assert HI.record_row(record('NCT2', [('DRUG', 'unknown')], ['Asthma']), 1, 'II', d2i, smiles_of) is None
    assert HI.record_row(record('NCT3', [('DRUG', 'drugx')], ['Gout']), 1, 'II', d2i, smiles_of) is None


def test_training_files(tmp_path):
    path = write_top(tmp_path, {
        ('I', 'train'): [top_row('NCT1', ['asthma'], [['J45']], label=1), top_row('NCT2', ['asthma'], [['J45']])],
        ('II', 'train'): [top_row('NCT1', ['asthma'], [['J45']]), top_row('NCT3', ['asthma'], [['J45']])],
        ('II', 'valid'): [top_row('NCT4', ['asthma'], [['J45']])],
    })
    top = HI.top_rows(path)
    pool = pd.DataFrame({'nct_id': ['NCT8', 'NCT9', 'NCT7'], 'phase': ['II', 'II', 'III']})
    endpoint = pd.DataFrame({'nct_id': ['NCT1', 'NCT3', 'NCT8', 'NCT9', 'NCT7'], 'label': [0, 1, 1, 0, 1]})
    records = {'NCT8': record('NCT8', [('DRUG', 'drugx')], ['asthma']),
               'NCT9': record('NCT9', [('DRUG', 'drugx')], ['gout'])}
    files = HI.training_files(top, pool, endpoint, records, HI.disease_to_icd(path), smiles_of)

    assert files['I'].nctid.tolist() == ['NCT1']  # NCT2 has no endpoint label
    assert files['I'].label.tolist() == [0]  # the endpoint label replaces TOP's
    assert files['I'].phase.tolist() == ['phase 2']  # every other column is copied from TOP's file
    assert files['II'].nctid.tolist() == ['NCT3', 'NCT8']  # NCT1 stays in Phase I; NCT9 has no ICD code
    assert files['III'].empty  # NCT7 has no record
    assert all(list(f.columns) == HI.COLUMNS for f in files.values())


def test_score_files_keep_readable_trials_and_known_labels():
    trials = pd.DataFrame({'nct_id': ['NCT1', 'NCT2', 'NCT3'], 'phase': ['II', 'III', 'II'], 'label': [1, 0, 1]})
    records = {'NCT1': record('NCT1', [('DRUG', 'drugx')], ['asthma']),
               'NCT2': record('NCT2', [('BIOLOGICAL', 'drugy')], ['asthma'])}
    files = HI.score_files(trials, records, {'asthma': "['J45']"}, smiles_of)
    assert files['II'].nctid.tolist() == ['NCT1'] and files['III'].label.tolist() == [0]
    files = HI.score_files(trials.drop(columns='label'), records, {'asthma': "['J45']"}, smiles_of)
    assert files['II'].label.tolist() == [0]


def test_pubchem_uses_its_cache(tmp_path):
    cache = tmp_path / 'smiles.json'
    cache.write_text(json.dumps({'drugx': 'CCO', 'unknownium': None}))
    lookup = HI.PubChem(str(cache))
    assert lookup(' DrugX ') == 'CCO' and lookup('unknownium') is None


def test_criteria_sentences(tmp_path):
    path = tmp_path / 'phase_II_train.csv'
    pd.DataFrame([top_row('NCT1', [], []), dict(top_row('NCT2', [], []), criteria='kids')],
                 columns=HI.COLUMNS).to_csv(path, index=False)

    def split_protocol(text):
        return [[f'{text} in'], [f'{text} out']]

    assert CE.criteria_sentences([str(path)], split_protocol) == ['adults in', 'adults out', 'kids in', 'kids out']
