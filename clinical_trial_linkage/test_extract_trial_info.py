"""End-to-end test of extract_features_trial_info on tiny CTTI files.

    pytest clinical_trial_linkage/test_extract_trial_info.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import extract_trial_info
from extract_trial_info import build_parser, extract_features_trial_info, map_drug_names_wrapper, read_pipe_file

FILES = {
    'studies.txt': [
        'nct_id|brief_title|official_title|phase|start_date|completion_date|overall_status',
        'NCT1|Short 1|Official 1|PHASE1|2015-01-01|2016-02-03|COMPLETED',
        'NCT2|Short 2||PHASE2|2016-01-01|2017-01-01|COMPLETED',
        'NCT3|Short 3|Official 3|PHASE2|2016-01-01|2017-01-01|COMPLETED',      # behavioural only
        'NCT4|Short 4|Official 4|PHASE3|2016-01-01||RECRUITING',               # no completion date
        'NCT5|Short 5|Official 5|NA|2016-01-01|2017-01-01|COMPLETED',          # phase not used
        'NCT6|Short 6|Official 6|PHASE2/PHASE3|2018-05-01|2019-05-01|COMPLETED',
    ],
    'interventions.txt': [
        'id|nct_id|intervention_type|name|description',
        '1|NCT1|Drug|Tylenol®|pain relief',
        '2|NCT1|Drug|Placebo|sugar pill',
        '3|NCT2|Biological|Vaccine X|shot',
        '4|NCT3|Behavioral|Exercise|run',
        '5|NCT4|Drug|Aspirin|tab',
        '6|NCT5|Drug|Aspirin|tab',
        '7|NCT6|DRUG|Tylenol|tab',
    ],
    'sponsors.txt': [
        'id|nct_id|agency_class|lead_or_collaborator|name',
        '1|NCT1|INDUSTRY|lead|Pharma A',
        '2|NCT1|OTHER|collaborator|Uni B',
        '3|NCT6|INDUSTRY|lead|First Lead',
        '4|NCT6|INDUSTRY|lead|Second Lead',
        '5|NCT3|INDUSTRY|lead|Not Kept',
    ],
    'conditions.txt': [
        'id|nct_id|name|downcase_name',
        '1|NCT1|Pain|pain',
        '2|NCT1|Fever|fever',
        '3|NCT6|Pain|pain',
    ],
    'eligibilities.txt': [
        'id|nct_id|gender|criteria',
        '1|NCT1|ALL|Adults only',
        '2|NCT6|ALL|Over 18',
    ],
    'brief_summaries.txt': [
        'id|nct_id|description',
        '1|NCT1|First summary',
        '2|NCT1|Second summary',
        '3|NCT6|Summary 6',
    ],
}


def _write_fixture(root):
    data_path = root / 'ctti'
    data_path.mkdir()
    for name, lines in FILES.items():
        (data_path / name).write_text('\n'.join(lines) + '\n')
    (root / 'drug_bank').mkdir()
    (root / 'drug_bank' / 'drug_mapping.json').write_text(json.dumps({'tylenol': ['acetaminophen']}))
    save_path = root / 'clinical_trial_linkage'
    save_path.mkdir()
    return str(data_path), save_path


def test_extract_features_trial_info(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_trial_info, 'cpu_count', lambda: 2)
    data_path, save_path = _write_fixture(tmp_path)
    extract_features_trial_info(data_path, str(save_path))

    with open(save_path / 'trial_info.json') as f:
        trial_info = json.load(f)
    assert list(trial_info) == ['NCT1', 'NCT2', 'NCT6']
    assert list(trial_info['NCT1']) == ['official_title', 'phase', 'start_date', 'completion_date',
                                        'lead_sponsor', 'interventions', 'conditions', 'eligibility',
                                        'brief_summary']
    assert trial_info['NCT1'] == {
        'official_title': 'Official 1', 'phase': 'phase1',
        'start_date': '2015-01-01', 'completion_date': '2016-02-03',
        'lead_sponsor': 'Pharma A',
        'interventions': {'intervention_type': ['Drug', 'Drug'],
                          'intervention_name': ['Tylenol®', 'Placebo'],
                          'intervention_description': ['pain relief', 'sugar pill'],
                          'generic_name': ['acetaminophen', 'placebo']},
        'conditions': ['pain', 'fever'],
        'eligibility': 'Adults only',
        'brief_summary': 'First summary',             # the first summary row is kept
    }
    assert trial_info['NCT2'] == {
        'official_title': 'Short 2',                  # falls back to brief_title
        'phase': 'phase2', 'start_date': '2016-01-01', 'completion_date': '2017-01-01',
        'lead_sponsor': '',
        'interventions': {'intervention_type': ['Biological'],
                          'intervention_name': ['vaccine x'],
                          'intervention_description': ['shot'],
                          'generic_name': ['vaccine x']},
        'conditions': '', 'eligibility': '', 'brief_summary': '',
    }
    assert trial_info['NCT6']['phase'] == 'phase2/phase3'
    assert trial_info['NCT6']['lead_sponsor'] == 'Second Lead'   # the last lead row is kept
    # 'DRUG' (upper case) is not the 'Drug' that map_drug_names checks for, so no mapping.
    assert trial_info['NCT6']['interventions']['generic_name'] == ['tylenol']


def test_read_pipe_file_splits_the_header_and_keeps_data_lines_whole(tmp_path):
    path = tmp_path / 'x.txt'
    path.write_text('id|nct_id|name\n1|NCT1|a|b\n2|NCT2|\n\n')
    columns, rows = read_pipe_file(str(path))
    assert columns == ['id', 'nct_id', 'name']
    assert rows == ['1|NCT1|a|b', '2|NCT2|']


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert (args.data_path, args.save_path, args.dev) == (None, './', False)


def test_wrapper_returns_the_nct_id_with_the_mapped_trial():
    study = ('NCT9', {'interventions': {'intervention_type': ['Drug'], 'intervention_name': ['Tylenol'],
                                        'intervention_description': ['']}})
    nct_id, result = map_drug_names_wrapper((study, {'tylenol': ['acetaminophen']}))
    assert nct_id == 'NCT9'
    assert result['interventions']['generic_name'] == ['acetaminophen']
