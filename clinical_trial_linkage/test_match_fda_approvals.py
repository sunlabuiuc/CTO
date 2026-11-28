"""Tests for the Orange Book matching in match_fda_approvals.py, run with a fake cross-encoder.

test_approval_censoring.py covers the censoring flags; this file covers the matching itself and the
end-to-end run of match_FDA_approvals_main on a tiny save_path.

    pytest clinical_trial_linkage/test_match_fda_approvals.py
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from match_fda_approvals import (DEFAULT_APPROVAL_LAG_ALLOWANCE_DAYS, build_parser,
                                 get_sub_search_group_FDA_approval, match_FDA_approval_to_trials,
                                 match_FDA_approvals_main)


class FakeCrossEncoder:
    """Scores (ingredient, generic names) by how short the generic-name string is."""

    def predict(self, pairs):
        return [100.0 - len(candidate) for _, candidate in pairs]


APPROVAL = pd.Series({'Ingredient': 'ASPIRIN', 'Trade_Name': 'BAYER', 'Applicant': 'BAYER HLTH',
                      'Approval_Date': '2020-01-01'})


def _phase3_df():
    return pd.DataFrame({
        'nctid': ['T1', 'T2', 'T3', 'T4', 'T5'],
        'completion_date': ['2019-06-01', '2019-09-01', '2019-06-01', '2019-12-15', '2017-01-01'],
        'generic_name': [['aspirin'], ['aspirin', 'caffeine'], ['ibuprofen'], ['aspirin'], ['aspirin']],
        'intervention_name': [['Aspirin'], ['Aspirin', 'Caffeine'], ['Advil'], ['ASA'], ['ASA']],
    })


def test_sub_search_group_is_60_to_730_days_before_approval():
    got = get_sub_search_group_FDA_approval(APPROVAL, _phase3_df())
    # T4 completed 17 days before the approval, T5 more than two years before
    assert list(got['nctid']) == ['T1', 'T2', 'T3']


def test_match_picks_the_closest_preceding_trial_with_the_ingredient():
    similar = get_sub_search_group_FDA_approval(APPROVAL, _phase3_df())
    assert match_FDA_approval_to_trials(APPROVAL, similar, FakeCrossEncoder()) == 'T2'


def test_match_returns_empty_string_without_a_candidate():
    similar = get_sub_search_group_FDA_approval(APPROVAL, _phase3_df())
    other = APPROVAL.copy()
    other['Ingredient'] = 'METFORMIN'
    assert match_FDA_approval_to_trials(other, similar, FakeCrossEncoder()) == ''


# --------------------------------------------------------------------------- end to end

def _trial(phase, types, names, generic, start, done):
    return {'official_title': 't', 'phase': phase, 'start_date': start, 'completion_date': done,
            'lead_sponsor': f'sponsor of {names[0]}',
            'interventions': {'intervention_type': types, 'intervention_name': names,
                              'intervention_description': [''] * len(names), 'generic_name': generic},
            'conditions': ['pain'], 'eligibility': '', 'brief_summary': ''}


TRIAL_INFO = {
    'T1': _trial('phase3', ['DRUG'], ['Aspirin'], ['aspirin'], '2018-01-01', '2019-06-01'),
    'T2': _trial('phase3', ['DRUG'], ['Aspirin 81'], ['aspirin', 'aspirin'], '2018-01-01', '2019-09-01'),
    'T3': _trial('phase3', ['DRUG'], ['Advil'], ['ibuprofen'], '2018-01-01', '2019-06-01'),
    'T4': _trial('phase2/phase3', ['DRUG'], ['ASA'], ['aspirin'], '2018-01-01', '2019-12-15'),
    'T6': _trial('phase2', ['DRUG'], ['ASA'], ['aspirin'], '2018-01-01', '2019-06-01'),
    'T7': _trial('phase3', ['BEHAVIORAL'], ['aspirin talk'], ['aspirin talk'], '2018-01-01', '2019-06-01'),
    'T8': _trial('phase3', ['DRUG'], ['Newdrug'], ['newdrug'], '2022-01-01', '2023-06-01'),
}

PRODUCTS = ('Ingredient~DF;Route~Trade_Name~Applicant~Strength~Appl_Type~Appl_No~Product_No~'
            'TE_Code~Approval_Date~RLD~RS~Type~Applicant_Full_Name\n'
            'ASPIRIN~TABLET;ORAL~BAYER~BAYER HLTH~81MG~N~000001~001~~Jan 1, 2020~No~No~RX~BAYER\n'
            'ASPIRIN~TABLET;ORAL~BAYER~BAYER HLTH~81MG~N~000001~002~~Jan 1, 2020~No~No~RX~BAYER\n'
            'METFORMIN~TABLET;ORAL~GLUCO~ACME~5MG~N~000002~001~~Mar 3, 2024~No~No~RX~ACME\n')


def _write_fixture(root, products=PRODUCTS):
    (root / 'FDA' / 'FDA_new').mkdir(parents=True)
    (root / 'FDA' / 'FDA_new' / 'products.txt').write_text(products)
    linkage_root = root / 'clinical_trial_linkage'
    (linkage_root / 'trial_linkages' / 'outcome_labels').mkdir(parents=True)
    (linkage_root / 'trial_info.json').write_text(json.dumps(TRIAL_INFO))
    merged_path = linkage_root / 'trial_linkages' / 'outcome_labels' / 'Merged_(ALL)_trial_linkage_outcome_df.csv'
    pd.DataFrame({'nctid': ['T1', 'T2', 'T3', 'T8', 'NCT_UNKNOWN'],
                  'outcome': ['Not sure', 'Failure', 'Failure', 'Failure', 'Failure'],
                  'phase': ['phase3'] * 5}).to_csv(merged_path, index=False)
    return str(linkage_root / 'trial_linkages'), str(merged_path)


def test_main_writes_the_matches_and_promotes_matched_trials(tmp_path):
    save_path, merged_path = _write_fixture(tmp_path)
    match_FDA_approvals_main(save_path, merged_path, FakeCrossEncoder())

    matched = pd.read_csv(os.path.join(save_path, 'phase_3_fda_matched.csv'))
    assert list(matched.columns) == ['nctid', 'Approval_Date', 'Ingredient', 'Trade_Name', 'Applicant',
                                     'intervention_name', 'generic_name', 'start_date',
                                     'completion_date', 'condition', 'lead_sponsor']
    assert matched.to_dict('records') == [{
        'nctid': 'T2', 'Approval_Date': '2020-01-01', 'Ingredient': 'ASPIRIN', 'Trade_Name': 'BAYER',
        'Applicant': 'BAYER HLTH', 'intervention_name': "['Aspirin 81']",
        'generic_name': "['aspirin']", 'start_date': '2018-01-01', 'completion_date': '2019-09-01',
        'condition': "['pain']", 'lead_sponsor': 'sponsor of Aspirin 81'}]

    out = pd.read_csv(os.path.join(save_path, 'outcome_labels',
                                   'Merged_all_trial_linkage_outcome_df__FDA_updated.csv'))
    assert list(out.columns) == ['nctid', 'outcome', 'phase', 'completion_date', 'orange_book_horizon',
                                 'approval_lag_allowance_days', 'approval_evidence_censored']
    assert list(out['outcome']) == ['Not sure', 'Success', 'Failure', 'Failure', 'Failure']
    assert set(out['orange_book_horizon']) == {'2024-03-03'}
    assert set(out['approval_lag_allowance_days']) == {534}
    # T8 completed 2023-06-01, inside 534 days of the 2024-03-03 horizon; NCT_UNKNOWN has no date
    assert list(out['approval_evidence_censored']) == [False, False, False, True, False]
    assert out['completion_date'].isna().tolist() == [False, False, False, False, True]


def test_main_reads_pre_1982_approvals(tmp_path):
    """The real Orange Book mixes 'Mon D, YYYY' dates with 'Approved Prior to Jan 1, 1982'."""
    products = PRODUCTS + ('OLDDRUG~TABLET;ORAL~OLD~ACME~5MG~N~000003~001~~'
                           'Approved Prior to Jan 1, 1982~No~No~RX~ACME\n')
    save_path, merged_path = _write_fixture(tmp_path, products)
    match_FDA_approvals_main(save_path, merged_path, FakeCrossEncoder())
    out = pd.read_csv(os.path.join(save_path, 'outcome_labels',
                                   'Merged_all_trial_linkage_outcome_df__FDA_updated.csv'))
    assert list(out['outcome']) == ['Not sure', 'Success', 'Failure', 'Failure', 'Failure']
    assert set(out['orange_book_horizon']) == {'2024-03-03'}


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert (args.save_path, args.dev, args.approval_lag_allowance_days) == \
        ('', False, DEFAULT_APPROVAL_LAG_ALLOWANCE_DAYS)
