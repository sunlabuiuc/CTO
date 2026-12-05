import json

import numpy as np
import pandas as pd
import pytest

import registry_features as RF


def record(nct_id, **over):
    p = {
        'identificationModule': {'nctId': nct_id, 'officialTitle': 'A Randomized, Double-Blind, Placebo-Controlled '
                                                                   'Study of Drugx in Adults', 'briefTitle': 'Drugx'},
        'designModule': {'designInfo': {'allocation': 'RANDOMIZED', 'interventionModel': 'PARALLEL',
                                        'primaryPurpose': 'TREATMENT',
                                        'maskingInfo': {'masking': 'DOUBLE', 'whoMasked': ['PARTICIPANT', 'INVESTIGATOR']}}},
        'armsInterventionsModule': {
            'armGroups': [{'type': 'EXPERIMENTAL', 'description': 'Drugx daily.'},
                          {'type': 'PLACEBO_COMPARATOR', 'description': 'Placebo daily.'}],
            'interventions': [{'type': 'DRUG', 'name': 'Drugx', 'description': 'Tablet.'},
                              {'type': 'DRUG', 'name': 'Placebo'}]},
        'outcomesModule': {'primaryOutcomes': [{'measure': 'Change in HbA1c', 'timeFrame': '12 weeks and 26 weeks'}],
                           'secondaryOutcomes': [{'measure': 'Weight'}]},
        'eligibilityModule': {'sex': 'ALL', 'minimumAge': '18 Years', 'maximumAge': '6 Months',
                              'eligibilityCriteria': 'Inclusion Criteria:\n\n* adults\n* type 2 diabetes\n\n'
                                                     'Exclusion Criteria:\n\n* pregnancy'},
        'sponsorCollaboratorsModule': {'collaborators': [{'class': 'INDUSTRY'}]},
        'descriptionModule': {'briefSummary': 'This study tests drugx. The study was terminated early.'},
        'conditionsModule': {'conditions': ['Type 2 Diabetes'], 'keywords': ['glucose']},
    }
    p.update(over)
    return {'protocolSection': p, 'derivedSection': {'conditionBrowseModule': {'meshes': [{'term': 'Diabetes'}]}}}


def test_sanitize_drops_post_hoc_sentences():
    text = 'Adults with asthma. The study was terminated by the sponsor. Enrollment was closed early; Dose is fixed.'
    assert RF.sanitize(text) == 'Adults with asthma. Dose is fixed.'
    assert RF.sanitize('Change in FEV1 | Results posted later') == 'Change in FEV1'
    assert RF.sanitize('') == ''


def test_durations_and_ages():
    assert RF.timeframe_days('12 weeks and 26 weeks') == 26 * 7
    assert RF.timeframe_days('2 years') == 730
    assert np.isnan(RF.timeframe_days('end of study'))
    assert RF.age_years('18 Years') == 18
    assert RF.age_years('6 Months') == pytest.approx(0.5)
    assert np.isnan(RF.age_years(None))


def test_parse_record():
    r = RF.parse_record(record('NCT1'))
    assert r['allocation'] == 'RANDOMIZED' and r['masking'] == 'DOUBLE' and r['n_masked'] == 2
    assert r['arm_placebo'] == 1.0 and r['arm_exp_n'] == 1.0 and r['n_interventions'] == 2
    assert r['primary_tf_days'] == 182 and r['n_primary'] == 1 and r['n_secondary'] == 1
    assert r['collab_industry'] == 1.0 and r['iv_types'] == 'DRUG'
    assert r['cond_mesh'] == 'Diabetes' and r['iv_mesh'] == ''


def test_results_section_is_never_read():
    a = record('NCT1')
    b = dict(a, resultsSection={'outcomeMeasuresModule': {'outcomeMeasures': [{'type': 'PRIMARY'}]}})
    assert RF.parse_record(a) == RF.parse_record(b)


def write_jsonl(path, studies):
    path.write_text(''.join(json.dumps(s) + '\n' for s in studies))
    return str(path)


def test_first_file_wins(tmp_path):
    a = write_jsonl(tmp_path / 'a.jsonl', [record('NCT1')])
    b = write_jsonl(tmp_path / 'b.jsonl', [record('NCT1', conditionsModule={'conditions': ['Other']}), record('NCT2')])
    records = RF.load_records([a, b])
    assert records.index.tolist() == ['NCT1', 'NCT2']
    assert records.loc['NCT1', 'conditions_txt'] == 'Type 2 Diabetes'
    assert RF.record_ids([a, b]) == {'NCT1', 'NCT2'}


def studies_table():
    return pd.DataFrame({'nct_id': ['NCT1'], 'start_date': pd.to_datetime(['2010-03-01']),
                         'study_first_submitted_date': pd.to_datetime(['2010-01-01']), 'number_of_arms': ['2'],
                         'has_dmc': ['t'], 'is_fda_regulated_drug': [None], 'source_class': ['Industry']})


def test_structured_features(tmp_path):
    records = RF.load_records([write_jsonl(tmp_path / 'r.jsonl', [record('NCT1')])])
    trials = pd.DataFrame({'nct_id': ['NCT1', 'NCT9'], 'phase': ['II', 'III']})
    X = RF.structured(trials, records, studies_table())
    assert X.shape == (2, 78)
    one, missing = X.iloc[0], X.iloc[1]
    assert one.phase == 2 and one.n_arms == 2 and one.has_dmc == 1 and np.isnan(one.fda_drug)
    assert one.src_INDUSTRY == 1 and one.reg_before_start_days == 59
    assert one.allocation_RANDOMIZED == 1 and one.masking_DOUBLE == 1 and one.iv_DRUG == 1
    assert one.n_inc == 2 and one.n_exc == 1
    assert one.t_placebo == 1 and one.t_double == 1 and one.t_random == 1 and one.t_open == 0
    assert missing.phase == 3 and missing.allocation_RANDOMIZED == 0 and np.isnan(missing.n_armgroups)


def test_text_channels_are_sanitized(tmp_path):
    records = RF.load_records([write_jsonl(tmp_path / 'r.jsonl', [record('NCT1')])])
    ch = RF.text_channels(pd.DataFrame({'nct_id': ['NCT1'], 'phase': ['II']}), records)
    assert list(ch) == ['criteria', 'title', 'primary', 'secondary', 'summary', 'cond', 'drug', 'arms']
    assert 'terminated' not in ch['summary'].iloc[0] and 'tests drugx' in ch['summary'].iloc[0]
    assert ch['cond'].iloc[0] == 'Type 2 Diabetes ; glucose ; Diabetes ; '
