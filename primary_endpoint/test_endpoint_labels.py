import json

import pytest

import endpoint_labels as EL


def analysis(p):
    return {'pValue': p}


def outcome(kind, *ps):
    return {'type': kind, 'analyses': [analysis(p) for p in ps]}


def study(*outcomes):
    return {'resultsSection': {'outcomeMeasuresModule': {'outcomeMeasures': list(outcomes)}}}


@pytest.mark.parametrize('value, expected', [
    ('0.03', 0.03), ('.2', 0.2), ('p = 0.2', 0.2), ('1.2e-5', 1.2e-5), ('0.05', 0.05), (0.4, 0.4),
    (None, None), ('NA', None), ('', None),
])
def test_parse_p_value(value, expected):
    assert EL.parse_p_value(value) == expected


def test_less_than_reads_just_under_the_bound():
    p = EL.parse_p_value('<0.05')
    assert p < 0.05 and p == pytest.approx(0.05)
    assert EL.endpoint_label(p) == 1


def test_first_primary_outcome_with_a_p_value_decides():
    s = study(outcome('SECONDARY', '0.001'), outcome('PRIMARY'), outcome('PRIMARY', 'NA'),
              outcome('PRIMARY', '0.30', '0.04'), outcome('PRIMARY', '0.001'))
    assert EL.primary_endpoint_p(s) == 0.04


def test_secondary_outcomes_never_label():
    assert EL.primary_endpoint_p(study(outcome('SECONDARY', '0.01'))) is None
    assert EL.primary_endpoint_p({}) is None
    assert EL.primary_endpoint_p(None) is None


def test_threshold():
    assert EL.endpoint_label(0.0499) == 1
    assert EL.endpoint_label(0.05) == 0
    assert EL.endpoint_label(None) is None


def test_fresh_query_starts_the_day_after():
    q = EL.fresh_query('2024-10-02')
    assert 'AREA[ResultsFirstPostDate]RANGE[2024-10-03,MAX]' in q
    assert 'AREA[InterventionType](DRUG OR BIOLOGICAL)' in q


def fresh_study(nct_id, phases, start, p):
    s = study(outcome('PRIMARY', p)) if p else {}
    s['protocolSection'] = {'identificationModule': {'nctId': nct_id}, 'designModule': {'phases': phases},
                            'statusModule': {'startDateStruct': {'date': start}}}
    return s


def test_fresh_set_filters_and_drops_results():
    studies = [
        fresh_study('NCT1', ['PHASE2'], '2016-03', '0.01'),
        fresh_study('NCT2', ['PHASE3'], '2018-01-05', '0.2'),
        fresh_study('NCT3', ['PHASE2', 'PHASE3'], '2018-01-05', '0.01'),  # combined phases
        fresh_study('NCT4', ['PHASE2'], '2012-01-01', '0.01'),  # started before the cutoff
        fresh_study('NCT5', ['PHASE2'], '2018-01-01', None),  # no primary p-value
        fresh_study('NCT6', ['PHASE1'], '2018-01-01', '0.01'),  # excluded
        fresh_study('NCT7', ['PHASE4'], '2018-01-01', '0.01'),
    ]
    df, records = EL.fresh_set(studies, exclude={'NCT6'})
    assert df.nct_id.tolist() == ['NCT1', 'NCT2']
    assert df.phase.tolist() == ['II', 'III']
    assert df.label.tolist() == [1, 0]
    assert all('resultsSection' not in r for r in records)
    assert [r['protocolSection']['identificationModule']['nctId'] for r in records] == ['NCT1', 'NCT2']


def test_label_trials_reads_the_cache(tmp_path):
    for nct_id, s in {'NCT1': study(outcome('PRIMARY', '0.01')), 'NCT2': study(outcome('PRIMARY', '0.5')),
                      'NCT3': study(outcome('SECONDARY', '0.01'))}.items():
        (tmp_path / f'{nct_id}.json').write_text(json.dumps(s))
    df = EL.label_trials(['NCT1', 'NCT2', 'NCT3'], str(tmp_path))
    assert df.to_dict('list') == {'nct_id': ['NCT1', 'NCT2'], 'p_value': [0.01, 0.5], 'label': [1, 0]}
