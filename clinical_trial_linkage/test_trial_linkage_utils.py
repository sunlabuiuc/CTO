"""Tests for the helpers in trial_linkage_utils.py.

The string, phase and search-group helpers are pure and run with the light dependency set.
get_top_k_ancestors needs torch and sentence_transformers and is skipped without them.

    pytest clinical_trial_linkage/test_trial_linkage_utils.py
"""

import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trial_linkage_utils import (PHASE_GROUPS, clean_string, create_connected_phase_dict, create_passage,
                                 drug_biologics_nct_ids, get_sub_search_group, group_trials_by_phase,
                                 map_drug_names)


def _trial(types, names):
    return {'interventions': {'intervention_type': types, 'intervention_name': names,
                              'intervention_description': [''] * len(names)}}


# --------------------------------------------------------------------------- string cleaning

def test_clean_string_removes_superscripts_and_registered_sign_only():
    assert clean_string('Drug® X²⁴ (100 mg)') == 'Drug X (100 mg)'
    assert clean_string('plain-text 123') == 'plain-text 123'
    assert clean_string('') == ''


def test_clean_string_removes_every_listed_character():
    text = '¹²³⁰⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ®abc'
    assert clean_string(text) == 'abc'
    # other superscripts and marks are kept
    assert clean_string('ⁱ™©') == 'ⁱ™©'


def test_group_trials_by_phase_keeps_trial_order_and_every_phase():
    trial_info = {'N1': {'phase': 'phase2'}, 'N2': {'phase': 'phase1'}, 'N3': {'phase': 'phase2'},
                  'N4': {'phase': 'na'}}
    got = group_trials_by_phase(trial_info)
    assert list(got) == PHASE_GROUPS
    assert list(got['phase2']) == ['N1', 'N3']
    assert got['phase1'] == {'N2': {'phase': 'phase1'}}
    assert got['phase4'] == {}


# --------------------------------------------------------------------------- map_drug_names

DRUG_MAPPING = {
    'tylenol': ['acetaminophen'],
    'tylenol 500': ['acetaminophen', 'paracetamol'],
    'aspirin': ['acetylsalicylic acid'],
    'talk': ['talk therapy'],
}


def test_no_interventions_gives_an_empty_generic_list():
    trial = {'interventions': {'intervention_type': '', 'intervention_name': '',
                               'intervention_description': ''}}
    out = map_drug_names(trial, DRUG_MAPPING)
    assert out['interventions']['generic_name'] == []


def test_non_drug_trials_are_cleaned_and_lowercased_without_mapping():
    trial = _trial(['Biological', 'Behavioral'], ['Vaccine X®', 'Aspirin Talk'])
    out = map_drug_names(trial, DRUG_MAPPING)
    assert out['interventions']['generic_name'] == ['vaccine x', 'aspirin talk']
    # Current behaviour: generic_name is the intervention_name list itself, cleaned in place, so
    # trial_info.json carries the cleaned names under both keys for non-drug trials.
    assert out['interventions']['intervention_name'] is out['interventions']['generic_name']


def test_uppercase_drug_type_is_not_mapped():
    # The check is for the exact string 'Drug'; CTTI exports that spell it 'DRUG' skip the mapping.
    out = map_drug_names(_trial(['DRUG'], ['Tylenol']), DRUG_MAPPING)
    assert out['interventions']['generic_name'] == ['tylenol']


def test_drug_names_map_to_the_longest_matching_key():
    trial = _trial(['Drug', 'Drug', 'Drug', 'Behavioral'],
                   ['Tylenol 500mg', 'Placebo', 'NewDrug-1²', 'Exercise'])
    out = map_drug_names(trial, DRUG_MAPPING)
    assert out['interventions']['generic_name'] == [
        'acetaminophen, paracetamol',   # 'tylenol 500' beats 'tylenol'
        'placebo',
        'newdrug-1',                    # no key matches: the cleaned name is kept
        'exercise',                     # not a drug: cleaned name, no mapping
    ]
    assert out['interventions']['intervention_name'][0] == 'Tylenol 500mg'


def test_duplicate_names_shift_the_type_index():
    # Names are de-duplicated before indexing into intervention_type, so after a repeated name the
    # types are read one position early. 'Talk' is read as a Drug here and gets mapped.
    trial = _trial(['Drug', 'Drug', 'Behavioral'], ['Aspirin', 'Aspirin', 'Talk'])
    out = map_drug_names(trial, DRUG_MAPPING)
    assert out['interventions']['generic_name'] == ['acetylsalicylic acid', 'talk therapy']


# --------------------------------------------------------------------------- search groups

def _candidate(completion, types, generic):
    return {'completion_date': completion,
            'interventions': {'intervention_type': types, 'generic_name': generic}}


def test_sub_search_group_keeps_earlier_trials_sharing_a_type_and_a_drug():
    target = {'start_date': '2020-01-01',
              'interventions': {'intervention_type': ['Drug'], 'generic_name': ['aspirin']}}
    candidates = {
        'A': _candidate('2019-06-01', ['DRUG'], ['aspirin, caffeine']),  # type match is case-insensitive
        'B': _candidate('2020-06-01', ['Drug'], ['aspirin']),             # completed after the start
        'C': _candidate('', ['Drug'], ['aspirin']),                       # no completion date
        'D': _candidate('2019-01-01', ['Behavioral'], ['aspirin']),       # no shared type
        'E': _candidate('2019-01-01', ['Drug'], ['asp']),                 # substring the other way round
        'F': _candidate('2020-01-01', ['Drug'], ['aspirin']),             # completed on the start date
        'G': _candidate('2019-01-01', ['Drug'], ['ibuprofen']),           # no shared drug
    }
    got = get_sub_search_group(target, candidates)
    assert list(got) == ['A', 'E', 'F']
    assert got['A'] is candidates['A']


def test_create_passage_joins_unique_drugs_and_conditions():
    phase_trials = {
        'phase1': {'N1': {'interventions': {'generic_name': ['a', 'b', 'a']},
                          'conditions': ['c1', 'c1', 'c2']}},
        'phase2': {'N2': {'interventions': {'generic_name': []}, 'conditions': ''}},
    }
    out = create_passage(phase_trials)
    assert out['phase1']['N1']['intervention_passage'] == 'a, b'
    assert out['phase1']['N1']['condition_passage'] == 'c1, c2'
    assert out['phase2']['N2']['intervention_passage'] == ''
    assert out['phase2']['N2']['condition_passage'] == ''


def test_connected_phase_dict_unions_the_connected_phases_in_order():
    phase_trials = {'early_phase1': {'B': 2}, 'phase1': {'A': 1}, 'phase2': {'C': 3},
                    'phase3': {'D': 4}}
    out = create_connected_phase_dict(phase_trials, {'phase2': ['phase1', 'early_phase1']})
    assert out == {'phase2': {'A': 1, 'B': 2}}
    assert list(out['phase2']) == ['A', 'B']


def test_drug_biologics_nct_ids_filters_case_insensitively_and_keeps_duplicates(tmp_path):
    path = tmp_path / 'interventions.txt'
    path.write_text('id|nct_id|intervention_type|name\n'
                    '1|NCT1|Drug|x\n'
                    '2|NCT2|BIOLOGICAL|y\n'
                    '3|NCT3|Behavioral|z\n'
                    '4|NCT1|DRUG|w\n')
    assert drug_biologics_nct_ids(str(path)) == ['NCT1', 'NCT2', 'NCT1']


# --------------------------------------------------------------------------- get_top_k_ancestors

class FakeCrossEncoder:
    """Scores a (target, candidate) text pair by looking the candidate text up in a table."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append([list(p) for p in pairs])
        return np.array([self.scores[candidate] for _, candidate in pairs], dtype=np.float32)


def _ancestor_setup(tmp_path, scores):
    torch = pytest.importorskip('torch')
    pytest.importorskip('sentence_transformers')
    from trial_linkage_utils import get_top_k_ancestors

    def basis(i):
        v = torch.zeros(768)
        v[i] = 1.0
        return v

    info_list = ['a', 'b']
    info_wei_list = {'a': 2, 'b': 1}
    # The target pickle stores one tensor per field, as get_embedding_for_trial_linkage.py writes it.
    with open(tmp_path / 'T.pkl', 'wb') as f:
        pickle.dump({'a_embedding': basis(0), 'b_embedding': basis(1).unsqueeze(0)}, f)
    combined = {
        'X': torch.stack([basis(0), basis(1)]),   # cosine 1, 1 -> similarity 1
        'Y': torch.stack([basis(0), basis(2)]),   # cosine 1, 0 -> similarity 2/3
        'Z': torch.stack([basis(3), basis(1)]),   # cosine 0, 1 -> similarity 1/3
    }
    candidates = {t: {'a': f'{t} a text', 'b': f'{t} b text'} for t in combined}
    target = {'a': 'Target A', 'b': 'Target B'}
    encoder = FakeCrossEncoder(scores)

    def run(top_k=5):
        return get_top_k_ancestors(target, 'T', candidates, str(tmp_path), combined, info_list,
                                   info_wei_list, encoder, 'cpu', top_k=top_k)
    return run, encoder, candidates


def test_top_k_ancestors_reranks_and_drops_non_positive_scores(tmp_path):
    scores = {'X a text': -1, 'X b text': -1, 'Y a text': 3, 'Y b text': 0,
              'Z a text': 0.5, 'Z b text': 0.5}
    run, encoder, candidates = _ancestor_setup(tmp_path, scores)
    got = run()
    assert list(got) == ['Y', 'Z']
    assert got['Y']['nct_id'] == 'Y'
    assert got['Y']['similarity_score'] == pytest.approx(2 / 3, abs=1e-6)
    assert got['Y']['cross_encoder_scores'] == pytest.approx(2.0, abs=1e-6)
    assert got['Z']['similarity_score'] == pytest.approx(1 / 3, abs=1e-6)
    assert got['Z']['cross_encoder_scores'] == pytest.approx(0.5, abs=1e-6)
    assert set(got['Y']) == {'nct_id', 'similarity_score', 'cross_encoder_scores'}
    # The cross-encoder sees the lowercased target fields against the raw candidate fields, in
    # order of decreasing bi-encoder similarity.
    assert encoder.calls == [[['target a', 'X a text'], ['target b', 'X b text'],
                              ['target a', 'Y a text'], ['target b', 'Y b text'],
                              ['target a', 'Z a text'], ['target b', 'Z b text']]]
    # Scores are also written back onto the candidate dicts.
    assert candidates['X']['similarity_score'] == pytest.approx(1.0, abs=1e-6)
    assert candidates['X']['cross_encoder_score'] == pytest.approx(-1.0, abs=1e-6)


def test_top_k_ancestors_keeps_all_when_no_score_is_positive(tmp_path):
    scores = {'X a text': -1, 'X b text': -1, 'Y a text': -3, 'Y b text': 0,
              'Z a text': -0.5, 'Z b text': -0.5}
    run, _, _ = _ancestor_setup(tmp_path, scores)
    got = run()
    assert list(got) == ['Z', 'X', 'Y']
    assert got['Y']['cross_encoder_scores'] == pytest.approx(-2.0, abs=1e-6)


def test_top_k_ancestors_truncates_to_top_k(tmp_path):
    scores = {'X a text': 1, 'X b text': 1, 'Y a text': 3, 'Y b text': 0,
              'Z a text': 0.5, 'Z b text': 0.5}
    run, _, _ = _ancestor_setup(tmp_path, scores)
    assert list(run(top_k=1)) == ['Y']
    assert list(run(top_k=2)) == ['Y', 'X']


def test_stack_info_embeddings_fills_empty_fields_with_zeros():
    torch = pytest.importorskip('torch')
    from trial_linkage_utils import stack_info_embeddings
    saved = {'a_embedding': torch.ones(768),            # short field: 1-D
             'b_embedding': torch.full((1, 768), 2.0),  # long field: already (1, 768)
             'c_embedding': torch.zeros(0, 768)}        # empty field
    got = stack_info_embeddings(saved, ['b', 'c', 'a'])
    assert got.shape == (3, 768)
    assert torch.equal(got[0], torch.full((768,), 2.0))
    assert torch.equal(got[1], torch.zeros(768))
    assert torch.equal(got[2], torch.ones(768))
