"""Helpers shared by the trial linkage scripts: drug-name mapping, phase grouping, search groups and
the embedding + cross-encoder ranking of candidate ancestor trials.

torch and sentence_transformers are imported inside the functions that use them, so the pure helpers
import with pandas alone.
"""
from datetime import datetime
import os
import pickle
import re
from collections import OrderedDict

import pandas as pd
from tqdm import tqdm

# Phase labels as they appear in trial_info.json (lowercased CTTI phases).
PHASE_GROUPS = ['early_phase1', 'phase1', 'phase1/phase2', 'phase2', 'phase2/phase3', 'phase3', 'phase4']

# Width of the PubMedBERT embeddings; a field with an empty embedding is replaced by zeros.
EMBEDDING_DIM = 768
# Candidates are scored against the target in batches of at most this many trials.
SIMILARITY_BATCH_SIZE = 30000
# Number of best bi-encoder candidates that are reranked by the cross-encoder.
RERANK_POOL_SIZE = 32

# Superscript digits and signs, and the registered trademark sign, which appear in drug names.
SPECIAL_CHARS_PATTERN = r"[\u00B2\u00B3\u00B9\u2070\u2074\u2075\u2076\u2077\u2078\u2079\u207A\u207B\u207C\u207D\u207E\u207F\u00AE]"


def clean_string(text):
    """Remove superscript characters and the registered trademark sign."""
    return re.sub(SPECIAL_CHARS_PATTERN, "", text)


def drug_biologics_nct_ids(intervention_path):
    """nct_ids of the rows of a CTTI interventions.txt whose type is drug or biological (one entry
    per matching row, so an id can repeat)."""
    df = pd.read_csv(intervention_path, sep='|')
    df = df[['nct_id','intervention_type']]
    type_list = ['drug','biological']
    df = df[df['intervention_type'].str.lower().isin(type_list)]
    return df['nct_id'].tolist()


def group_trials_by_phase(trial_info):
    """{phase: {nct_id: trial}} for every phase in PHASE_GROUPS, in trial_info order."""
    return {phase: {study: trial_info[study]
                    for study in trial_info if trial_info[study]['phase'] == phase}
            for phase in PHASE_GROUPS}


def map_drug_names(target_phase_trial_dict,drug_mapping):
    """Add interventions['generic_name'] to one trial and return the trial.

    In a trial with a 'Drug' intervention, each drug name is replaced by the generic names of the
    longest drug_mapping key it contains, or kept if no key matches. Other interventions keep
    their cleaned, lowercased name.
    """
    generic_name_list = []
    if target_phase_trial_dict['interventions']['intervention_name'] == '':
        target_phase_trial_dict['interventions']['generic_name'] = generic_name_list
        return target_phase_trial_dict
    elif 'Drug' not in target_phase_trial_dict['interventions']['intervention_type']:
        # This list is intervention_name itself, so the names are cleaned in place under both keys.
        generic_name_list = target_phase_trial_dict['interventions']['intervention_name']
        for i in range(len(generic_name_list)):
            generic_name_list[i] = clean_string(generic_name_list[i]).lower()
        target_phase_trial_dict['interventions']['generic_name'] = generic_name_list
        return target_phase_trial_dict

    drug_name_list = list(OrderedDict.fromkeys(target_phase_trial_dict['interventions']['intervention_name']))

    for i in range(len(drug_name_list)):
        # do mapping only if the intervention is a drug
        if target_phase_trial_dict['interventions']['intervention_type'][i] == 'Drug':
            drug_name = clean_string(drug_name_list[i]).lower()
            if drug_name == 'placebo':
                generic_name_list.append('placebo')
                continue

            # the longest drug_mapping key contained in the name wins
            best_len = 0
            best_key = drug_name
            for drug in drug_mapping:
                cleaned = clean_string(drug).lower()
                if cleaned in drug_name and len(cleaned) > best_len:
                    best_len = len(cleaned)
                    best_key = drug
            if best_len > 0:
                generic_name_list.append(', '.join(drug_mapping[best_key]))
            else:
                generic_name_list.append(drug_name)
        else:
            generic_name_list.append(clean_string(drug_name_list[i]).lower())

    target_phase_trial_dict['interventions']['generic_name'] = generic_name_list
    return target_phase_trial_dict


def get_sub_search_group(target_trial_dict, phase_trials):
        """The candidate ancestors of a target trial: trials completed on or before its start date
        that share an intervention type and at least one generic name (substring either way)."""
        datetime_format = "%Y-%m-%d"
        target_start_date = target_trial_dict['start_date']
        target_start_date = datetime.strptime(target_start_date, datetime_format)

        target_intervention_type = list(OrderedDict.fromkeys(target_trial_dict['interventions']['intervention_type']))
        # convert to lower case
        target_intervention_type = [intervention_type.lower() for intervention_type in target_intervention_type]

        target_intervention_generic = list(OrderedDict.fromkeys(target_trial_dict['interventions']['generic_name']))

        similar_trials = {}
        for trial in phase_trials:
            trial_dict = phase_trials[trial]

            if trial_dict['completion_date'] == '':
                continue
            trial_completion_date = trial_dict['completion_date']
            trial_completion_date = datetime.strptime(trial_completion_date, datetime_format)

            if trial_completion_date <= target_start_date:
                #get intersection of intervention types
                trial_intervention_type = list(OrderedDict.fromkeys(trial_dict['interventions']['intervention_type']))
                #convert to lower case
                trial_intervention_type = [intervention_type.lower() for intervention_type in trial_intervention_type]
                intersection_intervention_type = list(set(target_intervention_type).intersection(trial_intervention_type))
                if len(intersection_intervention_type) > 0:
                    trial_intervention_generic = list(OrderedDict.fromkeys(trial_dict['interventions']['generic_name']))
                    # check if any generic name in target_intervention_generic has a overlap with any string in trial_intervention_generic and vice versa
                    if any([any([drug in trial_drug for trial_drug in trial_intervention_generic]) for drug in target_intervention_generic]):
                        similar_trials[trial] = trial_dict
                    elif any([any([drug in target_drug for target_drug in target_intervention_generic]) for drug in trial_intervention_generic]):
                        similar_trials[trial] = trial_dict
        return similar_trials


def create_passage(phase_trials):
    """Add 'intervention_passage' and 'condition_passage' (unique values joined by ', ') to every
    trial of {phase: {nct_id: trial}}."""
    for phase in tqdm(phase_trials):
        for study in phase_trials[phase]:

            #Intervention String
            drug_name_list = list(OrderedDict.fromkeys(phase_trials[phase][study]['interventions']['generic_name']))
            phase_trials[phase][study]['intervention_passage'] = f'''{', '.join(drug_name_list)}'''
            # Condition String
            condition_list = list(OrderedDict.fromkeys(phase_trials[phase][study]['conditions']))
            phase_trials[phase][study]['condition_passage'] = f'''{', '.join(condition_list)}'''

    return phase_trials


def create_connected_phase_dict(phase_trials, phase_connect):
    """{phase: union of the trials of its connected phases} for every phase in phase_connect."""
    combined_search_space = {}
    for phase in tqdm(phase_trials):
        if phase in combined_search_space:
            continue
        if phase in phase_connect:
            connected_phases = phase_connect[phase]
            combined_search_space[phase] = {}
            for connected_phase in connected_phases:
                combined_search_space[phase].update(phase_trials[connected_phase])
    return combined_search_space


def stack_info_embeddings(embedding_dict, info_list):
    """A (len(info_list), EMBEDDING_DIM) tensor of one trial's field embeddings, as saved by
    get_embedding_for_trial_linkage.py; a field with an empty embedding gives a zero row."""
    import torch

    embed_list = []
    for info in info_list:
        if embedding_dict[f'{info}_embedding'].shape[0] == 0:
            embed_list.append(torch.zeros(1,EMBEDDING_DIM))
        else:
            embed_list.append(embedding_dict[f'{info}_embedding'].squeeze().unsqueeze(0))
    return torch.cat(embed_list, dim=0)


def get_top_k_ancestors(target_trial_dict,study, sub_search_trials,embedding_path,combined_embeddings,info_list,info_wei_list,cross_encoder,device, top_k=5):
    """Rank the candidate ancestors of one target trial.

    Candidates are scored by the weighted per-field cosine similarity of their embeddings to the
    target's, the best RERANK_POOL_SIZE are rescored by the cross-encoder with the same weights, and
    the top_k by cross-encoder score are returned, dropping those scoring <= 0 unless none scores
    above 0. Returns {nct_id: {'nct_id', 'similarity_score', 'cross_encoder_scores'}}.
    """
    import torch
    from sentence_transformers import util

    # information to be used for similarity score and weights
    wei_list =  [info_wei_list[info] for info in info_list]
    wei_list = [x/sum(wei_list) for x in wei_list]
    # normalised weights as a (1, len(info_list)) row vector
    wei_list = torch.tensor(wei_list).to(device).unsqueeze(0)
    # obtain the target embeddings
    target_info_list =  [target_trial_dict[info].lower() for info in info_list]
    with open(os.path.join(embedding_path, study + '.pkl'), 'rb') as f:
        target_embeddings = stack_info_embeddings(pickle.load(f), info_list)

    # create batches of sub_search_trials
    sub_search_trials_list = list(sub_search_trials.keys())
    batch_size = min(len(sub_search_trials_list), SIMILARITY_BATCH_SIZE)
    sub_search_trials_list = [sub_search_trials_list[i:i + batch_size] for i in range(0, len(sub_search_trials_list), batch_size)]

    for sub_search_trials_batch in sub_search_trials_list:
        sub_search_embedding_list = []
        for trial in sub_search_trials_batch:
            # read from the embeddings_dict
            sub_search_embedding_list.append(combined_embeddings[trial])

        sub_search_embeddings = torch.cat(sub_search_embedding_list, dim=0)
        cosine_scores = util.cos_sim(target_embeddings, sub_search_embeddings).to(device)
        # field j of the target against field j of candidate i, weighted and summed
        for i, trial in enumerate(sub_search_trials_batch):
            sub_search_trials[trial]['similarity_score'] = (wei_list @ torch.diagonal(cosine_scores[:,i*len(info_list):(i+1)*len(info_list)]).unsqueeze(1)).item()

    # Sort the trials based on similarity score
    top_k_trials = dict(sorted(sub_search_trials.items(), key=lambda x: x[1]['similarity_score'], reverse=True)[:RERANK_POOL_SIZE])

    # rerank the best candidates using the cross encoder
    top_k_trials_list = list(top_k_trials.keys())

    cross_encoder_input = []
    for trial in top_k_trials_list:
        sub_search_info_list = [sub_search_trials[trial][info] for info in info_list]
        cross_encoder_input.extend([[target_info, sub_search_info] for target_info, sub_search_info in zip(target_info_list, sub_search_info_list)])

    cross_encoder_scores = cross_encoder.predict(cross_encoder_input)
    cross_encoder_scores = torch.tensor(cross_encoder_scores).reshape(-1,len(info_list))
    cross_encoder_scores = cross_encoder_scores.to(device) @ wei_list.T
    cross_encoder_scores = cross_encoder_scores.reshape(-1)

    for i, trial in enumerate(top_k_trials_list):
        top_k_trials[trial]['cross_encoder_score'] = cross_encoder_scores[i].item()

    # Sort the trials based on cross encoder score and select top_k
    top_k_trials = dict(sorted(top_k_trials.items(), key=lambda x: x[1]['cross_encoder_score'], reverse=True)[:top_k])

    # remove the trials with cross encoder score <= 0, unless that would remove all of them
    if not all([top_k_trials[trial]['cross_encoder_score'] <= 0 for trial in top_k_trials]):
        top_k_trials = {trial: top_k_trials[trial] for trial in top_k_trials if top_k_trials[trial]['cross_encoder_score'] > 0}

    # extract only the nct_id, similarity score, cross encoder score
    top_k_trials = {trial: {'nct_id': trial,'similarity_score': sub_search_trials[trial]['similarity_score'], 'cross_encoder_scores': sub_search_trials[trial]['cross_encoder_score']} for trial in top_k_trials}

    return top_k_trials
