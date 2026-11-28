"""Step 1 of the linkage pipeline: collect the features of every drug or biological trial in a CTTI
export (title, phase, dates, lead sponsor, interventions mapped to generic names, conditions,
eligibility, brief summary) into <save_path>/clinical_trial_linkage/trial_info.json.

The drug name mapping is read from <save_path>/drug_bank/drug_mapping.json.
"""
import argparse
import json
import os
from multiprocessing import Pool, cpu_count

import pandas as pd
from tqdm import tqdm

from trial_linkage_utils import PHASE_GROUPS, drug_biologics_nct_ids, map_drug_names


def read_pipe_file(file_path):
    """Header and data lines of a pipe-delimited CTTI file. The lines are split on '|' by the
    caller, without any quoting."""
    with open(file_path, 'r') as f:
        lines = f.read().strip().split('\n')
    return lines[0].split('|'), lines[1:]


def map_drug_names_wrapper(args):
    study, drug_mapping = args
    nct_id, study_data = study
    return nct_id, map_drug_names(study_data, drug_mapping)


def extract_features_trial_info(data_path,save_path, dev = False):
    """Write <save_path>/trial_info.json from the CTTI files in data_path. With dev, only one
    trial goes through the drug name mapping."""
    # filter the nct_id that are drug or biological
    intervention_path = os.path.join(data_path,'interventions.txt')
    drug_biologics_nct_ids_list = drug_biologics_nct_ids(intervention_path)
    drug_biologics_nct_ids_list = list(set(drug_biologics_nct_ids_list))    
    print(f'Number of nct_id with drug or biological intervention: {len(drug_biologics_nct_ids_list)}')
    # Read the studies.txt file --> Basic info about the trials (nct_id, official_title, phase, start_date, completion_date)
    print('Extracting basic trial info')
    file_data = pd.read_csv(os.path.join(data_path, 'studies.txt'),sep='|',parse_dates=['start_date','completion_date'])
    print(file_data.shape)
    file_data['start_date'] = file_data['start_date'].dt.strftime('%Y-%m-%d')
    file_data['completion_date'] = file_data['completion_date'].dt.strftime('%Y-%m-%d')
    # keep only the columns used downstream
    file_data = file_data[['nct_id','official_title','phase','start_date','completion_date','brief_title']]
    print('before removing trials with no start_date or completion_date:',file_data.shape)

    # filter the nct_id that are drug or biological
    file_data = file_data[file_data['nct_id'].isin(drug_biologics_nct_ids_list)]
    print('Number of nct_id with drug or biological intervention from studies file: ',file_data.shape)

    # remove rows with nan for start_date and completion_date
    file_data = file_data.dropna(subset=['start_date','completion_date'])
    print('after removing trials with no start_date or completion_date:',file_data.shape)

    # lowercase the phase and keep only the phases that are linked
    file_data['phase'] = file_data['phase'].str.lower()
    file_data = file_data[file_data['phase'].isin(PHASE_GROUPS)]
    print('after removing trials with phase not in group_list:',file_data.shape)

    #if official_title is nan, replace with brief_title
    file_data['official_title'] = file_data['official_title'].fillna(file_data['brief_title'])
    print(file_data.isnull().sum())

    # drop brief_title
    file_data = file_data.drop(columns=['brief_title'])
    
    # convert file_data to dict with nct_id as key
    trial_info = file_data.set_index('nct_id').to_dict(orient='index')
    print('Number of trials: ',len(trial_info))

    # Get counts of phase
    phase_counts = {}
    for study in trial_info:
        phase = trial_info[study]['phase']
        if phase not in phase_counts:
            phase_counts[phase] = 0
        phase_counts[phase] += 1
        
    #print the count of trials in each phase
    for phase in phase_counts:
        print(phase, phase_counts[phase])
        
    
    # obtain list of lead sponsors
    print('Extracting lead sponsors')
    columns, rows = read_pipe_file(os.path.join(data_path, 'sponsors.txt'))

    for study in tqdm(rows):
        study = study.split('|')
        nct_id = study[columns.index('nct_id')]
        if nct_id not in trial_info:
            continue
        # the last lead sponsor row of a trial wins
        if study[columns.index('lead_or_collaborator')]=='lead':
            trial_info[nct_id]['lead_sponsor'] = study[columns.index('name')]

    # add '' for studies without lead sponsor
    for study in trial_info:
        if 'lead_sponsor' not in trial_info[study]:
            trial_info[study]['lead_sponsor'] = ''
            
    # Extract Intervention info
    print('Extracting interventions')
    columns, rows = read_pipe_file(os.path.join(data_path, 'interventions.txt'))

    for study in tqdm(rows):
        study = study.split('|')
        nct_id = study[columns.index('nct_id')]
        if nct_id not in trial_info:
            continue

        if 'interventions' not in trial_info[nct_id]:
            # in dev mode the raw names stand in for generic names, since only one trial is mapped
            if dev:
                trial_info[nct_id]['interventions'] = {'intervention_type':[], 'intervention_name':[],'intervention_description':[],'generic_name':[]}
            else:
                trial_info[nct_id]['interventions'] = {'intervention_type':[], 'intervention_name':[],'intervention_description':[]}
            
        trial_info[nct_id]['interventions']['intervention_type'].append(study[columns.index('intervention_type')])
        trial_info[nct_id]['interventions']['intervention_name'].append(study[columns.index('name')])
        trial_info[nct_id]['interventions']['intervention_description'].append(study[columns.index('description')])
        
        if dev:
            trial_info[nct_id]['interventions']['generic_name'].append(study[columns.index('name')])
        
    # if there are no interventions for a study, add ''
    for study in trial_info:
        if 'interventions' not in trial_info[study]:
            if dev:
                trial_info[study]['interventions'] = {'intervention_type':'', 'intervention_name':'','intervention_description':'','generic_name':''}
            else:
                trial_info[study]['interventions'] = {'intervention_type':'', 'intervention_name':'','intervention_description':''}

    # Extract conditions
    print('Extracting conditions')
    columns, rows = read_pipe_file(os.path.join(data_path, 'conditions.txt'))
    print(columns)

    for study in tqdm(rows):
        study = study.split('|')
        nct_id = study[columns.index('nct_id')]
        if nct_id not in trial_info:
            continue

        if 'conditions' not in trial_info[nct_id]:
            trial_info[nct_id]['conditions'] = []
            
        trial_info[nct_id]['conditions'].append(study[columns.index('downcase_name')])
        
    # if there are no conditions for a study, add ''
    for study in trial_info:
        if 'conditions' not in trial_info[study]:
            trial_info[study]['conditions'] = ''
            

    # Extract eligibility criteria
    print('Extracting eligibility criteria')
    columns, rows = read_pipe_file(os.path.join(data_path, 'eligibilities.txt'))
    print(columns)

    for study in tqdm(rows):
        study = study.split('|')
        nct_id = study[columns.index('nct_id')]
        if nct_id not in trial_info:
            continue
        trial_info[nct_id]['eligibility'] = study[columns.index('criteria')]

    # if there are no eligibility criteria for a study, add ''
    for study in trial_info:
        if 'eligibility' not in trial_info[study]:
            trial_info[study]['eligibility'] = ''
            

    #brief summary of trial
    print('Extracting brief summaries')
    columns, rows = read_pipe_file(os.path.join(data_path, 'brief_summaries.txt'))
    print(columns)

    for study in tqdm(rows):
        study = study.split('|')
        nct_id = study[columns.index('nct_id')]
        if nct_id not in trial_info:
            continue
        
        # the first summary row of a trial wins
        if 'brief_summary' not in trial_info[nct_id]:
            trial_info[nct_id]['brief_summary'] = study[columns.index('description')]

    # if there are no brief summaries for a study, add ''
    for study in trial_info:
        if 'brief_summary' not in trial_info[study]:
            trial_info[study]['brief_summary'] = ''
            
    print('len(trial_info):',len(trial_info))        
            
    # mapping drug names
    print('mapping drug names ===>')
    drug_mapping_path = save_path.replace('clinical_trial_linkage','drug_bank')
    with open(os.path.join(drug_mapping_path,"drug_mapping.json"), 'r') as f:
        drug_mapping = json.load(f)

    study_items = list(trial_info.items())
    with Pool(cpu_count()) as pool:
        for study, result in tqdm(pool.imap_unordered(map_drug_names_wrapper, [(study, drug_mapping) for study in study_items]), total=len(study_items)):
            trial_info[study] = result
            if dev:
                break

    print('mapping drug names done ===>')
    print('len(trial_info):',len(trial_info))
    # save trial info to json
    with open(os.path.join(save_path, 'trial_info.json'), 'w') as f:
        json.dump(trial_info, f, indent=4)

    if len(trial_info) == 0:
        raise ValueError('Size of extracted trial_info is 0. No trial info extracted from the data files. Please check the data files and try again.')    
    
    print('trial_info saved ===>',os.path.join(save_path, 'trial_info.json'))


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default=None, help='Path to data files folder from CTTI')
    parser.add_argument('--save_path', type=str, default='./', help='Path to save the extracted features')
    parser.add_argument('--dev', action='store_true', help='Run in dev mode')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()

    data_path = args.data_path # < Path to data files folder from CTTI >
    save_path = os.path.join(args.save_path, 'clinical_trial_linkage')
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    if data_path is None:
        raise ValueError('Please provide the path to the data files from CTTI at data_path')
    extract_features_trial_info(data_path,save_path, args.dev)
