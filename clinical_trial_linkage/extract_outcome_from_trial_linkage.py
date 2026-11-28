"""Step 4 of the linkage pipeline: turn the trial linkages into weak outcome labels.

A trial linked to a next-phase trial with a positive cross-encoder score is a 'Success'. A trial
with only non-positive links is 'Not sure' and one with no link a 'Failure', or 'Recent trial' for
either if it completed too recently to judge (see link_outcome). Reads trial_info.json and the linkage folders
written by create_trial_linkage.py and writes, to <trial_linkage_path>/outcome_labels/, the index
maps, adjacency and edge-value matrices, one label CSV per phase group, the merged Phase 1 / Early
Phase 1 labels and Merged_(ALL)_trial_linkage_outcome_df.csv.
"""
import argparse
import glob
import json
import os
import pickle
from datetime import datetime

# numpy is also needed by the eval() of the 'connected next phase' cells below, which numpy 2
# writes as np.float64(...).
import numpy as np
import pandas as pd
from tqdm import tqdm

# How long a trial is given to register a linked next-phase trial before the absence of a link is
# read as failure ("Recent trial" inside the window, "Failure" / "Not sure" after it).
#
# 'legacy' (the default) is the released rule, unchanged: six calendar months before the as-of date,
# pd.DateOffset(months=6). A no-flag run reproduces the released labels.
#
# 'per_phase' is opt-in. On the 2014-2016 cohorts, where nearly a decade of follow-up makes the
# observed latency close to the true one, the median time from completion to registration of the
# linked next-phase trial is 469 days in Phase 1, 648 in Phase 2 and 720 in Phase 3, so six months
# records many trials that will still link as unlinked. A wider window only helps if "Recent trial"
# abstains, though: under lfs.py --lf_polarity legacy it votes failure, so widening the window would
# turn "Not sure" abstentions into failure votes. lfs.py therefore refuses a per_phase linkage file
# unless --lf_polarity abstain is set.
CENSORING_WINDOWS = ('legacy', 'per_phase')
LEGACY_CENSORING_WINDOW = '6 months'
PER_PHASE_CENSORING_WINDOW_DAYS = {
    'early_phase1': 469, 'phase1': 469, 'phase1/phase2': 469,
    'phase2': 648, 'phase2/phase3': 648,
    'phase3': 720, 'phase4': 720,
}


def censoring_cutoff(trial_phase, as_of_date, window='legacy'):
    """(cutoff, label) for one trial. A trial completed after the cutoff is too recent to judge.
    Under 'per_phase' the window is that of the trial's OWN phase (the phase being labeled), not of
    the next phase it would link to."""
    if window == 'legacy':
        return as_of_date - pd.DateOffset(months=6), LEGACY_CENSORING_WINDOW
    if window == 'per_phase':
        if trial_phase not in PER_PHASE_CENSORING_WINDOW_DAYS:
            raise ValueError(f'no per-phase censoring window for phase {trial_phase!r}')
        days = PER_PHASE_CENSORING_WINDOW_DAYS[trial_phase]
        return as_of_date - pd.Timedelta(days=days), f'{days} days'
    raise ValueError(f'censoring window must be one of {CENSORING_WINDOWS}, got {window!r}')


def link_outcome(linked, positive_edge, completion_date, trial_phase, as_of_date, window='legacy'):
    """Linkage label for one trial, and the window that produced it."""
    cutoff, window_label = censoring_cutoff(trial_phase, as_of_date, window)
    if linked and positive_edge:
        return 'Success', window_label
    if completion_date > cutoff:
        return 'Recent trial', window_label
    return ('Not sure' if linked else 'Failure'), window_label


def get_trial_linkage_weak_outcome_labels(save_path, trial_linkage_path, as_of_date=None,
                                          censoring_window='legacy'):
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # The phases each target phase is linked back to. The order of the two Phase 1 lists differs on
    # purpose: it names the two Phase 1 label files, which must not overwrite each other.
    phase_connect = {
        'phase4': ['phase3','phase2/phase3'],
        'phase3': ['phase2','phase1/phase2'],
        'phase2/phase3': ['phase1', 'early_phase1'],
        'phase2': ['early_phase1','phase1'],
    }

    # read trial info from json
    trial_info_path = trial_linkage_path.replace('trial_linkages','trial_info.json')
    with open(trial_info_path, 'r') as f:
        trial_info = json.load(f)

    # Separate the trials into groups based on phase
    group_list = ['early_phase1', 'phase1', 'phase1/phase2', 'phase2', 'phase2/phase3', 'phase3', 'phase4']

    #separate trials by phase
    phase_trials = {}
    for phase in group_list:
        phase_trials[phase] = {}
        for study in trial_info:
            if trial_info[study]['phase'] == phase:
                phase_trials[phase][study] = trial_info[study]
                
    # print the count of trials in each phase
    for phase in phase_trials:
        print(phase, len(phase_trials[phase]))

    # create trial to index and index to trial mapping
    trial_to_index_map = {}
    index_to_trial_map = {}
    for phase in list(phase_connect.keys()):
        trial_to_index_map[phase] = {}
        index_to_trial_map[phase] = {}
        
        for i, trial in enumerate(phase_trials[phase]):
            trial_to_index_map[phase][trial] = i
            index_to_trial_map[phase][i] = trial
            
        i = 0
        trial_to_index_map[f'{phase} connected'] = {}
        index_to_trial_map[f'{phase} connected'] = {}
        for connect_phase in phase_connect[phase]:
            for trial in phase_trials[connect_phase]:
                trial_to_index_map[f'{phase} connected'][trial] = i
                index_to_trial_map[f'{phase} connected'][i] = trial
                i += 1
                
        # assert
        for trial in trial_to_index_map[phase]:
            assert index_to_trial_map[phase][trial_to_index_map[phase][trial]] == trial
        for trial in trial_to_index_map[f'{phase} connected']:
            assert index_to_trial_map[f'{phase} connected'][trial_to_index_map[f'{phase} connected'][trial]] == trial

    #save the trial to index mapping
    with open(f'{save_path}/trial_to_index_map.json', 'w') as f:
        json.dump(trial_to_index_map, f)

    #save the index to trial mapping
    with open(f'{save_path}/index_to_trial_map.json', 'w') as f:
        json.dump(index_to_trial_map, f)

    for key in list(phase_connect.keys()):
        # create adjacency matrix and edge value matrix
        adj_matrix = np.zeros((len(trial_to_index_map[key]), len(trial_to_index_map[f'{key} connected'])))
        edge_values = np.zeros((len(trial_to_index_map[key]), len(trial_to_index_map[f'{key} connected'])))
        
        assert adj_matrix.shape[0] == len(phase_trials[key])
        print(adj_matrix.shape[1], len([phase_trials[connect_phase] for connect_phase in phase_connect[key]])   )
        assert adj_matrix.shape[1] == sum([len(phase_trials[connect_phase]) for connect_phase in phase_connect[key]])

        phase = key
        key = key.replace('/', '_')
        print(f'Processing trial linkage of {key} ')
        path_to_trial_key = os.path.join(trial_linkage_path, key)
        list_of_phase_file = glob.glob(f'{path_to_trial_key}/*.json')

        print(f'Extracting adjacency matrix and edge values for {phase}')
        for file in tqdm(list_of_phase_file):
            with open(file, 'r') as f:
                data = json.load(f)

            # get main key
            target_trial = list(data.keys())[0]
            Connected_trials_list = list(data[target_trial].keys())

            for connected_trial in Connected_trials_list:
                adj_matrix[trial_to_index_map[phase][target_trial], trial_to_index_map[f'{phase} connected'][connected_trial]] = 1
                edge_values[trial_to_index_map[phase][target_trial], trial_to_index_map[f'{phase} connected'][connected_trial]] = data[target_trial][connected_trial]['cross_encoder_scores']
            
        #save the adjacency matrix and edge values as pickle
        with open(f'{save_path}/{key}_adj_matrix.pkl', 'wb') as f:
            pickle.dump(adj_matrix, f)

        with open(f'{save_path}/{key}_edge_values.pkl', 'wb') as f:
            pickle.dump(edge_values, f)

        # Label every trial of the connected phases (the columns of adj_matrix) with link_outcome:
        # 1) any edge value above 0: Success
        # 2) linked, but no edge value above 0: Not sure
        # 3) not linked: Failure
        # where 2) and 3) become Recent trial when the trial completed after the censoring cutoff.
        phase_names = '(' + ' '.join(phase_connect[phase]).replace('/','_') + ')'
        
        print(f'Extracting outcome labels for {phase_names}')
        trial_linkage_outcome_labels = {}
        # The as-of date is a parameter, not the wall clock. Reading datetime.now() here made the
        # released labels a function of the day the pipeline happened to be run, with nothing in the
        # output recording which day that was, so two runs of the same code over the same registry
        # snapshot produced different labels and neither could be reproduced later.
        current_date = as_of_date if as_of_date is not None else datetime.now()
        current_date = datetime.strptime(current_date.strftime("%Y-%m-%d"), '%Y-%m-%d')
        windows_used = set()

        for i in tqdm(range(adj_matrix.shape[1])):
            trial = index_to_trial_map[f'{phase} connected'][i]
            trial_linkage_outcome_labels[trial] = {}
            # Under 'per_phase' the window comes from the labeled trial's own phase. `phase` here is
            # the target phase it would link to, which is why it must not be used for the lookup.
            outcome, window_label = link_outcome(
                linked=np.sum(adj_matrix[:,i]) > 0,
                positive_edge=any(edge_values[:,i] > 0),
                completion_date=datetime.strptime(trial_info[trial]['completion_date'], '%Y-%m-%d'),
                trial_phase=trial_info[trial]['phase'],
                as_of_date=current_date,
                window=censoring_window)
            trial_linkage_outcome_labels[trial]['outcome'] = outcome
            windows_used.add((trial_info[trial]['phase'], window_label))

            # get additional info (use connected phase)
            for ph in phase_connect[phase]:
                if trial in phase_trials[ph]:
                    trial_linkage_outcome_labels[trial]['phase'] = phase_trials[ph][trial]['phase']
                    break
            trial_linkage_outcome_labels[trial]['connected next phase'] = []
            if  any(edge_values[:,i] > 0):
                connected_target_index = np.where(edge_values[:,i]>0)
                for index in connected_target_index[0]:
                    temp_dict = {'trial':index_to_trial_map[phase][index],'cross_encoder_score':edge_values[index,i]}
                    trial_linkage_outcome_labels[trial]['connected next phase'].append(temp_dict)
            
            # Provenance, so a downstream user can tell which as-of date and window produced
            # this label without having to know when the pipeline was run.
            trial_linkage_outcome_labels[trial]['as_of_date'] = current_date.strftime('%Y-%m-%d')
            trial_linkage_outcome_labels[trial]['censoring_window'] = window_label
            trial_linkage_outcome_labels[trial]['weakly connected next phase'] = []
            if any(adj_matrix[:,i] == 1) and not any(edge_values[:,i] > 0):
                connected_target_index = np.where(adj_matrix[:,i] == 1)
                for index in connected_target_index[0]:
                    temp_dict = {'trial':index_to_trial_map[phase][index],'cross_encoder_score':edge_values[index,i]}
                    trial_linkage_outcome_labels[trial]['weakly connected next phase'].append(temp_dict)

        print(f'  as-of date {current_date:%Y-%m-%d}, censoring windows used (phase, window): {sorted(windows_used)}')
        # convert the outcome labels to a dataframe
        outcome_df = pd.DataFrame.from_dict(trial_linkage_outcome_labels,orient='index').reset_index()
        print(f'Saving outcome labels for {phase_names} of size {outcome_df.shape}')
        outcome_df.rename(columns={'index':'nctid'},inplace=True)
        outcome_df.to_csv(os.path.join(save_path,f'{phase_names}_trial_linkage_outcome_df.csv'),index=False)

    print('Done extracting outcome labels for trial linkage.')

    # Phase 1 and Early Phase 1 trials are labeled twice, from Phase 2/Phase 3 (df1) and from
    # Phase 2 (df2). Combine them: Success beats anything, Not sure beats Failure.
    print('Combining Phase 1 and Early Phase 1 labels')
    phase1_df1 = pd.read_csv(os.path.join(save_path,'(phase1 early_phase1)_trial_linkage_outcome_df.csv'))
    phase1_df2 = pd.read_csv(os.path.join(save_path,'(early_phase1 phase1)_trial_linkage_outcome_df.csv'))

    merge_dict = {}
    nct_id_list = set(list(phase1_df1['nctid'].values) + list(phase1_df2['nctid'].values))
    print(f'Number of unique trials in Phase 1 and Early Phase 1: {len(nct_id_list)}')
    
    for trial in nct_id_list:
        merge_dict[trial] = {}
        trial_1_dict = phase1_df1[phase1_df1['nctid'] == trial]
        trial_2_dict = phase1_df2[phase1_df2['nctid'] == trial]

        merge_dict[trial]['phase'] = trial_1_dict['phase'].iloc[0]
        # Carry the provenance columns through the merge; both rows come from the same trial and
        # the same run, so they must agree.
        for col in ('as_of_date', 'censoring_window'):
            assert trial_1_dict[col].iloc[0] == trial_2_dict[col].iloc[0], (trial, col)
            merge_dict[trial][col] = trial_1_dict[col].iloc[0]

        if trial_1_dict['outcome'].iloc[0] == trial_2_dict['outcome'].iloc[0]:
            merge_dict[trial]['outcome'] = trial_1_dict['outcome'].iloc[0]
            merge_dict[trial]['connected next phase'] = eval(trial_1_dict['connected next phase'].iloc[0])+eval(trial_2_dict['connected next phase'].iloc[0])
            merge_dict[trial]['weakly connected next phase'] = eval(trial_1_dict['weakly connected next phase'].iloc[0])+eval(trial_2_dict['weakly connected next phase'].iloc[0])
        else:
            if trial_1_dict['outcome'].iloc[0] == 'Success' and trial_2_dict['outcome'].iloc[0] != 'Success':
                merge_dict[trial]['outcome'] = trial_1_dict['outcome'].iloc[0]
                merge_dict[trial]['connected next phase'] = eval(trial_1_dict['connected next phase'].iloc[0])
                merge_dict[trial]['weakly connected next phase'] = eval(trial_1_dict['weakly connected next phase'].iloc[0])

            elif trial_2_dict['outcome'].iloc[0] == 'Success' and trial_1_dict['outcome'].iloc[0] != 'Success':
                merge_dict[trial]['outcome'] = trial_2_dict['outcome'].iloc[0]
                merge_dict[trial]['connected next phase'] = eval(trial_2_dict['connected next phase'].iloc[0])
                merge_dict[trial]['weakly connected next phase'] = eval(trial_2_dict['weakly connected next phase'].iloc[0])

            elif trial_1_dict['outcome'].iloc[0] == 'Not sure' and trial_2_dict['outcome'].iloc[0] == 'Failure':
                merge_dict[trial]['outcome'] = trial_1_dict['outcome'].iloc[0]
                merge_dict[trial]['connected next phase'] = eval(trial_1_dict['connected next phase'].iloc[0])
                merge_dict[trial]['weakly connected next phase'] = eval(trial_1_dict['weakly connected next phase'].iloc[0])

            elif trial_2_dict['outcome'].iloc[0] == 'Not sure' and trial_1_dict['outcome'].iloc[0] == 'Failure':
                merge_dict[trial]['outcome'] = trial_2_dict['outcome'].iloc[0]
                merge_dict[trial]['connected next phase'] = eval(trial_2_dict['connected next phase'].iloc[0])
                merge_dict[trial]['weakly connected next phase'] = eval(trial_2_dict['weakly connected next phase'].iloc[0])

            else:
                # With one window per trial, "Recent trial" cannot disagree between the two rows,
                # so every disagreement is one of the pairs above. Anything else is a bug.
                raise ValueError(f'unhandled outcome pair for {trial}: '
                                 f'{trial_1_dict["outcome"].iloc[0]!r} / {trial_2_dict["outcome"].iloc[0]!r}')

    merge_df = pd.DataFrame.from_dict(merge_dict, orient='index').reset_index()
    print(f'Saving merged Phase 1 and Early Phase 1 labels of size {merge_df.shape}')
    merge_df.rename(columns={'index':'nctid'},inplace=True)
    merge_df.to_csv(os.path.join(save_path,'Merged_(Early Phase 1 Phase 1)_trial_linkage_outcome_df.csv'),index=False)

    # delete the individual phase 1 and early phase 1 files
    os.remove(os.path.join(save_path,'(phase1 early_phase1)_trial_linkage_outcome_df.csv'))
    os.remove(os.path.join(save_path,'(early_phase1 phase1)_trial_linkage_outcome_df.csv'))
    print('Done combining Phase 1 and Early Phase 1 labels')

    # combine all the phase labels (every CSV now in save_path)
    print('Combining all phase labels')
    outcome_file_paths = glob.glob(f'{save_path}/*.csv')
    print(outcome_file_paths)
    
    all_merge_df = pd.read_csv(outcome_file_paths[0])
    for file in outcome_file_paths[1:]:
        print('Reading and merging file:',file)
        df = pd.read_csv(file)
        all_merge_df = pd.concat([all_merge_df,df],axis=0)

    print(f'Saving merged outcome labels of size {all_merge_df.shape}')
    all_merge_df.to_csv(os.path.join(save_path,'Merged_(ALL)_trial_linkage_outcome_df.csv'),index=False)

    print('Done combining all phase labels')


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, default='', help='path to save the data')
    parser.add_argument('--as_of_date', type=str, default=None,
                        help='YYYY-MM-DD the labels are cut as of. Defaults to today, but pass it '
                             'explicitly for a reproducible release: it is recorded in the output.')
    parser.add_argument('--censoring_window', type=str, default='legacy', choices=list(CENSORING_WINDOWS),
                        help="How long a trial is given to register a linked next-phase trial before "
                             "the absence of one is read as failure. 'legacy' (default) is the "
                             "released six calendar months. 'per_phase' uses the measured medians in "
                             "PER_PHASE_CENSORING_WINDOW_DAYS and must be paired with lfs.py "
                             "--lf_polarity abstain.")
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()

    as_of_date = datetime.strptime(args.as_of_date, '%Y-%m-%d') if args.as_of_date else None

    # the linkage folder written by create_trial_linkage.py
    trial_linkage_path = os.path.join(args.save_path, 'clinical_trial_linkage/trial_linkages')
    save_path = os.path.join(trial_linkage_path,'outcome_labels') # Path to save the extracted outcome labels, a outcome_labels path in the trial linkage folder
    print(f'Extracting outcome labels for trial linkage from {trial_linkage_path} to {save_path}')
    get_trial_linkage_weak_outcome_labels(save_path, trial_linkage_path, as_of_date=as_of_date,
                                          censoring_window=args.censoring_window)
