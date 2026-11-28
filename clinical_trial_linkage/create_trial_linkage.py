"""Step 3 of the linkage pipeline: for every trial of --target_phase, find its likely ancestor trials
in the preceding phases and save them to
<save_path>/clinical_trial_linkage/trial_linkages/<target_phase with / as _>/<nct_id>.json.

Candidates share an intervention type and a generic drug name with the target and completed before
it started; they are ranked by weighted embedding similarity and reranked with a cross-encoder (see
trial_linkage_utils.get_top_k_ancestors). Needs trial_info.json and the embeddings from steps 1-2,
and one GPU per worker.
"""
import argparse
import json
import os
import pickle
from multiprocessing import Manager, Process, Queue, get_context, set_start_method

from tqdm import tqdm

from trial_linkage_utils import (EMBEDDING_DIM, create_connected_phase_dict, create_passage,
                                 get_sub_search_group, get_top_k_ancestors, group_trials_by_phase,
                                 stack_info_embeddings)

# The phases each target phase is linked back to.
PHASE_CONNECT = {
    'phase4': ['phase3','phase2/phase3'],
    'phase3': ['phase2','phase1/phase2'],
    'phase2/phase3': ['phase1', 'early_phase1'],
    'phase2': ['phase1', 'early_phase1'],
}

# Fields compared between trials and their weights. Eligibility embeddings are saved by step 2
# but not used.
INFO_LIST = ['condition_passage', 'intervention_passage','official_title','lead_sponsor','brief_summary']
INFO_WEIGHTS = {'condition_passage': 2, 'intervention_passage': 2, 'official_title': 1, 'lead_sponsor': 1, 'brief_summary': 0.5}

CROSS_ENCODER_MODEL = 'cross-encoder/ms-marco-MiniLM-L-12-v2'
TOP_K = 5


def get_trial_linkage(root_folder,embedding_path,target_phase,info_list, info_wei_list,gpu_ids,task_queue,progress_dict,dev= False):
    """Worker: link the trials taken from task_queue until it is empty."""
    import torch
    from sentence_transformers import CrossEncoder

    save_target_phase = target_phase.replace('/','_')

    # worker n (Process-n) uses gpu_ids[(n - 1) % len(gpu_ids)]
    process_id = int(get_context().current_process().name.split('-')[-1]) - 1
    device_id = gpu_ids[process_id % len(gpu_ids)]
    device = f'cuda:{device_id}'

    # exist_ok: several workers create the same folder at start-up
    os.makedirs(os.path.join(root_folder,save_target_phase), exist_ok=True)

    cross_encoder = CrossEncoder(model_name=CROSS_ENCODER_MODEL, device=device)

    trial_info_path = embedding_path.replace('trial_embeddings','trial_info.json')
    with open(trial_info_path, 'r') as f:
        trial_info = json.load(f)

    # 1) Separate the trials into groups based on phase
    phase_trials = group_trials_by_phase(trial_info)

    # print the count of trials in each phase
    for phase in phase_trials:
        print(phase, len(phase_trials[phase]))

    # 2) Create the intervention and condition passages of each trial
    phase_trials = create_passage(phase_trials)

    ## create search space based on the relation between phases
    connected_phase_search_space = create_connected_phase_dict(phase_trials, PHASE_CONNECT)

    # read the embeddings of the trials in connected_phase_search_space[target_phase]
    combined_embeddings = {}
    for sub_study in connected_phase_search_space[target_phase]:
        embedding_file = os.path.join(embedding_path,sub_study + '.pkl')
        if dev and not os.path.exists(embedding_file):
            # in dev mode, a trial without saved embeddings gets zeros
            sub_study_embedding = {f'{info}_embedding': torch.zeros(1,EMBEDDING_DIM) for info in info_list}
        else:
            with open(embedding_file, 'rb') as f:
                sub_study_embedding = pickle.load(f)
        combined_embeddings[sub_study] = stack_info_embeddings(sub_study_embedding, info_list)

    # 3) Extract possible ancestors for trials in target phase in the connected search space
    print(f'Extracting trial linkage for trials in {target_phase}')

    num = 0
    while not task_queue.empty():
        study = task_queue.get()
        linkage_file = os.path.join(root_folder, save_target_phase, f'{study}.json')

        if os.path.exists(linkage_file) and dev:
            progress_dict[study] = 'done'
            continue

        target_trial_dict = phase_trials[target_phase][study]

        sub_search_group = get_sub_search_group(target_trial_dict, connected_phase_search_space[target_phase])
        if len(sub_search_group) == 0:
            print(f'No search group found for {study}')
            progress_dict[study] = 'done'
            continue
        top_k_ancestors = get_top_k_ancestors(target_trial_dict,
                                                study,
                                                sub_search_group,
                                                embedding_path,
                                                combined_embeddings,
                                                info_list,
                                                info_wei_list,
                                                cross_encoder,
                                                device,
                                                top_k=TOP_K)

        # save the possible ancestors
        with open(linkage_file, 'w') as f:
            json.dump({study: top_k_ancestors},f)
        num+=1
        progress_dict[study] = 'done'
        if dev and num >= 10:
            break


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, default='', help='path to save the data')
    parser.add_argument('--target_phase', type=str, default = 'Phase 2/Phase 3', help='Phase to create linkage with the previous phases. select from ["phase2", "phase2/phase3", "phase3", "phase4"]')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')
    parser.add_argument('--gpu_ids', type=str, default= '0,1', help='List of gpu ids to use')
    parser.add_argument('--dev', action='store_true', help='Run in development mode')
    return parser


def main():
    args = build_parser().parse_args()

    set_start_method('spawn', force=True)
    root_folder = os.path.join(args.save_path,'clinical_trial_linkage/trial_linkages')  # where the linkages are saved
    target_phase = args.target_phase
    embedding_path = os.path.join(args.save_path,'clinical_trial_linkage/trial_embeddings')  # embeddings from step 2
    num_workers = args.num_workers
    gpu_ids = args.gpu_ids.split(',')

    info_list = INFO_LIST
    info_wei_list = INFO_WEIGHTS

    print(f'Creating linkage for {target_phase}')
    print(f'Using features: {info_list}')
    print(f'Using feature weights: {info_wei_list}')

    if not os.path.exists(root_folder):
        os.makedirs(root_folder)
    trial_info_path = embedding_path.replace('trial_embeddings','trial_info.json')
    with open(trial_info_path, 'r') as f:
        trial_info = json.load(f)

    task_queue = Queue()
    manager = Manager()
    progress_dict = manager.dict()
    for study in trial_info:
        if trial_info[study]['phase'] == target_phase:
            task_queue.put(study)
            progress_dict[study] = 'pending'

    processes = []
    for _ in range(num_workers):
        p = Process(target=get_trial_linkage, args=(root_folder, embedding_path, target_phase, info_list, info_wei_list, gpu_ids, task_queue, progress_dict, args.dev))
        p.start()
        processes.append(p)

    # Monitoring progress
    with tqdm(total=len(progress_dict)) as pbar:
        while any(p.is_alive() for p in processes):
            done_count = list(progress_dict.values()).count('done')
            pbar.n = done_count
            pbar.refresh()

    for p in processes:
        p.join()

    print("All Done!")


if __name__ == '__main__':
    main()
