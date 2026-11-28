"""Step 2 of the linkage pipeline: embed the text fields of every trial in trial_info.json with
PubMedBERT and save one pickle per trial to
<save_path>/clinical_trial_linkage/trial_embeddings/<nct_id>.pkl.

Each pickle maps '<field>_embedding' to a tensor. The short fields are embedded whole; the long ones
(brief summary, eligibility) are cut into 512-word segments whose embeddings are averaged.
Needs one GPU per worker.
"""
import argparse
import json
import os
import pickle
from multiprocessing import Process, get_context, set_start_method

from tqdm import tqdm

from trial_linkage_utils import PHASE_GROUPS, create_passage, group_trials_by_phase

BI_ENCODER_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
MAX_SEQ_LENGTH = 512
# Fields to embed: the first NUM_SHORT_FIELDS whole, the others in segments of SEGMENT_WORDS words.
INFO_LIST = ['condition_passage', 'intervention_passage','official_title','lead_sponsor','brief_summary','eligibility']
NUM_SHORT_FIELDS = 4
SEGMENT_WORDS = 512


def word_segments(text, size=SEGMENT_WORDS):
    """text cut into chunks of at most `size` whitespace-separated words."""
    words = text.split()
    return [' '.join(words[i:i+size]) for i in range(0,len(words),size)]


def embed_trial(study_info, bi_encoder):
    """{'<field>_embedding': tensor} for one trial, as saved to its pickle."""
    import torch

    study_info_list = [study_info[info].lower() for info in INFO_LIST]
    short_info_list = study_info_list[:NUM_SHORT_FIELDS]
    long_info_list = study_info_list[NUM_SHORT_FIELDS:]

    short_target_embedding = bi_encoder.encode(short_info_list, convert_to_tensor=True)
    embedding_dict = {f'{info}_embedding': short_target_embedding[i].detach().cpu() for i, info in enumerate(INFO_LIST[:NUM_SHORT_FIELDS])}

    for info, long_info in zip(INFO_LIST[NUM_SHORT_FIELDS:], long_info_list):
        long_target_embedding = bi_encoder.encode(word_segments(long_info), convert_to_tensor=True)
        # get average embedding
        if long_target_embedding.size(0) > 1:
            long_target_embedding = torch.mean(long_target_embedding, dim=0).unsqueeze(0)
        embedding_dict[f'{info}_embedding'] = long_target_embedding.detach().cpu()
    return embedding_dict


def sample_process(root_folder,gpu_ids, dev = False):
    """Worker: embed the trials and save them under root_folder. Every worker goes through all
    trials; in dev mode, trials that already have a pickle are skipped."""
    from sentence_transformers import SentenceTransformer, models

    # worker n (Process-n) uses gpu_ids[(n - 1) % len(gpu_ids)]
    process_id = int(get_context().current_process().name.split('-')[-1]) - 1
    device_id = gpu_ids[process_id % len(gpu_ids)]
    device = f'cuda:{device_id}'

    os.makedirs(root_folder, exist_ok=True)

    # Initialize the PubMedBERT model to obtain embeddings
    embeddings = models.Transformer(BI_ENCODER_MODEL).to(device)
    pooling = models.Pooling(embeddings.get_word_embedding_dimension()).to(device)
    bi_encoder = SentenceTransformer(modules=[embeddings, pooling], device=device)
    bi_encoder.max_seq_length = MAX_SEQ_LENGTH

    trial_info_path = root_folder.replace('trial_embeddings','trial_info.json')
    with open(trial_info_path, 'r') as f: #  read the trial info extracted from the CTTI data
        trial_info = json.load(f)

    print('Dividing into phases ===>')
    phase_trials = group_trials_by_phase(trial_info)

    # print the count of trials in each phase
    for phase in phase_trials:
        print(phase, len(phase_trials[phase]))
    phase_trials = create_passage(phase_trials)

    #extract embedding for each trial and save as a pickle file
    for target_phase in PHASE_GROUPS:
        print(f'Processing {target_phase} ')
        num = 0
        for study in tqdm(phase_trials[target_phase]):
            embedding_file = os.path.join(root_folder, study + '.pkl')
            if os.path.exists(embedding_file) and dev:
                continue
            embedding_dict = embed_trial(phase_trials[target_phase][study], bi_encoder)
            with open(embedding_file, 'wb') as f:
                pickle.dump(embedding_dict, f)
            num+=1
            if dev and num >= 100:
                break


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, default='', help='path to save the data')
    parser.add_argument('--dev', action='store_true', help='Run in development mode')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')
    parser.add_argument('--gpu_ids', type=str, default= '0,1', help='List of gpu ids to use')
    return parser


def main():
    args = build_parser().parse_args()

    set_start_method('spawn')
    root_folder = os.path.join(args.save_path,'clinical_trial_linkage/trial_embeddings') # < Path to save the embeddings >
    num_workers = args.num_workers # number of workers
    gpu_ids = args.gpu_ids.split(',') # list of gpu ids to use

    if not os.path.exists(root_folder):
        os.makedirs(root_folder)

    processes = []
    for i in range(num_workers):
        p = Process(target=sample_process, args=(root_folder,gpu_ids,args.dev))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("All Done!")


if __name__ == '__main__':
    main()
