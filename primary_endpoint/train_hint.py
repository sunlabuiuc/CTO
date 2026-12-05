"""Retrain HINT from scratch on a training file per phase and score other files with it.

Run from a checkout of the TOP repository (https://github.com/futianfan/clinical-trial-outcome-prediction), which has
HINT's code, data/ and save_model/admet_model.ckpt. The settings are those of the repository's learn_phase*.py scripts
(at commit 8dc0497): 5 epochs, batch size 32, learning rate 1e-3, 3e-4 and 1e-3 for Phases I, II and III, the
ADMET-pretrained molecule encoder loaded fresh for each phase, and the model after the last epoch. One run is one seed;
average the predictions of several seeds.

    cd clinical-trial-outcome-prediction
    python ../primary_endpoint/train_hint.py --train '../hint_endpoint/phase_{phase}_train.csv' \\
        --score '../hint_endpoint/fresh_phase_{phase}.csv' --seed 0 --save_path ../hint_preds/endpoint_s0.csv

HINT's own TOP training split is --train 'data/phase_{phase}_train.csv'. The criteria-embedding file in the
repository at that commit (data/sentence2embedding.pkl) is empty, so the criteria encoder sees zeros; pass the file
from criteria_embeddings.py with --embeddings to use real sentence vectors.
"""
import argparse
import csv
import os
import pickle
import sys
import time

LEARNING_RATE = {'I': 1e-3, 'II': 3e-4, 'III': 1e-3}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train', required=True, help='training CSV per phase, with {phase} for I, II or III')
    parser.add_argument('--score', nargs='+', required=True, help='CSVs to score per phase, with {phase}')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--embeddings', help='criteria sentence embeddings (criteria_embeddings.py)')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--save_path', required=True)
    args = parser.parse_args()

    sys.path.append('.')
    import torch
    torch.set_num_threads(args.threads)
    import HINT.protocol_encode as PE
    if args.embeddings:
        PE.load_sentence_2_vec = lambda: pickle.load(open(args.embeddings, 'rb'))
    import HINT.molecule_encode as ME
    featurize, memo = ME.smiles2mpnnfeature, {}
    ME.smiles2mpnnfeature = lambda s: memo[s] if s in memo else memo.setdefault(s, featurize(s))
    from HINT.dataloader import csv_three_feature_2_dataloader, sentence2vec
    from HINT.icdcode_encode import GRAM, build_icdcode2ancestor_dict
    from HINT.model import HINTModel
    from HINT.molecule_encode import MPNN
    from HINT.protocol_encode import Protocol_Embedding
    print(f'{len(sentence2vec)} criteria sentences have an embedding', flush=True)

    device = torch.device('cpu')
    icd = build_icdcode2ancestor_dict()
    out = []
    for phase in ['I', 'II', 'III']:
        start = time.time()
        torch.manual_seed(args.seed)
        train_path = args.train.format(phase=phase)
        with open(train_path, encoding='utf-8') as f:
            n_train = sum(1 for _ in csv.reader(f)) - 1
        if n_train < 2:
            print(phase, 'skipped: no training rows', flush=True)
            continue
        loader = csv_three_feature_2_dataloader(train_path, shuffle=True, batch_size=32)
        admet = torch.load('save_model/admet_model.ckpt', weights_only=False).to(device)
        admet.set_device(device)
        model = HINTModel(molecule_encoder=MPNN(mpnn_hidden_size=50, mpnn_depth=3, device=device),
                          disease_encoder=GRAM(embedding_dim=50, icdcode2ancestor=icd, device=device),
                          protocol_encoder=Protocol_Embedding(output_dim=50, highway_num=3, device=device),
                          device=device, global_embed_size=50, highway_num_layer=2,
                          prefix_name=f'endpoint_{phase}_s{args.seed}', gnn_hidden_size=50, epoch=5,
                          lr=LEARNING_RATE[phase], weight_decay=0)
        model.init_pretrain(admet)

        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE[phase], weight_decay=0)
        model.train()
        for epoch in range(model.epoch):
            total, n = 0.0, 0
            for nct_ids, labels, smiles, icdcodes, criteria in loader:
                loss = model.loss(model.forward(smiles, icdcodes, criteria).view(-1), labels.float())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total, n = total + loss.item() * len(nct_ids), n + len(nct_ids)
            print(f'{phase} epoch {epoch} train loss {total / n:.4f}', flush=True)

        model.eval()
        with torch.no_grad():
            for pattern in args.score:
                path = pattern.format(phase=phase)
                for nct_ids, labels, smiles, icdcodes, criteria in csv_three_feature_2_dataloader(
                        path, shuffle=False, batch_size=32):
                    prob = torch.sigmoid(model.forward(smiles, icdcodes, criteria).view(-1)).tolist()
                    out += [(n, phase, path, p) for n, p in zip(nct_ids, prob)]
        print(f'{phase}: {n_train} training rows, {time.time() - start:.0f}s', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    with open(args.save_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['nct_id', 'phase', 'file', 'prob'])
        w.writerows(out)


if __name__ == '__main__':
    main()
