"""Rebuild HINT's eligibility-criteria sentence embeddings.

The file HINT loads (data/sentence2embedding.pkl in the TOP repository, at commit 8dc0497) is empty, so the criteria
encoder sees zeros for every sentence. This rebuilds it as HINT's save_sentence_bert_dict_pkl does, with transformers
in place of the biobert_embedding package: split each trial's criteria with HINT's own split_protocol, and embed every
sentence with BioBERT v1.1 as the mean of its last-layer token vectors. Embed every file HINT will train on or score,
since a sentence without a vector is a zero vector.

    python primary_endpoint/criteria_embeddings.py --hint_repo clinical-trial-outcome-prediction \\
        --files 'clinical-trial-outcome-prediction/data/phase_*_*.csv' 'hint_endpoint/*.csv' \\
        --save_path sentence2embedding.pkl
"""
import argparse
import csv
import glob
import importlib.util
import os
import pickle
import time

MODEL = 'dmis-lab/biobert-v1.1'


def criteria_sentences(paths, split_protocol):
    sentences = set()
    csv.field_size_limit(10 ** 9)
    for path in paths:
        with open(path, encoding='utf-8') as f:
            for row in list(csv.reader(f))[1:]:
                parts = split_protocol(row[9])
                sentences.update(parts[0])
                sentences.update(parts[-1])
    return sorted(sentences)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hint_repo', required=True, help='checkout of the TOP repository')
    parser.add_argument('--files', nargs='+', required=True, help='HINT CSVs (globs allowed)')
    parser.add_argument('--save_path', required=True)
    parser.add_argument('--batch_size', type=int, default=256)
    args = parser.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = importlib.util.spec_from_file_location('protocol_encode',
                                                  os.path.join(args.hint_repo, 'HINT', 'protocol_encode.py'))
    protocol_encode = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol_encode)
    paths = sorted({p for pattern in args.files for p in glob.glob(pattern)})
    sentences = criteria_sentences(paths, protocol_encode.split_protocol)
    print(f'{len(sentences)} sentences in {len(paths)} files', flush=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    E = np.zeros((len(sentences), 768), np.float32)
    order = np.argsort([len(s) for s in sentences])  # similar lengths per batch, less padding
    start = time.time()
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16 if device == 'cuda' else torch.bfloat16,
                                         enabled=device == 'cuda'):
        for b in range(0, len(sentences), args.batch_size):
            idx = order[b:b + args.batch_size]
            enc = tokenizer([sentences[i] for i in idx], padding=True, truncation=True, max_length=512,
                            return_tensors='pt').to(device)
            hidden = model(**enc).last_hidden_state.float()
            mask = enc['attention_mask'].unsqueeze(-1).float()
            E[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
    assert np.isfinite(E).all()
    with open(args.save_path, 'wb') as f:
        pickle.dump({s: torch.from_numpy(E[i].copy()) for i, s in enumerate(sentences)}, f)
    print(f'{len(sentences)} vectors written in {time.time() - start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
