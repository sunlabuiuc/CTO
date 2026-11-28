#!/bin/bash
# BERT-embedding + MLP baseline with BioBERT and with PubMedBERT.
# Expects data/<model>_{train,valid,test}_embeddings.pkl next to this script; add
# --compute_embeddings (and --studies_csv) to build them. GPU 2 by default: GPU=0 bash run_bert.sh
cd "$(dirname "$0")"
GPU=${GPU:-2}

CUDA_VISIBLE_DEVICES=$GPU python biobert_trial_outcome.py --model=dmis-lab/biobert-base-cased-v1.2
CUDA_VISIBLE_DEVICES=$GPU python biobert_trial_outcome.py --model=microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract
