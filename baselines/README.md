# Baselines

Outcome-prediction baselines. Run each script from this folder; `--help` lists every flag.

1. **TF-IDF + SVM, XGBoost, MLP, RF, LR** (`baselines.py`). Trains on train+valid and prints
   bootstrapped F1, PR-AUC and ROC-AUC per phase for one split:
   ```bash
   python baselines.py --run comparison_with_TOP   # or TOP, pre2020, post2020
   ```
   The split files are read from `./test_train_spit_comparison_with_TOP.zip`, `./CTOD_splits.zip`
   or the TOP repo's `./clinical-trial-outcome-prediction/data/`; `--comparison_zip`,
   `--splits_zip` and `--top_data_path` point elsewhere.

2. **BioBERT / PubMedBERT embeddings + MLP** (`biobert_trial_outcome.py`, both models via `run_bert.sh`):
   ```bash
   python biobert_trial_outcome.py --model dmis-lab/biobert-base-cased-v1.2
   python biobert_trial_outcome.py --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract
   ```
   Reads cached embeddings from `data/<model>_{train,valid,test}_embeddings.pkl` and writes
   `data/<model>_test_predictions.csv`. Add `--compute_embeddings --studies_csv <csv>` to build the
   cache first (trials before 2022 train, later trials test).

3. **SPOT** (`run_spot.py`). Needs [PyTrial](https://github.com/RyanWangZf/PyTrial) cloned into
   `baselines/PyTrial`, plus `pip install torchmetrics lightning`. Trains on the HINT train/valid splits and tests on the TOP test split:
   ```bash
   python run_spot.py --train_csv HINT_train.csv --valid_csv HINT_valid.csv --test_csv TOP_test.csv \
       --dates_csv submitted_dates.csv --titles_csv titles.csv --output_dir spot_output/
   ```

Tests: `pytest baselines` (offline; the torch-dependent tests are skipped without torch).
