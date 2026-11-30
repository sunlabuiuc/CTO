# Clinical Trial Linkage Generation

![trial_linkage_algorithm.png](trial_linkage_algorithm.png)

Every script takes `--save_path`, the root data folder, and reads and writes fixed paths under it
(`pipeline.sh` at the repository root runs them in order):

```
<save_path>/
  FDA/FDA_new/products.txt                        Orange Book
  drug_bank/                                      NDC directory, DrugBank dump, drug_mapping.json
  clinical_trial_linkage/trial_info.json          step 1
  clinical_trial_linkage/trial_embeddings/        step 2, one <nct_id>.pkl per trial
  clinical_trial_linkage/trial_linkages/          step 3, one folder per target phase
  clinical_trial_linkage/trial_linkages/outcome_labels/   steps 4 and 5
```

## Prerequisites

- The CTTI (AACT) pipe-delimited export. `download_ctti.py` at the repository root downloads the newest snapshot through the AACT API; it needs an API key from a free account at https://aact.ctti-clinicaltrials.org in `AACT_API_KEY` (or a snapshot link passed with `--url`). Its folder is `--data_path` below.
- The FDA Orange Book and the openFDA [NDC directory](https://open.fda.gov/data/downloads/): `python download_data.py --save_path $SAVE_PATH` downloads the current edition of both. The released dataset used the April 2024 Orange Book, so a later edition can match more approvals in step 5. See the [Orange Book data files](https://www.fda.gov/drugs/drug-approvals-and-databases/orange-book-data-files) for details.
- The drug name mapping `drug_mapping.json` provided here; copy it to `<save_path>/drug_bank/` (`pipeline.sh` does this when there is no DrugBank dump). To rebuild it, save the [DrugBank](https://go.drugbank.com/releases/latest) full database (account needed) as `<save_path>/drug_bank/drugbank_all_full_database.xml.zip` and run:

```bash
python process_drugbank.py --save_path $SAVE_PATH
python create_drug_mapping.py --save_path $SAVE_PATH
```

## 1. Extract trial info

```bash
python extract_trial_info.py --data_path $DATA_PATH --save_path $SAVE_PATH
```

## 2. Embed the trials (GPU)

PubMedBERT embeddings of each trial's conditions, interventions, title, sponsor, summary and eligibility.

```bash
python get_embedding_for_trial_linkage.py --save_path $SAVE_PATH --num_workers 2 --gpu_ids 0,1
```

## 3. Link trials across phases (GPU)

Each trial of the target phase is linked back to its most similar trials of the preceding phases (embedding similarity, reranked with a cross-encoder). Run it for each target phase, using the lowercase phase labels of `trial_info.json` (the default `--target_phase` matches no trial):

```bash
for phase in phase4 phase3 phase2/phase3 phase2; do
    python create_trial_linkage.py --save_path $SAVE_PATH --target_phase $phase --num_workers 1 --gpu_ids 0
done
```

## 4. Extract outcome labels

```bash
python extract_outcome_from_trial_linkage.py --save_path $SAVE_PATH --as_of_date 2024-04-30
```

`--as_of_date` defaults to today; pass it for a reproducible release, it is recorded in the output. `--censoring_window per_phase` replaces the six-month window with the per-phase medians and must be paired with `labeling/lfs.py --lf_polarity abstain`. Writes `outcome_labels/Merged_(ALL)_trial_linkage_outcome_df.csv`.

## 5. FDA approval matching (GPU)

Matches Orange Book approvals to Phase 3 and Phase 2/Phase 3 trials and relabels the matched trials as successes.

```bash
python match_fda_approvals.py --save_path $SAVE_PATH
```

The final labels are written to `<save_path>/clinical_trial_linkage/trial_linkages/outcome_labels/Merged_all_trial_linkage_outcome_df__FDA_updated.csv`. Its `approval_evidence_censored` column flags trials that completed within `--approval_lag_allowance_days` (default 534) of the Orange Book snapshot, for which no approval could have appeared yet; it changes no label.

## Evaluation against TOP

```bash
python evaluate_top.py --trial_outcome_path $SAVE_PATH/clinical_trial_linkage/trial_linkages --top_data_path <TOP data folder>
```

It reads `outcome_labels/Merged_(ALL)_trial_linkage_outcome_df_FDA_updated.csv` (the name of the released label file) and writes the metrics to `./results/`.

## Tests

```bash
pytest clinical_trial_linkage
```
