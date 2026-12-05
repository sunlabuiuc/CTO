# Primary-endpoint labels

This module labels trials by whether they met their primary endpoint, using the results they posted on
ClinicalTrials.gov, and trains outcome models on that label. It has the code for the label, the trial lists, a
registry model trained on TOP's label or on the endpoint label, HINT retrained on the endpoint label, and the
evaluation.

## The label

For each trial with posted results, take the first outcome listed as PRIMARY in the ClinicalTrials.gov v2 API
(`resultsSection.outcomeMeasuresModule`) that reports at least one analysis with a parseable p-value. The label is 1 if
the smallest p-value among that outcome's analyses is below 0.05 and 0 otherwise. A p-value written as `<0.001` is read
as just under 0.001. Trials that report no primary p-value, which includes many single-arm trials, get no label.

The label does not look at the direction of the effect, non-inferiority margins, or which outcome the sponsor meant as
primary when several are listed.

## Trial lists

`trials/` has the three sets used so far, fetched from ClinicalTrials.gov on 2026-10-30.

| File | Trials | What |
| --- | --- | --- |
| `endpoint_train.csv` | 5,112 | Training trials: TOP's training and validation trials, plus CTO trials outside TOP that started before 2014, that report a primary p-value. Columns `nct_id`, `p_value`, `label`, `results_first_submitted`. |
| `endpoint_dev.csv` | 3,271 | Development set: CTO trials outside TOP that started in 2014 or later, had posted results by the CTTI snapshot, and report a primary p-value. |
| `endpoint_fresh.csv` | 924 | Fresh set: Phase 1, 2 or 3 interventional drug or biologic trials whose results were first posted after 2024-10-02, the last results date in the CTTI snapshot, that started in 2014 or later, have a single phase and report a primary p-value. Trials in any TOP split, in CTO's human-labeled set, in the dev set or held out in earlier experiments are left out. |

The dev and fresh lists have `nct_id`, `phase` (I, II or III), `start`, `label` and `hint_readable` (1 if the trial
has the drug SMILES string and ICD code HINT needs, as built by `hint_inputs.py`). The fresh set's results did not
exist when the CTTI snapshot was taken, so no model trained on that snapshot could have seen them. TOP's test trials
are not used anywhere in this module.

To build a fresh set for a later date, or label another list of trials:

```bash
python primary_endpoint/endpoint_labels.py --results_posted_after 2026-10-30 \
    --exclude primary_endpoint/trials/endpoint_fresh.csv --records_path new_fresh_records.jsonl \
    --save_path new_fresh_trials.csv
python primary_endpoint/endpoint_labels.py --trials my_trials.csv --cache_dir ctgov_results/ --save_path my_labels.csv
```

## Running

Commands run from the repository root, as for the other modules. Inputs:

- `--hint_path`: the `data/` folder of the [TOP repository](https://github.com/futianfan/clinical-trial-outcome-prediction).
- `--data_path`: the CTTI (AACT) tables, as for `labeling/lfs.py`. Only `studies.txt` is read.
- `--cto_path`: a folder with the released `phase1_CTO_rf.csv`, `phase2_CTO_rf.csv` and `phase3_CTO_rf.csv` from
  [Hugging Face](https://huggingface.co/datasets/chufangao/CTO). Their votes give the earlier CTO trials a soft TOP
  label.
- `--records`: ClinicalTrials.gov v2 records, one JSON study per line. `--fetch_records` downloads any training or
  scored trial missing from the first file (about 55,000 trials the first time).

### Registry model

```bash
python primary_endpoint/registry_model.py --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \
    --cto_path cto/ --records records.jsonl --fetch_records \
    --endpoint_labels primary_endpoint/trials/endpoint_train.csv \
    --score primary_endpoint/trials/endpoint_fresh.csv primary_endpoint/trials/endpoint_dev.csv \
    --save_path registry_predictions.csv --n_jobs 8
```

Features come from each trial's registration only (`registry_features.py`): 78 numeric fields from the design, arms,
interventions, outcome counts and time frames, eligibility, sponsor and oversight, with no enrollment, status,
completion dates or results; and one score per free-text field (eligibility criteria, titles, primary and secondary
outcomes, summary, conditions, interventions, arm descriptions), each from a TF-IDF logistic regression fit
out-of-fold on the training rows. Records are the current version, so sentences with words like "terminated" or
"enrollment was closed" are dropped from the free text first. For TOP trials, two more text fields hold TOP's own
inputs (criteria, and drug, disease and ICD strings); for other trials they hold the registry equivalents.

Gradient-boosted trees (5 seeds averaged) take both. The output has two columns, one per training label:

- `top_label`: TOP's training and validation trials with TOP's label, plus the earlier CTO trials outside TOP with a
  soft label at weight 0.25. The soft label maps a trial's CTO votes (status, p-values, results reported, adverse
  events, sites and so on) to TOP's label and is fit on TOP's training and validation trials. Votes that describe
  later trials or the market (linkage, stock price, news, more recent update) are not used.
- `endpoint_label`: the same features and code, fit on the trials in `endpoint_train.csv`.

On one machine every run gives the same predictions. Between machines they shift slightly, because small
floating-point differences change some tree splits; on the fresh set, AUCs from a Mac and from Linux differ by up to
about 0.003.

### HINT on the endpoint label

```bash
# HINT's input files: endpoint-labeled training trials, and the trials to score
python primary_endpoint/hint_inputs.py train --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \
    --cto_path cto/ --records records.jsonl --endpoint_labels primary_endpoint/trials/endpoint_train.csv \
    --save_dir hint_endpoint/
python primary_endpoint/hint_inputs.py score --hint_path clinical-trial-outcome-prediction/data/ \
    --records records.jsonl --trials primary_endpoint/trials/endpoint_fresh.csv --name fresh --save_dir hint_endpoint/

# HINT's criteria embeddings (the released data/sentence2embedding.pkl is empty); a GPU helps
python primary_endpoint/criteria_embeddings.py --hint_repo clinical-trial-outcome-prediction \
    --files 'clinical-trial-outcome-prediction/data/phase_*_*.csv' 'hint_endpoint/*.csv' \
    --save_path sentence2embedding.pkl

# retrain HINT from scratch, once per seed, on the endpoint label and on TOP's label
cd clinical-trial-outcome-prediction
for seed in 0 1 2; do
  python ../primary_endpoint/train_hint.py --train '../hint_endpoint/phase_{phase}_train.csv' \
      --score '../hint_endpoint/fresh_phase_{phase}.csv' --embeddings ../sentence2embedding.pkl \
      --seed $seed --save_path ../hint_preds/endpoint_s$seed.csv
  python ../primary_endpoint/train_hint.py --train 'data/phase_{phase}_train.csv' \
      --score '../hint_endpoint/fresh_phase_{phase}.csv' --embeddings ../sentence2embedding.pkl \
      --seed $seed --save_path ../hint_preds/top_s$seed.csv
done
```

`hint_inputs.py` keeps TOP's own rows for TOP trials and builds the others from their records: drug SMILES strings
from PubChem (cached in `pubchem_smiles.json`), ICD codes by exact disease-name match against the pairs in TOP's
files, and the eligibility text. `train_hint.py` uses the per-phase settings of the TOP repository's
`learn_phase*.py` (at commit 8dc0497) and runs on CPU. Predictions vary between seeds and machines, so average at
least three seeds and compare HINT runs made on the same machine.

### Evaluation

```bash
python primary_endpoint/evaluate_endpoint.py --labels primary_endpoint/trials/endpoint_fresh.csv \
    --predictions registry_predictions.csv \
    --hint hint_endpoint='hint_preds/endpoint_s*.csv' hint_top='hint_preds/top_s*.csv' \
    --compare top_label:endpoint_label hint_endpoint:endpoint_label hint_top:endpoint_label
```

Each `a:b` pair reports ROC-AUC of both models and AUC(b) - AUC(a) with a 95% interval from 2,000 paired bootstrap
resamples of trials, on the trials both models scored (so a comparison with HINT covers the HINT-readable trials),
for all trials and for each phase with at least 30 trials.

## Tests

```bash
pytest primary_endpoint
```

The tests run offline on small synthetic records.
