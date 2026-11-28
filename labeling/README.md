# Labeling CTO

`lfs.py` holds the labeling functions and the script that combines their votes into CTO's trial
outcome labels. Every labeling function returns, per trial, 1 (success), 0 (failure) or -1 (abstain).

## Inputs

- `--CTTI_PATH`: the AACT pipe-delimited tables (download from https://aact.ctti-clinicaltrials.org/download,
  or use the copy we provide with the released data). Give the directory with a trailing `/`.
- `--HINT_PATH`: the `data/` directory of the public [TOP](https://www.sciencedirect.com/science/article/pii/S2666389922000186) benchmark:
  ```bash
  git clone https://github.com/futianfan/clinical-trial-outcome-prediction
  ```
- Outputs of the other modules: `--GPT_PATH` (`llm_prediction_on_pubmed`), `--LINKAGE_PATH`
  (`clinical_trial_linkage`), `--LABELS_AND_TICKERS_PATH` (a CSV with `nct_id`, `Slope` and
  `amendment_counts`, from `stock_price`) and `--STUDIES_WITH_NEWS_PATH` (a CSV with `nct_id` and
  `lf`, from `news_headlines`).
- `--CTO_GOLD_PATH` (required): the CTO gold labels (`nct_id`, `labels`, `phase`). These trials are
  left out of threshold tuning and are used to score the produced labels.

## Running

Tune the per-phase thresholds and label with a random forest, as `update_labels.sh` does:

```bash
python labeling/lfs.py --get_thresholds=True --label_mode=RF \
    --CTTI_PATH=CTTI/ --HINT_PATH=clinical-trial-outcome-prediction/data/ \
    --GPT_PATH=pubmed_gpt_outcomes.csv --LINKAGE_PATH=linkage_outcomes.csv \
    --LABELS_AND_TICKERS_PATH=labels_and_tickers.csv --STUDIES_WITH_NEWS_PATH=news_lfs.csv \
    --CTO_GOLD_PATH=cto_gold_labels.csv --LF_EACH_THRESH_PATH=lf_each_thresh.csv --SAVE_PATH=out/
```

Rerun with another `--label_mode` and without `--get_thresholds` to reuse the threshold table.

`--get_thresholds=True` writes `--LF_EACH_THRESH_PATH`: for each threshold labeling function, phase
and quantile from 0.05 to 0.95, its votes on the TOP trials, coverage, and accuracy and Cohen's kappa
against TOP. In DP mode each function then uses its most accurate quantile per phase (if that
accuracy is above 0.5); the other modes use the median.

Outputs in `--SAVE_PATH`, where `<mode>` is `--label_mode` in lower case:

- `phase{1,2,3}_<mode>.csv`: the vote matrix of that phase's drug and biological trials (`nct_id`,
  one column per labeling function), then the label `pred` (0/1) and `pred_proba`.
- `combined_eval_<mode>.csv`: the CTO gold trials joined with their predictions.
- `run_config_<mode>.json`: the configuration that produced the labels.

The metrics against the CTO gold labels are printed per phase and overall.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--label_mode` | `DP` | `DP` Snorkel label model; `DP_nohint` the same without the TOP columns; `MV` majority vote; `RF`, `SVM`, `LR` a classifier on the other votes, trained on the TOP votes |
| `--get_thresholds` | `False` | `True` recomputes `--LF_EACH_THRESH_PATH` before labeling |
| `--SKIP_LIST` | none | Python list literal of vote-matrix columns to leave out, e.g. `"['new_headlines']"` |
| `--lf_duplication` | `legacy` | `legacy` repeats the hint, status, gpt and linkage columns as released; `dedupe` keeps one column each |
| `--hint_splits` | `train,valid,test` | TOP splits the hint labeling function reads; `train,valid` holds TOP's test split out |
| `--lf_polarity` | `legacy` | `legacy` lets unposted results, linkage `Recent trial` and GPT `Not sure` vote failure, as released; `abstain` makes them abstain |
| `--override_mode` | `legacy` | `legacy` lets the status and p-value votes override the label model, as released; `vote` leaves them to the model |
| `--class_balance` | `.4,.4,.4` | success prior for DP modes, one value or one per phase |

The defaults reproduce the released labels. The vote-matrix rows follow the order of a Python set,
so set `PYTHONHASHSEED` to get the same row order, and the same RF predictions, on a rerun.

## Tests

```bash
pytest labeling/
```

The tests run offline on small synthetic copies of the input tables.

## Notebooks

`create_labels.ipynb` and `hint_test.ipynb` are earlier exploratory notebooks (the first label
model, and text baselines on TOP). They predate the current `lfs.py` interface and do not run
against it as they stand.
