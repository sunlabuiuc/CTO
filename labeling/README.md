# Labeling CTO

`lfs.py` holds the labeling functions and the script that combines their votes into CTO's trial
outcome labels. Every labeling function returns, per trial, 1 (success), 0 (failure) or -1 (abstain).

## Inputs

- `--data_path` (alias `--CTTI_PATH`): the AACT pipe-delimited tables (download a snapshot from
  https://aact.ctti-clinicaltrials.org/snapshots, which needs a free sign-in, or use the copy we
  provide with the released data). Give the directory with a trailing `/`.
- `--HINT_PATH`: the TOP/HINT labels, `phase_{I,II,III}_{train,valid,test}.csv`. They are the `data/`
  folder of the [TOP repository](https://github.com/futianfan/clinical-trial-outcome-prediction), the
  public benchmark of the [TOP paper](https://www.sciencedirect.com/science/article/pii/S2666389922000186):
  ```bash
  git clone https://github.com/futianfan/clinical-trial-outcome-prediction
  # then pass --HINT_PATH=clinical-trial-outcome-prediction/data/
  ```
- Outputs of the other stages (see `pipeline.sh`):
  - `--GPT_PATH`: the PubMed LLM predictions (`llm_prediction_on_pubmed`).
  - `--LINKAGE_PATH`: the trial linkage outcomes (`clinical_trial_linkage`).
  - `--STUDIES_WITH_NEWS_PATH`: `news_headlines/news_lfs.csv` from the news stage, with `nct_id` and `lf`.
  - `--STOCK_PATH` (alias `--LABELS_AND_TICKERS_PATH`): a CSV with `nct_id` and `Slope`, one row per
    trial and sponsor with a ticker. Either `stock_labels.csv` from the stocks stage
    (`stock_price/get_stocks.py`) or the released `labels_and_tickers.csv`, the hand-merged file the
    released labels took their stock slopes from; no script in this repository builds that file.
- `--CTO_GOLD_PATH` (required): the CTO gold labels (`nct_id`, `labels`, `phase`). These trials are
  left out of threshold tuning and are used to score the produced labels.

## Running

Tune the per-phase thresholds and label with a random forest, as the labels stage of `pipeline.sh`
does:

```bash
python labeling/lfs.py --get_thresholds=True --label_mode=RF \
    --data_path=CTTI/ --HINT_PATH=clinical-trial-outcome-prediction/data/ \
    --GPT_PATH=pubmed_gpt_outcomes.csv --LINKAGE_PATH=linkage_outcomes.csv \
    --STOCK_PATH=stock_labels.csv --STUDIES_WITH_NEWS_PATH=news_lfs.csv \
    --CTO_GOLD_PATH=cto_gold_labels.csv \
    --LF_EACH_THRESH_PATH=lf_each_thresh.csv --save_path=out/
```

Rerun with another `--label_mode` and without `--get_thresholds` to reuse the threshold table. A
threshold table written before the amendments labeling function was removed, such as the released
`lf_each_thresh.csv`, has rows for it and is refused; rebuild it with `--get_thresholds=True`.

`--get_thresholds=True` writes `--LF_EACH_THRESH_PATH`: for each threshold labeling function, phase
and quantile from 0.05 to 0.95, its votes on the TOP trials, coverage, and accuracy and Cohen's kappa
against TOP. In DP mode each function then uses its most accurate quantile per phase (if that
accuracy is above 0.5); the other modes use the median.

Outputs in `--save_path` (alias `--SAVE_PATH`), where `<mode>` is `--label_mode` in lower case:

- `phase{1,2,3}_<mode>.csv`: the vote matrix of that phase's drug and biological trials (`nct_id`,
  one column per labeling function), then the label `pred` (0/1) and `pred_proba`.
- `combined_eval_<mode>.csv`: the CTO gold trials joined with their predictions.
- `run_config_<mode>.json`: the configuration that produced the labels, including the profile, the
  resolved value of every profile option, and every input path (the stock file as `stock_path`).

The metrics against the CTO gold labels are printed per phase and overall.

## Difference from the released labels

The released labels also used a labeling function on the number of protocol amendments, with a
tuned quantile threshold like the CTTI count functions. It was removed because its source, the
version history of each trial on ClinicalTrials.gov, can only be scraped with a browser, and the
AACT export has no copy of it. Current runs therefore differ from the release by that labeling
function; every other labeling function and every default is unchanged.

On the inputs of the released run (with `PYTHONHASHSEED=0`), the change leaves every RF label as
released. DP changes 431 of the 41,504 phase 1 labels (380 to failure, 51 to success) and no phase 2
or phase 3 label. Accuracy against the CTO gold labels, per trial: RF 0.9706 in the release and now,
DP 0.9185 in the release and 0.9167 now. The released `labels_and_tickers.csv` and a stocks-stage
file with the same rows give byte-identical outputs.

## Profiles

`--profile` sets the defaults of the five options that change labels. A flag passed explicitly
overrides its profile value.

| Option | `release` (default) | `v2` |
|---|---|---|
| `--lf_duplication` | `legacy` | `dedupe` |
| `--lf_polarity` | `legacy` | `abstain` |
| `--override_mode` | `legacy` | `vote` |
| `--hint_splits` | `train,valid,test` | `train,valid` |
| `--class_balance` | `.4,.4,.4` | `.4,.4,.4` |

`release` is the released setting of each option. `v2` is a convenience bundle of the opt-in options the code
already offers, so they can be switched on together. It is not a validated label definition. It keeps
the released class balance because neither the code nor its comments define another.
`run_config_<mode>.json` records `profile`, the resolved values, and `profile_overrides`, the
options passed explicitly.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--data_path`, `--CTTI_PATH` | `../CTTI/` | AACT tables, with a trailing `/` |
| `--save_path`, `--SAVE_PATH` | `./` | output folder |
| `--STOCK_PATH`, `--LABELS_AND_TICKERS_PATH` | `../stock_price/stock_labels.csv` | stock slopes (`nct_id`, `Slope`) for the stock price function |
| `--label_mode` | `DP` | `DP` Snorkel label model; `DP_nohint` the same without the TOP columns; `MV` majority vote; `RF`, `SVM`, `LR` a classifier on the other votes, trained on the TOP votes |
| `--get_thresholds` | `False` | `True` recomputes `--LF_EACH_THRESH_PATH` before labeling |
| `--SKIP_LIST` | none | Python list literal of vote-matrix columns to leave out, e.g. `"['new_headlines']"` |
| `--profile` | `release` | defaults for the five options below |
| `--lf_duplication` | from `--profile` | `legacy` repeats the hint, status, gpt and linkage columns as released; `dedupe` keeps one column each |
| `--hint_splits` | from `--profile` | TOP splits the hint labeling function reads; `train,valid` holds TOP's test split out |
| `--lf_polarity` | from `--profile` | `legacy` lets unposted results, linkage `Recent trial` and GPT `Not sure` vote failure, as released; `abstain` makes them abstain |
| `--override_mode` | from `--profile` | `legacy` lets the status and p-value votes override the label model, as released; `vote` leaves them to the model |
| `--class_balance` | from `--profile` | success prior for DP modes, one value or one per phase |

The defaults are the released settings; the labels differ from the release only by the removed
amendments labeling function (see above). The vote-matrix rows follow the order of a Python set, so
set `PYTHONHASHSEED` to get the same row order, and the same RF predictions, on a rerun.

## Tests

```bash
pytest labeling/
```

The tests run offline on small synthetic copies of the input tables.
