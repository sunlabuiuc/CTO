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
  - `--STOCK_PATH`: `stock_labels.csv` from the stocks stage (`stock_price/get_stocks.py`), one row per
    trial and sponsor with a ticker, with `nct_id` and `Slope`.
  - `--AMENDMENTS_PATH`: `amendment_counts.csv` from the amendments stage
    (`stock_price/scrape_amendments.py`), one row per trial, with `nct_id` and `amendment_count`.
- `--LABELS_AND_TICKERS_PATH`: the release route for the stock price and amendments functions. A CSV
  merged by hand with `nct_id`, `Slope` and `amendment_counts`, one row per trial and sponsor with a
  ticker; no script in this repository builds it. The released labels were built from it. Each of
  `--STOCK_PATH` and `--AMENDMENTS_PATH` replaces it for its own function, so with both given it is
  not read.
- `--CTO_GOLD_PATH` (required): the CTO gold labels (`nct_id`, `labels`, `phase`). These trials are
  left out of threshold tuning and are used to score the produced labels.

## Running

Tune the per-phase thresholds and label with a random forest, as the labels stage of `pipeline.sh`
does:

```bash
python labeling/lfs.py --get_thresholds=True --label_mode=RF \
    --data_path=CTTI/ --HINT_PATH=clinical-trial-outcome-prediction/data/ \
    --GPT_PATH=pubmed_gpt_outcomes.csv --LINKAGE_PATH=linkage_outcomes.csv \
    --STOCK_PATH=stock_labels.csv --AMENDMENTS_PATH=amendment_counts.csv \
    --STUDIES_WITH_NEWS_PATH=news_lfs.csv --CTO_GOLD_PATH=cto_gold_labels.csv \
    --LF_EACH_THRESH_PATH=lf_each_thresh.csv --save_path=out/
```

To reproduce the released labels, pass `--LABELS_AND_TICKERS_PATH=labels_and_tickers.csv` instead of
`--STOCK_PATH` and `--AMENDMENTS_PATH`. Rerun with another `--label_mode` and without
`--get_thresholds` to reuse the threshold table.

`--get_thresholds=True` writes `--LF_EACH_THRESH_PATH`: for each threshold labeling function, phase
and quantile from 0.05 to 0.95, its votes on the TOP trials, coverage, and accuracy and Cohen's kappa
against TOP. In DP mode each function then uses its most accurate quantile per phase (if that
accuracy is above 0.5); the other modes use the median.

Outputs in `--save_path` (alias `--SAVE_PATH`), where `<mode>` is `--label_mode` in lower case:

- `phase{1,2,3}_<mode>.csv`: the vote matrix of that phase's drug and biological trials (`nct_id`,
  one column per labeling function), then the label `pred` (0/1) and `pred_proba`.
- `combined_eval_<mode>.csv`: the CTO gold trials joined with their predictions.
- `run_config_<mode>.json`: the configuration that produced the labels, including the profile, the
  resolved value of every profile option, and the files the stock price and amendments functions read
  (`stock_path`, `amendments_path`; `labels_and_tickers_path` is null when neither read it).

The metrics against the CTO gold labels are printed per phase and overall.

## Stock price and amendment inputs

The two routes read the same stock slopes but can give different amendment votes.

The stock price function votes on the sign of each row's slope, so splitting the merged file into a
stocks-stage file with the same rows gives the same votes.

The amendments function compares each trial's count with a quantile taken over the rows of the file
it reads. The merged file repeats a trial once per sponsor with a ticker; the amendments stage lists
each trial once. The quantiles, and so the votes, can differ.

The repeated rows also reach the vote matrix. Merging a frame that lists a trial k times multiplies
that trial's rows by k, so on the release route a trial with k sponsor rows is multiplied by k for
the stock price function and by k again for the amendments function. The stage route repeats it only
for the stock price function, so the label model is fitted on a different set of rows.

We measured the difference on the release inputs. We split the released `labels_and_tickers.csv`
(19,884 rows; 18,839 trials with an amendment count, 763 of them on more than one row) into a stocks
file with the same rows and an amendments file with one row per trial, ran the release command (RF
with `--get_thresholds=True`, then DP) on both routes with `PYTHONHASHSEED=0`, and compared:

- Stock price votes: identical.
- Threshold table: the amendments quantiles agree at every grid point except 0.5, 0.55, 0.85, 0.9
  and 0.95, where the quantile over rows is one amendment higher (the median is 8 over rows and 7
  over trials). 57 of the 513 rows differ: every amendments row, since their vote counts change
  even where the threshold agrees. DP still picks the 0.05 quantile for amendments in every phase.
- RF, which uses the median: the amendments vote differs on 303, 288 and 184 trials in phases 1, 2
  and 3. No RF label changes. The per-trial `pred_proba` moves by up to 0.051.
- DP: the amendments votes are the same, but the vote matrices have fewer repeated rows (45,806
  instead of 46,286 in phase 1), and the label model fitted on them turns 14 phase-1 labels from
  failure to success, out of 117,069 trial labels over the three phases. The per-trial `pred_proba`
  moves by up to 0.022.
- Accuracy against the CTO gold labels: RF 0.9705 on the release route and 0.9709 on the stage
  route, DP 0.9210 and 0.9219.

This split isolates the counting effect. A real amendments stage run can differ more: it scrapes the
drug and biological trials started in the last `--years` years, not only trials whose sponsor has a
ticker, and reads each trial's version history on the day it runs unless `--as_of` fixes a date.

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

`release` reproduces the released labels. `v2` is a convenience bundle of the opt-in options the code
already offers, so they can be switched on together. It is not a validated label definition. It keeps
the released class balance because neither the code nor its comments define another.
`run_config_<mode>.json` records `profile`, the resolved values, and `profile_overrides`, the
options passed explicitly.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--data_path`, `--CTTI_PATH` | `../CTTI/` | AACT tables, with a trailing `/` |
| `--save_path`, `--SAVE_PATH` | `./` | output folder |
| `--STOCK_PATH` | none | stocks stage output; replaces `--LABELS_AND_TICKERS_PATH` for the stock price function |
| `--AMENDMENTS_PATH` | none | amendments stage output; replaces `--LABELS_AND_TICKERS_PATH` for the amendments function |
| `--label_mode` | `DP` | `DP` Snorkel label model; `DP_nohint` the same without the TOP columns; `MV` majority vote; `RF`, `SVM`, `LR` a classifier on the other votes, trained on the TOP votes |
| `--get_thresholds` | `False` | `True` recomputes `--LF_EACH_THRESH_PATH` before labeling |
| `--SKIP_LIST` | none | Python list literal of vote-matrix columns to leave out, e.g. `"['new_headlines']"` |
| `--profile` | `release` | defaults for the five options below |
| `--lf_duplication` | from `--profile` | `legacy` repeats the hint, status, gpt and linkage columns as released; `dedupe` keeps one column each |
| `--hint_splits` | from `--profile` | TOP splits the hint labeling function reads; `train,valid` holds TOP's test split out |
| `--lf_polarity` | from `--profile` | `legacy` lets unposted results, linkage `Recent trial` and GPT `Not sure` vote failure, as released; `abstain` makes them abstain |
| `--override_mode` | from `--profile` | `legacy` lets the status and p-value votes override the label model, as released; `vote` leaves them to the model |
| `--class_balance` | from `--profile` | success prior for DP modes, one value or one per phase |

The defaults reproduce the released labels. The vote-matrix rows follow the order of a Python set,
so set `PYTHONHASHSEED` to get the same row order, and the same RF predictions, on a rerun.

## Tests

```bash
pytest labeling/
```

The tests run offline on small synthetic copies of the input tables.
