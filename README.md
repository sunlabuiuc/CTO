<p align="center"><img src="./CTO.png"/></p>

# CTO

Code for Automatically Labeling Clinical Trial Outcomes: A Large-Scale Benchmark for Drug Development

[Paper Link (Arxiv): Automatically Labeling Clinical Trial Outcomes: A Large-Scale Benchmark for Drug Development](https://arxiv.org/abs/2406.10292)

[![Dataset Link](https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-md.svg)](https://huggingface.co/datasets/chufangao/CTO)

Please see [Tutorials](./tutorials) if you want to play around with CTO as soon as possible. **This includes off-the-shelf Google Colab notebooks!**

## Modules for weakly supervised labeling functions

Each module below turns one data source into weak trial outcome labels, called labeling functions (LFs). The `labeling` module combines them into the CTO labels.

- **[llm_prediction_on_pubmed](./llm_prediction_on_pubmed)** predicts outcomes from PubMed abstracts. For each drug or biological trial it downloads the abstracts that ClinicalTrials.gov references for the trial and, optionally, the top PubMed search hits for its NCT ID. It keeps the derived, results and search-result abstracts published no later than five years after completion, and selects the two whose titles are closest to the official trial title by PubMedBERT embedding similarity. An LLM then summarizes the two abstracts and predicts success, failure or unsure. The released labels came from gpt-3.5-turbo. The code now defaults to a local model served by vLLM (`Qwen/Qwen3.8-27B`), with the OpenAI API as an option. The prompt is in `get_llm_predictions.py`.

- **[clinical_trial_linkage](./clinical_trial_linkage)** links each trial to its likely predecessor trials in earlier phases. Candidates share an intervention type and a generic drug name with the later trial and completed before it started. They are ranked by PubMedBERT embedding similarity and reranked with a cross-encoder. A trial linked to a next-phase trial with a positive cross-encoder score is labeled a success, and a trial with no link a failure, unless it completed within six months of the as-of date. Phase 3 and Phase 2/Phase 3 trials are then matched to FDA Orange Book approvals, and the matched trials are relabeled as successes.

- **[news_headlines](./news_headlines)** searches Google News through SerpAPI for `"<nct_id> clinical trial"`, for every completed Phase 1, 2 or 3 drug or biological trial. It scores the title and snippet of each result with the sentiment model `cardiffnlp/twitter-roberta-base-sentiment-latest` and takes the most common sentiment per trial. A positive or neutral majority votes success, a negative one votes failure, and trials without news abstain.

- **[stock_price](./stock_price)** uses the sponsor's stock price after trial completion. It downloads the daily price history of every sponsor listed in a tickers file from Yahoo Finance. For each trial of those sponsors it computes the 5-day simple moving average (SMA) of the closing price and the slope of that SMA over the 7 trading days after the completion date. A positive slope votes success, and a zero or negative slope votes failure. The folder also holds `scrape_amendments.py`, which counts how often recent trials amended their ClinicalTrials.gov registration, for the amendments LF.

- **[labeling](./labeling)** combines the votes of the modules above with LFs that `lfs.py` computes from the ClinicalTrials.gov tables of the CTTI (AACT) export, such as trial status, primary-endpoint p-values, results reporting, and the numbers of sites, patients and adverse events. For the LFs that compare a trial's number with a quantile across trials, it scores quantiles from 0.05 to 0.95 per phase (1, 2 and 3) against the labels of the [TOP](https://github.com/futianfan/clinical-trial-outcome-prediction) benchmark (all three TOP splits by default) and keeps the LFs whose best accuracy is above 0.5. `--label_mode DP` uses each kept LF's most accurate quantile, and the other modes use the median. The released labels come from `--label_mode RF`: a random forest trained on the TOP labels with the other votes as features. By default, the trial status vote and then a significant primary-endpoint p-value take precedence over the model's prediction. A Snorkel label model, majority vote, SVM and logistic regression are also available.

## Running the pipeline

`pipeline.sh` runs any subset of the stages in order. It is configured through environment variables, and API keys are read from the environment only.

```bash
./pipeline.sh                                    # list stages and variables
export AACT_API_KEY=...                          # from a free account at aact.ctti-clinicaltrials.org
SAVE_PATH=/data/cto ./pipeline.sh download       # newest CTTI snapshot, saved as /data/cto/CTTI_new.zip
DATA_PATH=/data/ctti SAVE_PATH=/data/cto ./pipeline.sh linkage
git clone https://github.com/futianfan/clinical-trial-outcome-prediction   # TOP labels, for HINT_PATH
# labels from the earlier stages' outputs under SAVE_PATH
DATA_PATH=/data/ctti SAVE_PATH=/data/cto HINT_PATH=clinical-trial-outcome-prediction/data/ \
  CTO_GOLD_PATH=cto_gold_labels.csv LABEL_MODES="RF DP" ./pipeline.sh labels
# the release route: stock slopes and amendment counts from the hand-merged file
DATA_PATH=/data/ctti SAVE_PATH=/data/cto HINT_PATH=clinical-trial-outcome-prediction/data/ \
  CTO_GOLD_PATH=cto_gold_labels.csv LABELS_AND_TICKERS_PATH=labels_and_tickers.csv ./pipeline.sh labels
```

The labels stage reads the pubmed, linkage, news, stocks and amendments outputs under `SAVE_PATH`; `GPT_PATH`, `LINKAGE_PATH` and `STUDIES_WITH_NEWS_PATH` point it elsewhere. Setting `LABELS_AND_TICKERS_PATH` replaces the stocks and amendments outputs with the hand-merged file the released labels were built from. The two routes can give different amendments votes, as [labeling/README.md](./labeling/README.md) explains. `PROFILE` (default `release`) is passed to `lfs.py --profile`.

With no flags, every script reproduces the released labels, and the labels stage does so on the release route. Options that change labels (for example `PROFILE=v2`, `lfs.py --lf_polarity abstain` or `extract_outcome_from_trial_linkage.py --censoring_window per_phase`) are opt-in and recorded in `run_config_<mode>.json` next to the labels.

## Tests

The tests run offline on small synthetic inputs, without GPUs, API keys or the full data.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # snorkel needs torch
pip install -r requirements-test.txt
ruff check . && pytest
```

## Reference
```bash
@article{gao2024automatically,
  title={Automatically Labeling Clinical Trial Outcomes: A Large-Scale Benchmark for Drug Development},
  author={Gao, Chufan and Pradeepkumar, Jathurshan and Das, Trisha and Thati, Shivashankar and Sun, Jimeng},
  journal={arXiv preprint arXiv:2406.10292},
  year={2024}
}
```    
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)

[DOI: 10.57967/hf/4597](https://doi.org/10.57967/hf/4597)


### Authors

- [@chufangao](https://www.github.com/chufangao)
- [@Jathurshan0330](https://www.github.com/Jathurshan0330)
- [@trishad2](https://www.github.com/trishad2)

### Special Thanks

A huge thanks to [SerpApi](https://serpapi.com/) for their powerful search API--an invaluable resource for scalably gathering clinical trial news, making our research faster and more efficient. Specifically, we used SerpAPI to search more than 80,000 clinical trials using their Google search API.
