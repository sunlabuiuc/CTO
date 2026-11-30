# News Headlines

`get_news.py` searches Google News for each trial through [SerpAPI](https://serpapi.com/) and turns the sentiment of the headlines into a weak label.

## Prerequisites

- The CTTI (AACT) flat files from the [AACT snapshots page](https://aact.ctti-clinicaltrials.org/snapshots) (free sign-in required). The script reads `studies.txt.zip` and `interventions.txt.zip` from the folder passed as `--data_path` (the old name `--CTTI_PATH` still works).
- A SerpAPI key for `get_news`, supplied through the `SERPAPI_API_KEY` environment variable. The script stops right away if it is not set.
- `pip install serpapi` for `get_news`, and `transformers` plus `torch` for `process_news`.

## 1. Scrape the news

For every completed phase 1, 2 or 3 drug or biological trial, the script searches Google News for `"<nct_id> clinical trial"` and saves the raw SerpAPI response to `<SAVE_NEWS_LOG_PATH>/<nct_id>.json`. Trials that already have a non-empty log are skipped, so an interrupted run can be restarted. This takes a long time and uses one SerpAPI search per trial.

```bash
export SERPAPI_API_KEY=<your key>
python news_headlines/get_news.py --mode=get_news --data_path=<ctti_dir> --SAVE_NEWS_LOG_PATH=./news_logs/
```

Each run covers half of the selected trials: the first half by default, the second half with `--continue_from_prev_log=True`. `--NCT_IDS_TO_PROCESS=<csv>` restricts the run to the trials listed in the `nct_id` column of a CSV file.

## 2. Score the headlines

`process_news` scores the title and snippet of every saved result with `--SENTIMENT_MODEL` (default `cardiffnlp/twitter-roberta-base-sentiment-latest`; the labels must be `positive`, `neutral` and `negative`). It writes one row per trial to `--SAVE_STUDY_NEWS_PATH` (default `./news_lfs.csv`): the scored results, the list of their sentiments, the majority sentiment (`mode`) and the vote `lf` (1 for positive or neutral, 0 for negative, -1 for trials without news).

```bash
python news_headlines/get_news.py --mode=process_news --SAVE_NEWS_LOG_PATH=./news_logs/ --SAVE_STUDY_NEWS_PATH=./news_lfs.csv
```

`labeling/lfs.py` reads this file through `--STUDIES_WITH_NEWS_PATH`. We share our scraped headlines on the Zenodo page.
