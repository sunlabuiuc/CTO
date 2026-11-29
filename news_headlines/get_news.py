"""News headlines labeling function.

Modes:
- get_news: search Google News (through SerpAPI) for "<nct_id> clinical trial" for each completed
  phase 1-3 drug or biological trial in the CTTI folder given by --data_path (old name --CTTI_PATH),
  and save each raw SerpAPI response to
  SAVE_NEWS_LOG_PATH/<nct_id>.json. Needs a SerpAPI key in the SERPAPI_API_KEY environment variable.
- process_news: score every saved headline (title + snippet) with a sentiment model and write one row
  per trial with the majority sentiment and its labeling-function vote to SAVE_STUDY_NEWS_PATH.
"""
import os
import json
import argparse
from collections import Counter

import pandas as pd
from tqdm import tqdm

MODES = ['get_news', 'process_news', 'correspond_news_and_studies']
# Majority headline sentiment -> labeling-function vote; anything else (e.g. no news) stays -1.
SENTIMENT_TO_LF = {'positive': 1, 'neutral': 1, 'negative': 0}


def serpapi_search(query):
    """One Google News search through SerpAPI; returns the raw response as a dict."""
    import serpapi
    client = serpapi.Client(api_key=os.getenv("SERPAPI_API_KEY"))
    results = client.search({
        'engine': 'google',
        "tbm": "nws",
        'q': query
    })
    return results.as_dict()


def select_studies(studies, interventions):
    """Keep completed phase 1, 2 or 3 trials that test a drug or biological."""
    interventions = interventions[interventions['intervention_type'].isin(['DRUG', 'BIOLOGICAL'])]
    studies = studies[studies['nct_id'].isin(interventions['nct_id'])]
    studies = studies[studies['overall_status']=='COMPLETED']
    studies = studies.dropna(subset=['phase'])
    return studies[studies['phase'].str.contains('1') | studies['phase'].str.contains('2') | studies['phase'].str.contains('3')]


def split_half(studies, second_half):
    """The first half of the studies, or the second half when second_half is set."""
    half = len(studies) // 2
    return studies.iloc[half:] if second_half else studies.iloc[:half]


def news_log_path(log_dir, nct_id):
    return os.path.join(log_dir, nct_id + ".json")


def scrape_news(nct_ids, log_dir, search=serpapi_search):
    """Search the news for each trial and save the raw response to <log_dir>/<nct_id>.json.

    Trials whose log already holds a non-empty response are skipped, so an interrupted run can be restarted.
    """
    for nct_id in tqdm(nct_ids):
        path = news_log_path(log_dir, nct_id)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                news = json.load(f)
            if len(news) > 0:
                print(f'Already scraped {nct_id}, skipping')
                continue

        news = search(f"{nct_id} clinical trial")
        if 'news_results' in news:
            print(f'Got {len(news["news_results"])} news for {nct_id}')

        with open(path, "w") as f:
            json.dump(news, f)


def add_sentiment(news_results, sentiment_task):
    """Label each news result in place with the sentiment of its title + snippet and the model's score."""
    for item in news_results:
        out = sentiment_task(item['title'] + ' ' + item['snippet'])
        item['sentiment'] = out[0]['label']
        item['sentiment_prob'] = out[0]['score']


def load_scored_news(log_dir, sentiment_task):
    """{nct_id: scored news results} for every log in log_dir that has a 'news_results' key."""
    news_dict = {}
    for file in tqdm(os.listdir(log_dir)):
        with open(os.path.join(log_dir, file)) as f:
            data = json.load(f)
        if 'news_results' in data.keys():
            add_sentiment(data['news_results'], sentiment_task)
            news_dict[file.replace('.json','')] = data['news_results']
    return news_dict


def build_news_lfs(news_dict):
    """One row per trial: its scored news results in columns 0..n-1, the list of their sentiments,
    the majority sentiment ('None' when there is no news; ties go to the first one seen) and the vote 'lf'."""
    news_df = pd.DataFrame.from_dict(news_dict, orient='index').reset_index().rename(columns={'index': 'nct_id'})
    news_cols = news_df.columns[1:]
    # trials with fewer results than the longest list are padded with None
    news_df['valid_sentiments'] = news_df.apply(lambda x: [x[i]['sentiment'] for i in news_cols if x[i] is not None], axis=1)
    news_df['mode'] = news_df['valid_sentiments'].apply(lambda x: Counter(x).most_common(1)[0][0] if len(x)>0 else 'None')

    news_df['lf'] = -1
    for sentiment, vote in SENTIMENT_TO_LF.items():
        news_df.loc[news_df['mode']==sentiment, 'lf'] = vote
    return news_df


def build_parser():
    parser = argparse.ArgumentParser(description='Scrape news headlines for clinical trials and turn their sentiment into a labeling function.')
    parser.add_argument('--mode', type=str, default='get_news', help='get_news or process_news (correspond_news_and_studies is no longer implemented)')
    parser.add_argument('--continue_from_prev_log', type=bool, default=False,
                        help='get_news only: scrape the second half of the selected trials instead of the first half')
    parser.add_argument('--data_path', '--CTTI_PATH', dest='data_path', type=str, default='../CTTI/',
                        help='folder with the CTTI studies.txt.zip and interventions.txt.zip (--CTTI_PATH is the old name)')
    parser.add_argument('--SENTIMENT_MODEL', type=str, default="cardiffnlp/twitter-roberta-base-sentiment-latest",
                        help='Hugging Face sentiment model; its labels must be positive / neutral / negative')
    parser.add_argument('--SAVE_NEWS_LOG_PATH', type=str, default='./news_logs/', help='folder for the per-trial SerpAPI responses')
    parser.add_argument('--SAVE_STUDY_NEWS_PATH', type=str, default='./news_lfs.csv', help='output CSV of process_news')
    parser.add_argument('--NCT_IDS_TO_PROCESS', type=str, default=None, help='optional CSV with an nct_id column to restrict get_news to')
    return parser


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()
    print(args)
    assert args.mode in MODES

    print(f'args.mode: {args.mode}')

    if args.mode == 'get_news': # warning: this will take a long time (multiple weeks)
        if not os.getenv("SERPAPI_API_KEY"):
            parser.error('get_news needs a SerpAPI key in the SERPAPI_API_KEY environment variable')

        print('Loading CTTI data')
        studies = pd.read_csv(os.path.join(args.data_path, 'studies.txt.zip'), sep='|', low_memory=False)
        interventions = pd.read_csv(os.path.join(args.data_path, 'interventions.txt.zip'), sep='|', low_memory=False)
        print('Loaded CTTI data')
        studies = select_studies(studies, interventions)

        if args.NCT_IDS_TO_PROCESS is not None:
            nct_ids_to_process = pd.read_csv(args.NCT_IDS_TO_PROCESS)
            studies = studies[studies['nct_id'].isin(nct_ids_to_process['nct_id'])]
        print(f'Processing {studies.shape[0]} studies')

        studies = split_half(studies, args.continue_from_prev_log)
        scrape_news(studies['nct_id'], args.SAVE_NEWS_LOG_PATH)

    elif args.mode == 'process_news':
        from transformers import pipeline
        sentiment_task = pipeline("sentiment-analysis", model=args.SENTIMENT_MODEL)

        news_df = build_news_lfs(load_scored_news(args.SAVE_NEWS_LOG_PATH, sentiment_task))
        print(news_df['lf'].value_counts())
        news_df.to_csv(args.SAVE_STUDY_NEWS_PATH, index=False)

    else:
        raise NotImplementedError('correspond_news_and_studies was removed together with the old GNews scraper')
