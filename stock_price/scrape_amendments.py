"""Amendment counts labeling function.

For drug or biological trials started in the last `--years` years (and not terminated, withdrawn or
suspended), read the version history tab on clinicaltrials.gov with a headless Firefox and record the
number of the latest version, i.e. how often the registration was amended.
"""
import pandas as pd
import time
import os
from tqdm import tqdm
from io import StringIO
import argparse

EXCLUDED_STATUSES = ['terminated', 'withdrawn', 'suspended', 'withheld', 'no longer available', 'temporarily not available']
SAVE_EVERY = 100  # write the partial results every this many trials


def select_studies(studies, interventions, years, current_year):
    """Drug or biological trials with a phase, not stopped early, started in or after current_year - years."""
    interventions = interventions[interventions['intervention_type'].str.lower().isin(['drug', 'biological'])]
    studies = studies[studies['nct_id'].isin(interventions['nct_id'])]

    studies = studies[~studies['overall_status'].str.lower().isin(EXCLUDED_STATUSES)]

    studies = studies.dropna(subset=['phase'])

    # select only trials with start date within the last `years` years
    studies['start_year'] = pd.to_datetime(studies['start_date'], errors='coerce').dt.year
    return studies[studies['start_year'] >= current_year - years]


def parse_latest_version(card_html):
    """Version number in the second-to-last row of the history table in the study's 'card-content' HTML."""
    versions_df = pd.read_html(StringIO(card_html))[0]
    return versions_df['Version'].iloc[-2]


def scrape_amendment_counts(nct_ids, get_card_html, save_path):
    """Write [nct_id, amendment_count] rows to save_path; trials whose page fails are reported and skipped."""
    amendment_counts = []
    for i, nct in enumerate(tqdm(nct_ids)):
        try:
            latest_version = parse_latest_version(get_card_html(nct))

            amendment_counts.append([nct, latest_version])

            if i % SAVE_EVERY == 0:
                out_df = pd.DataFrame(amendment_counts, columns=['nct_id', 'amendment_count'])
                out_df.to_csv(save_path, index=False)
        except Exception as e:
            print(f"Error for {nct}: {e}")

    out_df = pd.DataFrame(amendment_counts, columns=['nct_id', 'amendment_count'])
    out_df.to_csv(save_path, index=False)
    return out_df


def build_parser():
    parser = argparse.ArgumentParser(description='Scrape the number of protocol amendments of recent trials from clinicaltrials.gov.')
    parser.add_argument('--data_path', '--CTTI_PATH', dest='data_path', type=str, default='../CTTI/',
                        help='folder with the CTTI studies.txt and interventions.txt (--CTTI_PATH is the old name)')
    parser.add_argument('--SAVE_PATH', type=str, default='./amendment_counts.csv')
    parser.add_argument("--years", type=int, default=2, help="Number of years back to scrape amendments for")
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    from selenium import webdriver
    from selenium.webdriver.firefox.options import Options

    studies = pd.read_csv(os.path.join(args.data_path, 'studies.txt'), sep='|')
    interventions = pd.read_csv(os.path.join(args.data_path, 'interventions.txt'), sep='|')
    studies = select_studies(studies, interventions, args.years, time.localtime().tm_year)

    firefox_options = Options()
    firefox_options.add_argument("--headless") #FOR DEBUG COMMENT OUT SO YOU CAN SEE WHAT YOU'RE DOING
    driver = webdriver.Firefox(options=firefox_options)

    def get_card_html(nct):
        driver.get(f'https://clinicaltrials.gov/study/{nct}?tab=history')
        time.sleep(1)  # let the history table render
        return driver.find_element("class name","card-content").get_attribute('innerHTML')

    scrape_amendment_counts(studies['nct_id'], get_card_html, args.SAVE_PATH)
