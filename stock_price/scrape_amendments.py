"""Amendment counts labeling function.

For drug or biological trials started in the last `--years` years (and not terminated, withdrawn or
suspended), read each trial's version history from clinicaltrials.gov and record how often the registration
was amended.

The history is the JSON that the study page's history tab loads (HISTORY_PATH). That endpoint is not part of
the documented ClinicalTrials.gov API, and since September 2026 it answers 403 to clients that have not run
the site's own scripts, so the script still drives a headless Firefox: it opens the site once and then
requests each trial's history from inside that page.
"""
import pandas as pd
import time
import os
import json
import datetime
from tqdm import tqdm
import argparse

EXCLUDED_STATUSES = ['terminated', 'withdrawn', 'suspended', 'withheld', 'no longer available', 'temporarily not available']
SAVE_EVERY = 100  # write the partial results every this many trials
SITE_URL = 'https://clinicaltrials.gov/'
HISTORY_PATH = '/api/int/studies/{nct}?history=true'
PAGE_WAIT = 3  # seconds to let the site's scripts run after opening it
REQUEST_WAIT = 1  # seconds between history requests
UNPOSTED_RESULTS_EXTRA = 2  # added when a version that passed QC review has unposted results events

# Runs inside the page, so the request carries the cookies the site's scripts set.
FETCH_HISTORY_JS = """
const done = arguments[arguments.length - 1];
fetch(arguments[0], {headers: {Accept: 'application/json'}})
    .then(response => response.text().then(body => done({status: response.status, body: body})))
    .catch(error => done({status: 0, body: String(error)}));
"""


def select_studies(studies, interventions, years, current_year):
    """Drug or biological trials with a phase, not stopped early, started in or after current_year - years."""
    interventions = interventions[interventions['intervention_type'].str.lower().isin(['drug', 'biological'])]
    studies = studies[studies['nct_id'].isin(interventions['nct_id'])]

    studies = studies[~studies['overall_status'].str.lower().isin(EXCLUDED_STATUSES)]

    studies = studies.dropna(subset=['phase'])

    # select only trials with start date within the last `years` years
    studies['start_year'] = pd.to_datetime(studies['start_date'], errors='coerce').dt.year
    return studies[studies['start_year'] >= current_year - years]


def count_amendments(changes, as_of=None):
    """Amendment count from a trial's version history (the 'changes' list of the history JSON).

    The released counts were read from the history table between 7 December 2023 and 15 January 2024, when
    it numbered the versions from 0. They equal the number of versions minus one, plus UNPOSTED_RESULTS_EXTRA
    when a version that passed QC review carries unposted results events (results submitted but not posted).
    With as_of (YYYY-MM-DD), versions and events dated after that day are left out; as_of='2024-01-01'
    reproduces the released counts.
    """
    versions = [version for version in changes if as_of is None or version['date'] <= as_of]
    if not versions:
        raise ValueError(f'no version on or before {as_of}')
    unposted_results = any(as_of is None or event['date'] <= as_of
                           for version in versions if not version.get('reviewNotPassed')
                           for event in version.get('unpostedEvents', []))
    return len(versions) - 1 + UNPOSTED_RESULTS_EXTRA * unposted_results


def make_history_getter(driver):
    """get_history(nct) that requests a trial's history JSON from inside the clinicaltrials.gov page open in driver."""
    def get_history(nct):
        response = driver.execute_async_script(FETCH_HISTORY_JS, HISTORY_PATH.format(nct=nct))
        time.sleep(REQUEST_WAIT)
        if response['status'] != 200:
            raise RuntimeError(f"history request returned HTTP {response['status']}")
        return json.loads(response['body'])['history']['changes']
    return get_history


def scrape_amendment_counts(nct_ids, get_history, save_path, as_of=None):
    """Write [nct_id, amendment_count] rows to save_path; trials whose history fails are reported and skipped."""
    amendment_counts = []
    for i, nct in enumerate(tqdm(nct_ids)):
        try:
            amendment_counts.append([nct, count_amendments(get_history(nct), as_of)])

            if i % SAVE_EVERY == 0:
                out_df = pd.DataFrame(amendment_counts, columns=['nct_id', 'amendment_count'])
                out_df.to_csv(save_path, index=False)
        except Exception as e:
            print(f"Error for {nct}: {e}")

    out_df = pd.DataFrame(amendment_counts, columns=['nct_id', 'amendment_count'])
    out_df.to_csv(save_path, index=False)
    return out_df


def iso_date(text):
    """argparse type for a YYYY-MM-DD day."""
    return datetime.date.fromisoformat(text).isoformat()


def build_parser():
    parser = argparse.ArgumentParser(description='Scrape the number of protocol amendments of recent trials from clinicaltrials.gov.')
    parser.add_argument('--data_path', '--CTTI_PATH', dest='data_path', type=str, default='../CTTI/',
                        help='folder with the CTTI studies.txt and interventions.txt (--CTTI_PATH is the old name)')
    parser.add_argument('--SAVE_PATH', type=str, default='./amendment_counts.csv')
    parser.add_argument("--years", type=int, default=2, help="Number of years back to scrape amendments for")
    parser.add_argument('--as_of', type=iso_date, default=None,
                        help='count only versions dated on or before this day (YYYY-MM-DD); '
                             'default counts every version')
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
    try:
        driver.get(SITE_URL)
        time.sleep(PAGE_WAIT)
        scrape_amendment_counts(studies['nct_id'], make_history_getter(driver), args.SAVE_PATH, args.as_of)
    finally:
        driver.quit()
