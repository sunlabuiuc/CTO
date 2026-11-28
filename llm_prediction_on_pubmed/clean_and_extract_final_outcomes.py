import json
import os
import pandas as pd
from tqdm import tqdm
import argparse

# Raw LLM outcome strings -> the outcome names written to pubmed_gpt_outcomes.csv (anything else -> NaN).
OUTCOME_NAMES = {'unsure': 'Not sure', 'Unsure': 'Not sure', 'success': 'Success', 'Success': 'Success',
                 'partial success': 'Success', 'Fail': 'Failure', 'fail': 'Failure', 'failure': 'Failure'}


def outcome_from_text(text):
    '''Pull the "outcome" value out of an LLM reply that was saved as text because it was not valid JSON.'''
    return text.split(""""outcome":""")[-1].split(',')[0].split('"')[1].split('"')[0]


def main(gpt_decisions_path,top_2_pubmed_path):
    # get top 2 pubmed abstracts used
    top2_pubmed_pd = pd.read_csv(top_2_pubmed_path)

    # for each trial in the pubmed pd, extract trial outcome from json file
    # concat trial outcome to pubmed pd
    # save to new csv
    # create a new dataframe with trial nct ids and outcomes
    gpt_trial_outcomes = pd.DataFrame(columns=['nct_id', 'outcome'])

    for trial in tqdm(top2_pubmed_pd['nct_id'].values):
        if os.path.exists(os.path.join(gpt_decisions_path,f'{trial}_gpt_response.json')):
            with open(os.path.join(gpt_decisions_path,f'{trial}_gpt_response.json'), 'r') as f:
                json_data = json.load(f)

            # extract trial outcome
            trial_outcome = json_data['outcome']
            
            # add to gpt_trial_outcomes using concat
            gpt_trial_outcomes = pd.concat([gpt_trial_outcomes, pd.DataFrame({'nct_id': [trial], 'outcome': [trial_outcome]})])
            
        elif os.path.exists(os.path.join(gpt_decisions_path,f'{trial}_gpt_response.txt')):  
            with open(os.path.join(gpt_decisions_path,f'{trial}_gpt_response.txt'), 'r') as f:
                trial_outcome = outcome_from_text(f.read())

            # add to gpt_trial_outcomes using concat
            gpt_trial_outcomes = pd.concat([gpt_trial_outcomes, pd.DataFrame({'nct_id': [trial], 'outcome': [trial_outcome]})])

    # get common nct_ids in top2_pubmed_pd and gpt_trial_outcomes
    common_nct_ids = list(set(top2_pubmed_pd['nct_id'].values).intersection(set(gpt_trial_outcomes['nct_id'].values)))  
    print(f'Number of common nct_ids: {len(common_nct_ids)}')
    # merge top2_pubmed_pd with gpt_trial_outcomes on nct_id 
    top2_pubmed_pd = top2_pubmed_pd[top2_pubmed_pd['nct_id'].isin(common_nct_ids)]
    print(f'Number of trials with pubmed abstracts: {len(top2_pubmed_pd)}')
    merged_pd = pd.merge(top2_pubmed_pd,gpt_trial_outcomes,  on='nct_id', how='left')
    merged_pd.dropna(subset=['top_1_similar_article_title'], inplace=True)
    # rename nct_id to nctid; background/derived/result count columns, if a table has them, become num_of_*_pubs
    merged_pd.rename(columns={'background': 'num_of_background_pubs', 'derived': 'num_of_derived_pubs', 'result': 'num_of_result_pubs','nct_id':'nctid'}, inplace=True)

    print(f'Number of trials with outcomes: {len(merged_pd)}')
    
    # save csv file
    merged_pd['outcome'] = merged_pd['outcome'].map(OUTCOME_NAMES)
    save_path = top_2_pubmed_path.replace('top_2_extracted_pubmed_articles.csv','')
    merged_pd.to_csv(os.path.join(save_path,'pubmed_gpt_outcomes.csv'), index=False)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, default= None, help='Path to save the LLM decisions')

    args = parser.parse_args()
    if args.save_path is None:
        raise ValueError('Please provide the path to save the LLM decisions')

    gpt_decisions_path = os.path.join(args.save_path,'llm_predictions_on_pubmed','gpt_responses')
    top_2_pubmed_path = os.path.join(args.save_path,'llm_predictions_on_pubmed','top_2_extracted_pubmed_articles.csv')

    main(gpt_decisions_path,top_2_pubmed_path)
    print(f'Final outcomes saved in {top_2_pubmed_path.replace("top_2_extracted_pubmed_articles.csv","")}pubmed_gpt_outcomes.csv')
    print('Done')
