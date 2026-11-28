"""Build drug_mapping.json, which maps DrugBank names, synonyms and product names (cleaned and
lowercased) to the list of generic drug names they stand for.

Reads <save_path>/drug_bank/processed_drug_names_all.csv (written by process_drugbank.py) and writes
<save_path>/drug_bank/drug_mapping.json.
"""
import argparse
import json
import os

import pandas as pd
from tqdm import tqdm

from trial_linkage_utils import clean_string


def main(drug_bank_process_csv_path,save_path):
    df = pd.read_csv(drug_bank_process_csv_path,
                    converters={'Synonyms': eval, 'International Brands': eval, 'Products': eval})

    #create a mapping dict to map synonyms and product names to drug generic names
    drug_mapping = {}
    for i in tqdm(range(len(df))):
        name = clean_string(df['Name'][i]).lower()
        # a drug's own entry is reset here, even if an earlier drug listed the name as a synonym
        drug_mapping[name] = [name]
        for syn in df['Synonyms'][i]:
            if clean_string(syn.lower()) in drug_mapping:
                drug_mapping[clean_string(syn.lower())].append(name.strip())
            else:
                drug_mapping[clean_string(syn.lower())] = [name.strip()]
        for product in list(df['Products'][i]):
            if clean_string(product.lower()) in drug_mapping:
                drug_mapping[clean_string(product.lower())].append(name.strip())
            else:
                drug_mapping[clean_string(product.lower())] = [name.strip()]

    print(f'Number of drugs in drug mapping: {len(drug_mapping)}')

    # go through the drug mapping dict and delete duplicates
    for key in drug_mapping:
        drug_mapping[key] = list(set(drug_mapping[key]))
    print(f'Number of drugs in drug mapping after removing duplicates: {len(drug_mapping)}')

    with open(os.path.join(save_path, 'drug_mapping.json'), 'w') as f:
        json.dump(drug_mapping, f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create drug mapping')
    parser.add_argument('--save_path', type=str, default='', help='path to save the data')
    args = parser.parse_args()

    drug_bank_process_csv_path = os.path.join(args.save_path,'drug_bank/processed_drug_names_all.csv')
    save_path = os.path.join(args.save_path,'drug_bank')
    main(drug_bank_process_csv_path,save_path)
