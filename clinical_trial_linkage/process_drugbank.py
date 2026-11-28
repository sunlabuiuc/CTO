"""Turn the DrugBank XML dump into a table of drug names, synonyms, brands and products.

Reads <save_path>/drug_bank/drugbank_all_full_database.xml.zip (DrugBank, downloaded by hand), and
<save_path>/drug_bank/drug-ndc-0001-of-0001.json.zip and <save_path>/FDA/FDA_new/products.txt (both
fetched by download_data.py). Writes to <save_path>/drug_bank/:
- processed_drug_names_all.csv: every DrugBank drug (the input of create_drug_mapping.py)
- processed_drug_names_in_orangebook.csv: the drugs with a product whose NDA/ANDA number is in the
  Orange Book
"""
import argparse
import json
import os
import zipfile

import pandas as pd
from tqdm import trange


def as_list(value):
    """xmltodict returns one child element as a dict and repeated ones as a list."""
    if type(value) is not list:
        return [value]
    return value


def parse_drugbank(data_dict):
    """One row per drug of the xmltodict-parsed DrugBank <drug> records."""
    all_names = []
    all_indications = []
    all_products = []
    all_ndc_product_code = []
    all_ndc_id = []
    all_synonyms = []
    all_international_brands = []

    for i in trange(len(data_dict)):
        drug = data_dict[i]
        # do not print whole drug records: the full database is large enough to hang the terminal
        all_names.append(drug['name'])
        all_indications.append(drug['indication'])

        #  ============ get synonyms ============
        if drug['synonyms'] is not None:
            synonyms = as_list(drug['synonyms']['synonym'])
            all_synonyms.append([_['#text'] for _ in synonyms])
        else:
            all_synonyms.append([])

        #  ============ get international brands ============
        if drug['international-brands'] is not None:
            international_brands = as_list(drug['international-brands']['international-brand'])
            all_international_brands.append([_['name'] for _ in international_brands])
        else:
            all_international_brands.append([])

        #  ============ get products ============
        if drug['products'] is not None:
            products = as_list(drug['products']['product'])
            all_products.append([_['name'] for _ in products])
            all_ndc_id.append([_['ndc-id'] for _ in products])
            all_ndc_product_code.append([_['ndc-product-code'] for _ in products])
        else:
            all_products.append([])
            all_ndc_id.append([])
            all_ndc_product_code.append([])

    return pd.DataFrame({'Name': all_names, 'Synonyms': all_synonyms, 'International Brands': all_international_brands,
                         'Indications': all_indications, 'Products': all_products, 'Products NDC ID': all_ndc_id,
                         'NDC Product Code': all_ndc_product_code})


def keep_drugs_in_orange_book(drug_names, product, orange_book):
    """Add an 'Appl_No' column (one entry per product, None when the product's application number
    is not in the Orange Book) and keep the drugs with at least one match.

    product is the openFDA NDC directory (product_ndc, application_number); orange_book is
    products.txt read as strings.
    """
    prod_ndc_dict = drug_names[['Products', 'NDC Product Code']].explode(['Products', 'NDC Product Code'])
    prod_ndc_dict = pd.merge(prod_ndc_dict, product[['product_ndc','application_number']], left_on='NDC Product Code', right_on='product_ndc', how='left')
    prod_ndc_dict = prod_ndc_dict.dropna(subset=['application_number'])

    prod_ndc_dict['application_number'] = prod_ndc_dict['application_number'].str.replace(r'\D', '', regex=True)

    prod_ndc_dict = prod_ndc_dict[prod_ndc_dict['application_number'].isin(orange_book['Appl_No'])]
    prod_ndc_dict = prod_ndc_dict.set_index('NDC Product Code')['application_number'].to_dict()

    drug_names['Appl_No'] = drug_names['NDC Product Code'].apply(lambda x: [prod_ndc_dict.get(i) for i in x])
    # drop rows with no application number
    drug_names = drug_names[drug_names['Appl_No'].apply(lambda x:  any([i is not None for i in x]))]
    return drug_names


def main(save_path):
    import xmltodict

    orange_book = pd.read_csv(os.path.join(save_path, 'FDA/FDA_new/products.txt'), sep='~').astype(str)

    with zipfile.ZipFile(os.path.join(save_path, 'drug_bank/drug-ndc-0001-of-0001.json.zip')) as zf:
        with zf.open('drug-ndc-0001-of-0001.json') as f:
            data = json.load(f)
    product = pd.DataFrame(data['results'])

    with zipfile.ZipFile(os.path.join(save_path, 'drug_bank/drugbank_all_full_database.xml.zip')) as zf:
        with zf.open("full database.xml") as f:
            data_dict = xmltodict.parse(f.read())
    data_dict = data_dict['drugbank']['drug']
    print(data_dict[0].keys())

    drug_names = parse_drugbank(data_dict)
    drug_names.to_csv(os.path.join(save_path, 'drug_bank/processed_drug_names_all.csv'), index=False)

    drug_names = keep_drugs_in_orange_book(drug_names, product, orange_book)
    drug_names.to_csv(os.path.join(save_path, 'drug_bank/processed_drug_names_in_orangebook.csv'), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process Drugbank data')
    parser.add_argument('--save_path', type=str, default='', help='path to save the data')
    args = parser.parse_args()
    main(args.save_path)
