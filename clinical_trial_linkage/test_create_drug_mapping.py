"""Test create_drug_mapping.main on a tiny processed DrugBank CSV.

    pytest clinical_trial_linkage/test_create_drug_mapping.py
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from create_drug_mapping import main


def test_synonyms_and_products_map_to_cleaned_generic_names(tmp_path):
    pd.DataFrame({
        'Name': ['Aspirin®', 'Ibuprofen', 'Zinc ', 'Bayer'],
        'Synonyms': ["['ASA', 'Acetylsalicylic acid']", "['ASA']", "['Zn']", '[]'],
        'International Brands': ["['Aspro']", '[]', '[]', '[]'],
        'Indications': ['pain', 'pain', 'deficiency', 'none'],
        'Products': ["['Bayer', 'Ecotrin ']", "['Advil²']", '[]', '[]'],
    }).to_csv(tmp_path / 'processed_drug_names_all.csv', index=False)

    main(str(tmp_path / 'processed_drug_names_all.csv'), str(tmp_path))

    with open(tmp_path / 'drug_mapping.json') as f:
        mapping = json.load(f)
    assert {k: sorted(v) for k, v in mapping.items()} == {
        'aspirin': ['aspirin'],
        'asa': ['aspirin', 'ibuprofen'],          # a shared synonym maps to both drugs
        'acetylsalicylic acid': ['aspirin'],
        'bayer': ['bayer'],                       # a later drug name overwrites an earlier product
        'ecotrin ': ['aspirin'],                  # keys are not stripped, values are
        'ibuprofen': ['ibuprofen'],
        'advil': ['ibuprofen'],
        'zinc ': ['zinc '],                       # a drug's own entry is not stripped either
        'zn': ['zinc'],
    }
    # International brands are parsed but not used.
    assert 'aspro' not in mapping
