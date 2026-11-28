"""Tests for process_drugbank.py on a three-drug DrugBank dump.

The end-to-end test needs xmltodict and is skipped without it; the helpers are tested on records
shaped like xmltodict output.

    pytest clinical_trial_linkage/test_process_drugbank.py
"""

import json
import os
import sys
import zipfile

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from process_drugbank import as_list, keep_drugs_in_orange_book, main, parse_drugbank

DRUGBANK_XML = '''<?xml version="1.0" encoding="UTF-8"?>
<drugbank>
<drug><name>Aspirin</name><indication>Pain</indication>
  <synonyms><synonym language="english" coder="">ASA</synonym><synonym language="english" coder="">Acetylsalicylic acid</synonym></synonyms>
  <international-brands><international-brand><name>Aspro</name><company>X</company></international-brand></international-brands>
  <products>
    <product><name>Bayer Aspirin</name><ndc-id>111</ndc-id><ndc-product-code>0001-0001</ndc-product-code></product>
    <product><name>Generic ASA</name><ndc-id>222</ndc-id><ndc-product-code>0002-0002</ndc-product-code></product>
  </products>
</drug>
<drug><name>Ibuprofen</name><indication>Fever</indication>
  <synonyms><synonym language="english" coder="">Ibuprofene</synonym></synonyms>
  <international-brands/>
  <products><product><name>Advil</name><ndc-id>333</ndc-id><ndc-product-code>0003-0003</ndc-product-code></product></products>
</drug>
<drug><name>Zinc</name><indication/>
  <synonyms/>
  <international-brands><international-brand><name>Zn1</name></international-brand><international-brand><name>Zn2</name></international-brand></international-brands>
  <products/>
</drug>
</drugbank>
'''

PRODUCTS = ('Ingredient~DF;Route~Trade_Name~Applicant~Strength~Appl_Type~Appl_No~Product_No~TE_Code~'
            'Approval_Date~RLD~RS~Type~Applicant_Full_Name\n'
            'ASPIRIN~TABLET;ORAL~BAYER~BAYER~81MG~N~212345~001~~Jan 1, 2020~No~No~RX~BAYER\n'
            'ASPIRIN~TABLET;ORAL~ASA~ACME~81MG~A~012345~001~~Jan 1, 2021~No~No~RX~ACME\n')

NDC = {'results': [{'product_ndc': '0001-0001', 'application_number': 'NDA212345'},
                   {'product_ndc': '0002-0002', 'application_number': 'ANDA012345'},
                   {'product_ndc': '0003-0003'}]}

# Written by the script before the cleanup, on the files above.
EXPECTED_ALL = '''Name,Synonyms,International Brands,Indications,Products,Products NDC ID,NDC Product Code
Aspirin,"['ASA', 'Acetylsalicylic acid']",['Aspro'],Pain,"['Bayer Aspirin', 'Generic ASA']","['111', '222']","['0001-0001', '0002-0002']"
Ibuprofen,['Ibuprofene'],[],Fever,['Advil'],['333'],['0003-0003']
Zinc,[],"['Zn1', 'Zn2']",,[],[],[]
'''
# Appl_No 012345 is read as the integer 12345 and so never matches 'ANDA012345'.
EXPECTED_IN_ORANGE_BOOK = '''Name,Synonyms,International Brands,Indications,Products,Products NDC ID,NDC Product Code,Appl_No
Aspirin,"['ASA', 'Acetylsalicylic acid']",['Aspro'],Pain,"['Bayer Aspirin', 'Generic ASA']","['111', '222']","['0001-0001', '0002-0002']","['212345', None]"
'''


def test_as_list():
    assert as_list({'name': 'a'}) == [{'name': 'a'}]
    assert as_list([{'name': 'a'}, {'name': 'b'}]) == [{'name': 'a'}, {'name': 'b'}]
    assert as_list('x') == ['x']


def test_parse_drugbank_handles_single_repeated_and_missing_children():
    records = [
        {'name': 'A', 'indication': 'i', 'synonyms': {'synonym': {'#text': 'a1', '@language': 'en'}},
         'international-brands': None,
         'products': {'product': [{'name': 'P1', 'ndc-id': '1', 'ndc-product-code': 'c1'},
                                  {'name': 'P2', 'ndc-id': '2', 'ndc-product-code': 'c2'}]}},
        {'name': 'B', 'indication': None, 'synonyms': None,
         'international-brands': {'international-brand': {'name': 'BB'}}, 'products': None},
    ]
    df = parse_drugbank(records)
    assert list(df.columns) == ['Name', 'Synonyms', 'International Brands', 'Indications', 'Products',
                                'Products NDC ID', 'NDC Product Code']
    records_out = df.to_dict('records')
    # A missing indication is None under pandas 2 and NaN under pandas 3 (string dtype); both write
    # the same empty CSV cell.
    assert pd.isna(records_out[1].pop('Indications'))
    assert records_out == [
        {'Name': 'A', 'Synonyms': ['a1'], 'International Brands': [], 'Indications': 'i',
         'Products': ['P1', 'P2'], 'Products NDC ID': ['1', '2'], 'NDC Product Code': ['c1', 'c2']},
        {'Name': 'B', 'Synonyms': [], 'International Brands': ['BB'],
         'Products': [], 'Products NDC ID': [], 'NDC Product Code': []},
    ]


def test_keep_drugs_in_orange_book():
    drug_names = pd.DataFrame({'Name': ['A', 'B', 'C'],
                               'Products': [['p1', 'p2'], ['p3'], []],
                               'NDC Product Code': [['c1', 'c2'], ['c3'], []]})
    product = pd.DataFrame({'product_ndc': ['c1', 'c2', 'c3'],
                            'application_number': ['NDA200001', 'BLA300001', 'ANDA400001']})
    orange_book = pd.DataFrame({'Appl_No': ['200001', '400001']})
    got = keep_drugs_in_orange_book(drug_names, product, orange_book)
    assert list(got['Name']) == ['A', 'B']
    assert list(got['Appl_No']) == [['200001', None], ['400001']]


def test_main_writes_the_released_tables(tmp_path):
    pytest.importorskip('xmltodict')
    (tmp_path / 'FDA' / 'FDA_new').mkdir(parents=True)
    (tmp_path / 'FDA' / 'FDA_new' / 'products.txt').write_text(PRODUCTS)
    (tmp_path / 'drug_bank').mkdir()
    with zipfile.ZipFile(tmp_path / 'drug_bank' / 'drug-ndc-0001-of-0001.json.zip', 'w') as zf:
        zf.writestr('drug-ndc-0001-of-0001.json', json.dumps(NDC))
    with zipfile.ZipFile(tmp_path / 'drug_bank' / 'drugbank_all_full_database.xml.zip', 'w') as zf:
        zf.writestr('full database.xml', DRUGBANK_XML)

    main(str(tmp_path))

    assert (tmp_path / 'drug_bank' / 'processed_drug_names_all.csv').read_text() == EXPECTED_ALL
    assert (tmp_path / 'drug_bank' / 'processed_drug_names_in_orangebook.csv').read_text() == EXPECTED_IN_ORANGE_BOOK
