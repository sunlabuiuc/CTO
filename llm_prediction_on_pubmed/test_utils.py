"""Tests for utils.drug_biologics_nct_ids on a tiny AACT-style interventions.txt."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import drug_biologics_nct_ids


def test_keeps_drug_and_biological_rows_in_file_order(tmp_path):
    path = tmp_path / 'interventions.txt'
    path.write_text(
        'id|nct_id|intervention_type|name\n'
        '1|NCT001|Drug|aspirin\n'
        '2|NCT002|Device|stent\n'
        '3|NCT003|Biological|vaccine\n'
        '4|NCT001|DRUG|placebo\n'
        '5|NCT004|Behavioral|diet\n'
        '6|NCT005||unknown\n'
    )
    # Case-insensitive match; duplicates are kept; missing types are dropped.
    assert drug_biologics_nct_ids(str(path)) == ['NCT001', 'NCT003', 'NCT001']


def test_returns_empty_list_when_no_drug_or_biological(tmp_path):
    path = tmp_path / 'interventions.txt'
    path.write_text('id|nct_id|intervention_type\n1|NCT010|Procedure\n')
    assert drug_biologics_nct_ids(str(path)) == []
