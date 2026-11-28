"""Tests for extract_pubmed_abstracts.py: MEDLINE record parsing, the per-trial extraction loop and the CLI checks.

Network (urllib.urlretrieve) and Biopython's MEDLINE parser are replaced by fakes, so the tests run offline.
"""

import json
import os
import runpy
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import extract_pubmed_abstracts
from extract_pubmed_abstracts import get_all_data, get_data

SCRIPT = os.path.join(HERE, 'extract_pubmed_abstracts.py')


# ---------- get_data / get_all_data ----------

def test_get_data_joins_lists_and_defaults_to_empty_string():
    record = {'AD': ['Univ A', 'Univ B'], 'TI': 'A title'}
    assert get_data('AD', record) == 'Univ A||Univ B'
    assert get_data('TI', record) == 'A title'
    assert get_data('AB', record) == ''


def test_get_all_data_maps_medline_tags_to_named_fields():
    record = {
        'PMID': '111', 'PMC': 'PMC9', 'TI': 'Title', 'AD': ['A', 'B'], 'IRAD': 'Collab',
        'TA': 'J Abbr', 'JT': 'Journal', 'AB': 'Abstract text', 'CI': 'Copyright',
        'GR': ['G1', 'G2'], 'DP': '2016 Jan', 'DEP': '20151201', 'CRI': 'cri', 'CRF': 'crf', 'OWN': 'NLM',
    }
    assert get_all_data(record) == {
        'PMID': '111',
        'PMC ID': 'PMC9',
        'Title': 'Title',
        'Author(s) Affiliation': 'A||B',
        'Collaborator(s) Affiliation': 'Collab',
        'Journal Title Abbreviation': 'J Abbr',
        'Journal Title': 'Journal',
        'Abstract': 'Abstract text',
        'Copyright Information': 'Copyright',
        'Grant Number': 'G1||G2',
        'Date of Publication': '2016 Jan',
        'Date of Electronic Publication': '20151201',
        'Corrected and Republished in': 'cri',
        'Corrected and Republished from': 'crf',
        'Owner': 'NLM',
    }


def test_get_all_data_falls_back_to_other_abstract_and_other_copyright():
    data = get_all_data({'PMID': '1', 'OAB': ['part one', 'part two'], 'OCI': 'other copyright'})
    assert data['Abstract'] == 'part one part two'
    assert data['Copyright Information'] == 'other copyright'
    assert data['Title'] == ''


# ---------- main ----------

ARTICLES = {
    '111': {'PMID': '111', 'TI': 'Result paper', 'AB': 'NCT001 worked', 'DP': '2016', 'JT': 'J1'},
    '222': {'PMID': '222', 'TI': 'Background paper', 'DP': '2001'},
    '333': {'PMID': '333', 'TI': 'Derived paper', 'AB': 'NCT002 derived', 'DP': '2017 Mar', 'JT': 'J2'},
}


@pytest.fixture
def fake_medline(monkeypatch):
    """Replace Bio.Medline with a parser that reads one JSON record per line."""
    medline = types.SimpleNamespace(parse=lambda handle: [json.loads(line) for line in handle if line.strip()])
    bio = types.ModuleType('Bio')
    bio.Medline = medline
    monkeypatch.setitem(sys.modules, 'Bio', bio)
    return medline


@pytest.fixture
def fake_efetch(monkeypatch):
    """Replace urlretrieve with a stub that writes the requested PMID's record and logs the URL."""
    urls = []

    def urlretrieve(url, path):
        urls.append(url)
        pmid = str(int(float(url.split('id=')[1])))
        if pmid not in ARTICLES:
            raise OSError('not found')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(ARTICLES[pmid]) + '\n')

    monkeypatch.setattr(extract_pubmed_abstracts.urllib, 'urlretrieve', urlretrieve)
    monkeypatch.setattr(extract_pubmed_abstracts.time, 'sleep', lambda s: None)
    return urls


def _write_ctti(data_dir, references):
    data_dir.mkdir()
    (data_dir / 'study_references.txt').write_text(
        'id|nct_id|pmid|reference_type|citation\n' + ''.join(references))
    (data_dir / 'interventions.txt').write_text(
        'id|nct_id|intervention_type|name\n'
        '1|NCT001|Drug|a\n'
        '2|NCT002|Biological|b\n'
        '3|NCT003|Device|c\n'
        '4|NCT004|Drug|d\n'
    )


def test_main_writes_one_json_per_drug_trial_and_skips_background(tmp_path, monkeypatch, fake_medline,
                                                                  fake_efetch):
    data_dir = tmp_path / 'ctti'
    _write_ctti(data_dir, [
        '1|NCT001|111|result|c\n',
        '2|NCT001|222|background|c\n',
        '3|NCT002|333|derived|c\n',
        '4|NCT003|111|result|c\n',     # device trial: filtered out
        '5|NCT002||result|c\n',        # no PMID: dropped
    ])
    save_dir = tmp_path / 'save'
    save_dir.mkdir()
    monkeypatch.chdir(save_dir)

    extract_pubmed_abstracts.main(str(data_dir), 'MYKEY')

    prefix = ('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed'
              '&api_key=MYKEY&rettype=medline&retmode=text&id=')
    assert all(url.startswith(prefix) for url in fake_efetch)
    assert [float(url[len(prefix):]) for url in fake_efetch] == [111.0, 333.0]

    out1 = json.loads((save_dir / 'extracted_pubmed' / 'NCT001_pubmed_abs.json').read_text())
    assert out1['nct_id'] == 'NCT001'
    assert [(r['PMID'], r['Title'], r['Reference type']) for r in out1['References']] == \
        [('111', 'Result paper', 'result')]
    assert out1['References'][0] == dict(get_all_data(ARTICLES['111']), **{'Reference type': 'result'})

    out2 = json.loads((save_dir / 'extracted_pubmed' / 'NCT002_pubmed_abs.json').read_text())
    assert [(r['PMID'], r['Reference type']) for r in out2['References']] == [('333', 'derived')]
    assert not (save_dir / 'extracted_pubmed' / 'NCT003_pubmed_abs.json').exists()

    log = (save_dir / 'logs' / 'pubmed_reference_logs.txt').read_text()
    assert "Updated 2 nct_id: ['NCT001', 'NCT002']" in log


def test_main_records_failed_trials_and_keeps_going(tmp_path, monkeypatch, fake_medline, fake_efetch):
    data_dir = tmp_path / 'ctti'
    _write_ctti(data_dir, [
        '1|NCT004|999|result|c\n',     # efetch fails for this PMID
        '2|NCT002|333|derived|c\n',
    ])
    save_dir = tmp_path / 'save'
    save_dir.mkdir()
    monkeypatch.chdir(save_dir)

    extract_pubmed_abstracts.main(str(data_dir), 'MYKEY')

    assert not (save_dir / 'extracted_pubmed' / 'NCT004_pubmed_abs.json').exists()
    assert (save_dir / 'extracted_pubmed' / 'NCT002_pubmed_abs.json').exists()
    assert "Updated 1 nct_id: ['NCT002']" in (save_dir / 'logs' / 'pubmed_reference_logs.txt').read_text()


# ---------- command line ----------

def _run_cli(monkeypatch, argv):
    monkeypatch.setattr(sys, 'argv', [SCRIPT] + argv)
    runpy.run_path(SCRIPT, run_name='__main__')


@pytest.fixture
def no_ncbi_env(monkeypatch):
    for name in ('NCBI_API_KEY', 'NCBI_api_key', 'NCBI_EMAIL', 'NCBI_email'):
        monkeypatch.delenv(name, raising=False)


def test_cli_requires_data_path(tmp_path, monkeypatch, no_ncbi_env):
    with pytest.raises(ValueError, match='Please provide the path to the CITI data folder'):
        _run_cli(monkeypatch, ['--save_path', str(tmp_path)])


def test_cli_requires_an_ncbi_key(tmp_path, monkeypatch, no_ncbi_env):
    with pytest.raises(ValueError, match='Please provide the NCBI API key'):
        _run_cli(monkeypatch, ['--data_path', str(tmp_path), '--save_path', str(tmp_path)])


def test_cli_runs_with_env_key_and_relative_paths(tmp_path, monkeypatch, no_ncbi_env, fake_medline, fake_efetch):
    _write_ctti(tmp_path / 'ctti', ['1|NCT001|111|result|c\n'])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('NCBI_API_KEY', 'env-key')

    # The script changes into --save_path before reading --data_path, so a relative data path must still work.
    _run_cli(monkeypatch, ['--data_path', 'ctti', '--save_path', 'save'])

    assert [url.split('&api_key=')[1].split('&')[0] for url in fake_efetch] == ['env-key']
    out = json.loads((tmp_path / 'save' / 'extracted_pubmed' / 'NCT001_pubmed_abs.json').read_text())
    assert [r['PMID'] for r in out['References']] == ['111']


def test_ncbi_key_defaults_to_environment(monkeypatch, no_ncbi_env):
    assert extract_pubmed_abstracts.build_parser().parse_args([]).NCBI_api_key is None
    monkeypatch.setenv('NCBI_API_KEY', 'from-env')
    assert extract_pubmed_abstracts.build_parser().parse_args([]).NCBI_api_key == 'from-env'
    args = extract_pubmed_abstracts.build_parser().parse_args(['--NCBI_api_key', 'from-cli'])
    assert args.NCBI_api_key == 'from-cli'


def test_parser_keeps_flag_names_and_defaults(no_ncbi_env):
    args = extract_pubmed_abstracts.build_parser().parse_args([])
    assert vars(args) == {'data_path': None, 'NCBI_api_key': None, 'save_path': None, 'dev': False}
