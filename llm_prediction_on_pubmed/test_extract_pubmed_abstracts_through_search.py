"""Tests for extract_pubmed_abstracts_through_search.py with Entrez, efetch and the MEDLINE parser faked out."""

import json
import os
import runpy
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import extract_pubmed_abstracts_through_search as search
from extract_pubmed_abstracts import get_all_data

SCRIPT = os.path.join(HERE, 'extract_pubmed_abstracts_through_search.py')

ARTICLES = {
    '10': {'PMID': '10', 'TI': 'Found for NCT001', 'AB': 'abc', 'DP': '2018'},
    '30': {'PMID': '30', 'TI': 'Already stored', 'DP': '2012'},
    '31': {'PMID': '31', 'TI': 'New for NCT003', 'DP': '2014 Feb'},
}
SEARCH_RESULTS = {'NCT001': {'10'}, 'NCT002': {'20'}, 'NCT003': {'30', '31'}, 'NCT005': set()}


@pytest.fixture
def fake_bio(monkeypatch):
    """Fake Bio.Entrez (records esearch calls) and Bio.Medline (one JSON record per line)."""
    calls = []
    entrez = types.SimpleNamespace(email=None)

    def esearch(**kwargs):
        calls.append(kwargs)
        return kwargs['term']

    entrez.esearch = esearch
    entrez.read = lambda handle: {'IdList': ['2', '1', '2']}
    medline = types.SimpleNamespace(parse=lambda handle: [json.loads(line) for line in handle if line.strip()])
    bio = types.ModuleType('Bio')
    bio.Entrez = entrez
    bio.Medline = medline
    monkeypatch.setitem(sys.modules, 'Bio', bio)
    return entrez, calls


def test_get_pmids_queries_pubmed_by_relevance_and_dedups(fake_bio):
    entrez, calls = fake_bio
    assert search.get_pmids('NCT001', max_results=7, email='me@example.org') == {'1', '2'}
    assert entrez.email == 'me@example.org'
    assert calls == [{'db': 'pubmed', 'sort': 'relevance', 'retmax': '7', 'retmode': 'xml', 'term': 'NCT001'}]


@pytest.fixture
def fake_network(monkeypatch):
    urls = []

    def urlretrieve(url, path):
        urls.append(url)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(ARTICLES[url.split('id=')[1]]) + '\n')

    monkeypatch.setattr(search.urllib, 'urlretrieve', urlretrieve)
    monkeypatch.setattr(search, 'get_pmids', lambda nct_id, max_results=5, email='': set(SEARCH_RESULTS[nct_id]))
    monkeypatch.setattr(search.time, 'sleep', lambda s: None)
    return urls


def test_search_and_extract_adds_search_results_only_where_needed(tmp_path, monkeypatch, fake_bio, fake_network):
    data_dir = tmp_path / 'ctti'
    data_dir.mkdir()
    (data_dir / 'interventions.txt').write_text(
        'id|nct_id|intervention_type\n'
        '1|NCT001|Drug\n2|NCT002|Drug\n3|NCT003|Biological\n4|NCT004|Device\n5|NCT005|Drug\n')
    save_dir = tmp_path / 'save'
    extracted = save_dir / 'extracted_pubmed'
    extracted.mkdir(parents=True)
    # NCT002 already has a results paper, so it is left alone.
    nct002 = {'nct_id': 'NCT002', 'References': [{'PMID': '20', 'Reference type': 'Result'}]}
    (extracted / 'NCT002_pubmed_abs.json').write_text(json.dumps(nct002))
    # NCT003 has only a derived paper; the search hit it already holds (PMID 30) is not fetched again.
    nct003 = {'nct_id': 'NCT003', 'References': [{'PMID': '30', 'Reference type': 'derived'}]}
    (extracted / 'NCT003_pubmed_abs.json').write_text(json.dumps(nct003))
    monkeypatch.chdir(save_dir)

    search.search_and_extract_pubmed(str(data_dir), 'MYKEY', email='me@example.org')

    prefix = ('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed'
              '&api_key=MYKEY&rettype=medline&retmode=text&id=')
    assert sorted(fake_network) == [prefix + '10', prefix + '31']

    out1 = json.loads((extracted / 'NCT001_pubmed_abs.json').read_text())
    assert out1 == {'nct_id': 'NCT001',
                    'References': [dict(get_all_data(ARTICLES['10']), **{'Reference type': 'search_result'})]}
    assert json.loads((extracted / 'NCT002_pubmed_abs.json').read_text()) == nct002
    out3 = json.loads((extracted / 'NCT003_pubmed_abs.json').read_text())
    assert [(r['PMID'], r['Reference type']) for r in out3['References']] == [('30', 'derived'),
                                                                              ('31', 'search_result')]
    assert not (extracted / 'NCT004_pubmed_abs.json').exists()
    assert not (extracted / 'NCT005_pubmed_abs.json').exists()

    log = (save_dir / 'logs' / 'pubmed_search_logs.txt').read_text()
    assert 'Updated 2 nct_id:' in log
    assert "'NCT001'" in log and "'NCT003'" in log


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


def test_ncbi_key_and_email_default_to_environment(monkeypatch, no_ncbi_env):
    args = search.build_parser().parse_args([])
    assert vars(args) == {'data_path': None, 'NCBI_api_key': None, 'NCBI_email': '', 'save_path': None,
                          'dev': False}
    monkeypatch.setenv('NCBI_API_KEY', 'env-key')
    monkeypatch.setenv('NCBI_EMAIL', 'env@example.org')
    args = search.build_parser().parse_args([])
    assert (args.NCBI_api_key, args.NCBI_email) == ('env-key', 'env@example.org')
    args = search.build_parser().parse_args(['--NCBI_api_key', 'k', '--NCBI_email', 'cli@example.org'])
    assert (args.NCBI_api_key, args.NCBI_email) == ('k', 'cli@example.org')


def test_cli_runs_end_to_end_with_key_and_email_from_environment(tmp_path, monkeypatch, fake_bio, no_ncbi_env):
    entrez, _ = fake_bio
    urls = []

    def urlretrieve(url, path):
        urls.append(url)
        pmid = url.split('id=')[1]
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'PMID': pmid, 'TI': f'paper {pmid}'}) + '\n')

    monkeypatch.setattr(search.urllib, 'urlretrieve', urlretrieve)
    data_dir = tmp_path / 'ctti'
    data_dir.mkdir()
    (data_dir / 'interventions.txt').write_text('id|nct_id|intervention_type\n1|NCT001|Drug\n')
    save_dir = tmp_path / 'out'
    (save_dir / 'extracted_pubmed').mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('NCBI_API_KEY', 'env-key')
    monkeypatch.setenv('NCBI_EMAIL', 'env@example.org')

    _run_cli(monkeypatch, ['--data_path', str(data_dir), '--save_path', str(save_dir)])

    assert entrez.email == 'env@example.org'
    assert sorted(u.split('&api_key=')[1] for u in urls) == ['env-key&rettype=medline&retmode=text&id=1',
                                                             'env-key&rettype=medline&retmode=text&id=2']
    out = json.loads((save_dir / 'extracted_pubmed' / 'NCT001_pubmed_abs.json').read_text())
    assert sorted(r['PMID'] for r in out['References']) == ['1', '2']
    assert {r['Reference type'] for r in out['References']} == {'search_result'}
