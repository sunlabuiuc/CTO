import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import runpy
import time
import types

import pandas as pd
import pytest

import scrape_amendments as sa

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, 'scrape_amendments.py')


def history_table(n_versions):
    rows = ''.join(f'<tr><td>{v}</td><td>2024-01-0{v}</td></tr>' for v in range(1, n_versions + 1))
    return f'<table><thead><tr><th>Version</th><th>Submitted Date</th></tr></thead><tbody>{rows}</tbody></table>'


def write_ctti(ctti_dir, this_year):
    """Studies NCT01..NCT09; the filter keeps NCT01, NCT02 and NCT08."""
    os.makedirs(ctti_dir, exist_ok=True)
    recent, old = f'{this_year - 1}-03-01', f'{this_year - 5}-03-01'
    studies = pd.DataFrame([
        ('NCT01', 'Completed', 'PHASE2', recent),
        ('NCT02', 'RECRUITING', 'PHASE3', f'{this_year - 2}-06-01'),
        ('NCT03', 'TERMINATED', 'PHASE3', recent),
        ('NCT04', 'Withdrawn', 'PHASE3', recent),
        ('NCT05', 'COMPLETED', None, recent),
        ('NCT06', 'COMPLETED', 'PHASE2', old),
        ('NCT07', 'COMPLETED', 'PHASE2', recent),
        ('NCT08', 'ACTIVE_NOT_RECRUITING', 'PHASE1/PHASE2', recent),
        # pandas reads the literal phase 'NA' as missing, so this study is dropped.
        ('NCT09', 'COMPLETED', 'NA', recent),
    ], columns=['nct_id', 'overall_status', 'phase', 'start_date'])
    interventions = pd.DataFrame([
        ('NCT01', 'Drug'), ('NCT01', 'Device'), ('NCT02', 'BIOLOGICAL'), ('NCT03', 'DRUG'),
        ('NCT04', 'DRUG'), ('NCT05', 'DRUG'), ('NCT06', 'DRUG'), ('NCT07', 'BEHAVIORAL'), ('NCT08', 'DRUG'),
        ('NCT09', 'DRUG'),
    ], columns=['nct_id', 'intervention_type'])
    studies.to_csv(os.path.join(ctti_dir, 'studies.txt'), sep='|', index=False)
    interventions.to_csv(os.path.join(ctti_dir, 'interventions.txt'), sep='|', index=False)


@pytest.fixture
def fake_selenium(monkeypatch):
    """A fake Firefox driver: NCT02 fails to load, other studies have 3 + their index versions."""
    calls = {'urls': [], 'options': []}

    class Element:
        def __init__(self, html):
            self.html = html

        def get_attribute(self, name):
            assert name == 'innerHTML'
            return self.html

    class Driver:
        def __init__(self, options=None):
            calls['options'].append(options.arguments)
            self.url = None

        def get(self, url):
            calls['urls'].append(url)
            if 'NCT02' in url:
                raise RuntimeError('page did not load')
            self.url = url

        def find_element(self, by, value):
            assert (by, value) == ('class name', 'card-content')
            nct_index = int(self.url.split('/study/NCT')[1][:2])
            return Element(history_table(3 + nct_index))

    class Options:
        def __init__(self):
            self.arguments = []

        def add_argument(self, arg):
            self.arguments.append(arg)

    selenium = types.ModuleType('selenium')
    webdriver = types.ModuleType('selenium.webdriver')
    webdriver.Firefox = Driver
    firefox = types.ModuleType('selenium.webdriver.firefox')
    options = types.ModuleType('selenium.webdriver.firefox.options')
    options.Options = Options
    selenium.webdriver = webdriver
    for name, module in [('selenium', selenium), ('selenium.webdriver', webdriver),
                         ('selenium.webdriver.firefox', firefox), ('selenium.webdriver.firefox.options', options)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(time, 'sleep', lambda seconds: None)
    return calls


def test_script_scrapes_recent_drug_trials(tmp_path, monkeypatch, fake_selenium, capsys):
    pytest.importorskip('lxml')
    ctti = tmp_path / 'ctti'
    write_ctti(str(ctti), time.localtime().tm_year)
    out = tmp_path / 'amendment_counts.csv'
    monkeypatch.setattr(sys, 'argv', [SCRIPT, f'--data_path={ctti}', f'--SAVE_PATH={out}', '--years=2'])

    runpy.run_path(SCRIPT, run_name='__main__')

    assert fake_selenium['options'] == [['--headless']]
    assert fake_selenium['urls'] == [f'https://clinicaltrials.gov/study/{n}?tab=history'
                                     for n in ['NCT01', 'NCT02', 'NCT08']]
    assert 'Error for NCT02: page did not load' in capsys.readouterr().out
    df = pd.read_csv(out)
    assert list(df.columns) == ['nct_id', 'amendment_count']
    assert df.values.tolist() == [['NCT01', 3], ['NCT08', 10]]


# ---------------------------------------------------------------- helpers

def test_parser_defaults():
    args = sa.build_parser().parse_args([])
    assert vars(args) == {'data_path': '../CTTI/', 'SAVE_PATH': './amendment_counts.csv', 'years': 2}


@pytest.mark.parametrize('flag', ['--data_path', '--CTTI_PATH'])
def test_data_path_flag_and_its_old_name_set_the_ctti_folder(flag):
    assert sa.build_parser().parse_args([flag, '/ctti']).data_path == '/ctti'
    assert sa.build_parser().parse_args([f'{flag}=/ctti/']).data_path == '/ctti/'


def test_select_studies_filters_type_status_phase_and_start_year(tmp_path):
    write_ctti(str(tmp_path), 2030)
    studies = pd.read_csv(tmp_path / 'studies.txt', sep='|')
    interventions = pd.read_csv(tmp_path / 'interventions.txt', sep='|')
    selected = sa.select_studies(studies, interventions, years=2, current_year=2030)
    assert selected['nct_id'].tolist() == ['NCT01', 'NCT02', 'NCT08']
    assert selected['start_year'].tolist() == [2029, 2028, 2029]
    # with one year back, NCT02 (started two years ago) drops out
    assert sa.select_studies(studies, interventions, years=1, current_year=2030)['nct_id'].tolist() == ['NCT01', 'NCT08']


def test_select_studies_drops_unparseable_start_dates():
    studies = pd.DataFrame({'nct_id': ['NCT01', 'NCT02'], 'overall_status': ['COMPLETED'] * 2,
                            'phase': ['PHASE2'] * 2, 'start_date': ['2029-01-01', 'not a date']})
    interventions = pd.DataFrame({'nct_id': ['NCT01', 'NCT02'], 'intervention_type': ['DRUG'] * 2})
    assert sa.select_studies(studies, interventions, 2, 2030)['nct_id'].tolist() == ['NCT01']


def test_parse_latest_version_reads_second_to_last_row():
    pytest.importorskip('lxml')
    assert sa.parse_latest_version(history_table(5)) == 4


def test_scrape_amendment_counts_saves_periodically_and_at_the_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sa, 'parse_latest_version', lambda html: int(html))
    monkeypatch.setattr(sa, 'SAVE_EVERY', 2)
    out = tmp_path / 'counts.csv'
    saved_rows = []
    real_to_csv = pd.DataFrame.to_csv

    def record_to_csv(self, *args, **kwargs):
        saved_rows.append(len(self))
        return real_to_csv(self, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, 'to_csv', record_to_csv)

    def get_card_html(nct):
        if nct == 'NCT03':
            raise ValueError('no table')
        return nct[-1]

    df = sa.scrape_amendment_counts(['NCT01', 'NCT02', 'NCT03', 'NCT04', 'NCT05'], get_card_html, str(out))

    # saves after loop indices 0 and 4 (NCT03 at index 2 failed), then once more at the end
    assert saved_rows == [1, 4, 4]
    assert 'Error for NCT03: no table' in capsys.readouterr().out
    assert df.values.tolist() == [['NCT01', 1], ['NCT02', 2], ['NCT04', 4], ['NCT05', 5]]
    assert pd.read_csv(out).values.tolist() == df.values.tolist()


def test_scrape_amendment_counts_with_no_trials_writes_header_only(tmp_path):
    out = tmp_path / 'counts.csv'
    sa.scrape_amendment_counts([], lambda nct: '', str(out))
    assert out.read_text().strip() == 'nct_id,amendment_count'
