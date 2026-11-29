import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import runpy
import time
import types

import pandas as pd
import pytest

import scrape_amendments as sa

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, 'scrape_amendments.py')


def changes(dates, review_not_passed=(), unposted=None):
    """History 'changes' entries in the shape clinicaltrials.gov returns, one version per date.

    review_not_passed holds the version numbers that failed QC review; unposted maps a version number to its
    unposted results events as (type, date) pairs.
    """
    unposted = unposted or {}
    entries = []
    for version, date in enumerate(dates):
        entry = {'version': version, 'date': date, 'status': 'COMPLETED', 'studyType': 'INTERVENTIONAL',
                 'moduleLabels': [], 'lastUpdateSubmitQcDate': date}
        if version in review_not_passed:
            entry['reviewNotPassed'] = True
        if version in unposted:
            entry['unpostedEvents'] = [{'type': kind, 'date': day} for kind, day in unposted[version]]
        entries.append(entry)
    return entries


def history_json(n_versions):
    """Body of a history response for a trial with n_versions versions dated 2024-01-01, 2024-01-02, ..."""
    dates = [f'2024-01-{day:02d}' for day in range(1, n_versions + 1)]
    return json.dumps({'study': {}, 'topics': {}, 'history': {'changes': changes(dates)}})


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
    """A fake Firefox driver: NCT02's history request is refused, other studies have 3 + their index versions."""
    calls = {'urls': [], 'requests': [], 'options': [], 'quit': 0, 'sleeps': []}

    class Driver:
        def __init__(self, options=None):
            calls['options'].append(options.arguments)

        def get(self, url):
            calls['urls'].append(url)

        def execute_async_script(self, script, path):
            assert 'fetch(arguments[0]' in script
            calls['requests'].append(path)
            if 'NCT02' in path:
                return {'status': 403, 'body': '<title>403</title>403 Forbidden'}
            nct_index = int(path.split('/studies/NCT')[1][:2])
            return {'status': 200, 'body': history_json(3 + nct_index)}

        def quit(self):
            calls['quit'] += 1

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
    monkeypatch.setattr(time, 'sleep', calls['sleeps'].append)
    calls['driver_class'] = Driver
    return calls


def test_script_counts_amendments_of_recent_drug_trials(tmp_path, monkeypatch, fake_selenium, capsys):
    ctti = tmp_path / 'ctti'
    write_ctti(str(ctti), time.localtime().tm_year)
    out = tmp_path / 'amendment_counts.csv'
    monkeypatch.setattr(sys, 'argv', [SCRIPT, f'--data_path={ctti}', f'--SAVE_PATH={out}', '--years=2'])

    runpy.run_path(SCRIPT, run_name='__main__')

    assert fake_selenium['options'] == [['--headless']]
    # The site is opened once; each history is then requested from inside that page.
    assert fake_selenium['urls'] == ['https://clinicaltrials.gov/']
    assert fake_selenium['requests'] == [f'/api/int/studies/{n}?history=true' for n in ['NCT01', 'NCT02', 'NCT08']]
    assert fake_selenium['sleeps'] == [sa.PAGE_WAIT] + [sa.REQUEST_WAIT] * 3
    assert fake_selenium['quit'] == 1
    assert 'Error for NCT02: history request returned HTTP 403' in capsys.readouterr().out
    df = pd.read_csv(out)
    assert list(df.columns) == ['nct_id', 'amendment_count']
    assert df.values.tolist() == [['NCT01', 3], ['NCT08', 10]]


def test_as_of_flag_leaves_out_later_versions(tmp_path, monkeypatch, fake_selenium):
    ctti = tmp_path / 'ctti'
    write_ctti(str(ctti), time.localtime().tm_year)
    out = tmp_path / 'amendment_counts.csv'
    monkeypatch.setattr(sys, 'argv', [SCRIPT, f'--CTTI_PATH={ctti}', f'--SAVE_PATH={out}', '--as_of', '2024-01-03'])

    runpy.run_path(SCRIPT, run_name='__main__')

    # Versions are dated 2024-01-01, 2024-01-02, ..., so three are on or before the as_of day.
    assert pd.read_csv(out).values.tolist() == [['NCT01', 2], ['NCT08', 2]]


def test_script_closes_the_browser_when_the_site_does_not_open(tmp_path, monkeypatch, fake_selenium):
    ctti = tmp_path / 'ctti'
    write_ctti(str(ctti), time.localtime().tm_year)

    def failing_get(self, url):
        raise RuntimeError('no network')
    monkeypatch.setattr(fake_selenium['driver_class'], 'get', failing_get)
    monkeypatch.setattr(sys, 'argv', [SCRIPT, f'--data_path={ctti}', f'--SAVE_PATH={tmp_path / "out.csv"}'])

    with pytest.raises(RuntimeError, match='no network'):
        runpy.run_path(SCRIPT, run_name='__main__')
    assert fake_selenium['quit'] == 1


# ---------------------------------------------------------------- helpers

def test_parser_defaults():
    args = sa.build_parser().parse_args([])
    assert vars(args) == {'data_path': '../CTTI/', 'SAVE_PATH': './amendment_counts.csv', 'years': 2, 'as_of': None}


@pytest.mark.parametrize('flag', ['--data_path', '--CTTI_PATH'])
def test_data_path_flag_and_its_old_name_set_the_ctti_folder(flag):
    assert sa.build_parser().parse_args([flag, '/ctti']).data_path == '/ctti'
    assert sa.build_parser().parse_args([f'{flag}=/ctti/']).data_path == '/ctti/'


def test_as_of_flag_takes_a_calendar_day(capsys):
    assert sa.build_parser().parse_args(['--as_of', '2024-01-01']).as_of == '2024-01-01'
    with pytest.raises(SystemExit):
        sa.build_parser().parse_args(['--as_of', '2024-13-01'])
    assert "invalid iso_date value: '2024-13-01'" in capsys.readouterr().err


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


def test_count_amendments_is_the_number_of_versions_minus_one():
    assert sa.count_amendments(changes(['2015-06-25'])) == 0
    assert sa.count_amendments(changes(['2020-01-01', '2020-02-01', '2020-03-01'])) == 2


def test_unposted_results_on_a_version_that_passed_review_add_two():
    # Shaped like NCT00437658 (released count 13): 12 versions, results released and reset on version 10.
    dates = ['2007-02-16', '2007-03-10', '2007-09-05', '2008-01-02', '2008-02-14', '2008-04-14',
             '2009-09-28', '2012-02-20', '2012-02-24', '2012-03-06', '2013-01-02', '2018-09-14']
    assert sa.count_amendments(changes(dates, unposted={10: [('RELEASE', '2018-08-09'), ('RESET', '2018-09-06')]})) == 13
    # The two are added once, however many events or submission rounds there were (NCT00774202: released 8).
    events = [('RELEASE', '2017-03-28'), ('RESET', '2017-05-08'), ('RELEASE', '2018-08-23'), ('RESET', '2018-09-21')]
    dates = ['2008-10-16', '2011-02-18', '2011-12-22', '2017-01-31', '2018-10-17', '2018-11-27', '2018-12-21']
    assert sa.count_amendments(changes(dates, unposted={3: events})) == 8


def test_unposted_events_on_versions_that_failed_review_add_nothing():
    # Shaped like NCT03504839 (released count 6): versions 2 to 5 failed QC review, each with a reset event.
    dates = ['2018-04-12', '2020-01-29', '2021-02-01', '2021-02-19', '2021-03-12', '2021-06-29', '2021-09-22']
    unposted = {2: [('RESET', '2021-02-18')], 3: [('RESET', '2021-03-11')],
                4: [('RESET', '2021-04-05')], 5: [('RESET', '2021-06-29')]}
    assert sa.count_amendments(changes(dates, review_not_passed={2, 3, 4, 5}, unposted=unposted)) == 6


def test_as_of_leaves_out_versions_and_events_dated_after_it():
    history = changes(['2023-01-01', '2023-06-01', '2024-02-01'],
                      unposted={1: [('RELEASE', '2024-01-20'), ('RESET', '2024-02-10')]})
    assert sa.count_amendments(history) == 4
    assert sa.count_amendments(history, as_of='2024-01-31') == 3
    assert sa.count_amendments(history, as_of='2023-12-31') == 1
    # A version dated on the as_of day itself counts.
    assert sa.count_amendments(history, as_of='2023-06-01') == 1


def test_as_of_before_the_first_version_is_an_error():
    with pytest.raises(ValueError, match='no version on or before 2019-12-31'):
        sa.count_amendments(changes(['2020-01-01']), as_of='2019-12-31')


def test_history_getter_requests_the_history_path_from_the_page(monkeypatch):
    sleeps, scripts = [], []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    class Driver:
        def execute_async_script(self, script, path):
            scripts.append((script, path))
            return {'status': 200, 'body': history_json(2)}

    history = sa.make_history_getter(Driver())('NCT04368728')

    assert scripts == [(sa.FETCH_HISTORY_JS, '/api/int/studies/NCT04368728?history=true')]
    assert [entry['date'] for entry in history] == ['2024-01-01', '2024-01-02']
    assert sleeps == [sa.REQUEST_WAIT]


def test_history_getter_raises_on_a_refused_request(monkeypatch):
    monkeypatch.setattr(time, 'sleep', lambda seconds: None)
    driver = types.SimpleNamespace(execute_async_script=lambda script, path: {'status': 0, 'body': 'TypeError'})
    with pytest.raises(RuntimeError, match='history request returned HTTP 0'):
        sa.make_history_getter(driver)('NCT01')


def test_scrape_amendment_counts_saves_periodically_and_at_the_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sa, 'count_amendments', lambda history, as_of: int(history))
    monkeypatch.setattr(sa, 'SAVE_EVERY', 2)
    out = tmp_path / 'counts.csv'
    saved_rows = []
    real_to_csv = pd.DataFrame.to_csv

    def record_to_csv(self, *args, **kwargs):
        saved_rows.append(len(self))
        return real_to_csv(self, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, 'to_csv', record_to_csv)

    def get_history(nct):
        if nct == 'NCT03':
            raise ValueError('no history')
        return nct[-1]

    df = sa.scrape_amendment_counts(['NCT01', 'NCT02', 'NCT03', 'NCT04', 'NCT05'], get_history, str(out))

    # saves after loop indices 0 and 4 (NCT03 at index 2 failed), then once more at the end
    assert saved_rows == [1, 4, 4]
    assert 'Error for NCT03: no history' in capsys.readouterr().out
    assert df.values.tolist() == [['NCT01', 1], ['NCT02', 2], ['NCT04', 4], ['NCT05', 5]]
    assert pd.read_csv(out).values.tolist() == df.values.tolist()


def test_scrape_amendment_counts_passes_as_of_to_the_count(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(sa, 'count_amendments', lambda history, as_of: seen.append(as_of) or 0)
    sa.scrape_amendment_counts(['NCT01'], lambda nct: [], str(tmp_path / 'counts.csv'), as_of='2024-01-01')
    assert seen == ['2024-01-01']


def test_scrape_amendment_counts_with_no_trials_writes_header_only(tmp_path):
    out = tmp_path / 'counts.csv'
    sa.scrape_amendment_counts([], lambda nct: [], str(out))
    assert out.read_text().strip() == 'nct_id,amendment_count'
