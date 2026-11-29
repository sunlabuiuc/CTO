import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import runpy
import types

import pandas as pd
import pytest

import get_news

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, 'get_news.py')

# CTTI fixture: (nct_id, overall_status, phase, intervention_type).
# Kept by the study filter: NCT01, NCT02, NCT07, NCT08 (in this order).
CTTI_ROWS = [
    ('NCT01', 'COMPLETED', 'PHASE2', 'DRUG'),
    ('NCT02', 'COMPLETED', 'PHASE3', 'BIOLOGICAL'),
    ('NCT03', 'RECRUITING', 'PHASE3', 'DRUG'),
    ('NCT04', 'COMPLETED', 'PHASE4', 'DRUG'),
    ('NCT05', 'COMPLETED', None, 'DRUG'),
    ('NCT06', 'COMPLETED', 'PHASE1/PHASE2', 'DEVICE'),
    ('NCT07', 'COMPLETED', 'EARLY_PHASE1', 'DRUG'),
    ('NCT08', 'COMPLETED', 'PHASE1', 'DRUG'),
]


def ctti_frames():
    studies = pd.DataFrame([r[:3] for r in CTTI_ROWS], columns=['nct_id', 'overall_status', 'phase'])
    interventions = pd.DataFrame([(r[0], r[3]) for r in CTTI_ROWS], columns=['nct_id', 'intervention_type'])
    return studies, interventions


def write_ctti(ctti_dir):
    os.makedirs(ctti_dir, exist_ok=True)
    studies, interventions = ctti_frames()
    studies.to_csv(os.path.join(ctti_dir, 'studies.txt.zip'), sep='|', index=False, compression='zip')
    interventions.to_csv(os.path.join(ctti_dir, 'interventions.txt.zip'), sep='|', index=False, compression='zip')


def fake_sentiment(text):
    label = 'positive' if text.startswith('good') else 'negative' if text.startswith('bad') else 'neutral'
    return [{'label': label, 'score': 0.5}]


@pytest.fixture
def fake_heavy_modules(monkeypatch):
    """Stand-ins for torch, transformers and serpapi so the script runs offline."""
    calls = {'queries': [], 'api_keys': [], 'pipeline': []}

    transformers = types.ModuleType('transformers')

    def pipeline(task, model=None, **kwargs):
        calls['pipeline'].append((task, model))
        return fake_sentiment
    transformers.pipeline = pipeline

    serpapi = types.ModuleType('serpapi')

    class Results:
        def __init__(self, query):
            self.query = query

        def as_dict(self):
            return {'news_results': [{'title': self.query + ' title', 'snippet': 'snippet'}]}

    class Client:
        def __init__(self, api_key=None):
            calls['api_keys'].append(api_key)

        def search(self, params):
            assert params['engine'] == 'google' and params['tbm'] == 'nws'
            calls['queries'].append(params['q'])
            return Results(params['q'])
    serpapi.Client = Client

    monkeypatch.setitem(sys.modules, 'torch', types.ModuleType('torch'))
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    monkeypatch.setitem(sys.modules, 'serpapi', serpapi)
    return calls


def run_script(monkeypatch, *argv):
    monkeypatch.setattr(sys, 'argv', [SCRIPT, *argv])
    runpy.run_path(SCRIPT, run_name='__main__')


# ---------------------------------------------------------------- end to end

def test_get_news_mode_scrapes_first_half_and_skips_existing_logs(tmp_path, monkeypatch, fake_heavy_modules):
    ctti = str(tmp_path / 'ctti') + '/'
    logs = tmp_path / 'logs'
    logs.mkdir()
    write_ctti(ctti)
    # NCT01 has an empty log (scraped again), NCT02 a non-empty one (skipped).
    (logs / 'NCT01.json').write_text('{}')
    (logs / 'NCT02.json').write_text(json.dumps({'news_results': [{'title': 'old', 'snippet': 'old'}]}))
    monkeypatch.setenv('SERPAPI_API_KEY', 'test-key')

    run_script(monkeypatch, '--mode=get_news', f'--data_path={ctti}', f'--SAVE_NEWS_LOG_PATH={logs}')

    assert fake_heavy_modules['queries'] == ['NCT01 clinical trial']
    assert fake_heavy_modules['api_keys'] == ['test-key']
    assert json.loads((logs / 'NCT01.json').read_text()) == {
        'news_results': [{'title': 'NCT01 clinical trial title', 'snippet': 'snippet'}]}
    assert json.loads((logs / 'NCT02.json').read_text())['news_results'][0]['title'] == 'old'
    assert sorted(os.listdir(logs)) == ['NCT01.json', 'NCT02.json']


def test_get_news_mode_second_half_with_continue_flag(tmp_path, monkeypatch, fake_heavy_modules):
    ctti = str(tmp_path / 'ctti')  # no trailing slash
    logs = tmp_path / 'logs'
    logs.mkdir()
    write_ctti(ctti)
    monkeypatch.setenv('SERPAPI_API_KEY', 'test-key')

    # The old flag name --CTTI_PATH still works.
    run_script(monkeypatch, '--mode=get_news', '--continue_from_prev_log=True',
               f'--CTTI_PATH={ctti}', f'--SAVE_NEWS_LOG_PATH={logs}')

    assert fake_heavy_modules['queries'] == ['NCT07 clinical trial', 'NCT08 clinical trial']
    assert sorted(os.listdir(logs)) == ['NCT07.json', 'NCT08.json']


def test_get_news_mode_nct_ids_to_process(tmp_path, monkeypatch, fake_heavy_modules):
    ctti = str(tmp_path / 'ctti') + '/'
    logs = tmp_path / 'logs'
    logs.mkdir()
    write_ctti(ctti)
    ids = tmp_path / 'ids.csv'
    pd.DataFrame({'nct_id': ['NCT02', 'NCT08', 'NCT03']}).to_csv(ids, index=False)
    monkeypatch.setenv('SERPAPI_API_KEY', 'test-key')

    run_script(monkeypatch, '--mode=get_news', '--data_path', ctti,
               f'--SAVE_NEWS_LOG_PATH={logs}', f'--NCT_IDS_TO_PROCESS={ids}')

    # NCT03 is filtered out by status; of NCT02 and NCT08 the first half is NCT02.
    assert fake_heavy_modules['queries'] == ['NCT02 clinical trial']


def test_get_news_mode_without_key_stops_before_searching(tmp_path, monkeypatch, fake_heavy_modules):
    logs = tmp_path / 'logs'
    logs.mkdir()
    monkeypatch.delenv('SERPAPI_API_KEY', raising=False)
    with pytest.raises(SystemExit):
        run_script(monkeypatch, '--mode=get_news', f'--data_path={tmp_path}/missing/', f'--SAVE_NEWS_LOG_PATH={logs}')
    assert fake_heavy_modules['queries'] == []
    assert os.listdir(logs) == []


def test_process_news_mode_writes_majority_sentiment_labels(tmp_path, monkeypatch, fake_heavy_modules):
    logs = tmp_path / 'logs'
    logs.mkdir()
    out = tmp_path / 'news_lfs.csv'
    logs_content = {
        'NCT01': {'news_results': [{'title': 'good', 'snippet': 'a'}, {'title': 'bad', 'snippet': 'b'},
                                   {'title': 'good', 'snippet': 'c'}]},
        'NCT02': {'news_results': [{'title': 'bad', 'snippet': 'x'}]},
        'NCT07': {'search_metadata': {'status': 'Success'}},
        'NCT08': {'news_results': [{'title': 'meh', 'snippet': 'y'}]},
        'NCT09': {'news_results': []},
    }
    for nct_id, content in logs_content.items():
        (logs / f'{nct_id}.json').write_text(json.dumps(content))

    run_script(monkeypatch, '--mode=process_news', f'--SAVE_NEWS_LOG_PATH={logs}',
               f'--SAVE_STUDY_NEWS_PATH={out}', '--SENTIMENT_MODEL=some/model')

    assert fake_heavy_modules['pipeline'] == [('sentiment-analysis', 'some/model')]
    assert fake_heavy_modules['queries'] == []
    df = pd.read_csv(out, keep_default_na=False)
    assert list(df.columns) == ['nct_id', '0', '1', '2', 'valid_sentiments', 'mode', 'lf']
    df = df.set_index('nct_id').sort_index()
    # NCT07 has no 'news_results' key and is left out.
    assert list(df.index) == ['NCT01', 'NCT02', 'NCT08', 'NCT09']
    assert df['mode'].tolist() == ['positive', 'negative', 'neutral', 'None']
    assert df['lf'].tolist() == [1, 0, 1, -1]
    assert df.loc['NCT01', 'valid_sentiments'] == "['positive', 'negative', 'positive']"
    assert df.loc['NCT01', '1'] == str({'title': 'bad', 'snippet': 'b', 'sentiment': 'negative', 'sentiment_prob': 0.5})
    assert df.loc['NCT02', '1'] == ''


def test_correspond_news_and_studies_is_not_implemented(monkeypatch, fake_heavy_modules):
    with pytest.raises(NotImplementedError):
        run_script(monkeypatch, '--mode=correspond_news_and_studies')


# ---------------------------------------------------------------- helpers

def test_parser_defaults():
    args = get_news.build_parser().parse_args([])
    assert vars(args) == {
        'mode': 'get_news', 'continue_from_prev_log': False, 'data_path': '../CTTI/',
        'SENTIMENT_MODEL': 'cardiffnlp/twitter-roberta-base-sentiment-latest',
        'SAVE_NEWS_LOG_PATH': './news_logs/', 'SAVE_STUDY_NEWS_PATH': './news_lfs.csv',
        'NCT_IDS_TO_PROCESS': None,
    }


@pytest.mark.parametrize('flag', ['--data_path', '--CTTI_PATH'])
def test_data_path_flag_and_its_old_name(flag):
    assert get_news.build_parser().parse_args([flag, '/data/ctti']).data_path == '/data/ctti'


def test_select_studies_keeps_completed_phase_1_to_3_drug_trials():
    studies, interventions = ctti_frames()
    assert get_news.select_studies(studies, interventions)['nct_id'].tolist() == ['NCT01', 'NCT02', 'NCT07', 'NCT08']


@pytest.mark.parametrize('n, first, second', [(4, [0, 1], [2, 3]), (5, [0, 1], [2, 3, 4]), (1, [], [0]), (0, [], [])])
def test_split_half(n, first, second):
    df = pd.DataFrame({'x': range(n)})
    assert get_news.split_half(df, False)['x'].tolist() == first
    assert get_news.split_half(df, True)['x'].tolist() == second


def test_scrape_news_with_injected_search(tmp_path):
    queries = []

    def search(query):
        queries.append(query)
        return {'search_metadata': {}} if query.startswith('NCT02') else {'news_results': [{'title': query}]}

    (tmp_path / 'NCT03.json').write_text('{"news_results": []}')
    get_news.scrape_news(['NCT01', 'NCT02', 'NCT03'], str(tmp_path), search=search)

    # NCT03's log is non-empty (it has a key), so it is not searched again.
    assert queries == ['NCT01 clinical trial', 'NCT02 clinical trial']
    assert json.loads((tmp_path / 'NCT02.json').read_text()) == {'search_metadata': {}}
    assert get_news.news_log_path(str(tmp_path), 'NCT01') == str(tmp_path / 'NCT01.json')


def test_add_sentiment_scores_title_and_snippet():
    seen = []

    def task(text):
        seen.append(text)
        return [{'label': 'negative', 'score': 0.25}]

    items = [{'title': 'Trial fails', 'snippet': 'endpoint missed', 'link': 'u'}]
    get_news.add_sentiment(items, task)
    assert seen == ['Trial fails endpoint missed']
    assert items == [{'title': 'Trial fails', 'snippet': 'endpoint missed', 'link': 'u',
                      'sentiment': 'negative', 'sentiment_prob': 0.25}]


def test_load_scored_news_skips_logs_without_results(tmp_path):
    (tmp_path / 'NCT01.json').write_text(json.dumps({'news_results': [{'title': 'good', 'snippet': ''}]}))
    (tmp_path / 'NCT02.json').write_text(json.dumps({'error': 'quota'}))
    news = get_news.load_scored_news(str(tmp_path), fake_sentiment)
    assert news == {'NCT01': [{'title': 'good', 'snippet': '', 'sentiment': 'positive', 'sentiment_prob': 0.5}]}


def test_build_news_lfs_votes_and_ties():
    def item(label):
        return {'sentiment': label}
    news = {
        'NCT01': [item('negative'), item('positive'), item('negative')],
        'NCT02': [item('neutral'), item('negative')],  # tie: first seen wins
        'NCT03': [item('Positive')],  # labels are case sensitive
        'NCT04': [],
    }
    df = get_news.build_news_lfs(news)
    assert df['nct_id'].tolist() == ['NCT01', 'NCT02', 'NCT03', 'NCT04']
    assert df['mode'].tolist() == ['negative', 'neutral', 'Positive', 'None']
    assert df['lf'].tolist() == [0, 1, -1, -1]
    assert df['valid_sentiments'].tolist()[3] == []
