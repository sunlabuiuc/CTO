"""Tests for get_llm_predictions.py with a fake OpenAI-style client, so no key or network is needed."""

import json
import os
import runpy
import sys
import types

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import get_llm_predictions

SCRIPT = os.path.join(HERE, 'get_llm_predictions.py')


class _FakeClient:
    """Mimics client.chat.completions.create(...).choices[0].message.content."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.reasoning = None
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = types.SimpleNamespace(content=reply, reasoning=self.reasoning)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


def _row(nct_id, title='Article title'):
    row = {'nct_id': nct_id, 'official_title': f'Official {nct_id}'}
    for k in (1, 2):
        row.update({
            f'top_{k}_similar_article_title': title if k == 1 else '',
            f'top_{k}_similar_article_type': 'result',
            f'top_{k}_similar_article_journal': 'J',
            f'top_{k}_similar_article_pub_date': '2016',
            f'top_{k}_similar_article_abstract': 'abstract',
        })
    return row


def _layout(tmp_path, rows):
    base = tmp_path / 'llm_predictions_on_pubmed'
    save_path = base / 'gpt_responses'
    save_path.mkdir(parents=True)
    top2 = base / 'top_2_extracted_pubmed_articles.csv'
    pd.DataFrame(rows).to_csv(top2, index=False)
    return str(top2), str(save_path)


def test_main_saves_json_or_text_replies_and_logs_new_and_updated(tmp_path):
    rows = [_row('NCT001'), _row('NCT002', title=''), _row('NCT003'), _row('NCT004'), _row('NCT005')]
    top2, save_path = _layout(tmp_path, rows)
    with open(os.path.join(save_path, 'NCT001_gpt_response.json'), 'w') as f:
        f.write('{"outcome": "old"}')
    client = _FakeClient([
        '  {"outcome": "success", "description": "ok"}\n',
        'Sure! {"outcome": "fail", broken json  \n',
        RuntimeError('rate limited'),
    ])

    get_llm_predictions.main(top2, save_path, 'my-model', client,
                             upd_nct=['NCT001', 'NCT002', 'NCT004', 'NCT005'])

    # NCT002 has no article and NCT003 is not in the update list, so only three requests go out.
    assert len(client.calls) == 3
    for call in client.calls:
        assert call['model'] == 'my-model'
        assert call['temperature'] == 0.2
        assert [m['role'] for m in call['messages']] == ['user']

    with open(os.path.join(save_path, 'NCT001_gpt_response.json')) as f:
        assert json.load(f) == {'outcome': 'success', 'description': 'ok'}
    with open(os.path.join(save_path, 'NCT004_gpt_response.txt')) as f:
        assert f.read() == 'Sure! {"outcome": "fail", broken json'
    assert sorted(os.listdir(save_path)) == ['NCT001_gpt_response.json', 'NCT004_gpt_response.txt']

    with open(tmp_path / 'gpt_response_updated_new_nct_id.txt') as f:
        log = f.read()
    assert "Updated nct_ids: ['NCT001']" in log
    assert "New nct_ids: ['NCT004', 'NCT005']" in log


def test_main_passes_temperature_through(tmp_path):
    top2, save_path = _layout(tmp_path, [_row('NCT001')])
    client = _FakeClient(['{"outcome": "unsure"}'])
    get_llm_predictions.main(top2, save_path, 'm', client, upd_nct=['NCT001'], temperature=0.7)
    assert client.calls[0]['temperature'] == 0.7


def test_dev_mode_stops_after_ten_saved_replies(tmp_path):
    ids = [f'NCT{i:03d}' for i in range(12)]
    top2, save_path = _layout(tmp_path, [_row(n) for n in ids])
    client = _FakeClient(['{"outcome": "success"}'] * 12)
    get_llm_predictions.main(top2, save_path, 'm', client, upd_nct=ids, dev=True)
    assert len(client.calls) == 10


# ---------- command line ----------

def _run_cli(monkeypatch, argv):
    monkeypatch.setattr(sys, 'argv', [SCRIPT] + argv)
    runpy.run_path(SCRIPT, run_name='__main__')


def test_cli_requires_openai_key(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(ValueError, match='Please set the OPENAI_API_KEY'):
        _run_cli(monkeypatch, ['--save_path', str(tmp_path), '--backend', 'openai'])


def test_cli_requires_azure_key(tmp_path, monkeypatch):
    monkeypatch.delenv('AZURE_OPENAI_API_KEY', raising=False)
    with pytest.raises(ValueError, match='Please set the AZURE_OPENAI_API_KEY'):
        _run_cli(monkeypatch, ['--save_path', str(tmp_path), '--azure'])


def test_cli_requires_save_path(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    with pytest.raises(ValueError, match='Please provide the path to save the LLM decisions'):
        _run_cli(monkeypatch, [])


@pytest.fixture
def fake_openai(monkeypatch):
    """Fake openai module whose client classes record their constructor kwargs and reply with fixed JSON."""
    made = []

    def client_class(kind):
        def make(**kwargs):
            client = _FakeClient(['{"outcome": "success"}'] * 5)
            served = [types.SimpleNamespace(id='Qwen/Qwen3.8-27B')]
            client.models = types.SimpleNamespace(list=lambda: types.SimpleNamespace(data=served))
            made.append((kind, kwargs, client))
            return client
        return make

    fake = types.ModuleType('openai')
    fake.OpenAI = client_class('openai')
    fake.AzureOpenAI = client_class('azure')
    monkeypatch.setitem(sys.modules, 'openai', fake)
    return made


def _cli_layout(tmp_path):
    top2, save_path = _layout(tmp_path, [_row('NCT001'), _row('NCT002')])
    np.save(tmp_path / 'llm_predictions_on_pubmed' / 'updated_new_nct_id.npy', ['NCT002'])
    return save_path


def test_cli_uses_openai_key_from_environment(tmp_path, monkeypatch, fake_openai):
    save_path = _cli_layout(tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    _run_cli(monkeypatch, ['--save_path', str(tmp_path), '--backend', 'openai'])
    [(kind, kwargs, client)] = fake_openai
    assert (kind, kwargs) == ('openai', {'api_key': 'sk-test'})
    assert [c['model'] for c in client.calls] == ['gpt-3.5-turbo']   # only NCT002 is in the update list
    assert os.listdir(save_path) == ['NCT002_gpt_response.json']


def test_cli_uses_azure_settings_from_environment(tmp_path, monkeypatch, fake_openai):
    _cli_layout(tmp_path)
    for name, value in (('AZURE_OPENAI_API_KEY', 'az-key'), ('OPENAI_API_BASE', 'https://example.invalid'),
                        ('OPENAI_API_VERSION', '2024-01-01'), ('AZURE_OPENAI_DEPLOYMENT', 'my-deploy')):
        monkeypatch.setenv(name, value)
    _run_cli(monkeypatch, ['--save_path', str(tmp_path), '--azure'])
    [(kind, kwargs, client)] = fake_openai
    assert kind == 'azure'
    assert kwargs == {'api_key': 'az-key', 'azure_endpoint': 'https://example.invalid',
                      'azure_deployment': 'my-deploy', 'api_version': '2024-01-01'}
    assert [c['model'] for c in client.calls] == ['my-deploy']


def test_request_carries_the_filled_prompt_not_the_template(tmp_path):
    # Regression: from 2024-10-31 the request sent the raw template, so the model never saw the trial.
    row = _row('NCT009')
    row['top_1_similar_article_abstract'] = 'Primary endpoint met with p<0.001.'
    top2, save_path = _layout(tmp_path, [row])
    client = _FakeClient(['{"outcome": "success"}'])

    get_llm_predictions.main(top2, save_path, 'my-model', client, upd_nct=['NCT009'])

    content = client.calls[0]['messages'][0]['content']
    assert 'NCT009' in content and 'Official NCT009' in content
    assert 'Primary endpoint met with p<0.001.' in content
    for placeholder in ('[NCT ID]', '[CLINICAL TRIAL TITLE]', '[ABSTRACT]'):
        assert placeholder not in content


# ---------- local models through vLLM ----------

def test_vllm_request_options_follow_the_model_card():
    plain = get_llm_predictions.request_options('vllm', thinking=False, seed=0, json_mode=True, max_tokens=4096)
    assert plain == {
        'temperature': 0.7, 'top_p': 0.8, 'presence_penalty': 1.5, 'max_tokens': 4096, 'seed': 0,
        'response_format': {'type': 'json_object'},
        'extra_body': {'top_k': 20, 'min_p': 0.0, 'chat_template_kwargs': {'enable_thinking': False}},
    }
    thinking = get_llm_predictions.request_options('vllm', thinking=True)
    assert (thinking['temperature'], thinking['top_p'], thinking['presence_penalty']) == (1.0, 0.95, 0.0)
    assert thinking['extra_body']['chat_template_kwargs'] == {'enable_thinking': True}
    assert 'response_format' not in thinking and 'seed' not in thinking
    assert get_llm_predictions.request_options('vllm', temperature=0.0)['temperature'] == 0.0


def test_hosted_request_options_keep_the_original_temperature():
    assert get_llm_predictions.request_options('openai') == {'temperature': 0.2}
    assert get_llm_predictions.request_options('azure', temperature=0.5, max_tokens=100) == \
        {'temperature': 0.5, 'max_tokens': 100}


def test_answer_text_drops_a_think_block():
    msg = types.SimpleNamespace(content='<think>\nweighing p-values\n</think>\n\n {"outcome": "fail"} ')
    assert get_llm_predictions.answer_text(msg) == '{"outcome": "fail"}'
    assert get_llm_predictions.answer_text(types.SimpleNamespace(content=None)) == ''


def test_main_sends_the_given_options_and_runs_concurrently(tmp_path):
    ids = [f'NCT{i:03d}' for i in range(8)]
    top2, save_path = _layout(tmp_path, [_row(n) for n in ids])
    client = _FakeClient(['{"outcome": "success"}'] * 8)
    options = get_llm_predictions.request_options('vllm', seed=3)
    results = get_llm_predictions.main(top2, save_path, 'Qwen/Qwen3.8-27B', client, upd_nct=None,
                                       options=options, concurrency=4)
    assert results == ['json'] * 8                       # upd_nct=None means every trial
    assert sorted(os.listdir(save_path)) == [f'{n}_gpt_response.json' for n in ids]
    for call in client.calls:
        assert call['seed'] == 3 and call['extra_body']['top_k'] == 20 and 'temperature' in call


def test_cli_vllm_backend_uses_the_local_server(tmp_path, monkeypatch, fake_openai):
    save_path = _cli_layout(tmp_path)
    ids_file = tmp_path / 'pilot.txt'
    ids_file.write_text('NCT001\n')
    monkeypatch.delenv('LLM_API_KEY', raising=False)
    _run_cli(monkeypatch, ['--save_path', str(tmp_path), '--base_url', 'http://gpu-box:8000/v1',
                           '--nct_ids', str(ids_file), '--seed', '7', '--max_tokens', '2048'])
    [(kind, kwargs, client)] = fake_openai
    assert (kind, kwargs) == ('openai', {'base_url': 'http://gpu-box:8000/v1', 'api_key': 'EMPTY', 'timeout': 10800})
    [call] = client.calls                                 # --nct_ids overrides the update list
    assert call['model'] == 'Qwen/Qwen3.8-27B' and call['seed'] == 7 and call['max_tokens'] == 2048
    assert call['extra_body']['chat_template_kwargs'] == {'enable_thinking': True}   # thinking is on by default
    assert call['temperature'] == 1.0
    assert os.listdir(save_path) == ['NCT001_gpt_response.json']
    with open(tmp_path / 'llm_predictions_on_pubmed' / 'llm_run_config.json') as f:
        config = json.load(f)
    assert config['backend'] == 'vllm' and config['model'] == 'Qwen/Qwen3.8-27B'
    assert config['served_models'] == ['Qwen/Qwen3.8-27B'] and config['thinking'] is True
    assert config['request_options']['seed'] == 7 and config['nct_ids'] == str(ids_file)


def test_cli_vllm_backend_refuses_a_model_the_server_does_not_serve(tmp_path, monkeypatch, fake_openai):
    _cli_layout(tmp_path)
    with pytest.raises(ValueError, match='is not served at'):
        _run_cli(monkeypatch, ['--save_path', str(tmp_path), '--model', 'Qwen/Other'])


def test_read_nct_ids_from_csv_or_text(tmp_path):
    (tmp_path / 'ids.csv').write_text('nct_id,label\nNCT1,1\nNCT2,0\n')
    (tmp_path / 'ids.txt').write_text('NCT3\n\nNCT4\n')
    assert get_llm_predictions.read_nct_ids(str(tmp_path / 'ids.csv')) == ['NCT1', 'NCT2']
    assert get_llm_predictions.read_nct_ids(str(tmp_path / 'ids.txt')) == ['NCT3', 'NCT4']


def test_thinking_is_the_default_and_reasoning_effort_reaches_the_template():
    default = get_llm_predictions.request_options('vllm')
    assert default['extra_body']['chat_template_kwargs'] == {'enable_thinking': True}
    medium = get_llm_predictions.request_options('vllm', reasoning_effort='medium')
    assert medium['extra_body']['chat_template_kwargs'] == {'enable_thinking': True, 'reasoning_effort': 'medium'}
    off = get_llm_predictions.request_options('vllm', thinking=False, reasoning_effort='low')
    assert off['extra_body']['chat_template_kwargs'] == {'enable_thinking': False}


def test_reasoning_is_saved_beside_the_reply(tmp_path):
    top2, save_path = _layout(tmp_path, [_row('NCT001'), _row('NCT002')])
    client = _FakeClient(['{"outcome": "success"}', '{"outcome": "fail"}'])
    client.reasoning = '  The primary endpoint p-value is 0.01, so the trial met it.  '
    get_llm_predictions.main(top2, save_path, 'm', client, upd_nct=None)
    assert sorted(os.listdir(save_path)) == ['NCT001_gpt_reasoning.txt', 'NCT001_gpt_response.json',
                                             'NCT002_gpt_reasoning.txt', 'NCT002_gpt_response.json']
    with open(os.path.join(save_path, 'NCT001_gpt_reasoning.txt')) as f:
        assert f.read() == 'The primary endpoint p-value is 0.01, so the trial met it.'


def test_reasoning_text_reads_either_field_name():
    assert get_llm_predictions.reasoning_text(types.SimpleNamespace(content='x', reasoning=' r ')) == 'r'
    msg = types.SimpleNamespace(content='x', model_extra={'reasoning_content': 'rc'})
    assert get_llm_predictions.reasoning_text(msg) == 'rc'
    assert get_llm_predictions.reasoning_text(types.SimpleNamespace(content='x')) == ''


def test_cli_reasoning_effort_and_no_thinking(tmp_path, monkeypatch, fake_openai):
    _cli_layout(tmp_path)
    _run_cli(monkeypatch, ['--save_path', str(tmp_path), '--reasoning_effort', 'medium', '--timeout', '60'])
    _run_cli(monkeypatch, ['--save_path', str(tmp_path), '--no-thinking'])
    first, second = (client.calls[0] for _, _, client in fake_openai)
    assert first['extra_body']['chat_template_kwargs'] == {'enable_thinking': True, 'reasoning_effort': 'medium'}
    assert second['extra_body']['chat_template_kwargs'] == {'enable_thinking': False}
    assert second['temperature'] == 0.7
    assert fake_openai[0][1]['timeout'] == 60 and fake_openai[1][1]['timeout'] == 10800
