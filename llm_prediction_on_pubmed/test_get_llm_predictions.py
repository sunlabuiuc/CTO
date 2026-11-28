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
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = types.SimpleNamespace(content=reply)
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
        _run_cli(monkeypatch, ['--save_path', str(tmp_path)])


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
    _run_cli(monkeypatch, ['--save_path', str(tmp_path)])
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
