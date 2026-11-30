import email.message
import io
import json
import os
import runpy
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402


SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'download_ctti.py')
NEWEST_URL = 'https://ctti-aact.example/2026-11-27-pipe.zip'
OLDER_URL = 'https://ctti-aact.example/2026-11-26-pipe.zip'
API_KEY = 'test-key-5f3a9c'
API = 'https://aact.ctti-clinicaltrials.org/api/v1'
SNAPSHOT = {'id': 4529, 'type': 'flat', 'created_at': '2026-11-25T06:17:20Z', 'size_bytes': 2577505898}
SIGNED_URL = 'https://spaces.example/hjob0c?X-Amz-Expires=300&X-Amz-Signature=abc123'


class FakeResponse(io.BytesIO):
    status = 200


def http_error(url, code, headers=None, body=b''):
    message = email.message.Message()
    for name, value in (headers or {}).items():
        message[name] = value
    return urllib.error.HTTPError(url, code, 'error', message, io.BytesIO(body))


@pytest.fixture
def fake_api(monkeypatch):
    """Stand in for the AACT API: flat/latest describes SNAPSHOT and its download endpoint redirects to SIGNED_URL.

    Tests can replace calls['routes'][url] with a function of the request.
    """
    calls = {'requests': [], 'handlers': []}

    def latest(request):
        return FakeResponse(json.dumps({'data': SNAPSHOT}).encode())

    def download(request):
        raise http_error(request.full_url, 302, {'Location': SIGNED_URL})

    calls['routes'] = {f'{API}/snapshots/flat/latest': latest, f'{API}/snapshots/flat/4529/download': download}

    class Opener:
        def open(self, request, timeout=None):
            calls['requests'].append((request.full_url, request.get_header('Authorization'), timeout))
            return calls['routes'][request.full_url](request)

    def build_opener(*handlers):
        calls['handlers'].append(handlers)
        return Opener()

    monkeypatch.setattr(urllib.request, 'build_opener', build_opener)
    monkeypatch.delenv('AACT_API_KEY', raising=False)
    return calls


@pytest.fixture
def fake_urlretrieve(monkeypatch):
    calls = []

    def urlretrieve(url, filename=None):
        calls.append((url, filename))
        with open(filename, 'w') as f:
            f.write('zip bytes')
        return filename, None

    monkeypatch.setattr(urllib.request, 'urlretrieve', urlretrieve)
    return calls


def run_script(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', [SCRIPT, *args])
    runpy.run_path(SCRIPT, run_name='__main__')


def test_api_route_downloads_the_newest_snapshot(tmp_path, monkeypatch, capsys, fake_api, fake_urlretrieve):
    import download_ctti
    monkeypatch.setenv('AACT_API_KEY', API_KEY)
    monkeypatch.chdir(tmp_path)

    run_script(monkeypatch)

    bearer, timeout = f'Bearer {API_KEY}', download_ctti.API_TIMEOUT
    assert fake_api['requests'] == [(f'{API}/snapshots/flat/latest', bearer, timeout),
                                    (f'{API}/snapshots/flat/4529/download', bearer, timeout)]
    # Redirects are not followed, so the key goes to AACT only; the archive is fetched without it.
    assert [[h.__name__ for h in handlers] for handlers in fake_api['handlers']] == [['NoRedirect']] * 2
    expected = os.path.join('./downloads', 'CTTI_new.zip')
    assert fake_urlretrieve == [(SIGNED_URL, expected)]
    assert (tmp_path / 'downloads' / 'CTTI_new.zip').read_text() == 'zip bytes'
    assert capsys.readouterr().out == ('AACT snapshot 4529 created 2026-11-25T06:17:20Z (2577505898 bytes)\n'
                                       'Downloading url: https://spaces.example/hjob0c\n'
                                       f'Saved to {expected}\n')


def test_key_is_never_printed(tmp_path, monkeypatch, capsys, fake_api, fake_urlretrieve):
    monkeypatch.setenv('AACT_API_KEY', API_KEY)
    run_script(monkeypatch, '--save_path', str(tmp_path))
    with pytest.raises(SystemExit):
        run_script(monkeypatch, '--help')

    captured = capsys.readouterr()
    assert API_KEY not in captured.out + captured.err
    assert 'AACT_API_KEY' in captured.out


def test_api_key_flag_overrides_the_environment(tmp_path, monkeypatch, fake_api, fake_urlretrieve):
    monkeypatch.setenv('AACT_API_KEY', 'from-the-environment')

    run_script(monkeypatch, '--save_path', str(tmp_path), '--api_key', API_KEY)

    assert {auth for _, auth, _ in fake_api['requests']} == {f'Bearer {API_KEY}'}


@pytest.mark.parametrize('with_key', [True, False])
def test_url_route_skips_the_api(tmp_path, monkeypatch, capsys, fake_api, fake_urlretrieve, with_key):
    if with_key:
        monkeypatch.setenv('AACT_API_KEY', API_KEY)
    save_path = str(tmp_path / 'ctti' / 'latest')

    run_script(monkeypatch, '--save_path', save_path, f'--url={OLDER_URL}')

    assert fake_api['requests'] == []
    expected = os.path.join(save_path, 'CTTI_new.zip')
    assert fake_urlretrieve == [(OLDER_URL, expected)]
    assert capsys.readouterr().out == f'Downloading url: {OLDER_URL}\nSaved to {expected}\n'


@pytest.mark.parametrize('args', [[], ['--url', ''], ['--api_key', '']])
def test_missing_key_and_url_exits_with_instructions(tmp_path, monkeypatch, capsys, fake_api, fake_urlretrieve, args):
    save_path = tmp_path / 'ctti'

    with pytest.raises(SystemExit) as exit_info:
        run_script(monkeypatch, '--save_path', str(save_path), *args)

    assert exit_info.value.code == 2
    err = ' '.join(capsys.readouterr().err.split())
    assert ('error: an AACT API key or --url is required: sign in at https://aact.ctti-clinicaltrials.org and '
            'create an API key, then set AACT_API_KEY (or pass --api_key), or pass a snapshot link with --url') in err
    assert fake_api['requests'] == [] and fake_urlretrieve == []
    assert not save_path.exists()


def test_rejected_key_is_reported_without_the_key(tmp_path, monkeypatch, capsys, fake_api, fake_urlretrieve):
    def unauthorized(request):
        raise http_error(request.full_url, 401, body=b'{"error":{"code":"invalid_api_key"}}')
    fake_api['routes'][f'{API}/snapshots/flat/latest'] = unauthorized
    monkeypatch.setenv('AACT_API_KEY', API_KEY)

    with pytest.raises(RuntimeError, match='HTTP 401 for /snapshots/flat/latest') as error:
        run_script(monkeypatch, '--save_path', str(tmp_path))

    assert 'invalid_api_key' in str(error.value) and API_KEY not in str(error.value)
    captured = capsys.readouterr()
    assert API_KEY not in captured.out + captured.err
    assert fake_urlretrieve == []


def test_latest_snapshot_returns_the_api_description(fake_api):
    import download_ctti

    assert download_ctti.latest_snapshot(API_KEY) == SNAPSHOT


def test_download_endpoint_must_redirect(fake_api):
    import download_ctti
    fake_api['routes'][f'{API}/snapshots/flat/4529/download'] = lambda request: FakeResponse(b'{}')

    with pytest.raises(RuntimeError, match='HTTP 200 instead of a redirect'):
        download_ctti.resolve_download_url(4529, API_KEY)


def test_download_endpoint_errors_are_reported(fake_api):
    import download_ctti

    def not_found(request):
        raise http_error(request.full_url, 404, body=b'{"error":{"code":"not_found"}}')
    fake_api['routes'][f'{API}/snapshots/flat/4529/download'] = not_found

    with pytest.raises(RuntimeError, match='HTTP 404 for /snapshots/flat/4529/download'):
        download_ctti.resolve_download_url(4529, API_KEY)


def test_relative_redirect_is_resolved_against_the_api(fake_api):
    import download_ctti

    def relative(request):
        raise http_error(request.full_url, 302, {'Location': '/files/20261125_export_ctgov.zip'})
    fake_api['routes'][f'{API}/snapshots/flat/4529/download'] = relative

    url = download_ctti.resolve_download_url(4529, API_KEY)
    assert url == 'https://aact.ctti-clinicaltrials.org/files/20261125_export_ctgov.zip'


def test_download_errors_reach_the_caller(tmp_path, monkeypatch):
    def failing_urlretrieve(url, filename=None):
        raise OSError('connection reset')

    monkeypatch.setattr(urllib.request, 'urlretrieve', failing_urlretrieve)

    with pytest.raises(OSError, match='connection reset'):
        run_script(monkeypatch, '--save_path', str(tmp_path), '--url', NEWEST_URL)


def test_download_archive_returns_the_saved_path(tmp_path, capsys, fake_urlretrieve):
    import download_ctti

    path = download_ctti.download_archive(SIGNED_URL, str(tmp_path))

    assert path == str(tmp_path / 'CTTI_new.zip')
    assert fake_urlretrieve == [(SIGNED_URL, path)]
    # The signature in the query string is not printed.
    assert capsys.readouterr().out == f'Downloading url: https://spaces.example/hjob0c\nSaved to {path}\n'


def test_parser_defaults(monkeypatch):
    import download_ctti

    monkeypatch.delenv('AACT_API_KEY', raising=False)
    assert vars(download_ctti.build_parser().parse_args([])) == {'save_path': './downloads', 'api_key': None,
                                                                  'url': None}
    monkeypatch.setenv('AACT_API_KEY', API_KEY)
    assert download_ctti.build_parser().parse_args([]).api_key == API_KEY


def test_script_runs_without_selenium(tmp_path, monkeypatch, fake_urlretrieve):
    monkeypatch.setitem(sys.modules, 'selenium', None)  # any browser import would now fail
    monkeypatch.delitem(sys.modules, 'download_ctti', raising=False)

    run_script(monkeypatch, '--save_path', str(tmp_path), '--url', NEWEST_URL)

    assert fake_urlretrieve == [(NEWEST_URL, os.path.join(str(tmp_path), 'CTTI_new.zip'))]
