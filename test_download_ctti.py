import os
import runpy
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402


SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'download_ctti.py')
NEWEST_URL = 'https://ctti-aact.example/2026-11-27-pipe.zip'
OLDER_URL = 'https://ctti-aact.example/2026-11-26-pipe.zip'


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


def test_script_downloads_the_given_url_to_the_default_folder(tmp_path, monkeypatch, capsys, fake_urlretrieve):
    monkeypatch.chdir(tmp_path)

    run_script(monkeypatch, '--url', NEWEST_URL)

    expected = os.path.join('./downloads', 'CTTI_new.zip')
    assert fake_urlretrieve == [(NEWEST_URL, expected)]
    assert (tmp_path / 'downloads' / 'CTTI_new.zip').read_text() == 'zip bytes'
    assert capsys.readouterr().out == f'Downloading url: {NEWEST_URL}\nSaved to {expected}\n'


def test_save_path_flag_sets_the_download_folder(tmp_path, monkeypatch, fake_urlretrieve):
    save_path = str(tmp_path / 'ctti' / 'latest')

    run_script(monkeypatch, '--save_path', save_path, f'--url={OLDER_URL}')

    assert fake_urlretrieve == [(OLDER_URL, os.path.join(save_path, 'CTTI_new.zip'))]
    assert (tmp_path / 'ctti' / 'latest' / 'CTTI_new.zip').read_text() == 'zip bytes'


@pytest.mark.parametrize('args', [[], ['--url', '']])
def test_missing_url_exits_with_the_sign_in_instructions(tmp_path, monkeypatch, capsys, fake_urlretrieve, args):
    save_path = tmp_path / 'ctti'

    with pytest.raises(SystemExit) as exit_info:
        run_script(monkeypatch, '--save_path', str(save_path), *args)

    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert 'error: --url is required' in err
    assert 'sign in at https://aact.ctti-clinicaltrials.org/snapshots' in err
    assert fake_urlretrieve == []
    assert not save_path.exists()


def test_download_errors_reach_the_caller(tmp_path, monkeypatch):
    def failing_urlretrieve(url, filename=None):
        raise OSError('connection reset')

    monkeypatch.setattr(urllib.request, 'urlretrieve', failing_urlretrieve)

    with pytest.raises(OSError, match='connection reset'):
        run_script(monkeypatch, '--save_path', str(tmp_path), '--url', NEWEST_URL)


def test_download_archive_returns_the_saved_path(tmp_path, capsys, fake_urlretrieve):
    import download_ctti

    path = download_ctti.download_archive(OLDER_URL, str(tmp_path))

    assert path == str(tmp_path / 'CTTI_new.zip')
    assert fake_urlretrieve == [(OLDER_URL, path)]
    assert capsys.readouterr().out == f'Downloading url: {OLDER_URL}\nSaved to {path}\n'


def test_parser_defaults():
    import download_ctti

    assert vars(download_ctti.build_parser().parse_args([])) == {'save_path': './downloads', 'url': None}


def test_script_runs_without_selenium(tmp_path, monkeypatch, fake_urlretrieve):
    monkeypatch.setitem(sys.modules, 'selenium', None)  # any browser import would now fail
    monkeypatch.delitem(sys.modules, 'download_ctti', raising=False)

    run_script(monkeypatch, '--save_path', str(tmp_path), '--url', NEWEST_URL)

    assert fake_urlretrieve == [(NEWEST_URL, os.path.join(str(tmp_path), 'CTTI_new.zip'))]
