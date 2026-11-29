import os
import runpy
import sys
import types
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'download_ctti.py')
NEWEST_URL = 'https://ctti-aact.example/2026-11-27-pipe.zip'
OLDER_URL = 'https://ctti-aact.example/2026-11-26-pipe.zip'


class FakeOption:
    def __init__(self, value):
        self.value = value

    def get_attribute(self, name):
        assert name == 'value'
        return self.value


class FakeSelect:
    def __init__(self, dropdown):
        # The AACT dropdown starts with a "Select file to download" placeholder, then the newest archive.
        self.options = [FakeOption(''), FakeOption(NEWEST_URL), FakeOption(OLDER_URL)]

    def select_by_index(self, index):
        assert index == 1


class FakeOptions:
    def __init__(self):
        self.arguments = []
        self.experimental = {}

    def add_argument(self, argument):
        self.arguments.append(argument)

    def add_experimental_option(self, name, value):
        self.experimental[name] = value


class FakeChrome:
    instances = []

    def __init__(self, options=None):
        self.options = options
        self.visited = []
        self.quit_called = False
        FakeChrome.instances.append(self)

    def get(self, url):
        self.visited.append(url)

    def quit(self):
        self.quit_called = True


class FakeWait:
    def __init__(self, driver, timeout):
        self.driver = driver

    def until(self, condition):
        return condition(self.driver)


def presence_of_element_located(locator):
    return lambda driver: ('dropdown', locator)


@pytest.fixture
def fake_selenium(monkeypatch):
    """Install a stand-in selenium package so the script runs without Chrome or a network."""
    FakeChrome.instances = []
    attrs = {
        'selenium': {},
        'selenium.webdriver': {'Chrome': FakeChrome},
        'selenium.webdriver.chrome': {},
        'selenium.webdriver.chrome.options': {'Options': FakeOptions},
        'selenium.webdriver.common': {},
        'selenium.webdriver.common.by': {'By': types.SimpleNamespace(CLASS_NAME='class name', XPATH='xpath')},
        'selenium.webdriver.support': {},
        'selenium.webdriver.support.expected_conditions': {
            'presence_of_element_located': presence_of_element_located},
        'selenium.webdriver.support.ui': {'Select': FakeSelect, 'WebDriverWait': FakeWait},
    }
    modules = {name: types.ModuleType(name) for name in attrs}
    for name, module in modules.items():
        for key, value in attrs[name].items():
            setattr(module, key, value)
        parent, _, child = name.rpartition('.')
        if parent:
            setattr(modules[parent], child, module)
        monkeypatch.setitem(sys.modules, name, module)
    return FakeChrome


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


def test_script_downloads_newest_archive_to_default_folder(tmp_path, monkeypatch, capsys,
                                                           fake_selenium, fake_urlretrieve):
    monkeypatch.chdir(tmp_path)

    run_script(monkeypatch)

    expected = os.path.join('./downloads', 'CTTI_new.zip')
    assert fake_urlretrieve == [(NEWEST_URL, expected)]
    assert (tmp_path / 'downloads' / 'CTTI_new.zip').read_text() == 'zip bytes'
    (driver,) = fake_selenium.instances
    assert driver.visited == ['https://aact.ctti-clinicaltrials.org/pipe_files']
    assert '--headless' in driver.options.arguments
    assert driver.options.experimental['prefs'] == {'download.default_directory': './downloads'}
    out = capsys.readouterr().out
    assert f'Downloading url: {NEWEST_URL}\n' in out
    assert f'Saved to {expected}\n' in out


def test_save_path_flag_sets_download_folder_and_quits_browser(tmp_path, monkeypatch, capsys,
                                                               fake_selenium, fake_urlretrieve):
    save_path = str(tmp_path / 'ctti' / 'latest')

    run_script(monkeypatch, '--save_path', save_path)

    assert fake_urlretrieve == [(NEWEST_URL, os.path.join(save_path, 'CTTI_new.zip'))]
    (driver,) = fake_selenium.instances
    assert driver.options.experimental['prefs'] == {'download.default_directory': save_path}
    assert driver.quit_called


def test_browser_is_closed_when_the_download_fails(tmp_path, monkeypatch, fake_selenium):
    def failing_urlretrieve(url, filename=None):
        raise OSError('connection reset')

    monkeypatch.setattr(urllib.request, 'urlretrieve', failing_urlretrieve)

    with pytest.raises(OSError):
        run_script(monkeypatch, '--save_path', str(tmp_path))
    assert fake_selenium.instances[0].quit_called


def test_find_newest_archive_url_skips_the_placeholder_option(fake_selenium):
    import download_ctti

    driver = FakeChrome()
    assert download_ctti.find_newest_archive_url(driver) == NEWEST_URL
    assert driver.visited == [download_ctti.PIPE_FILES_URL]


def test_download_archive_returns_the_saved_path(tmp_path, capsys, fake_urlretrieve):
    import download_ctti

    path = download_ctti.download_archive(OLDER_URL, str(tmp_path))

    assert path == str(tmp_path / 'CTTI_new.zip')
    assert fake_urlretrieve == [(OLDER_URL, path)]
    assert capsys.readouterr().out == f'Downloading url: {OLDER_URL}\nSaved to {path}\n'


def test_module_imports_without_selenium(monkeypatch):
    monkeypatch.setitem(sys.modules, 'selenium', None)
    monkeypatch.delitem(sys.modules, 'download_ctti', raising=False)
    import download_ctti

    assert download_ctti.OUTPUT_NAME == 'CTTI_new.zip'


def test_url_flag_downloads_that_archive_without_a_browser(tmp_path, monkeypatch, capsys, fake_urlretrieve):
    monkeypatch.setitem(sys.modules, 'selenium', None)  # any browser import would now fail
    save_path = str(tmp_path / 'ctti')

    run_script(monkeypatch, '--save_path', save_path, '--url', OLDER_URL)

    expected = os.path.join(save_path, 'CTTI_new.zip')
    assert fake_urlretrieve == [(OLDER_URL, expected)]
    assert (tmp_path / 'ctti' / 'CTTI_new.zip').read_text() == 'zip bytes'
    assert capsys.readouterr().out == f'Downloading url: {OLDER_URL}\nSaved to {expected}\n'


def test_url_flag_is_off_by_default(tmp_path, monkeypatch, fake_selenium, fake_urlretrieve):
    run_script(monkeypatch, '--save_path', str(tmp_path))

    # Without --url the archive is still looked up in the browser.
    assert len(fake_selenium.instances) == 1
    assert fake_urlretrieve == [(NEWEST_URL, os.path.join(str(tmp_path), 'CTTI_new.zip'))]
