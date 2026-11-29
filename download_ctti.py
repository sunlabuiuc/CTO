"""Download the newest CTTI (AACT) pipe-delimited flat-file archive.

Opens the AACT pipe-files page in headless Chrome, reads the newest archive's URL from the file
dropdown and saves the archive as <save_path>/CTTI_new.zip. Needs selenium and a Chrome install.

AACT has since retired that page (it answers 404) and lists its snapshots only to signed-in users, so the
lookup no longer finds an archive. With --url the script skips the browser and downloads the given archive
over plain HTTP: sign in on the AACT site, copy the link of the newest flat-file snapshot and pass it.
"""
import argparse
import os
import urllib.request

PIPE_FILES_URL = 'https://aact.ctti-clinicaltrials.org/pipe_files'
OUTPUT_NAME = 'CTTI_new.zip'


def make_driver(download_path):
    """Headless Chrome that saves browser downloads to download_path."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options

    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_experimental_option("prefs", {"download.default_directory": download_path})
    return webdriver.Chrome(options=chrome_options)


def find_newest_archive_url(driver):
    """Return the URL of the newest archive listed in the AACT pipe-files dropdown."""
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import Select, WebDriverWait

    driver.get(PIPE_FILES_URL)
    # Wait until the dropdown is populated (wait up to 20 seconds)
    dropdown = WebDriverWait(driver, 20).until(
        EC.presence_of_element_located((By.XPATH, '//select[@class="form-select"]')))
    select = Select(dropdown)
    # Option 0 is the "Select file to download" placeholder; option 1 is the newest archive.
    select.select_by_index(1)
    return select.options[1].get_attribute('value')


def download_archive(url, save_path):
    """Save url as <save_path>/CTTI_new.zip and return that path."""
    output_path = os.path.join(save_path, OUTPUT_NAME)
    print("Downloading url:", url)
    urllib.request.urlretrieve(url, filename=output_path)
    print("Saved to", output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save_path', default='./downloads',
                        help='folder to save CTTI_new.zip into (created if missing)')
    parser.add_argument('--url', default=None,
                        help='archive URL to download directly, without a browser (copy it from the AACT '
                             'snapshot list after signing in); default looks it up on the pipe-files page')
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    if args.url:
        download_archive(args.url, args.save_path)
        return
    driver = make_driver(args.save_path)
    try:
        url = find_newest_archive_url(driver)
        download_archive(url, args.save_path)
    finally:
        driver.quit()


if __name__ == "__main__":
    main()
