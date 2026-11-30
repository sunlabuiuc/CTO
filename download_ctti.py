"""Download the newest CTTI (AACT) pipe-delimited flat-file archive.

By default the script asks the AACT API for the newest flat-file snapshot, follows its download link and
saves the archive as <save_path>/CTTI_new.zip. The API needs a key: sign in at
https://aact.ctti-clinicaltrials.org (sign-in is free), create an API key and set AACT_API_KEY or pass
--api_key. With --url the script downloads that archive link instead and needs no key.
"""
import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request

AACT_URL = 'https://aact.ctti-clinicaltrials.org'
API_URL = AACT_URL + '/api/v1'
LATEST_PATH = '/snapshots/flat/latest'
DOWNLOAD_PATH = '/snapshots/flat/{snapshot_id}/download'
API_TIMEOUT = 60  # seconds per API request
REDIRECT_CODES = (301, 302, 303, 307, 308)
OUTPUT_NAME = 'CTTI_new.zip'
MISSING_SOURCE_MESSAGE = (f'an AACT API key or --url is required: sign in at {AACT_URL} and create an API key, '
                          'then set AACT_API_KEY (or pass --api_key), or pass a snapshot link with --url')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hand redirects back to the caller, so the API key is sent to AACT only and never to the file host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_api(path, api_key):
    """Open API_URL + path with the key as a bearer token, without following redirects."""
    request = urllib.request.Request(API_URL + path, headers={'Authorization': f'Bearer {api_key}',
                                                              'Accept': 'application/json'})
    return urllib.request.build_opener(NoRedirect).open(request, timeout=API_TIMEOUT)


def latest_snapshot(api_key):
    """The newest flat-file snapshot as the API describes it: a dict with id, created_at and size_bytes."""
    try:
        with open_api(LATEST_PATH, api_key) as response:
            return json.load(response)['data']
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'AACT API returned HTTP {error.code} for {LATEST_PATH}: {error.read()[:200]!r}') from None


def resolve_download_url(snapshot_id, api_key):
    """The archive URL that the snapshot's download endpoint redirects to."""
    path = DOWNLOAD_PATH.format(snapshot_id=snapshot_id)
    try:
        with open_api(path, api_key) as response:
            raise RuntimeError(f'AACT API answered {path} with HTTP {response.status} instead of a redirect')
    except urllib.error.HTTPError as error:
        location = error.headers.get('Location') if error.headers else None
        if error.code not in REDIRECT_CODES or not location:
            raise RuntimeError(f'AACT API returned HTTP {error.code} for {path}: {error.read()[:200]!r}') from None
        return urllib.parse.urljoin(API_URL + path, location)


def download_archive(url, save_path):
    """Save url as <save_path>/CTTI_new.zip and return that path."""
    output_path = os.path.join(save_path, OUTPUT_NAME)
    # The API's download links are signed for a few minutes; the query string holds the signature, so leave it out.
    print("Downloading url:", urllib.parse.urlsplit(url)._replace(query='').geturl())
    urllib.request.urlretrieve(url, filename=output_path)
    print("Saved to", output_path)
    return output_path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save_path', default='./downloads',
                        help='folder to save CTTI_new.zip into (created if missing)')
    parser.add_argument('--api_key', default=os.environ.get('AACT_API_KEY'),
                        help='AACT API key (default: the AACT_API_KEY environment variable)')
    parser.add_argument('--url', default=None,
                        help='archive link to download instead of asking the API for the newest snapshot')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not args.url and not args.api_key:
        parser.error(MISSING_SOURCE_MESSAGE)

    url = args.url
    if not url:
        # The download link expires a few minutes after it is issued, so it is resolved right before the download.
        snapshot = latest_snapshot(args.api_key)
        print(f"AACT snapshot {snapshot['id']} created {snapshot['created_at']} "
              f"({snapshot.get('size_bytes')} bytes)")
        url = resolve_download_url(snapshot['id'], args.api_key)
    os.makedirs(args.save_path, exist_ok=True)
    download_archive(url, args.save_path)


if __name__ == "__main__":
    main()
