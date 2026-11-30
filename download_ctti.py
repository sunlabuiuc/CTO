"""Download a CTTI (AACT) pipe-delimited flat-file archive.

AACT lists its database snapshots only to signed-in users (sign-in is free), so the archive's link has to come
from you: sign in at https://aact.ctti-clinicaltrials.org/snapshots, copy the link of the newest
pipe-delimited flat-file snapshot and pass it with --url. The script saves the archive as <save_path>/CTTI_new.zip over plain HTTP.
"""
import argparse
import os
import urllib.request

AACT_URL = 'https://aact.ctti-clinicaltrials.org/snapshots'
OUTPUT_NAME = 'CTTI_new.zip'
MISSING_URL_MESSAGE = (f'--url is required: AACT lists its snapshots only to signed-in users, so sign in at '
                       f'{AACT_URL}, copy the link of the newest pipe-delimited flat-file snapshot and pass it '
                       f'with --url')


def download_archive(url, save_path):
    """Save url as <save_path>/CTTI_new.zip and return that path."""
    output_path = os.path.join(save_path, OUTPUT_NAME)
    print("Downloading url:", url)
    urllib.request.urlretrieve(url, filename=output_path)
    print("Saved to", output_path)
    return output_path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save_path', default='./downloads',
                        help='folder to save CTTI_new.zip into (created if missing)')
    parser.add_argument('--url', default=None,
                        help='link of the flat-file snapshot to download, copied from the AACT site after signing in')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not args.url:
        parser.error(MISSING_URL_MESSAGE)

    os.makedirs(args.save_path, exist_ok=True)
    download_archive(args.url, args.save_path)


if __name__ == "__main__":
    main()
