"""Download the UCSD Steam files used by this project.

The three files are the Australian review subset, the Australian user
libraries, and the game metadata. Existing local copies are left unchanged
unless --force is passed.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/steam"
FILES = [
    "steam_games.json.gz",
    "australian_user_reviews.json.gz",
    "australian_users_items.json.gz",
]


def download_file(name: str, force: bool = False) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    destination = RAW / name
    if destination.exists() and not force:
        print(f"Already present: {destination}")
        return destination

    url = f"{BASE_URL}/{name}"
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    print(f"Wrote {destination} ({destination.stat().st_size / 1_048_576:.1f} MB)")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even if the local file already exists.",
    )
    args = parser.parse_args()
    for name in FILES:
        download_file(name, force=args.force)


if __name__ == "__main__":
    main()
