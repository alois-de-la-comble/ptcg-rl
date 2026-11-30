"""Download the card images, and the card back, into data/images/ so the play page works offline.

    uv run python scripts/fetch_images.py            # fetch the cards that have no image yet
    uv run python scripts/fetch_images.py --force    # fetch every card again

Each card's high-resolution scan (from the `image` URL in data/cards.json) is saved as
data/images/<card id>.jpg, 600 px wide: sharp enough for the 300 px preview on a high-density screen
and about a tenth of the PNG's size. The card back, from the official TCG site, is data/images/back.jpg.
The conversion uses macOS `sips`; elsewhere the original file is kept as is.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from ptcg_rl.engine.carddb import DATA_DIR

IMAGE_DIR = DATA_DIR / "images"
WIDTH = 600
CARD_BACK_URL = "https://tcg.pokemon.com/assets/img/global/tcg-card-back-2x.jpg"


def fetch(name: str, url: str) -> Path:
    """Download `url` as data/images/<name>.jpg (or keep the original format without `sips`)."""
    with tempfile.TemporaryDirectory() as directory:
        png = Path(directory) / f"{name}{Path(url).suffix}"
        # The host answers 403 to urllib's default user agent; name the client instead.
        request = urllib.request.Request(url, headers={"User-Agent": "ptcg-rl-fetch-images/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            png.write_bytes(response.read())
        if shutil.which("sips") is None:
            target = IMAGE_DIR / png.name
            shutil.move(png, target)
            return target
        target = IMAGE_DIR / f"{name}.jpg"
        subprocess.run(
            ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", "--resampleWidth", str(WIDTH),
             str(png), "--out", str(target)],
            check=True, capture_output=True,
        )
        return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download the images that are already there too")
    args = parser.parse_args()

    IMAGE_DIR.mkdir(exist_ok=True)
    cards = json.loads((DATA_DIR / "cards.json").read_text())
    wanted = {"back": ("card back", CARD_BACK_URL)}
    wanted |= {card_id: (card["name"], card.get("image")) for card_id, card in sorted(cards.items())}
    for name, (label, url) in wanted.items():
        if any(IMAGE_DIR.glob(f"{name}.*")) and not args.force:
            continue
        if not url:
            print(f"{name} {label}: no image URL")
            continue
        target = fetch(name, url)
        print(f"{name} {label}: {target.relative_to(DATA_DIR.parent)} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
