"""Card images, downloaded into data/images/ the first time the page needs them.

The repository holds no card scans: the artwork belongs to The Pokémon Company. Each player's
server downloads the scan of a card (the `image` URL in data/cards.json, from pokemontcg.io),
or the card back (from the official TCG site), when the page first asks for it, and keeps it in data/images/, which git ignores. After that the
page works offline. `scripts/play.py` also downloads every missing image in the background at
start, so the first game does not wait on them.

On macOS, `sips` turns each scan into a 600 px wide JPEG: sharp enough for the 300 px preview on a
high-density screen and about a tenth of the PNG's size. Elsewhere the original file is kept.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

from ..engine import card_db
from ..engine.carddb import DATA_DIR

IMAGE_DIR = DATA_DIR / "images"
if sys.platform == "darwin" and getattr(sys, "frozen", False):
    # Keep the signed Finder bundle read-only, even when it runs from a translocated path.
    IMAGE_DIR = Path.home() / "Library" / "Caches" / "ptcg-play" / "images"
WIDTH = 600
TIMEOUT = 20  # seconds; offline, the request fails long before
CARD_BACK = "back"  # served as /images/back.jpg; style.css draws a back while it is missing
CARD_BACK_URL = "https://tcg.pokemon.com/assets/img/global/tcg-card-back-2x.jpg"

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def image_urls() -> dict[str, str]:
    """Card id (or "back") -> the URL of its scan."""
    urls = {CARD_BACK: CARD_BACK_URL}
    return urls | {definition.id: definition.image for definition in card_db().values() if definition.image}


def local_image(card_id: str) -> Path | None:
    """The card's image in data/images/, if it was downloaded."""
    found = sorted(IMAGE_DIR.glob(f"{card_id}.*"))
    return found[0] if found else None


def ensure_image(card_id: str, force: bool = False) -> Path | None:
    """The card's image in data/images/, downloaded first if it is missing.

    None for an unknown card id, or when the download fails (offline): the page then shows the
    card's name instead. Two requests for the same card download it once."""
    url = image_urls().get(card_id)
    if url is None:
        return None
    with _lock(card_id):
        path = local_image(card_id)
        if path is not None and not force:
            return path
        try:
            return download(card_id, url)
        except (OSError, subprocess.CalledProcessError):  # URLError and timeouts are OSErrors
            return path


def prefetch() -> threading.Thread:
    """Download every missing image in a background thread."""
    thread = threading.Thread(target=lambda: [ensure_image(card_id) for card_id in image_urls()], daemon=True)
    thread.start()
    return thread


def download(card_id: str, url: str) -> Path:
    """Download `url` as data/images/<card id>.jpg (or in its own format without `sips`)."""
    # The host answers 403 to urllib's default user agent; name the client instead.
    request = urllib.request.Request(url, headers={"User-Agent": "ptcg-rl-fetch-images/1.0"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        data = response.read()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        original = Path(directory) / f"{card_id}{Path(url).suffix}"
        original.write_bytes(data)
        if shutil.which("sips") is None:
            converted = original
        else:
            converted = Path(directory) / f"{card_id}.jpg"
            subprocess.run(
                ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", "--resampleWidth", str(WIDTH),
                 str(original), "--out", str(converted)],
                check=True, capture_output=True,
            )
        # Moved in place only once complete, so an interrupted download leaves no broken file.
        return Path(shutil.move(converted, IMAGE_DIR / converted.name))


def _lock(card_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(card_id, threading.Lock())
