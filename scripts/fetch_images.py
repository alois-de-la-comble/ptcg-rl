"""Download every card image into data/images/ ahead of time, for example before going offline.

    uv run python scripts/fetch_images.py            # fetch the cards that have no image yet
    uv run python scripts/fetch_images.py --force    # fetch every card again

The play page does this on its own (ptcg_rl/web/images.py): the server downloads each missing image
the first time the page asks for it, and scripts/play.py fetches the missing ones in the background
at start. data/images/ is ignored by git: the scans belong to The Pokémon Company.
"""

from __future__ import annotations

import argparse

from ptcg_rl.engine import card_db
from ptcg_rl.engine.carddb import DATA_DIR
from ptcg_rl.web.images import CARD_BACK, ensure_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download the images that are already there too")
    args = parser.parse_args()

    wanted = [(CARD_BACK, "card back", True)]
    wanted += [(card.id, name, bool(card.image)) for name, card in sorted(card_db().items(), key=lambda item: item[1].id)]
    for card_id, label, has_url in wanted:
        if not has_url:
            print(f"{card_id} {label}: no image URL")
            continue
        path = ensure_image(card_id, force=args.force)
        if path is None:
            print(f"{card_id} {label}: download failed")
        else:
            print(f"{card_id} {label}: {path.relative_to(DATA_DIR.parent)} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
