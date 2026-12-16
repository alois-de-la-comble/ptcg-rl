"""Add a deck and the cards it needs: data/decks/<name>.json, data/cards.json, data/vocab.json.

    uv run python scripts/add_deck_cards.py flygon_ex.txt --name flygon_ex --title "Flygon EX" \\
        --player "Steffen From" --event "World Championships 2007 — Masters, 2nd place" --format DX-DP \\
        --source https://www.ptcglegends.com/tournaments/2007_WORLDS/masters/Steffen%20From-DK

The decklist file is the text of ptcglegends' "copy" button (ptcg_rl/cardpool.py describes it). The
cards missing from data/cards.json are fetched from pokemontcg.io, and their names appended to the
network's vocabularies. If a card has the name of another one already in the pool, give it a
suffix with --rename (e.g. --rename ex15-99="Eevee (DF)").

It also downloads the new cards' images into data/images/, as scripts/fetch_images.py would. They
stay out of git (the scans belong to The Pokémon Company): this only saves the play page from
downloading them the first time it shows them.

Adding cards is only the first step of adding a deck: their effects, the heuristic's card models
and the deck's profile come next (MORE_DECKS_IMPLEMENTATION_PLAN.md, Phase 4).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ptcg_rl.cardpool import add_deck, save
from ptcg_rl.engine.decks import DECKS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("decklist", type=Path, help="the text of the list, one '<count> <name> <set code> <number>' per line")
    parser.add_argument("--name", required=True, help="the deck's id: data/decks/<name>.json, lower case and underscores")
    parser.add_argument("--title", required=True, help="the name players know the deck by")
    parser.add_argument("--player", default="")
    parser.add_argument("--event", default="")
    parser.add_argument("--format", default="")
    parser.add_argument("--source", default="", help="the URL of the list")
    parser.add_argument("--rename", action="append", default=[], metavar="ID=NAME", help="a card's name in the pool, repeatable")
    parser.add_argument("--force", action="store_true", help="overwrite data/decks/<name>.json if it exists")
    args = parser.parse_args()

    if (DECKS_DIR / f"{args.name}.json").exists() and not args.force:
        parser.error(f"data/decks/{args.name}.json exists; use --force to overwrite it")
    renames = dict(item.split("=", 1) for item in args.rename)
    details = {"title": args.title, "player": args.player, "event": args.event, "format": args.format, "source": args.source}
    cards, deck, added = add_deck(args.decklist.read_text(), details, renames=renames)
    save(cards, args.name, deck)
    print(f"data/decks/{args.name}.json: {sum(entry['count'] for entry in deck['cards'])} cards")
    print(f"data/cards.json: {len(added)} cards added" + (f" ({', '.join(added)})" if added else ""))
    # In another process: the vocabulary module checks, when it is imported, that it knows every card.
    vocab = subprocess.run([sys.executable, "-m", "ptcg_rl.rl.vocab"], check=True, capture_output=True, text=True)
    print(f"data/vocab.json: {vocab.stdout.strip()}")

    from ptcg_rl.web.images import ensure_image  # after save: it reads the image URLs of the new pool

    failed = [card_id for card_id in added if ensure_image(card_id) is None]
    print(f"data/images/: {len(added) - len(failed)} images downloaded" + (f", failed: {', '.join(failed)} (the page shows their names)" if failed else ""))


if __name__ == "__main__":
    main()
