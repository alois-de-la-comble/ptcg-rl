"""Adding a deck and its cards (ptcg_rl/cardpool.py), with pokemontcg.io replaced by a stub."""

import json

import pytest

from ptcg_rl.cardpool import CARDS_FILE, add_deck, parse_decklist, pool_card

# Steffen From's list, 2nd at Worlds 2007, as ptcglegends' "copy" button gives it.
FLYGON_EX = """Pokémon:
4 Holon's Castform HP 44
3 Flygon ex LM 87
2 Vibrava δ HP 54
4 Trapinch δ HP 84
2 Nidoqueen δ DF 7
2 Nidoran ♀ δ DF 56
2 Magcargo DX 20
2 Slugma DX 74
1 Holon's Magnemite DS 70

Trainers:
3 TV Reporter DF 82
2 Holon Mentor DF 75
1 Holon Scientist DS 97
1 Holon Adventurer HP 85
1 Holon Farmer DS 91
1 Holon Researcher DS 95
4 Holon Transceiver DS 98
4 Rare Candy HP 90
3 Windstorm CG 85
2 PlusPower DP 109
2 Warp Point DP 116
1 Switch DP 119
2 Giant Stump LM 75

Energy:
1 Basic Lightning Energy PK 106
4 Boost Energy DF 87
3 Rainbow Energy LM 81
3 React Energy LM 82"""

DETAILS = {"title": "Flygon EX", "player": "Steffen From", "event": "World Championships 2007 — Masters, 2nd place", "format": "DX-DP", "source": ""}


def api_card(card_id: str, name: str, supertype: str = "Trainer", subtypes=("Item",)) -> dict:
    """What pokemontcg.io returns, reduced to a few fields, plus some the pool doesn't keep."""
    set_id, number = card_id.split("-")
    return {
        "id": card_id, "name": name, "supertype": supertype, "subtypes": list(subtypes), "rules": ["..."],
        "set": {"id": set_id, "name": f"Set {set_id}", "series": "EX"}, "number": number,
        "images": {"small": f"https://images.pokemontcg.io/{set_id}/{number}.png", "large": f"https://images.pokemontcg.io/{set_id}/{number}_hires.png"},
        "rarity": "Rare", "artist": "someone", "legalities": {},
    }


def stub_api(card_ids):
    names = {entry.card_id: entry.name for entry in parse_decklist(FLYGON_EX)}
    return {card_id: api_card(card_id, names[card_id]) for card_id in card_ids}


def test_a_decklist_line_gives_the_count_and_the_pokemontcg_id():
    entries = parse_decklist(FLYGON_EX)
    assert sum(entry.count for entry in entries) == 60
    assert (entries[1].count, entries[1].name, entries[1].card_id) == (3, "Flygon ex", "ex12-87")
    assert entries[-4].card_id == "ex16-106"  # Basic Lightning Energy, from Power Keepers


def test_a_bad_list_says_which_line_or_how_many_cards():
    with pytest.raises(ValueError, match="line 2: unknown set code 'XX'"):
        parse_decklist("Pokémon:\n4 Some Card XX 1")
    with pytest.raises(ValueError, match="has 4 cards, not 60"):
        parse_decklist("4 Rare Candy HP 90")


def test_only_the_missing_cards_are_fetched_and_the_deck_uses_the_pool_names():
    asked = []
    cards, deck, added = add_deck(FLYGON_EX, DETAILS, fetch=lambda ids: asked.extend(ids) or stub_api(ids))
    pool = json.loads(CARDS_FILE.read_text())
    assert set(asked) == set(added) and len(added) == 18 and not set(added) & set(pool)
    assert list(cards) == sorted(cards) and set(pool) <= set(cards)
    assert deck["title"] == "Flygon EX" and sum(entry["count"] for entry in deck["cards"]) == 60
    lightning = next(entry for entry in deck["cards"] if entry["id"] == "ex16-106")
    assert lightning["name"] == "Lightning Energy"  # the pool's name, not "Basic Lightning Energy"


def test_a_card_keeps_the_fields_the_engine_reads():
    card = pool_card(api_card("ex12-82", "React Energy", "Energy", ("Special",)))
    assert card["image"] == "https://images.pokemontcg.io/ex12/82_hires.png"
    assert card["set"] == {"id": "ex12", "name": "Set ex12"} and card["number"] == "82"
    assert "rarity" not in card and "images" not in card and "provides" not in card
    assert pool_card(api_card("ex16-108", "Fire Energy", "Energy", ("Basic",)))["provides"] == ["Fire"]


def test_a_name_already_in_the_pool_must_be_renamed():
    def eevee_again(ids):
        fetched = stub_api(ids)
        fetched["ex13-84"]["name"] = "Eevee"  # pretend Trapinch δ were another Eevee printing
        return fetched

    with pytest.raises(ValueError, match='ex13-84 is named \'Eevee\'.*--rename ex13-84="Eevee'):
        add_deck(FLYGON_EX, DETAILS, fetch=eevee_again)
    cards, deck, _ = add_deck(FLYGON_EX, DETAILS, fetch=eevee_again, renames={"ex13-84": "Eevee (HP)"})
    assert cards["ex13-84"]["name"] == "Eevee (HP)"
    assert {"count": 4, "id": "ex13-84", "name": "Eevee (HP)"} in deck["cards"]
