"""Trainer cards of the Destiny deck. `playable` is checked while the card is still in hand."""

from __future__ import annotations

from ..decisions import Option
from ..registry import trainer


def _has_other_card(g, p, card) -> bool:
    """Discard-cost Supporters need another card in hand to discard."""
    return len(p.hand) >= 2


@trainer("Professor Elm's Training Method")
def elms_training_method(g, p, card):
    found = yield from g.search_deck(p, lambda c: c.defn.is_evolution, 1, "Elm's Training Method: choose an Evolution card")
    p.hand.extend(found)


@trainer("Mary's Request")
def marys_request(g, p, card):
    g.draw(p, 1)
    if not any(s.defn.stage == 2 for s in p.in_play()):
        g.draw(p, 2)


@trainer("Holon Mentor", playable=_has_other_card)
def holon_mentor(g, p, card):
    yield from g.discard_from_hand(p, "Holon Mentor: discard a card")
    found = yield from g.search_deck(
        p, lambda c: c.defn.is_basic_pokemon and c.defn.hp <= 100, 3, "Holon Mentor: choose a Basic Pokémon (100 HP or less)"
    )
    p.hand.extend(found)


def _scientist_playable(g, p, card) -> bool:
    # After playing it and discarding a card, you must be able to draw at least 1 (compendium, Jan 2007).
    return len(p.hand) >= 2 and len(p.hand) - 2 < len(g.opponent(p).hand) and bool(p.deck)


@trainer("Holon Scientist", playable=_scientist_playable)
def holon_scientist(g, p, card):
    yield from g.discard_from_hand(p, "Holon Scientist: discard a card")
    g.draw(p, max(0, len(g.opponent(p).hand) - len(p.hand)))


@trainer("Holon Adventurer", playable=_has_other_card)
def holon_adventurer(g, p, card):
    c = yield from g.discard_from_hand(p, "Holon Adventurer: discard a card")
    g.draw(p, 4 if c.defn.is_pokemon and c.defn.is_delta else 3)


@trainer("Scott")
def scott(g, p, card):
    found = yield from g.search_deck(
        p, lambda c: c.defn.is_supporter or c.defn.is_stadium, 3, "Scott: choose a Supporter or Stadium card"
    )
    p.hand.extend(found)


def _is_holon_supporter(c) -> bool:
    return c.defn.is_supporter and "Holon" in c.name


@trainer("Holon Transceiver")
def holon_transceiver(g, p, card):
    opts, seen = [], set()
    for zone, cards in (("deck", p.deck), ("discard", p.discard)):
        for c in cards:
            if _is_holon_supporter(c) and (zone, c.name) not in seen:
                seen.add((zone, c.name))
                opts.append(Option("card", f"{c.name} from {zone}", c.name, value=(zone, c.name)))
    opts.append(Option("skip", "Search the deck and find nothing", value=("deck", None)))
    opt = yield from g.ask(p.index, "choose_card", opts, "Holon Transceiver: choose a Holon Supporter")
    zone, name = opt.value
    if name is not None:
        p.hand.append(g.take(p.deck if zone == "deck" else p.discard, name))
        g.log_(f"  P{p.index} takes {name} from the {zone}")
    if zone == "deck":
        g.shuffle(p)


@trainer("Super Scoop Up")
def super_scoop_up(g, p, card):
    if not g.flip("Super Scoop Up"):
        return
    # The Active can only be returned if a Benched Pokémon can replace it (see docs/rulings.md).
    choices = list(p.bench) + ([p.active] if p.bench else [])
    if not choices:
        return
    s = yield from g.choose_slot(p.index, choices, "Super Scoop Up: return 1 of your Pokémon to your hand")
    was_active = s is p.active
    g.remove_slot(s)
    p.hand.extend(s.all_cards())
    g.log_(f"  {s.name} and its attached cards return to P{p.index}'s hand")
    if was_active:
        new = yield from g.choose_slot(p.index, list(p.bench), "Choose your new Active Pokémon", kind="promote")
        g.switch(p, new)


@trainer("Windstorm", playable=lambda g, p, c: g.stadium is not None)
def windstorm(g, p, card):
    # Only Stadiums can be in play in this deck, and there is at most one.
    st = g.stadium
    g.stadium = None
    g.players[st.owner].discard.append(st)
    g.log_(f"  Windstorm discards {st.name}")


@trainer("Giant Stump")
def giant_stump(g, p, card):
    for pl in (p, g.opponent(p)):  # the player who played it discards first
        while len(pl.bench) > 3:
            s = yield from g.choose_slot(pl.index, list(pl.bench), "Giant Stump: discard a Benched Pokémon", kind="discard_bench")
            g.discard_slot(s)
            g.log_(f"  P{pl.index} discards {s.name} (Giant Stump)")
