"""Consistency checks run after every decision by the fuzzer and the tests."""

from __future__ import annotations

from itertools import pairwise

from .energy import can_attach_as_energy
from .registry import ATTACHED_TRAINERS, BASIC_STAGE


class InvariantError(AssertionError):
    pass


def _fail(message: str):
    raise InvariantError(message)


def _explain_misplaced_card(player_index: int, zones: dict[str, list], seen_uids: set[int]) -> None:
    """Fail on the first card of `zones` owned by the other player or already seen elsewhere."""
    seen_uids = set(seen_uids)
    for zone_name, cards in zones.items():
        for card in cards:
            if card.owner != player_index:
                _fail(f"{card} owned by P{card.owner} is in P{player_index}'s {zone_name}")
            if card.uid in seen_uids:
                _fail(f"{card} is in two places")
            seen_uids.add(card.uid)


def check_invariants(game) -> None:
    pending_kind = None if game.pending is None else game.pending.kind
    in_main_phase = game.phase == "play" and pending_kind == "main"
    bench_limit = game.bench_limit()
    seen_uids: set[int] = set()
    for player in game.players:
        in_play = player.in_play()
        zones = {
            "deck": player.deck,
            "hand": player.hand,
            "prizes": player.prizes,
            "discard": player.discard,
            "supporter_zone": player.supporter_zone,
            "in_play": [card for slot in in_play for card in slot.all_cards()],
            "limbo": [card for card in game.limbo if card.owner == player.index],
        }
        if game.stadium is not None and game.stadium.owner == player.index:
            zones["stadium"] = [game.stadium]
        # Every card belongs to this player and is in one place only. Checked with sets;
        # the card-by-card loop only runs to name the faulty card.
        total = sum(map(len, zones.values()))
        uids = {card.uid for cards in zones.values() for card in cards}
        owners = {card.owner for cards in zones.values() for card in cards}
        if len(uids) != total or not uids.isdisjoint(seen_uids) or owners - {player.index}:
            _explain_misplaced_card(player.index, zones, seen_uids)
        seen_uids |= uids
        if total != len(game.decks[player.index].cards):
            _fail(f"P{player.index} has {total} cards, expected {len(game.decks[player.index].cards)}")
        if len(player.prizes) > 6:
            _fail("more than 6 prizes")
        if len(player.bench) > bench_limit and pending_kind != "discard_bench":
            _fail(f"P{player.index} bench {len(player.bench)} > limit {bench_limit}")
        if player.active is None and player.bench and game.phase == "play" and pending_kind != "promote":
            _fail(f"P{player.index} has a Bench but no Active")
        if player.deck_top and player.deck_top != player.deck[::-1][:len(player.deck_top)]:
            _fail("known top differs from actual deck")
        for slot in in_play:
            if any(card.name not in ATTACHED_TRAINERS for card in slot.attached):
                _fail(f"invalid attached Trainer on {slot}")
            if slot.damage < 0 or slot.damage % 10:
                _fail(f"bad damage {slot.damage} on {slot}")
            if not slot.stack[0].definition.is_basic_pokemon:
                _fail(f"{slot} does not start with a Basic")
            for lower, upper in pairwise(slot.stack):
                if upper.definition.evolves_from != lower.name and BASIC_STAGE.get(upper.name) != lower.name:
                    _fail(f"{upper.name} cannot evolve from {lower.name}")
            for energy in slot.energies:
                if not can_attach_as_energy(energy.definition):
                    _fail(f"{energy} attached as energy")
            if in_main_phase and slot.damage >= slot.definition.hp:
                _fail(f"{slot} should have been Knocked Out")
    if in_main_phase and game.players[game.current].active is None:
        _fail("current player has no Active Pokémon in the main phase")
    if game.stadium is not None and not game.stadium.definition.is_stadium:
        _fail(f"{game.stadium} is not a Stadium")
