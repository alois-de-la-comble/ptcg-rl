"""Consistency checks run after every decision by the fuzzer and the tests."""

from __future__ import annotations

from .energy import can_attach_as_energy


class InvariantError(AssertionError):
    pass


def _fail(message: str):
    raise InvariantError(message)


def check_invariants(game) -> None:
    pending_kind = None if game.pending is None else game.pending.kind
    in_main_phase = game.phase == "play" and pending_kind == "main"
    seen_uids: set[int] = set()
    for player in game.players:
        zones = {
            "deck": player.deck,
            "hand": player.hand,
            "prizes": player.prizes,
            "discard": player.discard,
            "supporter_zone": player.supporter_zone,
            "in_play": [card for slot in player.in_play() for card in slot.all_cards()],
            "limbo": [card for card in game.limbo if card.owner == player.index],
        }
        if game.stadium is not None and game.stadium.owner == player.index:
            zones["stadium"] = [game.stadium]
        total = 0
        for zone_name, cards in zones.items():
            for card in cards:
                if card.owner != player.index:
                    _fail(f"{card} owned by P{card.owner} is in P{player.index}'s {zone_name}")
                if card.uid in seen_uids:
                    _fail(f"{card} is in two places")
                seen_uids.add(card.uid)
            total += len(cards)
        if total != len(game.decks[player.index]):
            _fail(f"P{player.index} has {total} cards, expected {len(game.decks[player.index])}")
        if len(player.prizes) > 6:
            _fail("more than 6 prizes")
        if len(player.bench) > game.bench_limit() and pending_kind != "discard_bench":
            _fail(f"P{player.index} bench {len(player.bench)} > limit {game.bench_limit()}")
        if player.active is None and player.bench and game.phase == "play" and pending_kind != "promote":
            _fail(f"P{player.index} has a Bench but no Active")
        for slot in player.in_play():
            if slot.damage < 0 or slot.damage % 10:
                _fail(f"bad damage {slot.damage} on {slot}")
            if not slot.stack[0].definition.is_basic_pokemon:
                _fail(f"{slot} does not start with a Basic")
            for lower, upper in zip(slot.stack, slot.stack[1:]):
                if upper.definition.evolves_from != lower.name:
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
