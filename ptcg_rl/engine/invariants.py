"""Consistency checks run after every decision by the fuzzer and the tests."""

from __future__ import annotations

from .energy import POKEMON_AS_ENERGY


class InvariantError(AssertionError):
    pass


def _fail(msg: str):
    raise InvariantError(msg)


def check_invariants(g) -> None:
    seen: set[int] = set()
    for p in g.players:
        zones = {
            "deck": p.deck,
            "hand": p.hand,
            "prizes": p.prizes,
            "discard": p.discard,
            "supporter_zone": p.supporter_zone,
            "in_play": [c for s in p.in_play() for c in s.all_cards()],
            "limbo": [c for c in g.limbo if c.owner == p.index],
        }
        if g.stadium is not None and g.stadium.owner == p.index:
            zones["stadium"] = [g.stadium]
        total = 0
        for zname, cards in zones.items():
            for c in cards:
                if c.owner != p.index:
                    _fail(f"{c} owned by P{c.owner} is in P{p.index}'s {zname}")
                if c.uid in seen:
                    _fail(f"{c} is in two places")
                seen.add(c.uid)
            total += len(cards)
        if total != len(g.decks[p.index]):
            _fail(f"P{p.index} has {total} cards, expected {len(g.decks[p.index])}")
        if len(p.prizes) > 6:
            _fail("more than 6 prizes")
        if len(p.bench) > g.bench_limit() and not (g.pending is not None and g.pending.kind == "discard_bench"):
            _fail(f"P{p.index} bench {len(p.bench)} > limit {g.bench_limit()}")
        if p.active is None and p.bench and g.phase == "play" and (g.pending is None or g.pending.kind != "promote"):
            _fail(f"P{p.index} has a Bench but no Active")
        for s in p.in_play():
            if s.damage < 0 or s.damage % 10:
                _fail(f"bad damage {s.damage} on {s}")
            if not s.stack[0].defn.is_basic_pokemon:
                _fail(f"{s} does not start with a Basic")
            for lower, upper in zip(s.stack, s.stack[1:]):
                if upper.defn.evolves_from != lower.name:
                    _fail(f"{upper.name} cannot evolve from {lower.name}")
            for e in s.energies:
                if not (e.defn.is_energy or e.name in POKEMON_AS_ENERGY):
                    _fail(f"{e} attached as energy")
            if g.phase == "play" and g.pending is not None and g.pending.kind == "main" and s.damage >= s.defn.hp:
                _fail(f"{s} should have been Knocked Out")
    if g.phase == "play" and g.pending is not None and g.pending.kind == "main":
        if g.players[g.current].active is None:
            _fail("current player has no Active Pokémon in the main phase")
    if g.stadium is not None and not g.stadium.defn.is_stadium:
        _fail(f"{g.stadium} is not a Stadium")
