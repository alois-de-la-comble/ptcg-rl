"""What one player is allowed to see. Agents only ever get this view."""

from __future__ import annotations

from .state import PlayerState, PokemonSlot


def slot_view(s: PokemonSlot | None) -> dict | None:
    if s is None:
        return None
    return {
        "name": s.name,
        "stack": [c.name for c in s.stack],
        "hp": s.defn.hp,
        "damage": s.damage,
        "energies": [c.name for c in s.energies],
        "condition": s.rotation,
        "poisoned": s.poisoned,
        "burned": s.burned,
        "protected": s.protected_turn >= 0,
    }


def _public(g, p: PlayerState) -> dict:
    return {
        "active": slot_view(p.active),
        "bench": [slot_view(s) for s in p.bench],
        "discard": [c.name for c in p.discard],
        "supporter_zone": [c.name for c in p.supporter_zone],
        "hand_count": len(p.hand),
        "deck_count": len(p.deck),
        "prizes_count": len(p.prizes),
    }


def observe(g, player: int) -> dict:
    me, opp = g.players[player], g.players[1 - player]
    mine = _public(g, me)
    mine.update(
        hand=[c.name for c in me.hand],
        energy_attached=me.energy_attached,
        supporter_played=me.supporter_played,
        stadium_played=me.stadium_played,
        retreated=me.retreated,
    )
    theirs = _public(g, opp)
    if g.phase == "setup":  # Pokémon are placed face down during setup
        theirs["active"] = None
        theirs["bench"] = []
    dec = g.pending
    return {
        "player": player,
        "phase": g.phase,
        "turn": g.turn,
        "current": g.current,
        "first_player": g.first_player,
        "winner": g.winner,
        "stadium": None if g.stadium is None else {"name": g.stadium.name, "owner": g.stadium.owner},
        "bench_limit": g.bench_limit(),
        "me": mine,
        "opponent": theirs,
        "decision": None
        if dec is None or dec.player != player
        else {"kind": dec.kind, "prompt": dec.prompt, "options": [o.label for o in dec.options]},
    }
