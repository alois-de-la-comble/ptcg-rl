"""The heuristic's Position: copies and content keys, which the planner and the transposition table rely on."""

from dataclasses import fields

from helpers import active, bench, hand, new_game, start

from ptcg_rl.engine import observe
from ptcg_rl.heuristic import position_from_observation
from ptcg_rl.heuristic.position import Pokemon, Position, Side


def _position():
    game = new_game()
    active(game, 0, "Absol ex")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Vaporeon ex", "Lightning Energy")
    start(game, turn=5, current=0)
    position = position_from_observation(observe(game, 0))
    position.me.unknown_cards_drawn_since_their_turn = 2  # a field the observation doesn't fill
    position.me.pokemon[0].condition = "asleep"
    return position


def test_copies_keep_every_field():
    """The copies call the constructors field by field: a field added later must be copied too."""
    position = _position()
    position.cache["filled"] = True
    copy = position.copy()
    assert copy.cache == {}
    for kind, original, copied in [
        (Position, position, copy),
        (Side, position.me, copy.me),
        (Pokemon, position.me.pokemon[0], copy.me.pokemon[0]),
    ]:
        for each in fields(kind):
            if each.name != "cache":
                assert getattr(copied, each.name) == getattr(original, each.name), (kind.__name__, each.name)
    assert copy.me.pokemon[0].energies is not position.me.pokemon[0].energies


def test_content_key_tells_positions_apart_by_any_field():
    position = _position()
    assert position.copy().content_key() == position.content_key()
    changed = position.copy()
    changed.me.pokemon[1].damage += 10
    assert changed.content_key() != position.content_key()
    changed = position.copy()
    changed.opponent.supporter_played = not changed.opponent.supporter_played
    assert changed.content_key() != position.content_key()
    position.cache["filled"] = True  # the cache is not content
    assert position.copy().content_key() == position.content_key()
