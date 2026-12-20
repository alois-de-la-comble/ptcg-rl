"""The engine's hooks (engine/registry.py), each tested with a card registered for the test only.

The decks of data/decks/ don't use every hook yet (activated Poké-Powers, end-of-turn effects, lasting
effects that block retreating or attacking come with the Flygon EX deck), so these tests give an existing
card a temporary rule with monkeypatch, which removes it afterwards.
"""

from helpers import act, active, bench, hand, new_game, start

from ptcg_rl.engine import observe, registry, rules
from ptcg_rl.engine.registry import PowerEffect
from ptcg_rl.engine.rules import NO_ATTACK, NO_RETREAT
from ptcg_rl.rl.encode import encode


def _draw_a_card_power(monkeypatch, pokemon="Jolteon ★", usable=None):
    """Give `pokemon` an activated Poké-Power that draws a card. Returns the list of its uses."""
    uses = []

    def use(game, player, slot):
        uses.append(game.position(slot))
        game.draw(player, 1)

    monkeypatch.setitem(registry.POWERS, pokemon, PowerEffect(usable or (lambda game, player, slot: True), use))
    return uses


def test_an_activated_power_is_a_main_option_once_per_turn(monkeypatch):
    uses = _draw_a_card_power(monkeypatch)
    game = new_game()
    active(game, 0, "Eevee")
    bench(game, 0, "Jolteon ★")
    active(game, 1, "Eevee")
    start(game)
    option = game.pending.options[game.pending.find(kind="use_power")]
    assert (option.card, option.target, option.label) == ("Jolteon ★", (0, 1), "Use Yellow Ray (Jolteon ★)")
    hand_size = len(game.players[0].hand)
    act(game, kind="use_power", card="Jolteon ★")
    assert uses == [(0, 1)] and len(game.players[0].hand) == hand_size + 1
    assert not game.pending.has(kind="use_power")  # once per turn
    act(game, kind="end_turn")
    act(game, kind="end_turn")  # the opponent's turn
    assert game.pending.has(kind="use_power", card="Jolteon ★")


def test_the_network_reads_a_power_option(monkeypatch):
    _draw_a_card_power(monkeypatch)
    game = new_game()
    active(game, 0, "Eevee")
    bench(game, 0, "Jolteon ★")
    active(game, 1, "Eevee")
    start(game)
    encode(observe(game, 0))  # raises on a kind the vocabulary doesn't know


def test_special_conditions_shield_beam_and_the_card_block_a_power(monkeypatch):
    allowed = {"yes": True}
    _draw_a_card_power(monkeypatch, usable=lambda game, player, slot: allowed["yes"])
    game = new_game()
    jolteon = active(game, 0, "Jolteon ★")
    active(game, 1, "Eevee")
    start(game)
    assert game.pending.has(kind="use_power")
    jolteon.poisoned = True
    assert not any(option.kind == "use_power" for option in game.main_options(game.players[0]))
    jolteon.poisoned = False
    game.players[0].powers_locked_turn = game.turn
    assert not any(option.kind == "use_power" for option in game.main_options(game.players[0]))
    game.players[0].powers_locked_turn = -1
    allowed["yes"] = False
    assert not any(option.kind == "use_power" for option in game.main_options(game.players[0]))


def test_an_evolved_pokemon_may_use_its_own_power_the_same_turn(monkeypatch):
    _draw_a_card_power(monkeypatch, pokemon="Eevee")
    _draw_a_card_power(monkeypatch, pokemon="Jolteon ex")
    game = new_game()
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Jolteon ex")
    start(game)
    act(game, kind="use_power", card="Eevee")
    act(game, kind="evolve", card="Jolteon ex")
    if game.pending.kind == "use_power":  # Evolutionary Thunder, the printed one
        act(game, kind="skip")
    assert game.pending.has(kind="use_power", card="Jolteon ex")


def test_lasting_effects_block_retreat_or_attacks_during_the_next_turn_only():
    game = new_game()
    active(game, 0, "Eevee")
    eevee = active(game, 1, "Eevee", energies=["L", "L"])
    bench(game, 1, "Eevee")
    hand(game, 0, "Lightning Energy", "Lightning Energy")  # so that every turn waits for a decision
    hand(game, 1, "Lightning Energy", "Lightning Energy")
    start(game)
    game.until_next_turn(eevee, NO_RETREAT)
    game.until_next_turn(eevee, NO_ATTACK)
    act(game, kind="end_turn")
    assert game.pending.player == 1
    assert not game.pending.has(kind="retreat") and not game.pending.has(kind="attack")
    act(game, kind="end_turn")
    act(game, kind="end_turn")
    assert game.pending.has(kind="retreat") and game.pending.has(kind="attack")


def test_leaving_the_active_spot_ends_lasting_effects():
    game = new_game()
    active(game, 0, "Eevee")
    eevee = active(game, 1, "Eevee")
    other = bench(game, 1, "Eevee")
    start(game)
    game.until_next_turn(eevee, NO_ATTACK)
    game.switch(game.players[1], other)
    assert not eevee.effects


def test_end_of_turn_effects_run_for_attached_cards(monkeypatch):
    discarded = []

    def discard_at_end_of_turn(game, slot, card):
        slot.energies.remove(card)
        game.players[slot.owner].discard.append(card)
        discarded.append(card.name)

    monkeypatch.setitem(registry.END_OF_TURN, "Multi Energy", discard_at_end_of_turn)
    game = new_game()
    eevee = active(game, 0, "Eevee", energies=["M", "L"])
    active(game, 1, "Eevee", energies=["M"])
    start(game)
    act(game, kind="end_turn")
    assert discarded == ["Multi Energy", "Multi Energy"]  # the current player's first, then the opponent's
    assert [card.name for card in eevee.energies] == ["Lightning Energy"]


def test_damage_modifiers_add_to_the_active_before_weakness(monkeypatch):
    monkeypatch.setitem(registry.DAMAGE_MODIFIERS, "Lightning Energy", lambda attacker: 10)
    game = new_game()
    active(game, 0, "Eevee", energies=["L", "L"])
    defender = active(game, 1, "Eevee")
    start(game)
    act(game, kind="attack", label="Rear Kick")
    # Rear Kick 20, +10 per Lightning Energy: Eevee (Colorless) has Fighting weakness, so no doubling.
    assert defender.damage == 40


def test_bench_limits_come_from_the_stadium():
    assert rules.bench_limit(None) == rules.BENCH_SIZE == 5
    assert rules.bench_limit("Giant Stump") == 3
    assert rules.bench_limit("Windstorm") == 5  # a name without a limit
