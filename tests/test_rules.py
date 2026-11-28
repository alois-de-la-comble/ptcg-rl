import random

from helpers import ENERGY, act, active, bench, hand, new_game, start, take

from ptcg_rl.engine import Game, check_invariants, observe
from ptcg_rl.engine.energy import can_pay, units
from ptcg_rl.engine.state import PokemonSlot


def test_new_game_reaches_setup_then_play():
    g = Game(seed=1)
    while g.phase == "setup":
        assert g.pending.kind in {"setup_active", "setup_bench", "choose_count"}
        g.step(0)
    assert g.pending.kind == "main"
    for p in g.players:
        assert p.active is not None
        assert len(p.prizes) == 6
    check_invariants(g)


def test_first_player_draws_and_cannot_play_trainers_or_evolve():
    g = new_game()
    active(g, 0, "Eevee", energies=["L"])
    active(g, 1, "Eevee")
    hand(g, 0, "Mary's Request", "Jolteon ex", "Lightning Energy", "Giant Stump", "Windstorm")
    g.begin(turn=1, current=0, draw=True)
    assert len(g.players[0].hand) == 6
    opts = g.pending.options
    assert not any(o.kind in ("play_trainer", "evolve") for o in opts)
    assert g.pending.has(kind="attach", target=(0, 0))
    assert g.pending.has(kind="attack", card="Eevee", label="Call for Family")  # the first player can attack


def test_cannot_evolve_a_pokemon_played_this_turn():
    g = new_game()
    active(g, 0, "Eevee")
    active(g, 1, "Eevee")
    hand(g, 0, "Eevee", "Jolteon ex")
    start(g)
    act(g, kind="play_basic", card="Eevee")
    assert g.pending.has(kind="evolve", target=(0, 0))
    assert not g.pending.has(kind="evolve", target=(0, 1))


def test_weakness_ex_knockout_gives_two_prizes_and_promotes():
    g = new_game()
    active(g, 0, "Jirachi ex", energies=["P", "L"])  # Star Light: Super Psy Bolt costs P+C against an ex
    active(g, 1, "Mew ex")  # 90 HP, weak to Psychic
    bench(g, 1, "Eevee")
    start(g)
    hand_before = len(g.players[0].hand)
    act(g, kind="attack", label="Super Psy Bolt")
    assert len(g.players[0].prizes) == 4
    assert len(g.players[0].hand) == hand_before + 2
    assert g.players[1].active.name == "Eevee"
    assert g.current == 1


def test_resistance():
    g = new_game()
    active(g, 0, "Jirachi ex", energies=["P", "L"])
    a = active(g, 1, "Absol ex")  # resists Psychic -30
    start(g)
    act(g, kind="attack", label="Super Psy Bolt")
    assert a.damage == 20


def test_retreat_discards_chosen_energy_and_switches():
    g = new_game()
    absol = active(g, 0, "Absol ex", energies=["D", "L"])
    eevee = bench(g, 0, "Eevee")
    active(g, 1, "Eevee")
    start(g)
    act(g, kind="retreat", target=(0, 1))
    assert g.pending.kind == "discard_energy"
    act(g, card="Lightning Energy")
    p = g.players[0]
    assert p.active is eevee and p.bench == [absol]
    assert [e.name for e in absol.energies] == ["Darkness Energy"]
    assert p.discard[-1].name == "Lightning Energy"
    assert not g.pending.has(kind="retreat")


def test_paralysis_blocks_attack_and_retreat_until_end_of_owners_turn():
    g = new_game(heads=True)
    active(g, 0, "Holon's Voltorb", energies=["L"])
    target = active(g, 1, "Eevee", energies=["L"])
    bench(g, 1, "Lickitung δ")
    start(g)
    act(g, kind="attack", label="Thundershock")
    assert target.paralyzed and target.damage == 10
    assert g.current == 1
    assert not g.pending.has(kind="attack") and not g.pending.has(kind="retreat")
    act(g, kind="end_turn")
    assert not target.paralyzed


def test_deck_out_loses():
    g = new_game()
    active(g, 0, "Eevee")
    active(g, 1, "Eevee")
    hand(g, 0, "Scott")  # otherwise "End turn" is the only option and P0's turn ends by itself
    start(g)
    p1 = g.players[1]
    p1.discard.extend(p1.deck)
    p1.deck.clear()
    act(g, kind="end_turn")
    assert g.done and g.winner == 0 and g.end_reason == "deck out"


def test_taking_last_prize_wins():
    g = new_game()
    active(g, 0, "Jirachi ex", energies=["P", "L"])
    active(g, 1, "Eevee")
    bench(g, 1, "Lickitung δ")
    g.players[0].prizes = [take(g, 0, "Scott")]
    start(g)
    act(g, kind="attack", label="Shield Beam")  # 30 is not enough on Eevee (50 HP)
    assert not g.done
    g2 = new_game()
    active(g2, 0, "Jirachi ex", energies=["P", "P", "L"])
    active(g2, 1, "Eevee")
    bench(g2, 1, "Lickitung δ")
    g2.players[0].prizes = [take(g2, 0, "Scott")]
    start(g2)
    act(g2, kind="attack", label="Super Psy Bolt")
    assert g2.done and g2.winner == 0 and g2.end_reason == "all prizes taken"


def test_no_pokemon_left_loses():
    g = new_game()
    active(g, 0, "Jirachi ex", energies=["P", "P", "L"])
    active(g, 1, "Eevee")
    start(g)
    act(g, kind="attack", label="Super Psy Bolt")
    assert g.done and g.winner == 0 and g.end_reason == "no Pokémon left"


def _slot_with(*energy_names):
    g = new_game()
    s = PokemonSlot([take(g, 0, "Eevee")], 0)
    for n in energy_names:
        s.energies.append(take(g, 0, ENERGY.get(n, n)))
    return s


def test_energy_units():
    multi = _slot_with("M")
    assert can_pay(units(multi), ["W"]) and can_pay(units(multi), ["D"])
    two_multi = _slot_with("M", "M")  # each cancels the other: Colorless only
    assert can_pay(units(two_multi), ["C", "C"]) and not can_pay(units(two_multi), ["L"])
    castform = _slot_with("L", "Holon's Castform")
    assert can_pay(units(castform), ["L", "W", "P"]) and not can_pay(units(castform), ["L", "C", "C", "C"])
    multi_castform = _slot_with("M", "Holon's Castform")  # Multi provides Colorless next to another Special Energy
    assert can_pay(units(multi_castform), ["W", "P", "C"]) and not can_pay(units(multi_castform), ["W", "P", "D"])
    voltorb = _slot_with("Holon's Voltorb", "L")
    assert can_pay(units(voltorb), ["L", "C"]) and not can_pay(units(voltorb), ["L", "L"])


def test_holons_castform_attach_needs_energy_and_returns_one():
    g = new_game()
    a = active(g, 0, "Eevee")
    b = bench(g, 0, "Mew ex", energies=["P"])
    active(g, 1, "Eevee")
    hand(g, 0, "Holon's Castform")
    start(g)
    assert not g.pending.has(kind="attach", target=(0, 0))
    act(g, kind="attach", card="Holon's Castform", target=(0, 1))
    assert [e.name for e in b.energies] == ["Holon's Castform"]
    assert [c.name for c in g.players[0].hand].count("Psychic Energy") == 1
    assert g.players[0].energy_attached
    assert not a.energies


def test_clone_replays_identically():
    g = Game(seed=7)
    r = random.Random(0)
    for _ in range(80):
        if g.done:
            break
        g.step(r.randrange(len(g.pending.options)))
    c = g.clone()
    assert observe(c, 0) == observe(g, 0) and observe(c, 1) == observe(g, 1)


def test_observation_hides_opponent_hand():
    g = Game(seed=3)
    obs = observe(g, 1 - g.pending.player)
    assert "hand" not in obs["opponent"] and isinstance(obs["opponent"]["hand_count"], int)
