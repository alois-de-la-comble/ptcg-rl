from helpers import act, active, bench, hand, names, new_game, prizes, start, take

from ptcg_rl.engine.rules import PROTECTED

# ---------------------------------------------------------------- attacks


def test_call_for_family_benches_without_triggering_powers():
    game = new_game()
    active(game, 0, "Eevee", energies=["L"])
    active(game, 1, "Eevee", damage=20)
    bench(game, 1, "Mew ex")
    start(game)
    act(game, kind="attack", label="Call for Family")
    act(game, card="Absol ex")  # Cursed Eyes only triggers from the hand: no power decision
    assert [pokemon.name for pokemon in game.players[0].bench] == ["Absol ex"]
    assert game.current == 1


def test_snap_tail_bench_ignores_weakness_active_does_not():
    on_bench = new_game()
    active(on_bench, 0, "Eevee", energies=["P", "L"], evolutions=["Espeon ex"])
    mew_active = active(on_bench, 1, "Mew ex")
    mew_bench = bench(on_bench, 1, "Mew ex")
    start(on_bench)
    act(on_bench, kind="attack", label="Snap Tail")
    act(on_bench, target=(1, 1))
    assert mew_bench.damage == 30 and mew_active.damage == 0

    on_active = new_game()
    active(on_active, 0, "Eevee", energies=["P", "L"], evolutions=["Espeon ex"])
    mew = active(on_active, 1, "Mew ex")
    bench(on_active, 1, "Eevee")
    start(on_active)
    act(on_active, kind="attack", label="Snap Tail")
    act(on_active, target=(1, 0))
    assert mew.damage == 60


def test_psyloop_counts_opponents_stadium():
    no_stadium = new_game()
    active(no_stadium, 0, "Eevee", energies=["P", "L", "L"], evolutions=["Espeon ex"])
    rayquaza = active(no_stadium, 1, "Rayquaza ex δ")
    start(no_stadium)
    act(no_stadium, kind="attack", label="Psyloop")
    assert rayquaza.damage == 60

    with_stadium = new_game()
    active(with_stadium, 0, "Eevee", energies=["P", "L", "L"], evolutions=["Espeon ex"])
    rayquaza = active(with_stadium, 1, "Rayquaza ex δ")
    with_stadium.stadium = take(with_stadium, 1, "Giant Stump")
    start(with_stadium)
    act(with_stadium, kind="attack", label="Psyloop")
    assert rayquaza.damage == 90


def test_second_bite_adds_damage_counters():
    game = new_game()
    active(game, 0, "Eevee", energies=["L", "L"], evolutions=["Jolteon ex"])
    absol = active(game, 1, "Absol ex", damage=30)
    start(game)
    act(game, kind="attack", label="Second Bite")
    assert absol.damage == 30 + 50


def test_thunder_blast_discards_chosen_lightning_provider():
    game = new_game()
    jolteon = active(game, 0, "Eevee", energies=["L", "M", "P"], evolutions=["Jolteon ex"])
    rayquaza = active(game, 1, "Rayquaza ex δ")
    start(game)
    act(game, kind="attack", label="Thunder Blast")
    assert game.pending.kind == "discard_energy"
    assert {option.card for option in game.pending.options} == {"Lightning Energy", "Multi Energy"}
    act(game, card="Multi Energy")
    assert rayquaza.damage == 70
    assert names(jolteon.energies) == ["Lightning Energy", "Psychic Energy"]


def test_fastwave_ignores_agility_protection():
    game = new_game()
    active(game, 0, "Eevee", energies=["M", "L"], evolutions=["Vaporeon ex"])
    jolteon_star = active(game, 1, "Jolteon ★")
    jolteon_star.effects[PROTECTED] = 5
    start(game)
    act(game, kind="attack", label="Fastwave")
    assert jolteon_star.damage == 40


def test_power_move_attaches_energy_and_may_switch():
    game = new_game()
    mew = active(game, 0, "Mew ex", energies=["P", "L"])
    eevee = bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    start(game)
    act(game, kind="attack", label="Power Move")
    act(game, card="Lightning Energy")
    act(game, target=(0, 1))
    assert game.players[0].active is eevee and game.players[0].bench == [mew]
    assert names(mew.energies) == ["Lightning Energy", "Lightning Energy", "Psychic Energy"]


def test_shield_beam_blocks_powers_on_next_turn():
    game = new_game()
    active(game, 0, "Jirachi ex", energies=["P", "L"])
    bench(game, 0, "Eevee", damage=20)
    active(game, 1, "Eevee")
    hand(game, 1, "Absol ex")
    start(game)
    act(game, kind="attack", label="Shield Beam")
    assert game.current == 1
    act(game, kind="play_basic", card="Absol ex")
    assert game.pending.kind == "main"  # no Cursed Eyes decision


def test_special_circuit_and_rage_aura():
    same_prizes = new_game()
    active(same_prizes, 0, "Rayquaza ex δ", energies=["L", "L"])
    active(same_prizes, 1, "Eevee")
    absol = bench(same_prizes, 1, "Absol ex")
    eevee = bench(same_prizes, 1, "Eevee")
    start(same_prizes)
    assert not same_prizes.pending.has(kind="attack", label="Sky-high Claws")  # same number of prizes: no Rage Aura
    act(same_prizes, kind="attack", label="Special Circuit")
    act(same_prizes, target=(1, 1))
    assert absol.damage == 50 and eevee.damage == 0

    behind_on_prizes = new_game()
    active(behind_on_prizes, 0, "Rayquaza ex δ", energies=["L", "L"])
    active(behind_on_prizes, 1, "Eevee")
    benched_eevee = bench(behind_on_prizes, 1, "Eevee")
    prizes(behind_on_prizes, 1, 5)
    start(behind_on_prizes)
    assert behind_on_prizes.pending.has(kind="attack", label="Sky-high Claws")  # Rage Aura: Colorless ignored
    act(behind_on_prizes, kind="attack", label="Special Circuit")
    act(behind_on_prizes, target=(1, 1))
    assert benched_eevee.damage == 30


def test_star_light_reduces_cost_against_ex():
    against_ex = new_game()
    active(against_ex, 0, "Jirachi ex", energies=["P"])
    active(against_ex, 1, "Mew ex")
    start(against_ex)
    assert against_ex.pending.has(kind="attack", label="Shield Beam")

    against_basic = new_game()
    active(against_basic, 0, "Jirachi ex", energies=["P"])
    active(against_basic, 1, "Eevee")
    start(against_basic)
    assert not against_basic.pending.has(kind="attack", label="Shield Beam")


def test_psychic_pulse_hits_damaged_bench():
    game = new_game()
    active(game, 0, "Absol ex", energies=["D", "L"])
    eevee = active(game, 1, "Eevee")
    hurt = bench(game, 1, "Mew ex", damage=10)
    healthy = bench(game, 1, "Jirachi ex")
    start(game)
    act(game, kind="attack", label="Psychic Pulse")
    # Darkness Energy: +10 to the Active only (Absol ex is a Darkness Pokémon)
    assert eevee.damage == 40 and hurt.damage == 20 and healthy.damage == 0


def test_each_darkness_energy_adds_10_to_a_darkness_attacker():
    game = new_game()
    active(game, 0, "Absol ex", energies=["D", "D"])
    absol = active(game, 1, "Absol ex")
    start(game)
    act(game, kind="attack", label="Psychic Pulse")
    assert absol.damage == 50  # 30 + 2 × 10


def test_darkness_energy_adds_nothing_to_other_attackers():
    game = new_game()
    active(game, 0, "Eevee", energies=["D", "L"])
    absol = active(game, 1, "Absol ex")
    start(game)
    act(game, kind="attack", label="Rear Kick")
    assert absol.damage == 20  # Eevee is Colorless


def test_darkness_energy_is_special_for_multi_energy():
    from ptcg_rl.engine.energy import COLORLESS, energy_units_from_names

    assert energy_units_from_names(["Darkness Energy", "Multi Energy"]) == [frozenset({"D"}), COLORLESS]


def test_agility_prevents_next_attack():
    game = new_game(heads=True)
    jolteon_star = active(game, 0, "Jolteon ★", energies=["L", "L", "L"])
    rayquaza = active(game, 1, "Rayquaza ex δ", energies=["L", "L", "L", "L"])
    start(game)
    act(game, kind="attack", label="Agility")
    assert rayquaza.damage == 40
    act(game, kind="attack", label="Sky-high Claws")
    assert jolteon_star.damage == 0


def test_lap_up_and_delta_mind():
    lap_up = new_game()
    active(lap_up, 0, "Lickitung δ", energies=["P"])
    active(lap_up, 1, "Eevee")
    start(lap_up)
    before = len(lap_up.players[0].hand)
    act(lap_up, kind="attack", label="Lap Up")
    assert len(lap_up.players[0].hand) == before + 2

    delta_mind = new_game()
    active(delta_mind, 0, "Lickitung δ", energies=["P"])
    active(delta_mind, 1, "Eevee")
    rayquaza = bench(delta_mind, 1, "Rayquaza ex δ")
    start(delta_mind)
    act(delta_mind, kind="attack", label="Delta Mind")
    act(delta_mind, target=(1, 1))
    assert rayquaza.damage == 30


def test_delta_draw_counts_delta_pokemon():
    game = new_game()
    active(game, 0, "Holon's Castform", energies=["L"])
    bench(game, 0, "Lickitung δ")
    bench(game, 0, "Rayquaza ex δ")
    active(game, 1, "Eevee")
    start(game)
    before = len(game.players[0].hand)
    act(game, kind="attack", label="Delta Draw")
    assert [option.label for option in game.pending.options] == ["0", "1", "2"]
    act(game, label="2")
    assert len(game.players[0].hand) == before + 2


# ---------------------------------------------------------------- Poké-Powers


def test_cursed_eyes_moves_up_to_three_counters():
    two_counters = new_game()
    active(two_counters, 0, "Eevee")
    eevee = active(two_counters, 1, "Eevee", damage=20)
    jirachi = bench(two_counters, 1, "Jirachi ex")
    hand(two_counters, 0, "Absol ex")
    start(two_counters)
    act(two_counters, kind="play_basic", card="Absol ex")
    act(two_counters, target=(1, 0))  # destination is the only other Pokémon: chosen automatically
    assert eevee.damage == 0 and jirachi.damage == 20

    five_counters = new_game()
    active(five_counters, 0, "Eevee")
    mew = active(five_counters, 1, "Mew ex", damage=50)
    jirachi = bench(five_counters, 1, "Jirachi ex")
    hand(five_counters, 0, "Absol ex")
    start(five_counters)
    act(five_counters, kind="play_basic", card="Absol ex")
    act(five_counters, target=(1, 0))
    assert mew.damage == 20 and jirachi.damage == 30


def test_yellow_ray_hits_both_actives():
    game = new_game()
    mine = active(game, 0, "Eevee")
    theirs = active(game, 1, "Eevee")
    hand(game, 0, "Jolteon ★")
    start(game)
    act(game, kind="play_basic", card="Jolteon ★")
    act(game, kind="use")
    assert mine.damage == 10 and theirs.damage == 10


def test_evolutionary_thunder_can_knock_out():
    game = new_game()
    active(game, 0, "Eevee")
    active(game, 1, "Eevee", damage=40)
    mew = bench(game, 1, "Mew ex")
    hand(game, 0, "Jolteon ex")
    start(game)
    act(game, kind="evolve", card="Jolteon ex")
    act(game, kind="use")
    assert game.players[1].active is mew and mew.damage == 10
    assert len(game.players[0].prizes) == 5


def test_devo_flash_returns_evolution_to_hand():
    game = new_game()
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    target = bench(game, 1, "Eevee", evolutions=["Jolteon ex"], energies=["L"])
    hand(game, 0, "Espeon ex", "Scott")  # Scott keeps the turn from ending automatically
    start(game)
    act(game, kind="evolve", card="Espeon ex")
    act(game, target=(1, 1))
    assert target.name == "Eevee" and [card.name for card in game.players[1].hand] == ["Jolteon ex"]


def test_evolutionary_swirl_reshuffles_opponent_hand():
    game = new_game()
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 1, "Scott", "Mary's Request", "Mew ex", "Jirachi ex", "Windstorm", "Lightning Energy")
    hand(game, 0, "Vaporeon ex", "Scott")
    start(game)
    act(game, kind="evolve", card="Vaporeon ex")
    act(game, kind="use")
    assert game.pending.player == 1 and game.pending.kind == "choose_count"
    act(game, label="4")
    assert len(game.players[1].hand) == 4


def test_mew_ex_versatile_copies_opponent_attack_without_body_discount():
    copies_attack = new_game()
    mew = active(copies_attack, 0, "Mew ex", energies=["L", "L", "L"])
    jolteon = active(copies_attack, 1, "Eevee", evolutions=["Jolteon ex"])
    start(copies_attack)
    assert copies_attack.pending.has(kind="attack", label="Second Bite (from Jolteon ex)")
    act(copies_attack, kind="attack", label="Thunder Blast (from Jolteon ex)")
    assert jolteon.damage == 70 and len(mew.energies) == 2

    no_discount = new_game()
    active(no_discount, 0, "Mew ex", energies=["L"])
    active(no_discount, 1, "Rayquaza ex δ")
    prizes(no_discount, 1, 5)
    start(no_discount)
    assert not no_discount.pending.has(kind="attack", label="Special Circuit (from Rayquaza ex δ)")


def test_a_poke_power_question_names_its_pokemon_but_the_observation_does_not():
    from ptcg_rl.engine import observe

    game = new_game()
    active(game, 0, "Eevee")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Jolteon ex")
    start(game)
    act(game, kind="evolve", card="Jolteon ex", target=(0, 1))
    assert game.pending.kind == "use_power" and game.pending.actor == (0, 1)
    assert "actor" not in observe(game, 0)["decision"]


def test_knock_outs_are_listed_by_uid():
    game = new_game()
    active(game, 0, "Eevee")
    eevee = active(game, 1, "Eevee", damage=40)
    bench(game, 1, "Mew ex")
    hand(game, 0, "Jolteon ex")
    start(game)
    act(game, kind="evolve", card="Jolteon ex")
    act(game, kind="use")
    assert game.knocked_out == [eevee.stack[0].uid]
