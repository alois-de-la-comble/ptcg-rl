from helpers import act, active, bench, hand, names, new_game, start

# ---------------------------------------------------------------- attacks


def test_call_for_family_benches_without_triggering_powers():
    g = new_game()
    active(g, 0, "Eevee", energies=["L"])
    active(g, 1, "Eevee", damage=20)
    bench(g, 1, "Mew ex")
    start(g)
    act(g, kind="attack", label="Call for Family")
    act(g, card="Absol ex")  # Cursed Eyes only triggers from the hand: no power decision
    assert [s.name for s in g.players[0].bench] == ["Absol ex"]
    assert g.current == 1


def test_snap_tail_bench_ignores_weakness_active_does_not():
    g = new_game()
    active(g, 0, "Eevee", energies=["P", "L"], evolutions=["Espeon ex"])
    mew_active = active(g, 1, "Mew ex")
    mew_bench = bench(g, 1, "Mew ex")
    start(g)
    act(g, kind="attack", label="Snap Tail")
    act(g, target=(1, 1))
    assert mew_bench.damage == 30 and mew_active.damage == 0
    g2 = new_game()
    active(g2, 0, "Eevee", energies=["P", "L"], evolutions=["Espeon ex"])
    m = active(g2, 1, "Mew ex")
    bench(g2, 1, "Eevee")
    start(g2)
    act(g2, kind="attack", label="Snap Tail")
    act(g2, target=(1, 0))
    assert m.damage == 60


def test_psyloop_counts_opponents_stadium():
    g = new_game()
    active(g, 0, "Eevee", energies=["P", "L", "L"], evolutions=["Espeon ex"])
    r = active(g, 1, "Rayquaza ex δ")
    start(g)
    act(g, kind="attack", label="Psyloop")
    assert r.damage == 60
    g2 = new_game()
    active(g2, 0, "Eevee", energies=["P", "L", "L"], evolutions=["Espeon ex"])
    r2 = active(g2, 1, "Rayquaza ex δ")
    g2.stadium = g2.players[1].deck.pop(g2.players[1].deck.index(next(c for c in g2.players[1].deck if c.name == "Giant Stump")))
    start(g2)
    act(g2, kind="attack", label="Psyloop")
    assert r2.damage == 90


def test_second_bite_adds_damage_counters():
    g = new_game()
    active(g, 0, "Eevee", energies=["L", "L"], evolutions=["Jolteon ex"])
    a = active(g, 1, "Absol ex", damage=30)
    start(g)
    act(g, kind="attack", label="Second Bite")
    assert a.damage == 30 + 50


def test_thunder_blast_discards_chosen_lightning_provider():
    g = new_game()
    j = active(g, 0, "Eevee", energies=["L", "M", "P"], evolutions=["Jolteon ex"])
    r = active(g, 1, "Rayquaza ex δ")
    start(g)
    act(g, kind="attack", label="Thunder Blast")
    assert g.pending.kind == "discard_energy"
    assert {o.card for o in g.pending.options} == {"Lightning Energy", "Multi Energy"}
    act(g, card="Multi Energy")
    assert r.damage == 70
    assert names(j.energies) == ["Lightning Energy", "Psychic Energy"]


def test_fastwave_ignores_agility_protection():
    g = new_game()
    active(g, 0, "Eevee", energies=["M", "L"], evolutions=["Vaporeon ex"])
    js = active(g, 1, "Jolteon ★")
    js.protected_turn = 5
    start(g)
    act(g, kind="attack", label="Fastwave")
    assert js.damage == 40


def test_power_move_attaches_energy_and_may_switch():
    g = new_game()
    mew = active(g, 0, "Mew ex", energies=["P", "L"])
    ev = bench(g, 0, "Eevee")
    active(g, 1, "Eevee")
    start(g)
    act(g, kind="attack", label="Power Move")
    act(g, card="Lightning Energy")
    act(g, target=(0, 1))
    assert g.players[0].active is ev and g.players[0].bench == [mew]
    assert names(mew.energies) == ["Lightning Energy", "Lightning Energy", "Psychic Energy"]


def test_shield_beam_blocks_powers_on_next_turn():
    g = new_game()
    active(g, 0, "Jirachi ex", energies=["P", "L"])
    bench(g, 0, "Eevee", damage=20)
    active(g, 1, "Eevee")
    hand(g, 1, "Absol ex")
    start(g)
    act(g, kind="attack", label="Shield Beam")
    assert g.current == 1
    act(g, kind="play_basic", card="Absol ex")
    assert g.pending.kind == "main"  # no Cursed Eyes decision


def test_special_circuit_and_rage_aura():
    g = new_game()
    active(g, 0, "Rayquaza ex δ", energies=["L", "L"])
    active(g, 1, "Eevee")
    absol = bench(g, 1, "Absol ex")
    eevee = bench(g, 1, "Eevee")
    start(g)
    assert not g.pending.has(kind="attack", label="Sky-high Claws")  # same number of prizes: no Rage Aura
    act(g, kind="attack", label="Special Circuit")
    act(g, target=(1, 1))
    assert absol.damage == 50 and eevee.damage == 0

    g2 = new_game()
    active(g2, 0, "Rayquaza ex δ", energies=["L", "L"])
    active(g2, 1, "Eevee")
    bench(g2, 1, "Eevee")
    g2.players[1].prizes = [g2.players[1].deck.pop() for _ in range(5)]
    start(g2)
    assert g2.pending.has(kind="attack", label="Sky-high Claws")  # Rage Aura: Colorless ignored
    act(g2, kind="attack", label="Special Circuit")
    act(g2, target=(1, 1))
    assert g2.players[1].bench[0].damage == 30


def test_star_light_reduces_cost_against_ex():
    g = new_game()
    active(g, 0, "Jirachi ex", energies=["P"])
    active(g, 1, "Mew ex")
    start(g)
    assert g.pending.has(kind="attack", label="Shield Beam")
    g2 = new_game()
    active(g2, 0, "Jirachi ex", energies=["P"])
    active(g2, 1, "Eevee")
    start(g2)
    assert not g2.pending.has(kind="attack", label="Shield Beam")


def test_psychic_pulse_hits_damaged_bench():
    g = new_game()
    active(g, 0, "Absol ex", energies=["D", "L"])
    e = active(g, 1, "Eevee")
    hurt = bench(g, 1, "Mew ex", damage=10)
    healthy = bench(g, 1, "Jirachi ex")
    start(g)
    act(g, kind="attack", label="Psychic Pulse")
    assert e.damage == 30 and hurt.damage == 20 and healthy.damage == 0


def test_agility_prevents_next_attack():
    g = new_game(heads=True)
    js = active(g, 0, "Jolteon ★", energies=["L", "L", "L"])
    r = active(g, 1, "Rayquaza ex δ", energies=["L", "L", "L", "L"])
    start(g)
    act(g, kind="attack", label="Agility")
    assert r.damage == 40
    act(g, kind="attack", label="Sky-high Claws")
    assert js.damage == 0


def test_lap_up_and_delta_mind():
    g = new_game()
    active(g, 0, "Lickitung δ", energies=["P"])
    active(g, 1, "Eevee")
    start(g)
    before = len(g.players[0].hand)
    act(g, kind="attack", label="Lap Up")
    assert len(g.players[0].hand) == before + 2
    g2 = new_game()
    active(g2, 0, "Lickitung δ", energies=["P"])
    active(g2, 1, "Eevee")
    r = bench(g2, 1, "Rayquaza ex δ")
    start(g2)
    act(g2, kind="attack", label="Delta Mind")
    act(g2, target=(1, 1))
    assert r.damage == 30


def test_delta_draw_counts_delta_pokemon():
    g = new_game()
    active(g, 0, "Holon's Castform", energies=["L"])
    bench(g, 0, "Lickitung δ")
    bench(g, 0, "Rayquaza ex δ")
    active(g, 1, "Eevee")
    start(g)
    before = len(g.players[0].hand)
    act(g, kind="attack", label="Delta Draw")
    assert [o.label for o in g.pending.options] == ["0", "1", "2"]
    act(g, label="2")
    assert len(g.players[0].hand) == before + 2


# ---------------------------------------------------------------- Poké-Powers


def test_cursed_eyes_moves_up_to_three_counters():
    g = new_game()
    active(g, 0, "Eevee")
    e = active(g, 1, "Eevee", damage=20)
    j = bench(g, 1, "Jirachi ex")
    hand(g, 0, "Absol ex")
    start(g)
    act(g, kind="play_basic", card="Absol ex")
    act(g, target=(1, 0))  # destination is the only other Pokémon: chosen automatically
    assert e.damage == 0 and j.damage == 20

    g2 = new_game()
    active(g2, 0, "Eevee")
    m = active(g2, 1, "Mew ex", damage=50)
    j2 = bench(g2, 1, "Jirachi ex")
    hand(g2, 0, "Absol ex")
    start(g2)
    act(g2, kind="play_basic", card="Absol ex")
    act(g2, target=(1, 0))
    assert m.damage == 20 and j2.damage == 30


def test_yellow_ray_hits_both_actives():
    g = new_game()
    mine = active(g, 0, "Eevee")
    theirs = active(g, 1, "Eevee")
    hand(g, 0, "Jolteon ★")
    start(g)
    act(g, kind="play_basic", card="Jolteon ★")
    act(g, kind="use")
    assert mine.damage == 10 and theirs.damage == 10


def test_evolutionary_thunder_can_knock_out():
    g = new_game()
    active(g, 0, "Eevee")
    active(g, 1, "Eevee", damage=40)
    m = bench(g, 1, "Mew ex")
    hand(g, 0, "Jolteon ex")
    start(g)
    act(g, kind="evolve", card="Jolteon ex")
    act(g, kind="use")
    assert g.players[1].active is m and m.damage == 10
    assert len(g.players[0].prizes) == 5


def test_devo_flash_returns_evolution_to_hand():
    g = new_game()
    active(g, 0, "Eevee")
    active(g, 1, "Eevee")
    target = bench(g, 1, "Eevee", evolutions=["Jolteon ex"], energies=["L"])
    hand(g, 0, "Espeon ex", "Scott")  # Scott keeps the turn from ending automatically
    start(g)
    act(g, kind="evolve", card="Espeon ex")
    act(g, target=(1, 1))
    assert target.name == "Eevee" and [c.name for c in g.players[1].hand] == ["Jolteon ex"]


def test_evolutionary_swirl_reshuffles_opponent_hand():
    g = new_game()
    active(g, 0, "Eevee")
    active(g, 1, "Eevee")
    hand(g, 1, "Scott", "Mary's Request", "Mew ex", "Jirachi ex", "Windstorm", "Lightning Energy")
    hand(g, 0, "Vaporeon ex", "Scott")
    start(g)
    act(g, kind="evolve", card="Vaporeon ex")
    act(g, kind="use")
    assert g.pending.player == 1 and g.pending.kind == "choose_count"
    act(g, label="4")
    assert len(g.players[1].hand) == 4


def test_mew_ex_versatile_copies_opponent_attack_without_body_discount():
    g = new_game()
    mew = active(g, 0, "Mew ex", energies=["L", "L", "L"])
    j = active(g, 1, "Eevee", evolutions=["Jolteon ex"])
    start(g)
    assert g.pending.has(kind="attack", label="Second Bite (from Jolteon ex)")
    act(g, kind="attack", label="Thunder Blast (from Jolteon ex)")
    assert j.damage == 70 and len(mew.energies) == 2

    g2 = new_game()
    active(g2, 0, "Mew ex", energies=["L"])
    active(g2, 1, "Rayquaza ex δ")
    g2.players[1].prizes = [g2.players[1].deck.pop() for _ in range(5)]
    start(g2)
    assert not g2.pending.has(kind="attack", label="Special Circuit (from Rayquaza ex δ)")
