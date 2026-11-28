from helpers import act, active, bench, hand, names, new_game, start, take


def _basic_position(seed=0, heads=None):
    g = new_game(seed, heads=heads)
    active(g, 0, "Eevee")
    active(g, 1, "Eevee")
    return g


def test_elms_training_method_finds_an_evolution():
    g = _basic_position()
    hand(g, 0, "Professor Elm's Training Method")
    start(g)
    act(g, kind="play_trainer", card="Professor Elm's Training Method")
    assert {o.label for o in g.pending.options} == {"Jolteon ex", "Espeon ex", "Vaporeon ex", "Stop searching"}
    act(g, card="Espeon ex")
    assert names(g.players[0].hand) == ["Espeon ex"]
    assert g.players[0].supporter_played
    assert not g.pending.has(kind="play_trainer", card="Professor Elm's Training Method")


def test_supporter_is_discarded_at_end_of_turn():
    g = _basic_position()
    hand(g, 0, "Mary's Request")
    start(g)
    act(g, kind="play_trainer", card="Mary's Request")
    assert len(g.players[0].hand) == 3
    assert [c.name for c in g.players[0].supporter_zone] == ["Mary's Request"]
    act(g, kind="end_turn")
    assert [c.name for c in g.players[0].discard] == ["Mary's Request"]


def test_holon_mentor_searches_basics_with_100_hp_or_less():
    g = _basic_position()
    hand(g, 0, "Holon Mentor", "Lightning Energy")
    start(g)
    act(g, kind="play_trainer", card="Holon Mentor")  # the only other card is discarded automatically
    assert not g.pending.has(card="Rayquaza ex δ")
    act(g, card="Mew ex")
    act(g, card="Absol ex")
    act(g, label="Stop")
    p = g.players[0]
    assert names(p.hand) == ["Absol ex", "Mew ex"]
    assert [c.name for c in p.discard] == ["Lightning Energy"]


def test_holon_scientist_needs_a_smaller_hand():
    g = _basic_position()
    hand(g, 0, "Holon Scientist", "Lightning Energy", "Psychic Energy")
    hand(g, 1, "Scott", "Mary's Request", "Mew ex", "Jirachi ex", "Windstorm")
    start(g)
    act(g, kind="play_trainer", card="Holon Scientist")
    act(g, card="Psychic Energy")
    assert len(g.players[0].hand) == 5

    g2 = _basic_position()
    hand(g2, 0, "Holon Scientist", "Lightning Energy", "Psychic Energy")
    hand(g2, 1, "Scott")
    start(g2)
    assert not g2.pending.has(kind="play_trainer", card="Holon Scientist")


def test_holon_adventurer_draws_four_after_discarding_a_delta():
    g = _basic_position()
    hand(g, 0, "Holon Adventurer", "Lickitung δ", "Lightning Energy")
    start(g)
    act(g, kind="play_trainer", card="Holon Adventurer")
    act(g, card="Lickitung δ")
    assert len(g.players[0].hand) == 1 + 4


def test_scott_searches_supporters_and_stadiums():
    g = _basic_position()
    hand(g, 0, "Scott")
    start(g)
    act(g, kind="play_trainer", card="Scott")
    assert not g.pending.has(card="Windstorm")
    act(g, card="Giant Stump")
    act(g, card="Mary's Request")
    act(g, card="Holon Mentor")
    assert names(g.players[0].hand) == ["Giant Stump", "Holon Mentor", "Mary's Request"]


def test_holon_transceiver_from_discard():
    g = _basic_position()
    hand(g, 0, "Holon Transceiver")
    g.players[0].discard.append(take(g, 0, "Holon Mentor"))
    start(g)
    act(g, kind="play_trainer", card="Holon Transceiver")
    act(g, label="Holon Mentor from discard")
    assert names(g.players[0].hand) == ["Holon Mentor"]
    assert names(g.players[0].discard) == ["Holon Transceiver"]


def test_super_scoop_up_returns_pokemon_and_attachments():
    g = new_game(heads=True)
    mew = active(g, 0, "Mew ex", energies=["P"])
    bench(g, 0, "Eevee", energies=["L"])
    active(g, 1, "Eevee")
    hand(g, 0, "Super Scoop Up")
    start(g)
    act(g, kind="play_trainer", card="Super Scoop Up")
    act(g, target=(0, 1))
    assert names(g.players[0].hand) == ["Eevee", "Lightning Energy"]
    assert g.players[0].active is mew and not g.players[0].bench


def test_super_scoop_up_on_active_promotes():
    g = new_game(heads=True)
    active(g, 0, "Mew ex", energies=["P"])
    e = bench(g, 0, "Eevee")
    active(g, 1, "Eevee")
    hand(g, 0, "Super Scoop Up")
    start(g)
    act(g, kind="play_trainer", card="Super Scoop Up")
    act(g, target=(0, 0))
    assert g.players[0].active is e
    assert names(g.players[0].hand) == ["Mew ex", "Psychic Energy"]


def test_windstorm_needs_a_stadium():
    g = _basic_position()
    hand(g, 0, "Windstorm")
    start(g)
    assert not g.pending.has(kind="play_trainer", card="Windstorm")
    g2 = _basic_position()
    hand(g2, 0, "Windstorm")
    g2.stadium = take(g2, 1, "Giant Stump")
    start(g2)
    act(g2, kind="play_trainer", card="Windstorm")
    assert g2.stadium is None and [c.name for c in g2.players[1].discard] == ["Giant Stump"]


def test_giant_stump_trims_both_benches_and_limits_them():
    g = _basic_position()
    for n in ["Eevee", "Eevee", "Mew ex", "Jirachi ex", "Absol ex"]:
        bench(g, 0, n)
    for n in ["Eevee", "Lickitung δ", "Mew ex", "Rayquaza ex δ"]:
        bench(g, 1, n)
    hand(g, 0, "Giant Stump", "Lickitung δ")
    start(g)
    act(g, kind="play_trainer", card="Giant Stump")
    act(g, card="Eevee", target=(0, 1))
    act(g, card="Eevee", target=(0, 1))
    assert g.pending.player == 1
    act(g, card="Lickitung δ")
    assert [s.name for s in g.players[0].bench] == ["Mew ex", "Jirachi ex", "Absol ex"]
    assert [s.name for s in g.players[1].bench] == ["Eevee", "Mew ex", "Rayquaza ex δ"]
    assert len(g.players[0].prizes) == 6  # discarded, not Knocked Out
    assert not g.pending.has(kind="play_basic")
    assert not g.pending.has(kind="play_trainer", card="Giant Stump")
