from helpers import act, active, bench, hand, names, new_game, start, take


def _eevee_against_eevee(seed=0, heads=None):
    game = new_game(seed, heads=heads)
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    return game


def test_elms_training_method_finds_an_evolution():
    game = _eevee_against_eevee()
    hand(game, 0, "Professor Elm's Training Method")
    start(game)
    act(game, kind="play_trainer", card="Professor Elm's Training Method")
    assert {option.label for option in game.pending.options} == {"Jolteon ex", "Espeon ex", "Vaporeon ex", "Stop searching"}
    act(game, card="Espeon ex")
    assert names(game.players[0].hand) == ["Espeon ex"]
    assert game.players[0].supporter_played
    assert not game.pending.has(kind="play_trainer", card="Professor Elm's Training Method")


def test_supporter_is_discarded_at_end_of_turn():
    game = _eevee_against_eevee()
    hand(game, 0, "Mary's Request")
    start(game)
    act(game, kind="play_trainer", card="Mary's Request")
    assert len(game.players[0].hand) == 3
    assert [card.name for card in game.players[0].supporter_zone] == ["Mary's Request"]
    act(game, kind="end_turn")
    assert [card.name for card in game.players[0].discard] == ["Mary's Request"]


def test_holon_mentor_searches_basics_with_100_hp_or_less():
    game = _eevee_against_eevee()
    hand(game, 0, "Holon Mentor", "Lightning Energy")
    start(game)
    act(game, kind="play_trainer", card="Holon Mentor")  # the only other card is discarded automatically
    assert not game.pending.has(card="Rayquaza ex δ")
    act(game, card="Mew ex")
    act(game, card="Absol ex")
    act(game, label="Stop")
    player = game.players[0]
    assert names(player.hand) == ["Absol ex", "Mew ex"]
    assert [card.name for card in player.discard] == ["Lightning Energy"]


def test_holon_scientist_needs_a_smaller_hand():
    smaller_hand = _eevee_against_eevee()
    hand(smaller_hand, 0, "Holon Scientist", "Lightning Energy", "Psychic Energy")
    hand(smaller_hand, 1, "Scott", "Mary's Request", "Mew ex", "Jirachi ex", "Windstorm")
    start(smaller_hand)
    act(smaller_hand, kind="play_trainer", card="Holon Scientist")
    act(smaller_hand, card="Psychic Energy")
    assert len(smaller_hand.players[0].hand) == 5

    larger_hand = _eevee_against_eevee()
    hand(larger_hand, 0, "Holon Scientist", "Lightning Energy", "Psychic Energy")
    hand(larger_hand, 1, "Scott")
    start(larger_hand)
    assert not larger_hand.pending.has(kind="play_trainer", card="Holon Scientist")


def test_holon_adventurer_draws_four_after_discarding_a_delta():
    game = _eevee_against_eevee()
    hand(game, 0, "Holon Adventurer", "Lickitung δ", "Lightning Energy")
    start(game)
    act(game, kind="play_trainer", card="Holon Adventurer")
    act(game, card="Lickitung δ")
    assert len(game.players[0].hand) == 1 + 4


def test_scott_searches_supporters_and_stadiums():
    game = _eevee_against_eevee()
    hand(game, 0, "Scott")
    start(game)
    act(game, kind="play_trainer", card="Scott")
    assert not game.pending.has(card="Windstorm")
    act(game, card="Giant Stump")
    act(game, card="Mary's Request")
    act(game, card="Holon Mentor")
    assert names(game.players[0].hand) == ["Giant Stump", "Holon Mentor", "Mary's Request"]


def test_holon_transceiver_from_discard():
    game = _eevee_against_eevee()
    hand(game, 0, "Holon Transceiver")
    game.players[0].discard.append(take(game, 0, "Holon Mentor"))
    start(game)
    act(game, kind="play_trainer", card="Holon Transceiver")
    act(game, label="Holon Mentor from discard")
    assert names(game.players[0].hand) == ["Holon Mentor"]
    assert names(game.players[0].discard) == ["Holon Transceiver"]


def test_super_scoop_up_returns_pokemon_and_attachments():
    game = new_game(heads=True)
    mew = active(game, 0, "Mew ex", energies=["P"])
    bench(game, 0, "Eevee", energies=["L"])
    active(game, 1, "Eevee")
    hand(game, 0, "Super Scoop Up")
    start(game)
    act(game, kind="play_trainer", card="Super Scoop Up")
    act(game, target=(0, 1))
    assert names(game.players[0].hand) == ["Eevee", "Lightning Energy"]
    assert game.players[0].active is mew and not game.players[0].bench


def test_super_scoop_up_on_active_promotes():
    game = new_game(heads=True)
    active(game, 0, "Mew ex", energies=["P"])
    eevee = bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Super Scoop Up")
    start(game)
    act(game, kind="play_trainer", card="Super Scoop Up")
    act(game, target=(0, 0))
    assert game.players[0].active is eevee
    assert names(game.players[0].hand) == ["Mew ex", "Psychic Energy"]


def test_windstorm_needs_a_stadium():
    no_stadium = _eevee_against_eevee()
    hand(no_stadium, 0, "Windstorm")
    start(no_stadium)
    assert not no_stadium.pending.has(kind="play_trainer", card="Windstorm")

    with_stadium = _eevee_against_eevee()
    hand(with_stadium, 0, "Windstorm")
    with_stadium.stadium = take(with_stadium, 1, "Giant Stump")
    start(with_stadium)
    act(with_stadium, kind="play_trainer", card="Windstorm")
    assert with_stadium.stadium is None and [card.name for card in with_stadium.players[1].discard] == ["Giant Stump"]


def test_giant_stump_trims_both_benches_and_limits_them():
    game = _eevee_against_eevee()
    for name in ["Eevee", "Eevee", "Mew ex", "Jirachi ex", "Absol ex"]:
        bench(game, 0, name)
    for name in ["Eevee", "Lickitung δ", "Mew ex", "Rayquaza ex δ"]:
        bench(game, 1, name)
    hand(game, 0, "Giant Stump", "Lickitung δ")
    start(game)
    act(game, kind="play_trainer", card="Giant Stump")
    act(game, card="Eevee", target=(0, 1))
    act(game, card="Eevee", target=(0, 1))
    assert game.pending.player == 1
    act(game, card="Lickitung δ")
    assert [pokemon.name for pokemon in game.players[0].bench] == ["Mew ex", "Jirachi ex", "Absol ex"]
    assert [pokemon.name for pokemon in game.players[1].bench] == ["Eevee", "Mew ex", "Rayquaza ex δ"]
    assert len(game.players[0].prizes) == 6  # discarded, not Knocked Out
    assert not game.pending.has(kind="play_basic")
    assert not game.pending.has(kind="play_trainer", card="Giant Stump")
