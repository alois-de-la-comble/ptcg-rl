"""The greedy heuristic agent: plays the option with the best Φ after it."""

import pytest
from helpers import active, bench, hand, heuristic_position, new_game, prizes, start

from ptcg_rl.agents import GreedyAgent, RandomAgent
from ptcg_rl.arena import play_game
from ptcg_rl.engine import observe


def _choice(game, agent=None):
    agent = agent or GreedyAgent()
    observation = observe(game, game.pending.player)
    return observation["decision"]["options"][agent.choose(observation)]


def test_takes_the_winning_knock_out():
    game = new_game()
    active(game, 0, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L", "L"])
    active(game, 1, "Eevee")
    hand(game, 0, "Holon Transceiver", "Psychic Energy")
    prizes(game, 0, 1)
    start(game)
    assert _choice(game)["label"] == "Thunder Blast"


def test_searches_the_evolution_it_can_use():
    game = new_game()
    active(game, 0, "Eevee", energies=["L", "L"])
    active(game, 1, "Absol ex")
    hand(game, 0, "Professor Elm's Training Method")
    start(game)
    game.step(game.pending.find(kind="play_trainer"))
    assert _choice(game)["card"] == "Jolteon ex"  # the only evolution that can attack with Lightning


def test_attaches_energy_where_it_readies_an_attack():
    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Psychic Energy")
    start(game)
    game.step(game.pending.find(kind="attach", target=(0, 0)))
    assert _choice(game)["label"] == "Psychic Pulse"  # 30 damage to a 50-HP Eevee, then the turn ends


def test_plan_sees_an_attack_readied_by_an_attachment():
    from ptcg_rl.heuristic import planner

    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Psychic Energy")
    start(game)
    agent = GreedyAgent()
    position = heuristic_position(game, settings=agent.settings)
    now = agent.ending_value(position)  # end the turn or attack with one energy
    planned = planner.plan_value(position, 1, agent.ending_value, agent.evaluate)  # attach, then Psychic Pulse
    assert planned > now


def test_plays_whole_games_without_unknown_decisions():
    greedy = GreedyAgent()
    for seed in range(4):
        agents = [greedy, RandomAgent()] if seed % 2 == 0 else [RandomAgent(), greedy]
        game = play_game(agents, seed)
        assert game.done
    assert not greedy.unhandled


def test_agents_take_parameters_after_a_colon():
    import pytest

    from ptcg_rl.agents import make_agent

    agent = make_agent("greedy:hand=0.5,attack_value=marginal")
    assert agent.weights["hand"] == 0.5 and agent.weights["prizes"] == 1.0
    assert agent.settings == {"attack_value": "marginal"}
    with pytest.raises(ValueError):
        make_agent("random:hand=0.5")
    with pytest.raises(ValueError, match="plan_depth"):
        make_agent("greedy:plan_detph=0")  # a misspelt setting is not silently ignored


def test_giant_stump_is_kept_unless_it_strictly_improves_the_end_of_turn():
    from ptcg_rl.agents.greedy import _keep_unless_strictly_better
    from ptcg_rl.decks.absolutions import PLAY_ONLY_IF_STRICTLY_BETTER

    options = [{"kind": "play_trainer", "card": "Giant Stump"}, {"kind": "end_turn", "card": None}]
    tied = [1.0 + 2e-6, 1.0 + 1e-6]  # equal ends, Giant Stump ahead on the immediate tie-break
    _keep_unless_strictly_better(options, [1.0, 1.0], tied, PLAY_ONLY_IF_STRICTLY_BETTER)
    assert tied[0] < tied[1]
    better = [1.5, 1.0]
    _keep_unless_strictly_better(options, [1.5, 1.0], better, PLAY_ONLY_IF_STRICTLY_BETTER)
    assert better[0] > better[1]


def test_absol_ex_stays_in_hand_at_setup_unless_the_active_would_be_alone():
    position = heuristic_position(new_game())
    score = position.me.profile.setup_bench_score

    options = [{"kind": "skip", "card": None}, {"kind": "play_basic", "card": "Absol ex"}, {"kind": "play_basic", "card": "Eevee"}]
    assert score(options[1], options, position) < -1.0
    alone = [options[0], options[1]]
    assert score(alone[1], alone, position) > -1.0


def test_attaches_an_energy_before_ending_the_turn_with_always_attach():
    from ptcg_rl.agents.greedy import _attach_before_ending_the_turn

    options = [
        {"kind": "attack", "card": "Absol ex"},
        {"kind": "attach", "card": "Multi Energy"},
        {"kind": "attach", "card": "Holon's Castform"},
        {"kind": "end_turn", "card": None},
    ]
    scores = [5.0, 4.0, 4.5, 4.9]
    _attach_before_ending_the_turn(options, scores, pokemon_as_energy=False)
    assert max(range(4), key=lambda index: scores[index]) == 2  # still the scores' choice among the attachments
    assert scores[0] < 4.0 and scores[3] < 4.0
    only_castform = options[:1] + options[2:]
    scores = [5.0, 4.5, 4.9]
    _attach_before_ending_the_turn(only_castform, scores, pokemon_as_energy=False)
    assert scores == [5.0, 4.5, 4.9]  # Castform is a Pokémon card: not forced
    winning = [100.0, 4.0, 4.5, 4.9]
    _attach_before_ending_the_turn(options, winning, pokemon_as_energy=True)
    assert winning[0] == 100.0  # an attack that wins the game is not delayed


def test_plays_a_supporter_before_ending_the_turn_with_always_supporter():
    from ptcg_rl.agents.greedy import _play_a_supporter_before_ending_the_turn

    options = [
        {"kind": "attack", "card": "Absol ex"},
        {"kind": "play_trainer", "card": "Holon Mentor"},
        {"kind": "play_trainer", "card": "Professor Elm's Training Method"},
        {"kind": "play_trainer", "card": "Super Scoop Up"},
        {"kind": "end_turn", "card": None},
    ]
    scores = [5.0, 4.0, 4.5, 4.8, 4.9]
    _play_a_supporter_before_ending_the_turn(options, scores, supporter_played=False)
    assert max(range(5), key=lambda index: scores[index]) == 3  # an Item may still come first
    assert scores[0] < 4.5 and scores[4] < 4.5  # but the turn doesn't end before the best Supporter
    winning = [100.0, 4.0, 4.5, 4.8, 4.9]
    _play_a_supporter_before_ending_the_turn(options, winning, supporter_played=False)
    assert winning[0] == 100.0  # an attack that wins the game is not delayed

    no_supporter = [options[0], {"kind": "play_trainer", "card": "Holon Transceiver"}, options[4]]
    scores = [5.0, 4.0, 4.9]
    _play_a_supporter_before_ending_the_turn(no_supporter, scores, supporter_played=False)
    assert max(range(3), key=lambda index: scores[index]) == 1  # Holon Transceiver fetches one first
    scores = [5.0, 4.0, 4.9]
    _play_a_supporter_before_ending_the_turn(no_supporter, scores, supporter_played=True)
    assert scores == [5.0, 4.0, 4.9]  # this turn's Supporter is already played


def test_a_single_energy_that_readies_two_attackers_may_wait_for_next_turn():
    from ptcg_rl.agents.greedy import _delays_the_choice_of_attacker

    def delays(eevee_energies, hand_energies):
        game = new_game()
        active(game, 0, "Absol ex", energies=["D"])  # Psychic Pulse: one energy away
        bench(game, 0, "Eevee", energies=eevee_energies)  # Rear Kick: one energy away with one energy
        active(game, 1, "Eevee")
        hand(game, 0, *hand_energies)
        start(game)
        return _delays_the_choice_of_attacker(heuristic_position(game), pokemon_as_energy=False)

    assert delays(["L"], ["P"])  # one energy, two Pokémon it would ready
    assert not delays(["L"], ["P", "L"])  # enough energy for both
    assert not delays([], ["P"])  # only Absol ex would be ready


def test_holon_mentor_keeps_the_evolution_of_the_basic_it_fetches_with_mentor_discard_after_search():
    """The owner's game: Mentor discarded Jolteon ex to go and fetch Eevee. Judged after the
    search (Eevee joins the hand), the discard is the weak card instead."""
    from ptcg_rl.heuristic import forward

    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    active(game, 1, "Absol ex")
    hand(game, 0, "Holon Mentor", "Jolteon ex", "Windstorm")  # no Eevee in play, all 4 in the deck
    start(game)
    agent = GreedyAgent(settings={"mentor_discard": "after_search"})

    position = heuristic_position(game, settings=agent.settings)
    [(_, [after_mentor])] = forward.play_trainer(position, "Holon Mentor", agent.evaluate)
    assert "Jolteon ex" in after_mentor.me.known_hand and "Eevee" in after_mentor.me.known_hand
    assert "Windstorm" in after_mentor.me.discard

    game.step(game.pending.find(kind="play_trainer", card="Holon Mentor"))
    assert game.pending.prompt.startswith("Holon Mentor: discard")
    assert _choice(game, agent)["card"] == "Windstorm"


def _mentor_discard(settings):
    """What Holon Mentor discards from Jolteon ex and Super Scoop Up, with no Eevee in play (all 4
    in the deck, so Mentor fetches one)."""
    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    active(game, 1, "Absol ex")
    hand(game, 0, "Holon Mentor", "Jolteon ex", "Super Scoop Up")
    start(game)
    game.step(game.pending.find(kind="play_trainer", card="Holon Mentor"))
    assert game.pending.prompt.startswith("Holon Mentor: discard")
    return _choice(game, GreedyAgent(settings=settings))["card"]


def test_holon_mentor_keeps_the_evolution_of_the_eevee_it_fetches_with_evolution_pair():
    """Judged after the search, Jolteon ex sits next to the fetched Eevee: with the pair value it
    is worth more than Super Scoop Up (6), without it less (5)."""
    after_search = {"mentor_discard": "after_search"}
    assert _mentor_discard({**after_search, "evolution_pair": "0"}) == "Jolteon ex"
    assert _mentor_discard({**after_search, "evolution_pair": "3"}) == "Super Scoop Up"
    assert _mentor_discard({}) == "Super Scoop Up"  # the default: after the search, pair value 6
    assert _mentor_discard({"mentor_discard": "before_search"}) == "Jolteon ex"  # the tie: first card listed


def test_evolution_pair_counts_one_bonus_per_evolution_card():
    from ptcg_rl.heuristic.evaluation import hand_value

    def value(cards, settings):
        game = new_game()
        active(game, 0, "Absol ex")
        active(game, 1, "Absol ex")
        hand(game, 0, *cards)
        start(game)
        position = heuristic_position(game, settings=settings)
        return hand_value(position.me, position)

    def pair_bonus(cards):
        return value(cards, {"evolution_pair": "3"}) - value(cards, {"evolution_pair": "0"})

    assert pair_bonus(["Jolteon ex"]) == 0  # no Eevee in hand or in play
    assert pair_bonus(["Jolteon ex", "Eevee"]) == 3
    assert pair_bonus(["Jolteon ex", "Eevee", "Eevee"]) == 3  # not one per pair
    assert pair_bonus(["Jolteon ex", "Vaporeon ex", "Eevee"]) == 6


def test_frozen_agents_play_whole_games():
    from ptcg_rl.agents import make_agent

    for name in ("greedy_v1", "greedy_v2:plan_depth=0"):
        game = play_game([make_agent(name), RandomAgent()], 1)
        assert game.done


def _hold_powers_choice(build):
    """The agent's choice with `hold_powers=1` in the position `build` sets up, and its reason to
    bench Absol ex there."""

    game = new_game()
    build(game)
    start(game)
    agent = GreedyAgent(settings={"hold_powers": "1"})
    position = heuristic_position(game, settings=agent.settings)
    return _choice(game, agent)["label"], agent.reason_to_bench_a_power(position, "Absol ex")


def test_absol_ex_stays_in_hand_while_cursed_eyes_has_nothing_to_move_with_hold_powers():
    def nothing_damaged(game):
        active(game, 0, "Absol ex", energies=["D", "P"])
        bench(game, 0, "Eevee")
        active(game, 1, "Eevee")
        bench(game, 1, "Eevee")
        hand(game, 0, "Absol ex")

    label, reason = _hold_powers_choice(nothing_damaged)
    assert reason is None
    assert label != "Bench Absol ex"


def test_absol_ex_is_benched_when_cursed_eyes_sets_up_a_knock_out_with_hold_powers():
    def damaged_bench(game):
        active(game, 0, "Absol ex", energies=["D", "P"])  # Psychic Pulse: 30 damage
        bench(game, 0, "Eevee")
        active(game, 1, "Eevee")  # 50 HP
        bench(game, 1, "Eevee", damage=30)  # Cursed Eyes moves these 3 counters to the Active
        hand(game, 0, "Absol ex")

    label, reason = _hold_powers_choice(damaged_bench)
    assert reason == "power useful"
    assert label == "Bench Absol ex"


def test_absol_ex_is_benched_next_to_a_lone_active_with_hold_powers():
    def alone(game):
        active(game, 0, "Eevee", damage=20)  # the opponent's Psychic Pulse Knocks it Out next turn
        active(game, 1, "Absol ex", energies=["D", "P"])
        bench(game, 1, "Eevee")
        hand(game, 0, "Absol ex")

    label, reason = _hold_powers_choice(alone)
    assert reason == "alone in play"
    assert label == "Bench Absol ex"


# ---------------------------------------------------------------- power_progress=attacks: Cursed Eyes and Yellow Ray

POWER_PROGRESS = {"power_progress": "attacks"}


def _choices_with_and_without_power_progress(build, before=None):
    """The choice with every damage counter counted (`power_progress=damage`) and with
    `power_progress=attacks` (the default), in the position `build` sets up (after `before`, if given)."""
    labels = []
    for settings in ({"power_progress": "damage"}, POWER_PROGRESS):
        game = new_game()
        build(game)
        start(game)
        if before is not None:
            before(game)
        labels.append(_choice(game, GreedyAgent(settings=settings))["label"])
    return labels


def _bench_absol_ex(game):
    game.step(game.pending.find(kind="play_basic", card="Absol ex"))
    assert game.pending.prompt.startswith("Cursed Eyes: move damage counters from")


def test_cursed_eyes_moving_one_counter_that_saves_no_attack_is_declined_with_power_progress():
    def one_counter(game):
        active(game, 0, "Absol ex")  # Psychic Pulse: 30 damage, once it has its energy
        bench(game, 0, "Eevee")
        active(game, 1, "Eevee")
        bench(game, 1, "Eevee", evolutions=["Jolteon ex"], damage=10)  # 1 counter to move: no Knock Out closer
        hand(game, 0, "Absol ex")

    counting_every_counter, with_power_progress = _choices_with_and_without_power_progress(one_counter)
    assert counting_every_counter == "Bench Absol ex" and with_power_progress == "End turn"
    counting_every_counter, with_power_progress = _choices_with_and_without_power_progress(one_counter, _bench_absol_ex)
    assert counting_every_counter == "Jolteon ex (P1 Bench 1)" and with_power_progress == "Don't use Cursed Eyes"


def test_cursed_eyes_setting_up_a_knock_out_is_used_with_power_progress():
    def damaged_bench(game):
        active(game, 0, "Absol ex", energies=["D", "P"])  # Psychic Pulse: 30 damage
        bench(game, 0, "Eevee")
        active(game, 1, "Eevee")  # 50 HP
        bench(game, 1, "Eevee", damage=30)  # Cursed Eyes moves these 3 counters to the Active: Psychic Pulse Knocks it Out
        hand(game, 0, "Absol ex")

    assert _choices_with_and_without_power_progress(damaged_bench) == ["Bench Absol ex"] * 2
    assert _choices_with_and_without_power_progress(damaged_bench, _bench_absol_ex) == ["Eevee (P1 Bench 1)"] * 2


def test_cursed_eyes_moving_counters_off_a_pokemon_knocked_out_anyway_is_used_with_power_progress():
    """The owner's "brilliant" use: Psyloop Knocks the Active Eevee Out with or without its 3
    counters, so Cursed Eyes moves them to Vaporeon ex first. On 120 HP facing attacks of 60 they
    save no attack: only the exception for counters taken off a Pokémon Knocked Out anyway keeps it."""
    from ptcg_rl.heuristic import forward, planner

    def knocked_out_anyway(game):
        active(game, 0, "Eevee", evolutions=["Espeon ex"], energies=["P", "P", "D"])  # Psyloop: 60 damage
        bench(game, 0, "Eevee")
        active(game, 1, "Eevee", damage=30)  # 50 HP: Psyloop Knocks it Out anyway
        bench(game, 1, "Eevee", evolutions=["Vaporeon ex"])
        hand(game, 0, "Absol ex")

    assert _choices_with_and_without_power_progress(knocked_out_anyway) == ["Bench Absol ex"] * 2
    assert _choices_with_and_without_power_progress(knocked_out_anyway, _bench_absol_ex) == ["Eevee (P1 Active)"] * 2

    game = new_game()
    knocked_out_anyway(game)
    start(game)
    _bench_absol_ex(game)
    agent = GreedyAgent(settings=POWER_PROGRESS)
    position = heuristic_position(game, settings=agent.settings)
    moved = forward.move_counters(position, 1, 0, 1)
    saved = agent.ending_value(planner.with_attack_progress(moved)) - agent.ending_value(planner.with_attack_progress(position))
    assert saved <= 0  # no attack saved on Vaporeon ex
    assert planner.counters_taken_are_free(position, moved, agent.ending_value)


def test_super_scoop_up_is_not_played_to_replay_yellow_ray_without_a_knock_out_with_power_progress():
    """The plan sees Super Scoop Up return Jolteon ★, then Jolteon ★ benched again for Yellow Ray:
    10 more on the opposing Absol ex (40 of 100 HP, facing attacks of 40 at most) saves no attack."""

    def jolteon_star_on_the_bench(game):
        active(game, 0, "Absol ex", energies=["D", "P"])  # Psychic Pulse: 30 damage
        bench(game, 0, "Jolteon ★")
        active(game, 1, "Absol ex", energies=["Holon's Castform"], damage=30)
        bench(game, 1, "Jirachi ex")
        hand(game, 0, "Super Scoop Up")
        prizes(game, 0, 3)

    assert _choices_with_and_without_power_progress(jolteon_star_on_the_bench) == ["Play Super Scoop Up", "Psychic Pulse"]


def _swirl_choice(settings, opponent_played_a_supporter):
    """The choice offered right after evolving into Vaporeon ex, against an opponent holding 6
    cards without a Supporter."""
    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Vaporeon ex")
    hand(game, 1, "Eevee", "Eevee", "Lightning Energy", "Lightning Energy", "Darkness Energy", "Multi Energy")
    game.players[1].supporter_played = opponent_played_a_supporter  # what they did last turn
    start(game)
    game.step(game.pending.find(kind="evolve", card="Vaporeon ex"))
    assert game.pending.prompt == "Use Evolutionary Swirl?"
    return _choice(game, GreedyAgent(settings=settings))["kind"]


def test_evolutionary_swirl_is_declined_against_an_opponent_who_played_no_supporter_with_swirl_rule():
    assert _swirl_choice({}, opponent_played_a_supporter=False) == "use"  # 6 cards down to 4
    assert _swirl_choice({"swirl_rule": "1"}, opponent_played_a_supporter=False) == "skip"
    assert _swirl_choice({"swirl_rule": "1"}, opponent_played_a_supporter=True) == "use"


def test_the_plan_does_not_count_on_a_declined_evolutionary_swirl():
    from ptcg_rl.heuristic import forward

    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Vaporeon ex")
    hand(game, 1, "Eevee", "Eevee", "Lightning Energy")
    start(game)
    position = heuristic_position(game)
    assert len(forward.evolve(position, "Vaporeon ex", 1)) == 2  # without the power, and with it
    position.settings = {"swirl_rule": "1"}
    assert len(forward.evolve(position, "Vaporeon ex", 1)) == 1  # only without it


def test_evolve_before_ending_is_shared_and_can_be_disabled():
    game = new_game()
    active(game, 0, "Absol ex")
    bench(game, 0, "Eevee")
    active(game, 1, "Absol ex")
    hand(game, 0, "Espeon ex")
    start(game)
    assert _choice(game)["kind"] == "evolve"
    assert _choice(game, GreedyAgent(settings={"evolve_before_ending": "0"}))["kind"] == "end_turn"


def test_mid_turn_power_ko_does_not_grant_an_early_turn():
    game = new_game()
    active(game, 0, "Eevee", damage=40)
    bench(game, 0, "Jirachi ex")
    bench(game, 0, "Absol ex")
    active(game, 1, "Absol ex")
    hand(game, 1, "Jolteon ★")
    start(game, current=1)
    game.step(game.pending.find(kind="play_basic", card="Jolteon ★"))
    game.step(game.pending.find(kind="use"))
    decision = observe(game, 0)["decision"]
    assert decision["kind"] == "promote" and not decision["turn_ending"]
    position = heuristic_position(game)
    [(_, [predicted])] = GreedyAgent()._outcomes(position, decision, decision["options"][0])
    assert predicted.current == 1 and predicted.turn == game.turn


def test_mentor_scores_every_discard_and_pick_by_planned_phi():
    from ptcg_rl.heuristic import forward
    from ptcg_rl.heuristic.search import DISCARD_SEARCHES

    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    active(game, 1, "Absol ex")
    hand(game, 0, "Holon Mentor", "Jolteon ex", "Super Scoop Up")
    start(game)
    game.players[0].has_searched_deck = True  # known prizes keep the comparison exact
    game.step(game.pending.find(kind="play_trainer", card="Holon Mentor"))
    agent = GreedyAgent()
    position = heuristic_position(game)
    model = DISCARD_SEARCHES["Holon Mentor"]
    scores = agent.option_scores(observe(game, 0))
    for option, score in zip(game.pending.options, scores):
        after = forward.discard_from_hand(position, option.card)
        assert score == max(agent.end_of_turn_value(p) for _, p in model.hands(after, model.limit))
    optimum = max(scores)
    game.step(scores.index(optimum))
    while game.pending.kind == "search":
        scores = agent.option_scores(observe(game, 0))
        assert max(scores) == optimum
        game.step(scores.index(optimum))
    assert agent.end_of_turn_value(heuristic_position(game)) == optimum


def test_discard_search_uses_combinations_even_when_no_single_pick_improves_phi(monkeypatch):
    game = new_game()
    active(game, 0, "Absol ex")
    active(game, 1, "Absol ex")
    hand(game, 0, "Holon Mentor", "Jolteon ex", "Windstorm")
    start(game)
    game.step(game.pending.find(kind="play_trainer", card="Holon Mentor"))

    # An artificial complementary pair distinguishes exhaustive search from sequential improvement.
    def value(position):
        return float({"Eevee", "Jolteon ex", "Holon's Castform"} <= set(position.me.known_hand))

    agent = GreedyAgent()
    monkeypatch.setattr(agent, "end_of_turn_value", value)
    assert _choice(game, agent)["card"] == "Windstorm"
    while game.pending.kind in ("discard", "search"):
        game.step(agent.choose(observe(game, 0)))
    assert value(heuristic_position(game)) == 1


@pytest.mark.parametrize("mode", ["after_search", "before_search"])
@pytest.mark.parametrize("source", ["turn_draw", "prize"])
@pytest.mark.parametrize("fast", ["0", "1"])
def test_mentor_can_discard_the_only_unknown_card(mode, source, fast):
    from ptcg_rl.heuristic import forward, planner

    game = new_game()
    active(game, 0, "Absol ex")
    hand(game, 0, "Holon Mentor")
    agent = GreedyAgent(settings={"mentor_discard": mode, "fast_mentor_discard": fast})
    if source == "turn_draw":
        # Flygon vs Absolutions, seed 816: planning turn 13 with only Mentor before drawing.
        active(game, 1, "Absol ex")
        hand(game, 1, "Lightning Energy")
        position = heuristic_position(start(game, turn=12, current=1), settings=agent.settings)
        forward.end_turn(position)
        assert position.current == 0 and position.turn == 13
    else:
        active(game, 1, "Eevee", damage=40)
        bench(game, 1, "Absol ex")
        hand(game, 0, "Jolteon ★")
        before = heuristic_position(start(game), settings=agent.settings)
        without_power, position = forward.play_basic(before, "Jolteon ★")
        assert not planner.planned_actions(without_power, agent.evaluate, agent.ending_value)

    assert position.me.known_hand == ["Holon Mentor"] and position.me.unknown_hand_count == 1
    # Prefer the largest legal search independently of the profile's hand scores.
    [[after]] = planner.planned_actions(position, lambda p: len(p.me.known_hand), agent.ending_value)
    assert after.me.supporter_zone == ["Holon Mentor"]
    assert after.me.unknown_hand_count == 0
    assert after.me.discard == position.me.discard  # no guessed identity for the discarded prize
    assert after.me.hand_count == position.me.deck_count - after.me.deck_count == 3
    assert position.me.hand_count == 2


def test_mentor_enumerates_legal_counts_and_excludes_known_prizes():
    from collections import Counter

    from ptcg_rl.heuristic.search import DISCARD_SEARCHES

    game = new_game()
    active(game, 0, "Absol ex")
    active(game, 1, "Absol ex")
    hand(game, 0, "Windstorm", "Holon Mentor")
    position = heuristic_position(start(game))
    side = position.me
    side.unseen = Counter({"Eevee": 3, "Jirachi ex": 1, "Jolteon ★": 1, "Lightning Energy": 1})
    side.prize_cards = Counter({"Eevee": 1, "Jolteon ★": 1})
    side.deck_count = 4
    search = DISCARD_SEARCHES["Holon Mentor"]
    choices = [picks for picks, _ in search.hands(position, search.limit)]
    assert sorted(choices) == sorted([
        (), ("Eevee",), ("Jirachi ex",), ("Eevee", "Eevee"), ("Eevee", "Jirachi ex"), ("Eevee", "Eevee", "Jirachi ex"),
    ])
