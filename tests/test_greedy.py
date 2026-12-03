"""The greedy heuristic agent: plays the option with the best Φ after it."""

from helpers import active, bench, hand, new_game, prizes, start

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
    from ptcg_rl.heuristic.position import position_from_observation

    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Psychic Energy")
    start(game)
    agent = GreedyAgent()
    position = position_from_observation(observe(game, 0))
    position.settings = agent.settings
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


def test_giant_stump_is_kept_unless_it_strictly_improves_the_end_of_turn():
    from ptcg_rl.agents.greedy import _keep_unless_strictly_better

    options = [{"kind": "play_trainer", "card": "Giant Stump"}, {"kind": "end_turn", "card": None}]
    tied = [1.0 + 2e-6, 1.0 + 1e-6]  # equal ends, Giant Stump ahead on the immediate tie-break
    _keep_unless_strictly_better(options, [1.0, 1.0], tied)
    assert tied[0] < tied[1]
    better = [1.5, 1.0]
    _keep_unless_strictly_better(options, [1.5, 1.0], better)
    assert better[0] > better[1]


def test_absol_ex_stays_in_hand_at_setup_unless_the_active_would_be_alone():
    from ptcg_rl.agents.greedy import _setup_bench_score

    options = [{"kind": "skip", "card": None}, {"kind": "play_basic", "card": "Absol ex"}, {"kind": "play_basic", "card": "Eevee"}]
    assert _setup_bench_score(options[1], options, {"bench": []}, hold_absol=True) < -1.0
    alone = [options[0], options[1]]
    assert _setup_bench_score(alone[1], alone, {"bench": []}, hold_absol=True) > -1.0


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
    from ptcg_rl.heuristic.position import position_from_observation

    def delays(eevee_energies, hand_energies):
        game = new_game()
        active(game, 0, "Absol ex", energies=["D"])  # Psychic Pulse: one energy away
        bench(game, 0, "Eevee", energies=eevee_energies)  # Rear Kick: one energy away with one energy
        active(game, 1, "Eevee")
        hand(game, 0, *hand_energies)
        start(game)
        return _delays_the_choice_of_attacker(position_from_observation(observe(game, 0)), pokemon_as_energy=False)

    assert delays(["L"], ["P"])  # one energy, two Pokémon it would ready
    assert not delays(["L"], ["P", "L"])  # enough energy for both
    assert not delays([], ["P"])  # only Absol ex would be ready


def test_holon_mentor_keeps_the_evolution_of_the_basic_it_fetches_with_mentor_discard_after_search():
    """The owner's game: Mentor discarded Jolteon ex to go and fetch Eevee. Judged after the
    search (Eevee joins the hand), the discard is the weak card instead."""
    from ptcg_rl.heuristic import forward
    from ptcg_rl.heuristic.position import position_from_observation

    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    active(game, 1, "Absol ex")
    hand(game, 0, "Holon Mentor", "Jolteon ex", "Windstorm")  # no Eevee in play, all 4 in the deck
    start(game)
    agent = GreedyAgent(settings={"mentor_discard": "after_search"})

    position = position_from_observation(observe(game, 0))
    position.settings = agent.settings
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
    assert _mentor_discard(after_search) == "Jolteon ex"
    assert _mentor_discard({**after_search, "evolution_pair": "3"}) == "Super Scoop Up"


def test_evolution_pair_counts_one_bonus_per_evolution_card():
    from ptcg_rl.heuristic.evaluation import hand_value
    from ptcg_rl.heuristic.position import position_from_observation

    def value(cards, settings):
        game = new_game()
        active(game, 0, "Absol ex")
        active(game, 1, "Absol ex")
        hand(game, 0, *cards)
        start(game)
        position = position_from_observation(observe(game, 0))
        position.settings = settings
        return hand_value(position.me, position)

    def pair_bonus(cards):
        return value(cards, {"evolution_pair": "3"}) - value(cards, {})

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
    from ptcg_rl.heuristic.position import position_from_observation

    game = new_game()
    build(game)
    start(game)
    agent = GreedyAgent(settings={"hold_powers": "1"})
    position = position_from_observation(observe(game, 0))
    position.settings = agent.settings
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
