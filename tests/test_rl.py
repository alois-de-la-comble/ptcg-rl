"""The RL plumbing: structured decisions, the encoder, the network and batched games."""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.agents import RandomAgent, make_agent  # noqa: E402
from ptcg_rl.arena import play_game  # noqa: E402
from ptcg_rl.engine import Game, observe  # noqa: E402
from ptcg_rl.rl.encode import FIRST_POKEMON, ZONE_TOKENS, collate, encode, upgrade_arrays  # noqa: E402
from ptcg_rl.rl.env import GameBatch, Learner  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet, adapt_state, to_tensors  # noqa: E402
from ptcg_rl.rl.policy import PolicyAgent, act_on_requests  # noqa: E402
from ptcg_rl.rl.vocab import CARDS, SOURCES  # noqa: E402

# Questions the game itself asks, not a card effect.
GAME_KINDS = {"main", "setup_active", "setup_bench", "promote"}
SMALL = NetConfig(width=32, layers=1, heads=2)


def random_observations(games: int):
    """(observation, decision) at every decision of random games."""
    for seed in range(games):
        game, answers = Game(seed=seed, keep_log=False), random.Random(seed)
        while not game.done:
            decision = game.pending
            yield observe(game, decision.player), decision
            game.step(answers.randrange(len(decision.options)))


def test_every_effect_question_names_its_source():
    seen = set()
    for observation, decision in random_observations(150):
        view = observation["decision"]
        mulligan_draws = decision.kind == "choose_count" and decision.prompt.startswith("Opponent mulliganed")
        retreat_cost = decision.kind == "discard_energy" and decision.prompt.startswith("Retreat")
        if decision.kind in GAME_KINDS or mulligan_draws or retreat_cost:
            assert view["source"] is None, decision
        else:
            assert view["source"] in SOURCES, decision
            seen.add(view["source"])
        if decision.kind == "discard_energy" or decision.prompt.startswith(("Cursed Eyes: move them", "Holon's Castform")):
            assert view["subject"] is not None, decision
    # Random play reaches most effects; this guards against a source that silently stopped being set.
    assert {"Holon Mentor", "Call for Family", "Super Scoop Up", "Professor Elm's Training Method"} <= seen


def test_options_carry_their_attack_count_and_zone():
    for observation, decision in random_observations(40):
        for option, view in zip(decision.options, observation["decision"]["options"]):
            if option.kind == "attack":
                assert view["attack"] in option.label
            if option.kind == "count":
                assert view["count"] == int(option.label)
            if "zone" in view:
                assert view["zone"] in ("deck", "discard") and view["zone"] in option.label


def test_pointers_reach_the_pokemon_they_target():
    for observation, decision in random_observations(40):
        encoded = encode(observation)
        assert encoded.options == len(decision.options)
        for option, (*_, pointer) in zip(decision.options, encoded.option_ints):
            if option.target is None:
                assert pointer == 0
                continue
            card, base, zone, owner, position = encoded.token_ints[pointer - FIRST_POKEMON]
            assert owner == (1 if option.target[0] == observation["player"] else 2)
            assert position == option.target[1] + 1


def test_zone_tokens_count_the_cards():
    for observation, _ in random_observations(5):
        zones = encode(observation).zones
        unseen = ZONE_TOKENS.index((1, "unseen"))
        assert round(zones[unseen].sum() * 4) == sum(observation["me"]["unseen_cards"].values())
        hand = ZONE_TOKENS.index((1, "hand"))
        assert round(zones[hand].sum() * 4) == len(observation["me"]["hand"])


def test_network_scores_only_legal_options():
    torch.manual_seed(0)
    items = [encode(observation) for observation, _ in random_observations(3)][:64]
    net = PolicyValueNet(SMALL)
    batch = to_tensors(collate(items))
    output = net(batch)
    assert torch.equal(torch.isfinite(output.logits), batch["option_mask"])
    assert torch.allclose(torch.softmax(output.logits, -1).sum(-1), torch.ones(len(items)))
    assert output.value.abs().max() <= 1
    restored = PolicyValueNet.from_checkpoint(net.checkpoint())
    assert torch.equal(restored(batch).logits, output.logits)


def _legacy(net):
    """The weights `net` would have had before data/vocab.json: two linear layers read the card counts."""
    state = {name: tensor.clone() for name, tensor in net.state_dict().items()}
    zone_card, total = state.pop("zone_card.weight"), state.pop("zone_total.weight")
    state["zone_counts.weight"] = torch.cat([zone_card[1:].T, total], dim=1)
    state["zone_counts.bias"] = state.pop("zone_total.bias")
    floats, energy = state["token_floats.weight"], state.pop("energy.weight")
    state["token_floats.weight"] = torch.cat([floats[:, :4], energy[1:].T, floats[:, 4:]], dim=1)
    return state


def test_checkpoints_from_before_the_vocabulary_file_load_unchanged():
    torch.manual_seed(0)
    items = [encode(observation) for observation, _ in random_observations(2)][:64]
    net = PolicyValueNet(SMALL).eval()
    batch = to_tensors(collate(items))
    restored = PolicyValueNet.from_checkpoint({"config": net.checkpoint()["config"], "state": _legacy(net)}).eval()
    assert torch.allclose(restored(batch).logits, net(batch).logits, atol=1e-5, equal_nan=True)


def test_checkpoint_rows_follow_their_card_names():
    torch.manual_seed(0)
    saved, fresh = PolicyValueNet(SMALL), PolicyValueNet(SMALL)
    checkpoint = saved.checkpoint()
    # Saved before "Eevee" was added, with the cards in another order.
    old_cards = [name for name in reversed(checkpoint["vocab"]["cards"]) if name != "Eevee"]
    rows = [0] + [CARDS[name] for name in old_cards]
    state = dict(checkpoint["state"])
    for table in ("card.weight", "base.weight", "zone_card.weight"):
        state[table] = state[table][rows]
    vocab = checkpoint["vocab"] | {"cards": old_cards}
    adapted = adapt_state(state, vocab, fresh.state_dict())
    for table in ("card.weight", "zone_card.weight"):
        for name in old_cards:
            assert torch.equal(adapted[table][CARDS[name]], saved.state_dict()[table][CARDS[name]])
        assert torch.equal(adapted[table][CARDS["Eevee"]], fresh.state_dict()[table][CARDS["Eevee"]])


def test_recorded_arrays_from_before_the_vocabulary_file_are_upgraded():
    items = [encode(observation) for observation, _ in random_observations(1)][:32]
    batch = collate(items)
    legacy = {name: getattr(batch, name) for name in batch.__slots__ if name != "token_energy"}
    legacy["token_floats"] = np.concatenate([batch.token_floats[..., :4], batch.token_energy, batch.token_floats[..., 4:]], axis=-1)
    legacy["zones"] = np.concatenate([batch.zones, batch.zones.sum(-1, keepdims=True) / 5], axis=-1)
    upgraded = upgrade_arrays(legacy)
    for name in batch.__slots__:
        assert np.array_equal(upgraded[name], getattr(batch, name)), name
    # Recorded with one card fewer: the missing last column counts 0.
    narrow = upgrade_arrays({name: getattr(batch, name) for name in batch.__slots__} | {"zones": batch.zones[..., :-1]})
    assert narrow["zones"].shape == batch.zones.shape and not narrow["zones"][..., -1].any()


def _play_batch(net, seats, games, seed):
    torch.manual_seed(seed)
    batch = GameBatch(4, seats, first_seed=seed, games=games)
    episodes, asked = [], 0
    while requests := batch.requests():
        asked += sum(request.learner.record for request in requests)
        actions, extras = act_on_requests(net, requests)
        episodes += batch.answer(actions, extras)
    assert batch.done
    return episodes, asked


def test_game_batch_records_learner_steps_and_outcomes():
    net = PolicyValueNet(SMALL).eval()
    episodes, asked = _play_batch(net, lambda number: (Learner(), Learner()), games=6, seed=0)
    assert sorted(episode.game_number for episode in episodes) == list(range(6))
    assert sum(len(steps) for episode in episodes for steps in episode.steps.values()) == asked
    for episode in episodes:
        assert episode.outcome(0) == -episode.outcome(1)
        step = episode.steps[0][0]
        assert 0 <= step.action < step.encoded.options and step.extras["log_prob"] <= 0

    again, _ = _play_batch(net, lambda number: (Learner(), Learner()), games=6, seed=0)
    assert [(e.game_number, e.winner, e.turns) for e in sorted(episodes, key=lambda e: e.game_number)] == [
        (e.game_number, e.winner, e.turns) for e in sorted(again, key=lambda e: e.game_number)
    ]


def test_game_batch_lets_agents_play_their_seats():
    net = PolicyValueNet(SMALL).eval()
    seats = lambda number: (Learner(), "random") if number % 2 == 0 else ("random", Learner(name="snapshot", record=False))  # noqa: E731
    episodes, _ = _play_batch(net, seats, games=4, seed=1)
    for episode in episodes:
        expected = {0} if episode.game_number % 2 == 0 else set()
        assert set(episode.steps) == expected


def test_policy_agent_plays_through_the_arena(tmp_path):
    net = PolicyValueNet(SMALL)
    game = play_game([PolicyAgent(net), RandomAgent()], seed=3)
    assert game.done
    path = tmp_path / "net.pt"
    torch.save(net.checkpoint(), path)
    agent = make_agent(f"policy:checkpoint={path},sample=1")
    assert isinstance(agent, PolicyAgent) and agent.sample
    with pytest.raises(ValueError):
        make_agent("policy")


def test_policy_agent_assesses_a_decision():
    agent = PolicyAgent(PolicyValueNet(SMALL))
    game = Game(seed=4)
    while game.pending.kind != "main":
        game.step(0)
    probabilities, value = agent.assess(observe(game, game.pending.player))
    assert len(probabilities) == len(game.pending.options)
    assert abs(sum(probabilities) - 1) < 1e-5 and -1 <= value <= 1


def test_recordings_without_deck_top_shift_only_nonzero_pointers():
    items = [encode(observation) for observation, _ in random_observations(2)]
    batch = collate(items)
    legacy = {key: getattr(batch, key).copy() for key in batch.__slots__}
    legacy["zones"] = legacy["zones"][:, :-1]
    legacy["token_floats"] = legacy["token_floats"][..., :-3]
    assert legacy["option_ints"][..., 4].any()
    for pointers in (legacy["option_ints"][..., 4], legacy["decision"][..., 2]):
        pointers[pointers > 0] -= 1
    upgraded = upgrade_arrays(legacy)
    for key in batch.__slots__:
        assert np.array_equal(upgraded[key], getattr(batch, key)), key


def test_private_top_card_and_attached_trainers_have_distinct_inputs():
    from helpers import act, active, hand, start

    from ptcg_rl.engine import load_deck
    from ptcg_rl.rl.vocab import ATTACHED_CARDS

    deck = load_deck("flygon_ex")
    game = Game(decks=(deck, deck), seed=12, start=False)
    active(game, 0, "Slugma", evolutions=["Magcargo"], energies=["L"])
    active(game, 1, "Slugma")
    hand(game, 0, "PlusPower")
    start(game)
    act(game, kind="play_trainer")
    act(game, kind="use_power")
    act(game, card="Flygon ex")
    item = encode(observe(game, 0))
    assert item.zones[ZONE_TOKENS.index((1, "deck_top")), CARDS["Flygon ex"] - 1] == 0.25
    assert item.token_energy[0, ATTACHED_CARDS["PlusPower"] - 1] == 0.25
    assert item.token_floats[0, 4] == pytest.approx(0.2)
    assert item.token_floats[0, -3:].tolist() == [1, 0, 0]


def test_checkpoint_without_turn_flags_ignores_new_columns():
    net = PolicyValueNet(SMALL)
    for state, vocab in ((net.state_dict(), net.checkpoint()["vocab"]), (_legacy(net), None)):
        state["token_floats.weight"] = state["token_floats.weight"][:, :-3]
        state["zone.weight"] = state["zone.weight"][:-1]
        if vocab:
            vocab = vocab | {"zones": vocab["zones"][:-1]}
        upgraded = adapt_state(state, vocab, net.state_dict())
        assert not upgraded["token_floats.weight"][:, -3:].any()
        assert torch.equal(upgraded["token_floats.weight"][:, :-3], net.token_floats.weight[:, :-3])
        assert torch.equal(upgraded["energy.weight"], net.energy.weight)
