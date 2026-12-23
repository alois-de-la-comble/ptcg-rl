"""Printed-card ablation and the independent heuristic damage inputs."""

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from helpers import active, start, take  # noqa: E402

from ptcg_rl.engine import Game, card_db, load_deck, observe  # noqa: E402
from ptcg_rl.rl.attributes import ATTRIBUTES, card_attributes  # noqa: E402
from ptcg_rl.rl.cli import parse_cli  # noqa: E402
from ptcg_rl.rl.encode import ME, TOKEN_FEATURES, ZONE_TOKENS, collate, encode  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet, to_tensors  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2, card_attributes=True)


def flygon_position():
    deck = load_deck("flygon_ex")
    game = Game(decks=(deck, deck), seed=12, start=False)
    active(game, 0, "Nidoran ♀ δ", evolutions=["Nidoqueen δ"], energies=["Boost Energy"])
    active(game, 1, "Trapinch δ", evolutions=["Flygon ex"])
    for name in ("Holon's Castform", "Slugma", "React Energy", "React Energy"):
        game.players[0].discard.append(take(game, 0, name))
    start(game)
    return encode(observe(game, 0))


def attributes(name):
    return dict(zip(ATTRIBUTES, card_attributes(card_db()[name]), strict=True))


def test_printed_attributes_distinguish_card_type_from_energy_provided():
    flygon = attributes("Flygon ex")
    assert flygon["stage_2"] and flygon["ex"] and flygon["type_C"] and flygon["power"]
    assert flygon["hp"] == 1.5 and flygon["prizes"] == 1
    assert attributes("Nidoqueen δ")["delta"]
    assert attributes("Boost Energy")["provides_C"] == 3
    assert attributes("Rainbow Energy")["units"] == 1
    castform = attributes("Holon's Castform")
    assert castform["pokemon"] and castform["basic"] and not castform["energy"]
    assert castform["units"] == castform["provides_L"] == 2


def test_discard_sums_attributes_and_vengeance_uses_attackers_discard():
    item = flygon_position()
    # Vengeance deals 30 + 2 × 10. Only Castform and Slugma count.
    assert item.token_floats[0, TOKEN_FEATURES][1] == pytest.approx(0.5)
    batch = to_tensors(collate([item]))
    net = PolicyValueNet(SMALL).eval()
    tokens = []
    index = 1 + ZONE_TOKENS.index((ME, "discard"))
    net.encoder.register_forward_pre_hook(lambda module, args: tokens.append(args[0][0, index]))
    with torch.no_grad():
        net(batch)
        net.attributes.weight[ATTRIBUTES.index("pokemon"), 0] = 1
        net.attributes.weight[ATTRIBUTES.index("energy"), 1] = 1
        net(batch)
    delta = tokens[1] - tokens[0]
    torch.testing.assert_close(delta[:2], torch.tensor([2 / 4, 2 / 4]))
    assert not delta[2:].any()


@pytest.mark.parametrize("computed", [False, True])
def test_same_start_then_trainable_projection_and_checkpoint_round_trip(computed):
    batch = to_tensors(collate([flygon_position()]))
    config = replace(SMALL, computed_features=computed)
    torch.manual_seed(7)
    baseline = PolicyValueNet(replace(config, card_attributes=False)).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(7)
    net = PolicyValueNet(config).eval()
    assert torch.equal(rng, torch.get_rng_state())
    before = net(batch)
    assert torch.equal(before.logits, baseline(batch).logits)
    assert torch.equal(before.value, baseline(batch).value)
    before.value.sum().backward()
    assert net.attributes.weight.grad.abs().sum() > 0
    torch.optim.SGD(net.parameters(), lr=0.01).step()
    assert not net.attributes()[0].any()
    restored = PolicyValueNet.from_checkpoint(net.checkpoint()).eval()
    assert restored.config == config
    assert torch.equal(restored(batch).logits, net(batch).logits)
    assert torch.equal(restored(batch).value, net(batch).value)
    older = baseline.checkpoint()
    del older["config"]["card_attributes"]
    assert torch.equal(PolicyValueNet.from_checkpoint(older).eval()(batch).value, before.value)


def test_launcher_can_ablate_each_input_separately():
    recipe = Path(__file__).parents[1] / "configs/absolutions-flygon.json"
    args = ["--config", str(recipe), "--record-data", "runs/shared"]
    experiment, _ = parse_cli("train_end_to_end", "", args + ["--clone-card-attributes", "--no-clone-computed-features"])
    assert experiment.clone.net.card_attributes and not experiment.clone.net.computed_features
    assert experiment.train.net == experiment.clone.net
    assert experiment.clone.data_dir == experiment.record.data_dir == "runs/shared"
    control, _ = parse_cli("train_end_to_end", "", args + ["--no-clone-card-attributes"])
    assert not control.clone.net.card_attributes and control.clone.net.computed_features


def test_printed_defenses_retreat_and_each_attack_keep_their_types():
    flygon = attributes("Flygon ex")
    assert flygon["weakness_C"] and flygon["resistance_L"] == 0.3 and flygon["retreat"] == 2
    assert flygon["attack_1_present"] and flygon["attack_1_damage"] == 0.4 and flygon["attack_1_plus"]
    assert flygon["attack_1_cost_L"] == flygon["attack_1_cost_C"] == 1
    assert flygon["attack_2_damage"] == 1 and not flygon["attack_2_plus"]
    assert flygon["attack_2_cost_G"] == flygon["attack_2_cost_L"] == 1
    assert flygon["attack_2_cost_C"] == 3
    vibrava = attributes("Vibrava δ")
    assert vibrava["resistance_L"] == vibrava["resistance_F"] == 0.3
    dual = replace(card_db()["Vibrava δ"], weaknesses=("C", "P"))
    row = dict(zip(ATTRIBUTES, card_attributes(dual), strict=True))
    assert row["weakness_C"] and row["weakness_P"] and not row["weakness_F"]
    assert attributes("Eevee")["attack_1_present"] and not attributes("Eevee")["attack_1_damage"]
    assert not any(v for k, v in attributes("Nidoqueen δ").items() if k.startswith("attack_2_"))


def test_printed_subtypes_use_the_card_in_the_discard():
    assert attributes("Holon Farmer")["supporter"]
    assert attributes("Giant Stump")["stadium"]
    assert attributes("PlusPower")["item"]
    assert attributes("Lightning Energy")["basic_energy"]
    assert attributes("Boost Energy")["special_energy"]
    for name in card_db():
        row = attributes(name)
        assert row["supporter"] + row["stadium"] + row["item"] == row["trainer"]
        assert row["basic_energy"] + row["special_energy"] == row["energy"]


def test_legacy_attribute_projection_preserves_outputs_and_can_learn_new_rows():
    batch = to_tensors(collate([flygon_position()]))
    net = PolicyValueNet(SMALL).eval()
    old_size = 31
    assert ATTRIBUTES[old_size] == "weakness_C"
    with torch.no_grad():
        net.attributes.weight[:old_size].normal_()
    checkpoint = net.checkpoint()
    checkpoint["state"]["attributes.weight"] = net.attributes.weight[:old_size].detach().clone()
    restored = PolicyValueNet.from_checkpoint(checkpoint).eval()
    assert torch.equal(restored.attributes.weight, net.attributes.weight)
    before, after = net(batch), restored(batch)
    assert torch.equal(before.logits, after.logits)
    assert torch.equal(before.value, after.value)
    after.value.sum().backward()
    assert restored.attributes.weight.grad[old_size:].abs().sum() > 0
