"""EX Legend Maker."""

from .. import forward, registry


@registry.effect("Mew ex", "Power Move")
def power_move(position, attacking, defending):
    for name in ("Multi Energy", "Psychic Energy", "Darkness Energy", "Lightning Energy"):
        if attacking.deck_pool[name]:
            forward.take_from_deck(attacking, name)
            attacking.active.energies.append(name)
            break


@registry.choice("search", "Power Move")
def find_energy(position, decision, option, evaluate, ending_value):
    outcome = position.copy()
    forward.take_from_deck(outcome.me, option["card"])
    outcome.me.active.energies.append(option["card"])
    return [outcome]


@registry.choice("choose_target", "Power Move")
def switch(position, decision, option, evaluate, ending_value):
    outcome = position.copy()
    forward.promote(outcome.me, forward.index_of(outcome.me, option["target"][1]))
    forward.end_turn(outcome)
    return [outcome]


@registry.trainer("Giant Stump", plan=True)
def giant_stump(position, side, evaluate):
    for each in (side, position.other(side)):  # keep the Pokémon with the most HP left
        while len(each.bench) > position.bench_limit:
            first = 1 if each.active is not None else 0
            weakest = min(range(first, len(each.pokemon)), key=lambda index: each.pokemon[index].hp_left)
            forward.discard_pokemon(each, weakest)
    return [(1.0, [position])]
