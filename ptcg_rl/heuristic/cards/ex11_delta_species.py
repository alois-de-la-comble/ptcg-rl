"""EX Delta Species."""

from ...engine.carddb import card_db
from ...engine.energy import energy_units_from_names
from .. import forward, registry
from ..attacks import Hit, active_damage, damage_to
from ..position import Pokemon
from ..search import discard_search


@registry.effect("Eevee", "Call for Family")
def call_for_family(position, attacking, defending):
    if len(attacking.pokemon) - 1 < position.bench_limit:
        basics = [name for name, count in attacking.deck_pool.items() if count and card_db()[name].is_basic_pokemon]
        if basics:
            name = max(basics, key=attacking.profile.card_values.__getitem__)
            forward.take_from_deck(attacking, name)
            attacking.pokemon.append(Pokemon.new_in_play(name, position.turn))


@registry.choice("search", "Call for Family")
def find_basic(position, decision, option, evaluate, ending_value):
    outcome = position.copy()
    forward.take_from_deck(outcome.me, option["card"])
    outcome.me.pokemon.append(Pokemon.new_in_play(option["card"], outcome.turn))
    return [outcome]


@registry.hits("Jolteon ex", "Second Bite")
def second_bite(attacker, defending, stadium_owner):
    defender = defending.active
    return [[Hit(0, active_damage(attacker, defender, 20 + 10 * (defender.damage // 10)))]]


@registry.effect("Jolteon ex", "Thunder Blast")
def thunder_blast(position, attacking, defending):
    energies = attacking.active.energies
    lightning = [name for name in energies if any("L" in unit for unit in energy_units_from_names([name]))]
    if lightning:
        energies.remove(lightning[0])
        attacking.discard.append(lightning[0])


@registry.power("Evolutionary Thunder")
def evolutionary_thunder(position, side):
    outcome = position.copy()
    for pokemon in outcome.side(position.other(side).index).pokemon:
        pokemon.damage += 10
    return [outcome]


@registry.hits("Vaporeon ex", "Fastwave")
def fastwave(attacker, defending, stadium_owner):
    return [[Hit(0, active_damage(attacker, defending.active, 40, ignore_resistance=True, ignore_effects=True))]]


@registry.power("Evolutionary Swirl")
def evolutionary_swirl(position, side):
    outcome = position.copy()
    opponent = outcome.side(position.other(side).index)
    opponent.deck_top = ()
    opponent.deck_count += opponent.hand_count
    opponent.unseen.update(opponent.known_hand)
    opponent.known_hand.clear()
    opponent.hand_count = 0
    forward.draw_unknown(opponent, 4)
    # Their previous turn gives us no information about this new hand.
    opponent.unknown_cards_drawn_since_their_turn = opponent.hand_count
    return [outcome]


registry.PRINTED_DAMAGE_ONLY["Holon's Voltorb", "Thundershock"] = "Ignore the coin flip for paralysis."


@registry.trainer("Holon Scientist")
def holon_scientist(position, side, evaluate):
    forward.discard_worst(position, side, evaluate)
    side = position.side(side.index)
    forward.draw_unknown(side, position.other(side).hand_count - side.hand_count)
    return [(1.0, [position])]


HOLON_SUPPORTERS = ("Holon Mentor", "Holon Scientist", "Holon Adventurer", "Holon Farmer", "Holon Researcher")


def can_fetch_supporter(side):
    return any(side.deck_pool[name] or name in side.discard for name in HOLON_SUPPORTERS)


@registry.trainer("Holon Transceiver", plan=True, supporter_search=can_fetch_supporter)
def transceiver(position, side, evaluate):
    failed = position.copy() if side.deck_top else position
    failed.side(side.index).deck_top = ()
    alternatives = [failed]
    for supporter in HOLON_SUPPORTERS:
        if side.deck_pool[supporter] > 0:
            alternatives.append(fetch(position, side.index, supporter, False))
        if supporter in side.discard:
            alternatives.append(fetch(position, side.index, supporter, True))
    return [(1.0, alternatives)]


def fetch(position, index, card, from_discard):
    outcome = position.copy()
    side = outcome.side(index)
    if from_discard:
        side.discard.remove(card)
    else:
        forward.take_from_deck(side, card)
    forward.add_to_hand(side, [card])
    return outcome


@registry.choice("choose_card", "Holon Transceiver")
def choose_supporter(position, decision, option, evaluate, ending_value):
    return [fetch(position, position.me.index, option["card"], option["zone"] == "discard")]


@registry.hits("Holon's Magnemite", "Linear Attack", targeted=True)
def linear_attack(attacker, defending, stadium_owner):
    return [[Hit(i, damage_to(attacker, target, 10))] for i, target in enumerate(defending.pokemon)]


@discard_search("Holon Researcher", 1)
def researcher_target(name):
    definition = card_db()[name]
    return (definition.is_pokemon and definition.is_delta) or name == "Metal Energy"


def recover(side, name):
    side.discard.remove(name)
    side.unseen[name] += 1
    side.deck_count += 1
    side.deck_top = ()


@registry.trainer("Holon Farmer")
def farmer(position, side, evaluate):
    def eligible(name):
        return card_db()[name].is_pokemon or card_db()[name].is_basic_energy

    if any(map(eligible, side.discard)):
        forward.discard_worst(position, side, evaluate)
        side = position.side(side.index)
    else:
        cost = min(filter(eligible, side.known_hand), key=side.profile.card_values.__getitem__)
        forward.remove_from_hand(side, cost)
        side.discard.append(cost)
    for category in ("is_basic_energy", "is_pokemon"):
        cards = [name for name in side.discard if getattr(card_db()[name], category)]
        for name in sorted(cards, key=side.profile.card_values.__getitem__, reverse=True)[:3]:
            recover(side, name)
    return [(1.0, [position])]


@registry.choice("choose_card", "Holon Farmer")
def choose_recovery(position, decision, option, evaluate, ending_value):
    outcome = position.copy()
    recover(outcome.me, option["card"])
    return [outcome]
