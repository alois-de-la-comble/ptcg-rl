"""EX Delta Species (ex11): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..decisions import Option
from ..energy import COLORLESS, provides_type
from ..registry import attack, energy_units, on_evolve_from_hand, trainer
from .common import choose_opponent_pokemon, has_another_card, is_holon_supporter

# ---------------------------------------------------------------- Pokémon


@attack("Eevee", "Call for Family")
def call_for_family(attack_context):
    game, player = attack_context.game, attack_context.player
    if len(player.bench) >= game.bench_limit():
        return
    found = yield from game.search_deck(player, lambda card: card.definition.is_basic_pokemon, 1, "Call for Family: choose a Basic Pokémon", source="Call for Family")
    for card in found:
        yield from game.put_on_bench(player, card, from_hand=False)


@attack("Jolteon ex", "Second Bite")
def second_bite(attack_context):
    attack_context.damage(attack_context.defender, 20 + 10 * attack_context.defender.counters)


@attack("Jolteon ex", "Thunder Blast")
def thunder_blast(attack_context):
    attack_context.damage(attack_context.defender, 70)
    attacker = attack_context.attacker
    lightning = [energy for energy in attacker.energies if provides_type(energy, attacker, "L")]
    if lightning:
        yield from attack_context.game.discard_attached_energy(
            attack_context.player, attacker, lightning, "Thunder Blast: discard a Lightning Energy", source="Thunder Blast"
        )


@on_evolve_from_hand("Jolteon ex")
def evolutionary_thunder(game, player, slot):
    if not (yield from game.ask_use_power(player.index, "Evolutionary Thunder", slot)):
        return
    for pokemon in game.opponent(player).in_play():
        pokemon.damage += 10
    game.log_message("  Evolutionary Thunder: 1 damage counter on each of the opponent's Pokémon")


@attack("Vaporeon ex", "Fastwave")
def fastwave(attack_context):
    attack_context.damage(attack_context.defender, 40, ignore_resistance=True, ignore_effects=True)


@on_evolve_from_hand("Vaporeon ex")
def evolutionary_swirl(game, player, slot):
    if not (yield from game.ask_use_power(player.index, "Evolutionary Swirl", slot)):
        return
    opponent = game.opponent(player)
    opponent.deck.extend(opponent.hand)
    opponent.hand.clear()
    game.shuffle(opponent)
    count = yield from game.choose_count(opponent.index, min(4, len(opponent.deck)), "Evolutionary Swirl: draw up to 4 cards", source="Evolutionary Swirl")
    game.draw(opponent, count)


@attack("Holon's Voltorb", "Thundershock")
def thundershock(attack_context):
    game, defender = attack_context.game, attack_context.defender
    attack_context.damage(defender, 10)
    if game.flip("Thundershock") and not game.is_protected(defender):
        defender.rotation = "paralyzed"
        game.log_message(f"  {defender.name} is Paralyzed")


# ---------------------------------------------------------------- Trainers


def _holon_scientist_playable(game, player, card) -> bool:
    # After playing it and discarding a card, you must be able to draw at least 1 (compendium, Jan 2007).
    return len(player.hand) >= 2 and len(player.hand) - 2 < len(game.opponent(player).hand) and bool(player.deck)


@trainer("Holon Scientist", playable=_holon_scientist_playable)
def holon_scientist(game, player, card):
    yield from game.discard_from_hand(player, "Holon Scientist: discard a card", source="Holon Scientist")
    game.draw(player, max(0, len(game.opponent(player).hand) - len(player.hand)))


@trainer("Holon Transceiver")
def holon_transceiver(game, player, card):
    options, seen = [], set()
    for zone_name, zone in (("deck", player.deck), ("discard", player.discard)):
        for candidate in zone:
            if is_holon_supporter(candidate) and (zone_name, candidate.name) not in seen:
                seen.add((zone_name, candidate.name))
                options.append(Option("card", f"{candidate.name} from {zone_name}", candidate.name, value=(zone_name, candidate.name)))
    options.append(Option("skip", "Search the deck and find nothing", value=("deck", None)))
    choice = yield from game.ask(player.index, "choose_card", options, "Holon Transceiver: choose a Holon Supporter", source="Holon Transceiver")
    zone_name, name = choice.value
    if name is not None:
        game.add_to_hand(player, [game.take_card(player.deck if zone_name == "deck" else player.discard, name)])
        game.log_message(f"  P{player.index} takes {name} from the {zone_name}")
    if zone_name == "deck":
        player.has_searched_deck = True
        game.shuffle(player)


# ---------------------------------------------------------------- Pokémon played as Energy


@energy_units("Holon's Magnemite", pokemon=True)
@energy_units("Holon's Voltorb", pokemon=True)
def holon_voltorb_energy(others):
    return [COLORLESS]


@attack("Holon's Magnemite", "Linear Attack")
def linear_attack(ctx):
    target = yield from choose_opponent_pokemon(ctx, "Linear Attack")
    ctx.damage(target, 10)


@trainer("Holon Researcher", playable=has_another_card)
def researcher(game, player, card):
    yield from game.discard_from_hand(player, "Holon Researcher: discard a card", source=card.name)

    def eligible(candidate):
        definition = candidate.definition
        return (definition.is_pokemon and definition.is_delta) or candidate.name == "Metal Energy"

    found = yield from game.search_deck(player, eligible, 1, "Holon Researcher: choose a card", source=card.name)
    game.add_to_hand(player, found)


def _can_farm(game, player, card):
    return len(player.hand) > 1 and any(c.definition.is_pokemon or c.definition.is_basic_energy for c in player.discard + player.hand)


@trainer("Holon Farmer", playable=_can_farm)
def farmer(game, player, card):
    if any(c.definition.is_pokemon or c.definition.is_basic_energy for c in player.discard):
        yield from game.discard_from_hand(player, "Holon Farmer: discard a card", source=card.name)
    else:
        costs = [c for c in player.hand if c.definition.is_pokemon or c.definition.is_basic_energy]
        cost = yield from game.choose_card(player.index, costs, "Holon Farmer: discard a card", kind="discard", source=card.name)
        player.hand.remove(cost)
        player.discard.append(cost)
    player.deck_top.clear()
    for matches in (lambda c: c.definition.is_basic_energy, lambda c: c.definition.is_pokemon):
        candidates = [c for c in player.discard if matches(c)]
        for _ in range(min(3, len(candidates))):
            selected = yield from game.choose_discard(player, candidates, card.name)
            candidates.remove(selected)
            player.deck.append(selected)
    game.shuffle(player)
