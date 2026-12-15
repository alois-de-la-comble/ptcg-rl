"""Forward model: what a card, an attack or an effect does to the heuristic's Position
(docs/heuristic.md, section 5). Every function modifies the position it is given: copy first.

Hidden outcomes are kept hidden. A card drawn is an unknown card in the hand (valued at the
average of the unseen cards), a coin flip is resolved by the caller with its probability.
"""

from __future__ import annotations

from ..engine.carddb import card_db
from ..engine.energy import can_pay, energy_units_from_names
from .attacks import attack_cost, attack_hits, available_attacks
from .evaluation import BASE_CARD_VALUES, HOLON_SUPPORTERS, opponent_hand_holds_no_supporter
from .position import GIANT_STUMP_BENCH, Pokemon, Position, Side
from .settings import text_setting

KEEP_IN_DECK = 6  # draw effects stop short of leaving fewer cards than this in the deck


# ---------------------------------------------------------------- zones


def index_of(side: Side, board_position: int) -> int:
    """Index in `side.pokemon` of an engine position (0 = Active, i+1 = Bench i)."""
    return board_position if side.active is not None else board_position - 1


def board_position_of(side: Side, index: int) -> int:
    """Engine position (0 = Active, i+1 = Bench i) of `side.pokemon[index]`: the inverse of `index_of`."""
    return index if side.active is not None else index + 1


def remove_from_hand(side: Side, name: str) -> None:
    if name in side.known_hand:
        side.known_hand.remove(name)
    side.hand_count -= 1


def add_to_hand(side: Side, names) -> None:
    for name in names:
        side.known_hand.append(name)
        side.hand_count += 1


def take_from_deck(side: Side, name: str) -> None:
    """A card searched out of the deck: no longer unseen."""
    if side.unseen[name] > 0:
        side.unseen[name] -= 1
    side.deck_count = max(0, side.deck_count - 1)


def draw_unknown(side: Side, count: int) -> None:
    """Hidden draws: the cards stay unknown (the evaluation values them at the unseen average)."""
    count = max(0, min(count, side.deck_count))
    side.hand_count += count
    side.deck_count -= count


def remove_pokemon(side: Side, index: int) -> Pokemon:
    pokemon = side.pokemon.pop(index)
    if pokemon.is_active and side.pokemon:
        pokemon.is_active = False  # the Active spot is empty until a promotion
    return pokemon


def discard_pokemon(side: Side, index: int) -> None:
    pokemon = remove_pokemon(side, index)
    side.discard.extend(pokemon.stack + pokemon.energies)


def promote(side: Side, index: int) -> None:
    """Make `side.pokemon[index]` the Active (the previous Active, if any, goes to the Bench)."""
    new_active = side.pokemon.pop(index)
    if side.active is not None:
        side.pokemon[0].is_active = False
    new_active.is_active = True
    side.pokemon.insert(0, new_active)


def promote_strongest(side: Side) -> None:
    """When a model has to promote for a player: the Pokémon with the most HP left."""
    if side.active is None and side.pokemon:
        promote(side, max(range(len(side.pokemon)), key=lambda index: side.pokemon[index].hp_left))


# ---------------------------------------------------------------- turns, Knock Outs, winning


def end_game(position: Position, winner: int | None) -> None:
    position.phase = "over"
    position.winner = winner


def check_knock_outs(position: Position) -> None:
    """Knocked Out Pokémon go to the discard pile, their opponent takes prizes, then the winner is checked."""
    current = position.side(position.current)
    for side in (position.me, position.opponent):
        taker = position.other(side)
        for index in reversed(range(len(side.pokemon))):
            pokemon = side.pokemon[index]
            if pokemon.hp_left <= 0:
                prizes = min(pokemon.definition.prize_value, taker.prizes_left)
                discard_pokemon(side, index)
                taker.prizes_left -= prizes
                taker.hand_count += prizes  # prizes taken are unknown cards to the model
    met = {side.index: (side.prizes_left == 0) + (not position.other(side).pokemon) for side in (position.me, position.opponent)}
    if any(met.values()):
        if met[position.me.index] == met[position.opponent.index]:
            end_game(position, None)
        else:
            end_game(position, max(met, key=met.get))
        return
    for side in (position.other(current), current):  # the opponent promotes first
        promote_strongest(side)


def end_turn(position: Position) -> None:
    """The turn passes; the next player draws (or loses if they can't)."""
    if position.phase == "over":
        return
    previous = position.side(position.current)
    previous.discard.extend(previous.supporter_zone)
    previous.supporter_zone.clear()
    previous.unknown_cards_drawn_since_their_turn = 0  # they held all their cards at the end of their turn
    position.current = 1 - position.current
    position.turn += 1
    player = position.side(position.current)
    player.energy_attached = player.supporter_played = player.stadium_played = player.retreated = False
    if player.deck_count == 0:
        end_game(position, 1 - player.index)
        return
    draw_unknown(player, 1)


# ---------------------------------------------------------------- Poké-Powers


def power_outcomes(position: Position, side: Side, power: str) -> list[Position]:
    """Each way `side` can use `power` (copies of `position`); empty if it can't be used."""
    if side.powers_locked:
        return []
    opponent_index = position.other(side).index
    outcomes = []
    if power == "Evolutionary Thunder":
        outcome = position.copy()
        for pokemon in outcome.side(opponent_index).pokemon:
            pokemon.damage += 10
        outcomes.append(outcome)
    elif power == "Yellow Ray":
        outcome = position.copy()
        for each in (outcome.me, outcome.opponent):
            if each.active is not None:
                each.active.damage += 10
        outcomes.append(outcome)
    elif power == "Cursed Eyes":
        defending = position.other(side)
        for source_index, source in enumerate(defending.pokemon):
            if source.damage <= 0 or len(defending.pokemon) < 2:
                continue
            for destination_index in range(len(defending.pokemon)):
                if destination_index != source_index:
                    outcomes.append(move_counters(position, opponent_index, source_index, destination_index))
    elif power == "Devo Flash":
        defending = position.other(side)
        for index, pokemon in enumerate(defending.pokemon):
            if not pokemon.is_active and len(pokemon.stack) > 1:
                outcomes.append(devolve(position, opponent_index, index))
    elif power == "Evolutionary Swirl" and not swirl_declined(position, side):
        outcome = position.copy()
        opponent = outcome.side(opponent_index)
        opponent.deck_count += opponent.hand_count
        # The cards we had seen in their hand are shuffled back: we can no longer locate them.
        opponent.unseen.update(opponent.known_hand)
        opponent.known_hand.clear()
        opponent.hand_count = 0
        draw_unknown(opponent, 4)
        # A new hand: what they did last turn (no Supporter played, no energy attached) says nothing about it.
        opponent.unknown_cards_drawn_since_their_turn = opponent.hand_count
        outcomes.append(outcome)
    for outcome in outcomes:
        check_knock_outs(outcome)
    return outcomes


def swirl_declined(position: Position, side: Side) -> bool:
    """docs/heuristic.md, rule 4 (setting swirl_rule=1): we don't refresh with Evolutionary Swirl
    an opponent who played no Supporter last turn. Their hand likely holds none (the inference of
    section 4), and a new hand of 4 cards would give them a fresh chance at one. The end-of-turn
    evaluation can't see this (after our turn the inference no longer applies), so the rule is
    applied here, to the plan and to the live decision alike."""
    if text_setting(position.settings, "swirl_rule") != "1" or not side.is_viewer:
        return False
    return opponent_hand_holds_no_supporter(position.other(side), position)


def move_counters(position: Position, owner: int, source_index: int, destination_index: int) -> Position:
    """Cursed Eyes: up to 3 damage counters move from one of `owner`'s Pokémon to another."""
    outcome = position.copy()
    pokemon = outcome.side(owner).pokemon
    moved = min(3, pokemon[source_index].damage // 10)
    pokemon[source_index].damage -= 10 * moved
    pokemon[destination_index].damage += 10 * moved
    return outcome


def devolve(position: Position, owner: int, index: int) -> Position:
    outcome = position.copy()
    side = outcome.side(owner)
    pokemon = side.pokemon[index]
    top = pokemon.stack.pop()
    pokemon.definition = card_db()[pokemon.stack[-1]]
    add_to_hand(side, [top])
    return outcome


POWERS_ON_BENCH = {"Absol ex": "Cursed Eyes", "Jolteon ★": "Yellow Ray"}
POWERS_ON_EVOLVE = {"Jolteon ex": "Evolutionary Thunder", "Espeon ex": "Devo Flash", "Vaporeon ex": "Evolutionary Swirl"}


def with_power_choices(position: Position, side: Side, power: str | None) -> list[Position]:
    """The position without the power, plus each way of using it."""
    if power is None:
        return [position]
    return [position, *power_outcomes(position, position.side(side.index), power)]


# ---------------------------------------------------------------- main-phase actions


def play_basic(position: Position, name: str) -> list[Position]:
    outcome = position.copy()
    side = outcome.side(outcome.current)
    remove_from_hand(side, name)
    side.pokemon.append(Pokemon.new_in_play(name, outcome.turn))
    return with_power_choices(outcome, side, POWERS_ON_BENCH.get(name))


def evolve(position: Position, name: str, board_position: int) -> list[Position]:
    outcome = position.copy()
    side = outcome.side(outcome.current)
    remove_from_hand(side, name)
    index = index_of(side, board_position)
    evolved = side.pokemon[index].evolved_into(card_db()[name])
    evolved.turn_evolved = outcome.turn
    side.pokemon[index] = evolved
    return with_power_choices(outcome, side, POWERS_ON_EVOLVE.get(name))


def attach(position: Position, name: str, board_position: int) -> list[Position]:
    """Attach an energy. Holon's Castform returns one of the Pokémon's energy cards to the hand."""
    base = position.copy()
    side = base.side(base.current)
    remove_from_hand(side, name)
    side.energy_attached = True
    index = index_of(side, board_position)
    if name != "Holon's Castform":
        side.pokemon[index].energies.append(name)
        return [base]
    outcomes = []
    for returned in dict.fromkeys(side.pokemon[index].energies):
        outcome = base.copy()
        outcome_side = outcome.side(outcome.current)
        energies = outcome_side.pokemon[index].energies
        energies.remove(returned)
        energies.append(name)
        add_to_hand(outcome_side, [returned])
        outcomes.append(outcome)
    return outcomes


def retreat(position: Position, board_position: int) -> list[Position]:
    """Retreat, discarding the cheapest energy cards that pay the cost."""
    outcome = position.copy()
    side = outcome.side(outcome.current)
    active = side.active
    cost = active.definition.retreat
    discarded: list[str] = []
    for name in sorted(active.energies, key=lambda energy: BASE_CARD_VALUES.get(energy, 0)):
        if len(energy_units_from_names(discarded)) >= cost:
            break
        discarded.append(name)
    for name in discarded:
        active.energies.remove(name)
    side.discard.extend(discarded)
    side.retreated = True
    promote(side, index_of(side, board_position))
    return [outcome]


def _attack_definition(source_name: str, attack_name: str):
    source = card_db()[source_name]
    return source, next(attack for attack in source.attacks if attack.name == attack_name)


def attack(position: Position, source_name: str, attack_name: str, forced_target: int | None = None) -> list[Position]:
    """Each way the attack can resolve (one per target choice), the turn ended. Coin flips are ignored."""
    attacking = position.side(position.current)
    defending = position.other(attacking)
    attacker = attacking.active
    source, attack_definition = _attack_definition(source_name, attack_name)
    outcomes = []
    for hits in attack_hits(attacker, source, attack_definition, attacking, defending, position.stadium_owner) or [[]]:
        if forced_target is not None and not any(hit.target == forced_target for hit in hits):
            continue
        outcome = position.copy()
        outcome_attacking = outcome.side(attacking.index)
        outcome_defending = outcome.other(outcome_attacking)
        for hit in hits:
            outcome_defending.pokemon[hit.target].damage += hit.damage
        _attack_side_effects(outcome, outcome_attacking, outcome_defending, source_name, attack_name)
        check_knock_outs(outcome)
        end_turn(outcome)
        outcomes.append(outcome)
    return outcomes


def _attack_side_effects(position: Position, attacking: Side, defending: Side, source_name: str, attack_name: str) -> None:
    attacker = attacking.active
    if attack_name == "Thunder Blast":
        lightning = [name for name in attacker.energies if any("L" in unit for unit in energy_units_from_names([name]))]
        if lightning:
            attacker.energies.remove(lightning[0])
            attacking.discard.append(lightning[0])
    elif attack_name == "Shield Beam":
        defending.powers_locked = True
    elif attack_name == "Lap Up":
        draw_unknown(attacking, 2)
    elif attack_name == "Delta Draw":
        delta_count = sum(pokemon.definition.is_delta for pokemon in attacking.pokemon)
        draw_unknown(attacking, min(delta_count, attacking.deck_count - KEEP_IN_DECK))
    elif attack_name == "Call for Family" and len(attacking.pokemon) - 1 < position.bench_limit:
        basics = [name for name, count in attacking.deck_pool.items() if count and card_db()[name].is_basic_pokemon]
        if basics:
            name = max(basics, key=lambda basic: BASE_CARD_VALUES[basic])
            take_from_deck(attacking, name)
            attacking.pokemon.append(Pokemon.new_in_play(name, position.turn))
    elif attack_name == "Power Move":
        for name in ("Multi Energy", "Psychic Energy", "Darkness Energy", "Lightning Energy"):
            if attacking.deck_pool[name]:
                take_from_deck(attacking, name)
                attacker.energies.append(name)
                break


def attack_continuations(position: Position) -> list[Position]:
    """Every way the current player's Active can attack now (each target choice), the turn ended."""
    attacking = position.side(position.current)
    active = attacking.active
    if active is None or active.condition in ("asleep", "paralyzed"):
        return []
    defending = position.other(attacking)
    outcomes = []
    for source, attack_definition in available_attacks(active, position):
        if can_pay(active.energy_units, attack_cost(active, source, attack_definition, attacking, defending)):
            outcomes.extend(attack(position, source.name, attack_definition.name))
    return outcomes


def end_turn_now(position: Position) -> list[Position]:
    outcome = position.copy()
    end_turn(outcome)
    return [outcome]


# ---------------------------------------------------------------- Trainers


def search_best(position: Position, side_index: int, candidates: list[str], up_to: int, evaluate) -> Position:
    """Take up to `up_to` cards from the deck into the hand, one at a time, while each improves Φ."""
    current = position
    for _ in range(up_to):
        best, best_value = None, evaluate(current)
        for name in candidates:
            if current.side(side_index).deck_pool[name] <= 0:
                continue
            outcome = current.copy()
            take_from_deck(outcome.side(side_index), name)
            add_to_hand(outcome.side(side_index), [name])
            value = evaluate(outcome)
            if value > best_value:
                best, best_value = outcome, value
        if best is None:
            break
        current = best
    return current


def _discard_worst(position: Position, side: Side, evaluate) -> str | None:
    """Discard the hand card whose loss costs the least; returns its name."""
    best, best_value, best_name = None, None, None
    for name in dict.fromkeys(side.known_hand):
        outcome = position.copy()
        outcome_side = outcome.side(side.index)
        remove_from_hand(outcome_side, name)
        outcome_side.discard.append(name)
        value = evaluate(outcome)
        if best_value is None or value > best_value:
            best, best_value, best_name = outcome, value, name
    if best is not None:
        position.me, position.opponent, position.cache = best.me, best.opponent, {}
    return best_name


def mentor_basics(side: Side) -> list[str]:
    """What Holon Mentor can find: the Basic Pokémon with 100 HP or less left in the deck."""
    return [name for name, count in side.deck_pool.items() if count > 0 and card_db()[name].is_basic_pokemon and card_db()[name].hp <= 100]


def discard_then_search(position: Position, side_index: int, candidates: list[str], up_to: int, evaluate) -> Position:
    """A discard followed by a search: each discard is judged by the position after the best
    search, so that a card isn't discarded for the very Basic it evolves from."""
    best, best_value = position, None
    for name in dict.fromkeys(position.side(side_index).known_hand):
        discarded = position.copy()
        remove_from_hand(discarded.side(side_index), name)
        discarded.side(side_index).discard.append(name)
        searched = search_best(discarded, side_index, candidates, up_to, evaluate)
        value = evaluate(searched)
        if best_value is None or value > best_value:
            best, best_value = searched, value
    return best


def play_trainer(position: Position, name: str, evaluate) -> list[tuple[float, list[Position]]]:
    """(probability, alternatives) pairs: the player then picks the best alternative of each case."""
    outcome = position.copy()
    side = outcome.side(outcome.current)
    remove_from_hand(side, name)
    definition = card_db()[name]
    if definition.is_supporter:
        side.supporter_played = True
        side.supporter_zone.append(name)
    elif definition.is_stadium:
        side.stadium_played = True
        if outcome.stadium is not None:
            outcome.side(outcome.stadium_owner).discard.append(outcome.stadium)
        outcome.stadium, outcome.stadium_owner = name, side.index
    else:
        side.discard.append(name)
    index = side.index
    deck_cards = [card for card, count in side.deck_pool.items() if count > 0]

    if name == "Professor Elm's Training Method":
        return [(1.0, [search_best(outcome, index, [card for card in deck_cards if card_db()[card].is_evolution], 1, evaluate)])]
    if name == "Mary's Request":
        stage_two = any(pokemon.definition.stage == 2 for pokemon in side.pokemon)
        draw_unknown(side, 1 if stage_two else 3)
        return [(1.0, [outcome])]
    if name == "Holon Mentor":
        basics = mentor_basics(side)
        if text_setting(outcome.settings, "mentor_discard") == "after_search":
            return [(1.0, [discard_then_search(outcome, index, basics, 3, evaluate)])]
        _discard_worst(outcome, outcome.side(index), evaluate)
        return [(1.0, [search_best(outcome, index, basics, 3, evaluate)])]
    if name == "Holon Scientist":
        _discard_worst(outcome, outcome.side(index), evaluate)
        side = outcome.side(index)
        draw_unknown(side, outcome.other(side).hand_count - side.hand_count)
        return [(1.0, [outcome])]
    if name == "Holon Adventurer":
        discarded = _discard_worst(outcome, outcome.side(index), evaluate)
        delta_pokemon = discarded is not None and card_db()[discarded].is_pokemon and card_db()[discarded].is_delta
        draw_unknown(outcome.side(index), 4 if delta_pokemon else 3)
        return [(1.0, [outcome])]
    if name == "Scott":
        wanted = [card for card in deck_cards if card_db()[card].is_supporter or card_db()[card].is_stadium]
        return [(1.0, [search_best(outcome, index, wanted, 3, evaluate)])]
    if name == "Holon Transceiver":
        alternatives = [outcome]
        for supporter in HOLON_SUPPORTERS:
            if side.deck_pool[supporter] > 0:
                from_deck = outcome.copy()
                take_from_deck(from_deck.side(index), supporter)
                add_to_hand(from_deck.side(index), [supporter])
                alternatives.append(from_deck)
            if supporter in side.discard:
                from_discard = outcome.copy()
                from_discard.side(index).discard.remove(supporter)
                add_to_hand(from_discard.side(index), [supporter])
                alternatives.append(from_discard)
        return [(1.0, alternatives)]
    if name == "Super Scoop Up":
        return [(0.5, [outcome]), (0.5, scoop_up_outcomes(outcome, index) or [outcome])]
    if name == "Windstorm":
        if outcome.stadium is not None:
            outcome.side(outcome.stadium_owner).discard.append(outcome.stadium)
            outcome.stadium = outcome.stadium_owner = None
        return [(1.0, [outcome])]
    if name == "Giant Stump":
        for each in (side, outcome.other(side)):  # keep the Pokémon with the most HP left
            while len(each.pokemon) - (each.active is not None) > GIANT_STUMP_BENCH:
                bench_start = 1 if each.active is not None else 0
                weakest = min(range(bench_start, len(each.pokemon)), key=lambda bench_index: each.pokemon[bench_index].hp_left)
                discard_pokemon(each, weakest)
        return [(1.0, [outcome])]
    return [(1.0, [outcome])]


def scoop_up_outcomes(position: Position, side_index: int) -> list[Position]:
    """Super Scoop Up's heads: each of the player's Pokémon it can return to the hand."""
    side = position.side(side_index)
    outcomes = []
    for index, pokemon in enumerate(side.pokemon):
        if pokemon.is_active and len(side.pokemon) < 2:
            continue  # the Active only goes back if a Benched Pokémon replaces it
        outcomes.append(scoop_up(position, side_index, index))
    return outcomes


def scoop_up(position: Position, side_index: int, index: int) -> Position:
    outcome = position.copy()
    side = outcome.side(side_index)
    pokemon = remove_pokemon(side, index)
    add_to_hand(side, pokemon.stack + pokemon.energies)
    promote_strongest(side)
    return outcome
