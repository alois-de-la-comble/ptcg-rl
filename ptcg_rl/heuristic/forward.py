"""Forward model: what a card, an attack or an effect does to the heuristic's Position
(docs/heuristic.md, section 5). Every function modifies the position it is given: copy first.

Hidden outcomes are kept hidden. A card drawn is an unknown card in the hand (valued at the
average of the unseen cards), a coin flip is resolved by the caller with its probability.
"""

from __future__ import annotations

from ..engine.carddb import card_db
from ..engine.energy import can_pay, energy_units_from_names
from ..engine.registry import END_OF_TURN, ON_BENCH_FROM_HAND, ON_EVOLVE_FROM_HAND
from . import registry
from .attacks import attack_cost, attack_hits, available_attacks
from .position import Pokemon, Position, Side, can_attach_to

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


def discard_from_hand(position: Position, card: str) -> Position:
    outcome = position.copy()
    remove_from_hand(outcome.me, card)
    outcome.me.discard.append(card)
    return outcome


def add_to_hand(side: Side, names) -> None:
    for name in names:
        side.known_hand.append(name)
        side.hand_count += 1


def take_from_deck(side: Side, name: str) -> None:
    """A card searched out of the deck: no longer unseen."""
    side.deck_top = ()
    side.__dict__.pop("deck_pool", None)
    if side.unseen[name] > 0:
        side.unseen[name] -= 1
    side.deck_count = max(0, side.deck_count - 1)


def draw_unknown(side: Side, count: int) -> None:
    """Hidden draws: the cards stay unknown (the evaluation values them at the unseen average)."""
    count = max(0, min(count, side.deck_count))
    if side.deck_top:
        known, side.deck_top = side.deck_top[:count], side.deck_top[count:]
        side.known_hand.extend(known)
        side.unseen.subtract(known)
        side.__dict__.pop("deck_pool", None)
    side.hand_count += count
    side.deck_count -= count


def remove_pokemon(side: Side, index: int) -> Pokemon:
    pokemon = side.pokemon.pop(index)
    if pokemon.is_active and side.pokemon:
        pokemon.is_active = False  # the Active spot is empty until a promotion
    return pokemon


def discard_pokemon(side: Side, index: int) -> None:
    pokemon = remove_pokemon(side, index)
    side.discard.extend([*pokemon.stack, *pokemon.energies, *pokemon.attached])


def promote(side: Side, index: int) -> None:
    """Make `side.pokemon[index]` the Active (the previous Active, if any, goes to the Bench)."""
    new_active = side.pokemon.pop(index)
    if side.active is not None:
        old = side.pokemon[0]
        old.is_active = old.no_attack = old.no_retreat = old.poisoned_or_burned = False
        old.condition = None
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
    previous.powers_locked = False
    for pokemon in previous.pokemon:
        pokemon.power_used = pokemon.no_attack = pokemon.no_retreat = False
        if pokemon.attached:
            previous.discard.extend(pokemon.attached)
            pokemon.attached = ()
        if any(name in END_OF_TURN for name in pokemon.energies):
            previous.discard.extend(name for name in pokemon.energies if name in END_OF_TURN)
            pokemon.energies = [name for name in pokemon.energies if name not in END_OF_TURN]
            pokemon.__dict__.pop("energy_units", None)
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


def use_power(position: Position, index: int) -> list[Position]:
    side = position.side(position.current)
    pokemon = side.pokemon[index]
    power = pokemon.definition.power
    if (power not in registry.ACTIVATED or pokemon.power_used or not side.deck_count
            or pokemon.condition or pokemon.poisoned_or_burned or side.powers_locked):
        return []
    base = position.copy()
    player = base.side(side.index)
    player.pokemon[index].power_used = True
    return registry.POWERS[power](base, player) or [base]


def power_outcomes(position: Position, side: Side, power: str, index: int | None = None) -> list[Position]:
    """Each way `side` can use `power` (copies of `position`); empty if it can't be used."""
    if side.powers_locked or side.profile.decline_power(power, side, position):
        return []
    model = registry.POWERS[power]
    outcomes = model(position, side, index) if power in registry.ON_EVOLVED_SLOT else model(position, side)
    for outcome in outcomes:
        check_knock_outs(outcome)
    return outcomes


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
    for name in pokemon.energies.copy():
        if not can_attach_to(name, pokemon):
            pokemon.energies.remove(name)
            side.discard.append(name)
    add_to_hand(side, [top])
    return outcome


def with_power_choices(position: Position, side: Side, power: str | None, index: int | None = None) -> list[Position]:
    """The position without the power, plus each way of using it."""
    if power is None:
        return [position]
    return [position, *power_outcomes(position, position.side(side.index), power, index)]


# ---------------------------------------------------------------- main-phase actions


def play_basic(position: Position, name: str) -> list[Position]:
    outcome = position.copy()
    side = outcome.side(outcome.current)
    remove_from_hand(side, name)
    side.pokemon.append(Pokemon.new_in_play(name, outcome.turn))
    return with_power_choices(outcome, side, card_db()[name].power if name in ON_BENCH_FROM_HAND else None)


def evolve(position: Position, name: str, board_position: int) -> list[Position]:
    outcome = position.copy()
    side = outcome.side(outcome.current)
    remove_from_hand(side, name)
    index = index_of(side, board_position)
    evolved = side.pokemon[index].evolved_into(card_db()[name])
    evolved.turn_evolved = outcome.turn
    side.pokemon[index] = evolved
    return with_power_choices(outcome, side, card_db()[name].power if name in ON_EVOLVE_FROM_HAND else None, index)


def attach(position: Position, name: str, board_position: int) -> list[Position]:
    """Apply any special attachment effect after removing the card from hand."""
    base = position.copy()
    side = base.side(base.current)
    remove_from_hand(side, name)
    side.energy_attached = True
    index = index_of(side, board_position)
    if name in registry.ATTACHMENTS:
        return registry.ATTACHMENTS[name](base, side, index)
    side.pokemon[index].energies.append(name)
    return [base]


def retreat(position: Position, board_position: int) -> list[Position]:
    """Retreat, discarding the cheapest energy cards that pay the cost."""
    outcome = position.copy()
    side = outcome.side(outcome.current)
    active = side.active
    cost = active.definition.retreat
    discarded: list[str] = []
    for name in sorted(active.energies, key=side.profile.card_values.__getitem__):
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
    effect = registry.EFFECTS.get((source_name, attack_name))
    for hits in attack_hits(attacker, source, attack_definition, attacking, defending, position.stadium_owner) or [[]]:
        if forced_target is not None and not any(hit.target == forced_target for hit in hits):
            continue
        outcome = position.copy()
        outcome_attacking = outcome.side(attacking.index)
        outcome_defending = outcome.other(outcome_attacking)
        # Hits are fixed. Resolve costs using the pre-hit HP of the defender.
        if effect is not None:
            effect(outcome, outcome_attacking, outcome_defending)
        for hit in hits:
            outcome_defending.pokemon[hit.target].damage += hit.damage
        check_knock_outs(outcome)
        end_turn(outcome)
        outcomes.append(outcome)
    return outcomes


def payable_attacks(position: Position):
    attacking = position.side(position.current)
    active = attacking.active
    if active is None or active.no_attack or active.condition in ("asleep", "paralyzed"):
        return
    defending = position.other(attacking)
    for source, attack_definition in available_attacks(active, position):
        if can_pay(active.energy_units, attack_cost(active, source, attack_definition, attacking, defending)):
            yield source, attack_definition


def active_damage_now(position: Position) -> int:
    """Best damage to the opposing Active with the current attachments, capped at a KO."""
    side = position.side(position.current)
    defending = position.other(side)
    damage = max((
        hit.damage for source, move in payable_attacks(position)
        for hits in attack_hits(side.active, source, move, side, defending, position.stadium_owner)
        for hit in hits if hit.target == 0
    ), default=0)
    return min(damage, defending.active.hp_left) if defending.active else 0


def attack_continuations(position: Position) -> list[Position]:
    """Every way the current player's Active can attack now (each target choice), the turn ended."""
    return [outcome for source, move in payable_attacks(position) for outcome in attack(position, source.name, move.name)]


def end_turn_now(position: Position) -> list[Position]:
    outcome = position.copy()
    end_turn(outcome)
    return [outcome]


# ---------------------------------------------------------------- Trainers


def search_best(position: Position, side_index: int, candidates: list[str], up_to: int, evaluate) -> Position:
    """Take up to `up_to` cards from the deck into the hand, one at a time, while each improves Φ."""
    current = position
    if position.side(side_index).deck_top:
        current = position.copy()
        current.side(side_index).deck_top = ()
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


def discard_worst(position: Position, side: Side, evaluate, candidates: tuple[str, ...] = ()) -> str | None:
    """Discard the hand card whose loss costs the least; returns its name."""
    best, best_value, best_name = None, None, None
    for name in candidates or dict.fromkeys(side.known_hand):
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


def play_trainer(position: Position, name: str, evaluate) -> list[tuple[float, list[Position]]]:
    """(probability, alternatives) pairs: the player then picks the best alternative of each case."""
    outcome = prepare_trainer(position, name)
    return registry.TRAINERS[name](outcome, outcome.side(outcome.current), evaluate)


def prepare_trainer(position: Position, name: str) -> Position:
    """Play the card into its zone, before resolving its effect."""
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
    return outcome
