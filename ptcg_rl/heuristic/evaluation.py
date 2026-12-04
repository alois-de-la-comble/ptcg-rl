"""Position evaluation Φ and the features it is built from (docs/heuristic.md, section 2).

Φ = Σᵢ wᵢ · log(max(mineᵢ, ε) / max(theirsᵢ, ε)) over three components: prizes (with
progress), hand and board (threats). Φ for one player is minus Φ for the other.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from functools import cache

from ..engine.carddb import CardDef, card_db
from ..engine.energy import POKEMON_AS_ENERGY, can_pay, energy_units_from_names
from .attacks import attack_cost, attack_hits, available_attacks, damage_to_active, missing_energy
from .position import FIRST_TURNS, Pokemon, Position, Side, is_attachable_energy, position_from_observation

# ---------------------------------------------------------------- parameters

POINTS_PER_COUNTER = 4  # 1 prize = 20 points = 5 damage counters
POINTS_PER_PRIZE = 20
LETHAL_POINTS = 1000  # an attack that takes the last prizes
THREAT_DISCOUNT = 0.5  # γ: an attack one turn later is worth half as much
THREAT_HORIZON = 3  # turns of attacks looked at by the attack schedule
NEED_FLOOR = 0.05  # ε for the prizes still needed
POINTS_FLOOR = 1.0  # ε for the hand and board values
PHI_GAME_OVER = 100.0  # above any ongoing position (|Φ| stays well under 20): winning always comes first
DEFAULT_WEIGHTS = {"prizes": 1.0, "hand": 0.1, "board": 1.0}  # hand 0.1 from the sweep against random; to be fitted


def setting(position: Position, name: str, default: float) -> float:
    """A numeric parameter of the evaluation: `position.settings[name]` when an agent sets it (for
    sweeps, e.g. "greedy:gamma=0.7"), the module's default otherwise."""
    return float(position.settings.get(name, default))

ELM = "Professor Elm's Training Method"
TRANSCEIVER = "Holon Transceiver"
HOLON_SUPPORTERS = ("Holon Mentor", "Holon Scientist", "Holon Adventurer")

# ---------------------------------------------------------------- 2.1 prizes, with progress


def damage_points(definition: CardDef, damage: int) -> float:
    """4 points per damage counter, plus one bonus for a Pokémon close to a Knock Out."""
    if damage <= 0:
        return 0.0
    points = POINTS_PER_COUNTER * damage / 10
    hp_left = definition.hp - damage
    if hp_left <= 20:
        points += 8 if definition.is_ex else 4
    elif hp_left < 50:
        points += 6 if definition.is_ex else 3
    return points


def prize_progress(pokemon: Pokemon, damage_per_attack: int = 0) -> float:
    """Fraction of the prizes this Pokémon gives that its damage already stands for. Equals the
    prize value at the Knock Out, so knocking it out never lowers the score.

    With `damage_per_attack` (setting "progress=attacks", the owner's view), damage counts only
    by the attacks it saves: 60 damage on a Pokémon that still takes as many attacks of that size
    to Knock Out is no progress. Otherwise every damage counter counts (`damage_points`)."""
    definition = pokemon.definition
    if damage_per_attack > 0:
        attacks_at_full_hp = math.ceil(definition.hp / damage_per_attack)
        attacks_left = math.ceil(max(0, definition.hp - pokemon.damage) / damage_per_attack)
        return definition.prize_value * (1 - attacks_left / attacks_at_full_hp)
    return definition.prize_value * damage_points(definition, pokemon.damage) / damage_points(definition, definition.hp)


PROGRESS_ENERGY_BUDGET = 3  # "progress=attacks" sizes attacks on the Pokémon in play, whatever energy they still need (measures much worse, off by default)


def damage_per_attack(pokemon: Pokemon, owner: Side, position: Position) -> int:
    """With "progress=attacks", the most damage an attack of the opponent of `owner` can do to
    `pokemon` (the Pokémon in play, energy not counted: the threat schedule counts the timing);
    0 (every counter counts) otherwise, or when they have no attack at all."""
    if position.settings.get("progress", "damage") != "attacks":
        return 0
    return incoming_damage(pokemon, owner, position, energy_budget=PROGRESS_ENERGY_BUDGET)


def prizes_needed(side: Side, position: Position) -> float:
    """Prizes `side` still has to take, minus the progress made on the opposing Pokémon."""
    defending = position.other(side)
    progress = sum(prize_progress(pokemon, damage_per_attack(pokemon, defending, position)) for pokemon in defending.pokemon)
    return max(setting(position, "need_floor", NEED_FLOOR), side.prizes_left - progress)


# ---------------------------------------------------------------- probabilities on hidden cards


def _probability_none(pool: Counter, matches, draws: float) -> float:
    """Chance that `draws` cards taken from `pool` include none matching `matches` (hypergeometric)."""
    total = sum(pool.values())
    matching = sum(count for name, count in pool.items() if matches(name))
    probability = 1.0
    for drawn in range(int(round(draws))):
        if total - drawn <= 0:
            break
        probability *= max(0.0, (total - matching - drawn) / (total - drawn))
    return probability


def _share(pool: Counter, matches) -> float:
    total = sum(pool.values())
    return sum(count for name, count in pool.items() if matches(name)) / total if total else 0.0


def _opponent_had_a_turn_since(position: Position, side: Side, first_turn_counts: bool) -> bool:
    """During the viewer's turn, `side` (the opponent) just played a turn, which its flags describe.
    Trainers can't be played on the first turn of the game, so that turn says nothing about Supporters."""
    if side.is_viewer or position.current != position.viewer:
        return False
    their_turn = position.turn - 1
    return their_turn >= (1 if first_turn_counts else 2)


def unknown_cards_that_may_match(side: Side, position: Position, flag_says_none: bool, first_turn_counts: bool) -> int:
    """Unknown hand cards that may be an energy (or a Supporter). If the opponent did not attach one
    (play one) last turn, assume they had none: the cards they held then can't be one. Cards drawn
    since (Evolutionary Swirl's 4) are ordinary unknown cards."""
    if flag_says_none and _opponent_had_a_turn_since(position, side, first_turn_counts):
        return min(side.unknown_cards_drawn_since_their_turn, side.unknown_hand_count)
    return side.unknown_hand_count


def is_supporter(name: str) -> bool:
    return card_db()[name].is_supporter


def has_basic(names) -> bool:
    return any(card_db()[name].is_basic_pokemon for name in names)


def expected_energy_in_hand(side: Side, position: Position) -> float:
    known = sum(1 for name in side.known_hand if is_attachable_energy(name))
    unknown = unknown_cards_that_may_match(side, position, not side.energy_attached, first_turn_counts=True)
    return known + unknown * _share(side.unseen, is_attachable_energy)


# ---------------------------------------------------------------- 2.3 threats


@cache
def evolutions_of() -> dict[str, tuple[CardDef, ...]]:
    result: dict[str, list[CardDef]] = {}
    for definition in card_db().values():
        if definition.is_evolution:
            result.setdefault(definition.evolves_from, []).append(definition)
    return {name: tuple(definitions) for name, definitions in result.items()}


def can_evolve_now(side: Side, pokemon: Pokemon, position: Position) -> bool:
    return (
        position.is_current(side)
        and position.turn > FIRST_TURNS
        and pokemon.turn_played < position.turn
        and pokemon.turn_evolved < position.turn
    )


def can_play_supporter_now(side: Side, position: Position) -> bool:
    return position.is_current(side) and not side.supporter_played and position.turn > 1


def evolution_factor(side: Side, pokemon: Pokemon, evolution: CardDef, position: Position) -> float:
    """How likely a Basic is to attack as `evolution`: 1 in hand and free to evolve now, 0.75 in hand
    but waiting for next turn, 0.8 one Prof. Elm away, 0.5 otherwise, 0 if no copy is left."""
    if evolution.name in side.known_hand:
        return 1.0 if can_evolve_now(side, pokemon, position) else 0.75
    if side.deck_pool[evolution.name] == 0:
        return 0.0
    if ELM in side.known_hand and can_play_supporter_now(side, position):
        return 0.8
    return 0.5


@dataclass(frozen=True)
class AttackOption:
    """A way for one Pokémon to attack: its form (itself or an evolution), energy still missing, value."""

    pokemon_index: int
    form: Pokemon
    attack: str
    missing: int
    value: float  # points, evolution factor applied
    cost: tuple[str, ...] = ()


def attack_value(hits, attacking: Side, defending: Side, mode: str = "marginal", position: Position | None = None) -> float:
    """"printed" (the owner's table): 20 points per prize the attack takes, 4 per damage counter on
    the Pokémon it doesn't Knock Out. "marginal": 20 points per prize of progress the attack *adds*,
    so damage already on the target, which the prize component counts, is not counted twice.
    Either way, 1000 if it takes the last prizes."""
    if mode == "marginal":
        return _marginal_attack_value(hits, attacking, defending, position)
    prizes, points = 0, 0.0
    for hit in hits:
        target = defending.pokemon[hit.target]
        if hit.damage >= target.hp_left:
            prizes += target.definition.prize_value
        else:
            points += POINTS_PER_COUNTER * hit.damage / 10
    if prizes and prizes >= attacking.prizes_left:
        return LETHAL_POINTS
    return points + POINTS_PER_PRIZE * prizes


def _marginal_attack_value(hits, attacking: Side, defending: Side, position: Position | None = None) -> float:
    prizes, progress_added = 0, 0.0
    for hit in hits:
        target = defending.pokemon[hit.target]
        per_attack = 0 if position is None else damage_per_attack(target, defending, position)
        before = prize_progress(target, per_attack)
        if hit.damage >= target.hp_left:
            prizes += target.definition.prize_value
            progress_added += target.definition.prize_value - before
        else:
            target_after = Pokemon(target.definition, target.damage + hit.damage, [], False, 0, -1, False)
            progress_added += prize_progress(target_after, per_attack) - before
    if prizes and prizes >= attacking.prizes_left:
        return LETHAL_POINTS
    return POINTS_PER_PRIZE * progress_added


def attack_options(side: Side, position: Position) -> list[AttackOption]:
    """For each Pokémon, the best attack for each amount of missing energy (only those that beat
    every cheaper one)."""
    key = ("attack_options", side.index)
    if key in position.cache:
        return position.cache[key]
    defending = position.other(side)
    options: list[AttackOption] = []
    for pokemon_index, pokemon in enumerate(side.pokemon):
        forms = [(pokemon, 1.0)]
        for evolution in evolutions_of().get(pokemon.name, ()):
            factor = evolution_factor(side, pokemon, evolution, position)
            if factor > 0:
                forms.append((pokemon.evolved_into(evolution), factor))
        best_by_missing: dict[int, AttackOption] = {}
        for form, factor in forms:
            for source, attack in available_attacks(form, position):
                cost = attack_cost(form, source, attack, side, defending)
                missing = missing_energy(form.energy_units, cost)
                outcomes = attack_hits(form, source, attack, side, defending, position.stadium_owner)
                mode = position.settings.get("attack_value", "marginal")
                value = factor * max((attack_value(hits, side, defending, mode, position) for hits in outcomes), default=0.0)
                if value > 0 and (missing not in best_by_missing or value > best_by_missing[missing].value):
                    best_by_missing[missing] = AttackOption(pokemon_index, form, attack.name, missing, value, tuple(cost))
        best_so_far = 0.0
        for missing in sorted(best_by_missing):
            option = best_by_missing[missing]
            if option.value > best_so_far:
                options.append(option)
                best_so_far = option.value
    position.cache[key] = options
    return options


def _raw_attacks(side: Side, position: Position) -> list[tuple[Pokemon, CardDef, object, int]]:
    """(form, source card, attack, missing energy) for every attack `side` has, evolutions in hand included."""
    key = ("raw_attacks", side.index)
    if key in position.cache:
        return position.cache[key]
    defending = position.other(side)
    result = []
    for pokemon in side.pokemon:
        forms = [pokemon] + [
            pokemon.evolved_into(evolution) for evolution in evolutions_of().get(pokemon.name, ()) if evolution.name in side.known_hand
        ]
        for form in forms:
            for source, attack in available_attacks(form, position):
                missing = missing_energy(form.energy_units, attack_cost(form, source, attack, side, defending))
                result.append((form, source, attack, missing))
    position.cache[key] = result
    return result


def energy_budget_next_turn(side: Side, position: Position) -> int:
    """Energy `side` can add before its next attack: one attachment if it still has one this turn
    (or next turn) and probably holds an energy card."""
    key = ("energy_budget_next_turn", side.index)
    if key not in position.cache:
        if position.is_current(side) and side.energy_attached:
            position.cache[key] = 0
        else:
            position.cache[key] = 1 if expected_energy_in_hand(side, position) >= 0.5 else 0
    return position.cache[key]


def incoming_damage(target: Pokemon, side: Side, position: Position, energy_budget: int | None = None) -> int:
    """Most damage the opponent of `side` can do to `target` as the Active in their next attack."""
    attacking = position.other(side)
    budget = energy_budget_next_turn(attacking, position) if energy_budget is None else energy_budget
    key = ("incoming_damage", side.index, target.name, target.damage, target.protected, budget)
    if key not in position.cache:
        position.cache[key] = _incoming_damage(target, attacking, position, budget)
    return position.cache[key]


def _incoming_damage(target: Pokemon, attacking: Side, position: Position, budget: int) -> int:
    return max(
        (
            damage_to_active(form, source, attack, attacking, target, position.stadium_owner)
            for form, source, attack, missing in _raw_attacks(attacking, position)
            if missing <= budget
        ),
        default=0,
    )


def attacks_before_knock_out(option: AttackOption, side: Side, position: Position) -> int:
    """How many times this Pokémon attacks before the opponent's replies Knock it Out."""
    damage_per_turn = incoming_damage(option.form, side, position)
    if damage_per_turn <= 0:
        return int(setting(position, "horizon", THREAT_HORIZON))
    hits_survived = math.ceil(option.form.hp_left / damage_per_turn) - 1
    hit_first = option.form.is_active and not position.is_current(side)  # the opponent attacks before our next turn
    return hits_survived if hit_first else hits_survived + 1


def energy_supply(side: Side, position: Position) -> list[float]:
    """Energy units `side` can have added by each of its next turns (cumulative): one attachment per
    turn, from the energy in hand, then from expected draws."""
    in_hand = expected_energy_in_hand(side, position)
    draw_rate = _share(side.deck_pool, is_attachable_energy)
    current = position.is_current(side)
    attachments_now = 0 if (current and side.energy_attached) else 1
    supply = []
    for turn in range(int(setting(position, "horizon", THREAT_HORIZON))):
        attachments = attachments_now + turn
        draws = turn if current else turn + 1
        supply.append(min(attachments, in_hand + draw_rate * draws))
    return supply


def can_switch_before_first_attack(side: Side, position: Position) -> bool:
    """Whether a Benched Pokémon can be the attacker of the first turn of the schedule."""
    active = side.active
    if active is None:
        return True
    if position.is_current(side):
        attachment = 0 if side.energy_attached else 1
        return not side.retreated and len(active.energy_units) + attachment >= active.definition.retreat
    if incoming_damage(active, side, position) >= active.hp_left:
        return True  # Knocked Out first, then any Benched Pokémon is promoted
    return len(active.energy_units) + 1 >= active.definition.retreat


def _switch_cost(side: Side, position: Position) -> tuple[int, int]:
    """(energy a Benched attacker costs to bring in while the Active stays, first turn of the
    schedule from which the opponent has Knocked the Active Out and the promotion is free).
    Retreating uses the Active's own energy first; what it lacks comes from the energy supply."""
    active = side.active
    if active is None:
        return 0, 0
    cost = max(0, active.definition.retreat - len(active.energy_units))
    damage_per_turn = incoming_damage(active, side, position)
    if damage_per_turn <= 0:
        return cost, int(setting(position, "horizon", THREAT_HORIZON))
    hits_to_knock_out = math.ceil(active.hp_left / damage_per_turn)
    # The opponent hits after each of our turns, and once before our first if it is their turn.
    return cost, hits_to_knock_out if position.is_current(side) else hits_to_knock_out - 1


def threat_value(side: Side, position: Position) -> float:
    """Value of the best attack schedule over the next turns: Σₜ γᵗ × value of turn t's attack.

    Each turn one Pokémon attacks; it keeps attacking until the opponent Knocks it Out, then the
    next one takes over, if the energy supply has readied it by then. This is why a second ready
    attacker matters when energy is scarce, and is wasted when it isn't."""
    key = ("threat_value", side.index)
    if key in position.cache:
        return position.cache[key]
    options = attack_options(side, position)
    supply = energy_supply(side, position)
    durations = {id(option): attacks_before_knock_out(option, side, position) for option in options}
    switch_first = can_switch_before_first_attack(side, position)
    horizon = int(setting(position, "horizon", THREAT_HORIZON))
    discount = setting(position, "gamma", THREAT_DISCOUNT)
    charge_switch = setting(position, "switch_cost", 1.0) > 0
    switch_cost, front_gone_at = _switch_cost(side, position) if charge_switch else (0, 0)

    def best_from(turn: int, used: frozenset[int], energy_spent: float, front_cleared: bool) -> tuple[float, int | None]:
        """(best value from `turn` on, Pokémon attacking at `turn` in that schedule). `front_cleared`:
        the Active standing in front of the Bench has been Knocked Out after attacking."""
        if turn >= horizon:
            return 0.0, None
        best = (best_from(turn + 1, used, energy_spent, front_cleared)[0], None)  # no attack this turn
        for option in options:
            if option.pokemon_index in used:
                continue
            if turn == 0 and not option.form.is_active and not switch_first:
                continue
            if turn == 0 and option.missing > 0 and side.is_viewer and not hand_completes(side, option):
                continue  # the energy in hand is of the wrong type for this attack
            spent = energy_spent + option.missing
            if not option.form.is_active and not front_cleared and turn < front_gone_at:
                spent += switch_cost  # the Active is still there: retreating it takes energy
            if spent > supply[turn] + 1e-9:
                continue
            attack_turns = min(durations[id(option)], horizon - turn)
            if attack_turns <= 0:
                continue
            value = sum(option.value * discount ** (turn + offset) for offset in range(attack_turns))
            value += best_from(turn + attack_turns, used | {option.pokemon_index}, spent, True)[0]
            if value > best[0]:
                best = (value, option.pokemon_index)
        return best

    value, first_attacker = best_from(0, frozenset(), 0.0, False)
    position.cache[key] = value
    position.cache[("planned_attacker", side.index)] = first_attacker
    return value


def planned_attacker(side: Side, position: Position) -> Pokemon | None:
    """The Pokémon the best attack schedule has attacking first (this turn, or `side`'s next turn)."""
    threat_value(side, position)
    index = position.cache[("planned_attacker", side.index)]
    return None if index is None else side.pokemon[index]


def hand_completes(side: Side, option: AttackOption) -> bool:
    """Whether one energy card of the (known) hand, attached now, pays the attack's cost."""
    for name in set(side.known_hand):
        if not is_attachable_energy(name) or (name == "Holon's Castform" and not option.form.energies):
            continue
        if can_pay(option.form.energy_units + energy_units_from_names([name]), option.cost):
            return True
    return False


LAST_POKEMON_PENALTY = 20.0  # Φ lost per unit of last_pokemon_risk (a lost game is 100); setting "last_pokemon"


def last_pokemon_risk(side: Side, position: Position) -> float:
    """Chance of losing for lack of Pokémon: a single Pokémon in play that the opponent's next attack
    Knocks Out. A Basic in hand only helps if `side` can still bench it, i.e. during its own turn."""
    if len(side.pokemon) != 1:
        return 0.0
    if position.is_current(side) and len(side.bench) < bench_limit(position):
        no_basic = 0.0 if has_basic(side.known_hand) else _probability_none(
            side.unseen, lambda name: card_db()[name].is_basic_pokemon, side.unknown_hand_count
        )
        if no_basic == 0.0:
            return 0.0
    else:
        no_basic = 1.0
    last = side.pokemon[0]
    knocked_out = incoming_damage(last, side, position) >= last.hp_left
    return no_basic * float(knocked_out)


def no_pokemon_left_risk(side: Side, position: Position) -> float:
    """Probability-weighted risk of losing for lack of Pokémon: one Pokémon in play and no Basic in hand."""
    if len(side.pokemon) != 1 or has_basic(side.known_hand):
        return 0.0
    return _probability_none(side.unseen, lambda name: card_db()[name].is_basic_pokemon, side.unknown_hand_count)


ENERGY_LEFT_POINTS = 8.0  # per energy card not yet discarded (sweep against random); setting "energy_left"


def energy_left(side: Side) -> int:
    """Energy cards `side` hasn't lost: attached, in hand, in the deck or prizes. Attaching keeps the
    count, discarding (to retreat, for Thunder Blast) lowers it."""
    attached = sum(1 for pokemon in side.pokemon for name in pokemon.energies if is_attachable_energy(name))
    in_hand = sum(1 for name in side.known_hand if is_attachable_energy(name))
    unseen = sum(count for name, count in side.unseen.items() if is_attachable_energy(name))
    return attached + in_hand + unseen


ATTACHED_ENERGY_POINTS = 8.0  # per energy card attached: one attachment per turn makes them worth more than in hand


def energy_attached_count(side: Side) -> int:
    return sum(1 for pokemon in side.pokemon for name in pokemon.energies if is_attachable_energy(name))


EVOLUTION_BASE_POINTS = 4.0  # per Pokémon in play that can still evolve; setting "evolution_base" (4, 8 and 16 measure the same)


def evolution_bases(side: Side) -> int:
    """Pokémon in play that an evolution card still left (in hand or unseen) could evolve. In play,
    they can evolve next turn; a Basic still in hand can't evolve before the turn after."""
    count = 0
    for pokemon in side.pokemon:
        evolutions = evolutions_of().get(pokemon.name, ())
        if any(side.unseen[evolution.name] > 0 or evolution.name in side.known_hand for evolution in evolutions):
            count += 1
    return count


CURSED_EYES_RESERVE_POINTS = 0.0  # per Absol ex in hand, its power not used yet; setting "cursed_eyes_reserve" (6 and 12 measure worse)


def expected_copies_in_hand(side: Side, name: str) -> float:
    """Copies of `name` in `side`'s hand: the known ones, plus the unknown cards' share."""
    pool_size = sum(side.unseen.values())
    share = side.unseen[name] / pool_size if pool_size else 0.0
    return side.known_hand.count(name) + side.unknown_hand_count * share


def board_value(side: Side, position: Position) -> float:
    points_per_energy = setting(position, "energy_left", ENERGY_LEFT_POINTS)
    points_per_attached = setting(position, "attached_energy", ATTACHED_ENERGY_POINTS)
    points_per_base = setting(position, "evolution_base", EVOLUTION_BASE_POINTS)
    points_per_reserve = setting(position, "cursed_eyes_reserve", CURSED_EYES_RESERVE_POINTS)
    return (
        threat_value(side, position)
        - 20 * no_pokemon_left_risk(side, position)
        + points_per_energy * energy_left(side)
        + points_per_attached * energy_attached_count(side)
        + (points_per_base * evolution_bases(side) if points_per_base else 0.0)
        + (points_per_reserve * expected_copies_in_hand(side, "Absol ex") if points_per_reserve else 0.0)
    )


# ---------------------------------------------------------------- 2.2 hand

BASE_CARD_VALUES = {
    "Absol ex": 7,
    "Rayquaza ex δ": 7,
    "Eevee": 7,
    "Jirachi ex": 2,
    "Jolteon ★": 5,
    "Lickitung δ": 3,
    "Mew ex": 3,
    "Jolteon ex": 5,
    "Vaporeon ex": 5,
    "Espeon ex": 5,
    ELM: 5,
    "Mary's Request": 5,
    "Holon Mentor": 6,
    "Holon Scientist": 5,
    "Holon Adventurer": 5,
    "Scott": 5,
    TRANSCEIVER: 7,
    "Super Scoop Up": 6,
    "Windstorm": 3,
    "Giant Stump": 3,
    "Holon's Castform": 10,
    "Holon's Voltorb": 4,
    "Multi Energy": 8,
    "Darkness Energy": 6,
    "Lightning Energy": 5,
    "Psychic Energy": 4,
}
COPY_DISCOUNT = 0.5  # (proposal) the k-th copy of a card counts COPY_DISCOUNT^(k-1)
NO_SUPPORTER_PENALTY = 10  # setting "need_penalty" (both needs)
NO_ENERGY_PENALTY = 10
LOW_DECK_SIZE = 6
LOW_DECK_PENALTY_PER_CARD = 5  # (proposal)
EVOLUTION_PAIR_POINTS = 6.0  # per Evolution in hand next to a Pokémon it evolves from; setting "evolution_pair" (0 turns it off)


def has_pokemon_to_evolve(evolution: str, side: Side) -> bool:
    """A Pokémon `evolution` can evolve from, in hand or in play (for the Eeveelutions, an Eevee)."""
    base = card_db()[evolution].evolves_from
    return base in side.known_hand or _in_play(side, base)


def _in_play(side: Side, name: str) -> bool:
    return any(pokemon.name == name for pokemon in side.pokemon)


def _losing_at_prizes(side: Side, position: Position) -> bool:
    """More prizes left than the opponent, or as many while their ready attacker can KO our Active."""
    opponent = position.other(side)
    if side.prizes_left > opponent.prizes_left:
        return True
    active = side.active
    return (
        side.prizes_left == opponent.prizes_left
        and active is not None
        and incoming_damage(active, side, position, energy_budget=0) >= active.hp_left
    )


def _damage_fraction(pokemon: Pokemon) -> float:
    return min(1.0, pokemon.damage / pokemon.definition.hp)


REDUNDANT_BASIC_VALUE = 1
REDUNDANT_IN_PLAY = 2  # copies of a Basic already in play beyond which another one in hand is redundant


def bench_limit(position: Position) -> int:
    return 3 if position.stadium == "Giant Stump" else 5


def is_redundant_basic(name: str, side: Side, position: Position) -> bool:
    """A Basic in hand that can't be benched (full Bench) or that we already have twice in play."""
    if not card_db()[name].is_basic_pokemon or name in POKEMON_AS_ENERGY:
        return False
    in_play = sum(1 for pokemon in side.pokemon if pokemon.stack and pokemon.stack[0] == name)
    return len(side.bench) >= bench_limit(position) or in_play >= REDUNDANT_IN_PLAY


def card_value(name: str, side: Side, position: Position) -> float:
    """Value of one card in `side`'s hand, given the board (docs/heuristic.md, table of 2.2)."""
    opponent = position.other(side)
    if is_redundant_basic(name, side, position):
        return REDUNDANT_BASIC_VALUE
    if name == "Rayquaza ex δ":
        return 9 if _losing_at_prizes(side, position) else 7
    if name == ELM:
        needs_evolution = any(pokemon.name in evolutions_of() for pokemon in side.pokemon) and not any(
            card_db()[card].is_evolution for card in side.known_hand
        )
        return 7 if needs_evolution else 5
    if name == "Holon Mentor":
        if not any(is_supporter(card) for card in side.discard + side.supporter_zone):
            return 7
        return 4 if _in_play(side, "Eevee") and _in_play(side, "Absol ex") else 6
    if name == "Holon Scientist":
        draws = opponent.hand_count - (side.hand_count - 2)
        return -1 + 2 * max(0, draws)
    if name == "Super Scoop Up":  # scooping a damaged ex up clears the way for the next attacker
        attacker = planned_attacker(side, position)
        scoopable = [pokemon for pokemon in side.pokemon if pokemon.definition.is_ex and pokemon is not attacker]
        return 6 + 3 * max((_damage_fraction(pokemon) for pokemon in scoopable), default=0.0)
    if name == "Windstorm":
        stump_blocks_us = position.stadium == "Giant Stump" and len(side.bench) >= 3 and has_basic(side.known_hand)
        return 6 if stump_blocks_us else 3
    if name == "Giant Stump":
        value = 6 if any(len(each.pokemon) >= 4 for each in (side, opponent)) else 3
        if side.bench:  # (proposal) the same damage-based form as Super Scoop Up
            value = max(value, 6 + 3 * max(_damage_fraction(pokemon) for pokemon in side.bench))
        return value
    return BASE_CARD_VALUES[name]


def has_supporter_access(names, side: Side) -> bool:
    """A Supporter in hand, or a Holon Transceiver with a Holon Supporter left to fetch."""
    if any(is_supporter(name) for name in names):
        return True
    return TRANSCEIVER in names and any(side.deck_pool[name] or name in side.discard for name in HOLON_SUPPORTERS)


def opponent_hand_holds_no_supporter(side: Side, position: Position) -> bool:
    """During our turn, the inference on `side` (the opponent) says their hand holds no Supporter:
    they played none last turn, so the cards they held then are none, they drew none since, and
    no Supporter (or Holon Transceiver reaching one) is known in their hand."""
    if side.supporter_played or not _opponent_had_a_turn_since(position, side, first_turn_counts=False):
        return False
    if has_supporter_access(side.known_hand, side):
        return False
    return unknown_cards_that_may_match(side, position, flag_says_none=True, first_turn_counts=False) == 0


def hand_value(side: Side, position: Position) -> float:
    copies: Counter = Counter()
    total = 0.0
    copy_discount = setting(position, "copy_discount", COPY_DISCOUNT)
    need_penalty = setting(position, "need_penalty", NO_SUPPORTER_PENALTY)
    pair_points = setting(position, "evolution_pair", EVOLUTION_PAIR_POINTS)
    for name in side.known_hand:
        value = card_value(name, side, position)
        # An Evolution with its Basic next to it (an Eevee in hand or in play) is a Pokémon that can
        # come into play and evolve; alone it waits for an Eevee. One bonus per Evolution card, and
        # like the card itself it is discounted for the second copy.
        if pair_points and card_db()[name].is_evolution and has_pokemon_to_evolve(name, side):
            value += pair_points
        total += value * copy_discount ** copies[name]
        copies[name] += 1
    unknown = side.unknown_hand_count
    if unknown > 0:
        pool_size = sum(side.unseen.values())
        if pool_size:
            average = sum(count * card_value(name, side, position) for name, count in side.unseen.items()) / pool_size
            total += unknown * average
    # Needs: a Supporter and an energy for the next opportunities.
    if not has_supporter_access(side.known_hand, side):
        draws = unknown_cards_that_may_match(side, position, not side.supporter_played, first_turn_counts=False)
        total -= need_penalty * _probability_none(side.unseen, is_supporter, draws)
    if not any(is_attachable_energy(name) for name in side.known_hand):
        draws = unknown_cards_that_may_match(side, position, not side.energy_attached, first_turn_counts=True)
        total -= need_penalty * _probability_none(side.unseen, is_attachable_energy, draws)
    total -= setting(position, "low_deck", LOW_DECK_PENALTY_PER_CARD) * max(0, LOW_DECK_SIZE - side.deck_count)
    return total


# ---------------------------------------------------------------- Φ


@dataclass
class Evaluation:
    phi: float
    components: dict[str, float]  # log(mine / theirs) for each component
    values: dict[str, float]  # the raw values behind them, both sides


def _log_ratio(mine: float, theirs: float, floor: float) -> float:
    return math.log(max(mine, floor) / max(theirs, floor))


def evaluate_position(position: Position, weights: dict[str, float] | None = None) -> Evaluation:
    weights = weights or DEFAULT_WEIGHTS
    if position.phase == "over":
        phi = 0.0 if position.winner is None else (PHI_GAME_OVER if position.winner == position.viewer else -PHI_GAME_OVER)
        return Evaluation(phi, {}, {})
    if position.phase == "setup":  # the opponent's Pokémon are face down: nothing to compare yet
        return Evaluation(0.0, {}, {})
    me, opponent = position.me, position.opponent
    values = {
        "prizes_needed_me": prizes_needed(me, position),
        "prizes_needed_opponent": prizes_needed(opponent, position),
        "hand_me": hand_value(me, position),
        "hand_opponent": hand_value(opponent, position),
        "board_me": board_value(me, position),
        "board_opponent": board_value(opponent, position),
    }
    components = {
        "prizes": _log_ratio(values["prizes_needed_opponent"], values["prizes_needed_me"], setting(position, "need_floor", NEED_FLOOR)),
        "hand": _log_ratio(values["hand_me"], values["hand_opponent"], setting(position, "points_floor", POINTS_FLOOR)),
        "board": _log_ratio(values["board_me"], values["board_opponent"], setting(position, "points_floor", POINTS_FLOOR)),
    }
    phi = sum(weights[name] * component for name, component in components.items())
    last_pokemon = setting(position, "last_pokemon", LAST_POKEMON_PENALTY)
    if last_pokemon:
        values["last_pokemon_risk_me"] = last_pokemon_risk(me, position)
        values["last_pokemon_risk_opponent"] = last_pokemon_risk(opponent, position)
        phi += last_pokemon * (values["last_pokemon_risk_opponent"] - values["last_pokemon_risk_me"])
    return Evaluation(phi, components, values)


def evaluate(observation: dict, weights: dict[str, float] | None = None) -> Evaluation:
    """Φ of an observation, for the player who sees it."""
    return evaluate_position(position_from_observation(observation), weights)


def features(observation: dict) -> dict[str, float]:
    """Named facts about the position, for the planner, debugging and the PPO's encoder."""
    position = position_from_observation(observation)
    evaluation = evaluate_position(position)
    result = dict(evaluation.values)
    result.update({f"component_{name}": value for name, value in evaluation.components.items()})
    result["phi"] = evaluation.phi
    if position.phase != "play":
        return result
    for label, side in (("me", position.me), ("opponent", position.opponent)):
        options = attack_options(side, position)
        ready = [option for option in options if option.missing == 0]
        result[f"prizes_left_{label}"] = side.prizes_left
        result[f"best_ready_attack_{label}"] = max((option.value for option in ready), default=0.0)
        result[f"ready_attackers_{label}"] = len({option.pokemon_index for option in ready})
        result[f"one_energy_away_{label}"] = len({option.pokemon_index for option in options if option.missing == 1})
        result[f"expected_energy_in_hand_{label}"] = expected_energy_in_hand(side, position)
        result[f"deck_count_{label}"] = side.deck_count
        active = side.active
        result[f"active_hp_left_{label}"] = active.hp_left if active is not None else 0
        result[f"active_survives_{label}"] = float(active is None or incoming_damage(active, side, position) < active.hp_left)
    return result
