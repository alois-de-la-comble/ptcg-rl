"""Turn an observation into arrays the network reads, and pad a batch of them.

An observation becomes tokens plus a few global numbers:
- one token per zone that holds cards: hand, discard, unseen cards, known prizes, Supporter zone,
  limbo, for each side, plus the viewer’s known top card. Its numbers are the count of each card name in it (the network turns them into
  a sum of card vectors). There are always ZONE_TOKENS of them, in a fixed order, so they need no padding;
- one token per Pokémon in play, with its card, the Basic at the bottom of its stack, its owner, its
  position, numbers (HP left, damage, number of Energy, conditions, turn flags), and the count of each
  attached card, including Trainers.

Arrays indexed by card name (zone counts, attached Energy) are as wide as their vocabulary. The
vocabularies only grow at the end, so an array recorded with fewer cards is padded with zeros
(`upgrade_arrays`).

A token per card instead of per zone would be finer, but it triples the number of tokens, and the
network's cost grows with it.

Owners are relative to the viewer: 1 is "me", 2 is the opponent. So the same network plays both seats.

The pending decision becomes its kind, the effect that asks (`source`) and the Pokémon it is about
(`subject`), and each option becomes its kind, card, attack, zone, a pointer to the token of its
target, and a few numbers. Pointers index the network's sequence: [summary, zone tokens, Pokémon
tokens]. A pointer of 0 ("no target") reads the summary.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ptcg_rl.engine.game import PRIZES

from .vocab import (
    ATTACHED_CARDS,
    ATTACKS,
    CARDS,
    CONDITIONS,
    DECISION_KINDS,
    OPTION_KINDS,
    OPTION_ZONES,
    SOURCES,
    ZONES,
    lookup,
)

ME, OPPONENT = 1, 2

# The zone tokens, in sequence order: (owner, zone).
ZONE_TOKENS = (
    (ME, "hand"),
    (ME, "discard"),
    (ME, "unseen"),
    (ME, "prizes"),
    (ME, "supporter"),
    (ME, "limbo"),
    (OPPONENT, "hand"),  # the cards they were seen to take
    (OPPONENT, "discard"),
    (OPPONENT, "unseen"),
    (OPPONENT, "supporter"),
    (OPPONENT, "limbo"),
    (ME, "deck_top"),
)
FIRST_POKEMON = 1 + len(ZONE_TOKENS)  # sequence index of the first Pokémon token

# Integer fields of a Pokémon token, embedded by the network.
TOKEN_INTS = ("card", "base", "zone", "owner", "position")
# Float fields of a Pokémon token: HP, damage, HP left, stack size, number of Energy, conditions, flags.
_CONDITION_OFFSET = 5
LEGACY_TOKEN_FLOATS = _CONDITION_OFFSET + len(CONDITIONS) + 6
SLOT_FLAGS = ("power_used", "no_retreat", "no_attack")
TOKEN_FLOATS = LEGACY_TOKEN_FLOATS + len(SLOT_FLAGS)
DECISION_INTS = ("kind", "source", "subject")
OPTION_INTS = ("kind", "card", "attack", "zone", "target")
OPTION_FLOATS = 4


@dataclass(slots=True)
class Encoded:
    """One observation as arrays. T Pokémon tokens, O options."""

    zones: np.ndarray  # (len(ZONE_TOKENS), len(CARDS)) float32, count of each card / 4
    token_ints: np.ndarray  # (T, len(TOKEN_INTS)) int64
    token_floats: np.ndarray  # (T, TOKEN_FLOATS) float32
    token_energy: np.ndarray  # (T, len(ATTACHED_CARDS)) float32, count of each attached card / 4
    globals: np.ndarray  # (GLOBALS,) float32
    decision: np.ndarray  # (len(DECISION_INTS),) int64
    option_ints: np.ndarray  # (O, len(OPTION_INTS)) int64
    option_floats: np.ndarray  # (O, OPTION_FLOATS) float32

    @property
    def options(self) -> int:
        return len(self.option_ints)


def encode(observation: dict) -> Encoded:
    """Encode an observation whose `decision` is pending for the viewer."""
    decision = observation["decision"]
    if decision is None:
        raise ValueError("the observation has no pending decision for its player")
    viewer, turn = observation["player"], observation["turn"]
    me, opponent = observation["me"], observation["opponent"]

    token_ints: list[tuple[int, ...]] = []
    token_floats: list[list[float]] = []
    token_energy: list[list[float]] = []
    pointer: dict[tuple[int, int], int] = {}  # (absolute owner, position) -> sequence index

    for owner, side, absolute in ((ME, me, viewer), (OPPONENT, opponent, 1 - viewer)):
        in_play = [] if side["active"] is None else [(0, side["active"])]
        in_play += [(index + 1, pokemon) for index, pokemon in enumerate(side["bench"])]
        for position, pokemon in in_play:
            pointer[(absolute, position)] = FIRST_POKEMON + len(token_ints)
            token_ints.append(
                (
                    lookup(CARDS, pokemon["name"]),
                    lookup(CARDS, pokemon["stack"][0]),
                    ZONES["active"] if position == 0 else ZONES["bench"],
                    owner,
                    position + 1,
                )
            )
            token_floats.append(_pokemon_floats(pokemon, turn))
            energy = [0.0] * len(ATTACHED_CARDS)
            for name in (*pokemon["energies"], *pokemon["attached"]):
                energy[ATTACHED_CARDS[name] - 1] += 0.25
            token_energy.append(energy)

    zone_counts = (
        Counter(me["hand"]),
        Counter(me["discard"]),
        me["unseen_cards"],
        me["prize_cards"] or {},
        Counter(me["supporter_zone"]),
        Counter(me["limbo"]),
        Counter(opponent["known_hand"]),
        Counter(opponent["discard"]),
        opponent["unseen_cards"],
        Counter(opponent["supporter_zone"]),
        Counter(opponent["limbo"]),
        Counter(me["deck_top"]),
    )
    zones = np.zeros((len(ZONE_TOKENS), len(CARDS)), dtype=np.float32)
    for row, counts in enumerate(zone_counts):
        for name, count in counts.items():
            zones[row, CARDS[name] - 1] = count / 4

    subject = decision.get("subject")
    option_ints, option_floats = [], []
    for option in decision["options"]:
        target = option["target"]
        option_ints.append(
            (
                lookup(OPTION_KINDS, option["kind"]),
                lookup(CARDS, option["card"]),
                lookup(ATTACKS, option.get("attack")),
                lookup(OPTION_ZONES, option.get("zone")),
                0 if target is None else pointer[tuple(target)],
            )
        )
        option_floats.append(
            [
                option.get("count", 0) / 10,
                float(target is not None and target[0] == viewer),
                float(target is not None and target[1] == 0),
                float(target is not None and target[1] > 0),
            ]
        )

    return Encoded(
        zones=zones,
        token_ints=np.array(token_ints, dtype=np.int64).reshape(-1, len(TOKEN_INTS)),
        token_floats=np.array(token_floats, dtype=np.float32).reshape(-1, TOKEN_FLOATS),
        token_energy=np.array(token_energy, dtype=np.float32).reshape(-1, len(ATTACHED_CARDS)),
        globals=np.array(_global_floats(observation), dtype=np.float32),
        decision=np.array(
            [
                lookup(DECISION_KINDS, decision["kind"]),
                lookup(SOURCES, decision.get("source")),
                0 if subject is None else pointer[tuple(subject)],
            ],
            dtype=np.int64,
        ),
        option_ints=np.array(option_ints, dtype=np.int64),
        option_floats=np.array(option_floats, dtype=np.float32),
    )


def _pokemon_floats(pokemon: dict, turn: int) -> list[float]:
    floats = [0.0] * TOKEN_FLOATS
    hp, damage = pokemon["hp"], pokemon["damage"]
    floats[0] = hp / 100
    floats[1] = damage / 100
    floats[2] = max(0, hp - damage) / 100
    floats[3] = len(pokemon["stack"]) / 3
    floats[4] = len(pokemon["energies"]) / 5
    if pokemon["condition"] is not None:
        floats[_CONDITION_OFFSET + CONDITIONS[pokemon["condition"]] - 1] = 1.0
    flags_at = _CONDITION_OFFSET + len(CONDITIONS)
    floats[flags_at] = float(pokemon["poisoned"])
    floats[flags_at + 1] = float(pokemon["burned"])
    floats[flags_at + 2] = float(pokemon["protected"])
    floats[flags_at + 3] = float(pokemon["turn_played"] == turn)
    floats[flags_at + 4] = float(pokemon["turn_evolved"] == turn)
    floats[flags_at + 5] = float(pokemon["turn_played"] < turn and pokemon["turn_evolved"] < turn)
    floats[LEGACY_TOKEN_FLOATS:] = [float(pokemon[name]) for name in SLOT_FLAGS]
    return floats


_SIDE_FLAGS = ("energy_attached", "supporter_played", "stadium_played", "retreated", "powers_locked")
GLOBALS = 9 + 2 * (5 + len(_SIDE_FLAGS))


def _global_floats(observation: dict) -> list[float]:
    viewer = observation["player"]
    me, opponent = observation["me"], observation["opponent"]
    stadium = observation["stadium"]
    floats = [
        observation["turn"] / 50,
        float(observation["current"] == viewer),
        float(observation["first_player"] == viewer),
        float(observation["phase"] == "setup"),
        float(me["prize_cards"] is not None),
        observation["bench_limit"] / 5,
        float(stadium is not None and stadium["owner"] == viewer),
        float(stadium is not None and stadium["owner"] != viewer),
        len(opponent["known_hand"]) / 10,
    ]
    for side in (me, opponent):
        floats += [
            side["prizes_count"] / PRIZES,
            side["hand_count"] / 10,
            side["deck_count"] / 60,
            len(side["bench"]) / 5,
            len(side["discard"]) / 20,
            *(float(side[flag]) for flag in _SIDE_FLAGS),
        ]
    return floats


# ---------------------------------------------------------------------------- batches


@dataclass(slots=True)
class Batch:
    """Encoded observations padded to the same numbers of Pokémon tokens (T) and options (O)."""

    zones: np.ndarray  # (B, len(ZONE_TOKENS), len(CARDS))
    token_ints: np.ndarray  # (B, T, len(TOKEN_INTS)); padding is all zeros
    token_floats: np.ndarray  # (B, T, TOKEN_FLOATS)
    token_energy: np.ndarray  # (B, T, len(ATTACHED_CARDS))
    token_mask: np.ndarray  # (B, T) bool, True for real tokens
    globals: np.ndarray  # (B, GLOBALS)
    decision: np.ndarray  # (B, len(DECISION_INTS))
    option_ints: np.ndarray  # (B, O, len(OPTION_INTS))
    option_floats: np.ndarray  # (B, O, OPTION_FLOATS)
    option_mask: np.ndarray  # (B, O) bool, True for real options


def collate(items: list[Encoded]) -> Batch:
    size = len(items)
    tokens = max(1, max(len(item.token_ints) for item in items))
    options = max(item.options for item in items)
    batch = Batch(
        zones=np.stack([item.zones for item in items]),
        token_ints=np.zeros((size, tokens, len(TOKEN_INTS)), dtype=np.int64),
        token_floats=np.zeros((size, tokens, TOKEN_FLOATS), dtype=np.float32),
        token_energy=np.zeros((size, tokens, len(ATTACHED_CARDS)), dtype=np.float32),
        token_mask=np.zeros((size, tokens), dtype=bool),
        globals=np.stack([item.globals for item in items]),
        decision=np.stack([item.decision for item in items]),
        option_ints=np.zeros((size, options, len(OPTION_INTS)), dtype=np.int64),
        option_floats=np.zeros((size, options, OPTION_FLOATS), dtype=np.float32),
        option_mask=np.zeros((size, options), dtype=bool),
    )
    for row, item in enumerate(items):
        count = len(item.token_ints)
        batch.token_ints[row, :count] = item.token_ints
        batch.token_floats[row, :count] = item.token_floats
        batch.token_energy[row, :count] = item.token_energy
        batch.token_mask[row, :count] = True
        count = item.options
        batch.option_ints[row, :count] = item.option_ints
        batch.option_floats[row, :count] = item.option_floats
        batch.option_mask[row, :count] = True
    return batch


def merge(batches: list[Batch]) -> Batch:
    """One batch from several, padded to the most Pokémon tokens and options among them.

    The inference server merges the batches of every worker into one forward pass (inference.py)."""
    if len(batches) == 1:
        return batches[0]
    size = sum(len(batch.globals) for batch in batches)

    def padded(name: str) -> np.ndarray:
        arrays = [getattr(batch, name) for batch in batches]
        width = max(array.shape[1] for array in arrays)
        result = np.zeros((size, width, *arrays[0].shape[2:]), dtype=arrays[0].dtype)
        start = 0
        for array in arrays:
            result[start : start + len(array), :array.shape[1]] = array
            start += len(array)
        return result

    merged = Batch(
        **{name: np.concatenate([getattr(batch, name) for batch in batches]) for name in ("zones", "globals", "decision")},
        token_ints=padded("token_ints"), token_floats=padded("token_floats"),
        token_energy=padded("token_energy"), token_mask=padded("token_mask"),
        option_ints=padded("option_ints"), option_floats=padded("option_floats"), option_mask=padded("option_mask"),
    )
    return merged


def upgrade_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Batch arrays recorded by an earlier version of the encoder, in the current layout.

    - Before data/vocab.json, a zone ended with its total / 20 (the network now sums the counts), and
      the attached Energy counts sat inside token_floats, after the first 4 numbers.
    - Recorded with fewer cards, the arrays indexed by card name are narrower: the cards added since go
      at the end, with a count of 0.
    """
    arrays = dict(arrays)
    old_layout = arrays["zones"].shape[-2] == len(ZONE_TOKENS) - 1
    if "token_energy" not in arrays:
        floats = arrays["token_floats"]
        energy_cards = floats.shape[-1] - (LEGACY_TOKEN_FLOATS if old_layout else TOKEN_FLOATS)
        arrays["token_energy"] = floats[..., 4 : 4 + energy_cards]
        arrays["token_floats"] = np.concatenate([floats[..., :4], floats[..., 4 + energy_cards :]], axis=-1)
        arrays["zones"] = arrays["zones"][..., :-1]
    # The private top-of-deck zone was appended before the Pokémon tokens.
    # Older training batches point one token earlier. Zero always means no target.
    if old_layout:
        arrays["zones"] = np.pad(arrays["zones"], [(0, 0)] * (arrays["zones"].ndim - 2) + [(0, 1), (0, 0)])
        for field, column in (("decision", 2), ("option_ints", 4)):
            arrays[field] = arrays[field].copy()
            pointers = arrays[field][..., column]
            pointers[pointers > 0] += 1
    for name, width in (("zones", len(CARDS)), ("token_energy", len(ATTACHED_CARDS)), ("token_floats", TOKEN_FLOATS)):
        missing = width - arrays[name].shape[-1]
        if missing < 0:
            raise ValueError(f"{name} has {arrays[name].shape[-1]} columns, more than the {width} names of the vocabulary")
        if missing:
            arrays[name] = np.pad(arrays[name], [(0, 0)] * (arrays[name].ndim - 1) + [(0, missing)])
    return arrays
