"""The policy/value network: a small transformer over the tokens of an observation, which scores each option.

1. Each Pokémon token is the sum of embeddings of its integer fields (card, Basic at the bottom of the
   stack, zone, owner, position), a projection of its numbers, and the vectors of its attached Energy
   cards, weighted by their counts. Each zone token is the embedding of its zone and owner, plus the
   vectors of the cards in it weighted by their counts, plus a projection of its total.
2. A summary token is put first: the global numbers plus the decision's kind and source. The
   sequence is [summary, zone tokens, Pokémon tokens].
3. A transformer encoder lets every token look at every other one.
4. The Pokémon a decision is about (`subject`) is added to the summary after encoding.
5. Each option is the sum of embeddings of its kind, card, attack and zone, a projection of its
   numbers, and the encoded token its target points to. An MLP scores it against the summary.
   Options that don't exist get a score of -inf, so the softmax is over legal options only.
6. The value head reads the summary and predicts the outcome for the viewer, in [-1, 1].

Card embeddings are shared between tokens and options, so "Absol ex on my Bench" and "Bench Absol ex"
start from the same vector. Cards in a zone and attached Energy have their own tables: a weighted sum
of rows is what a linear layer on the counts computed before, but a row belongs to a card name, so a
checkpoint can be loaded with more cards (`adapt_state`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .attributes import CardAttributes
from .encode import (
    BASE_TOKEN_FLOATS, GLOBALS, LEGACY_TOKEN_FLOATS, OPTION_FEATURES, OPTION_FLOATS,
    SLOT_FLAGS, TOKEN_FEATURES, TOKEN_FLOATS, ZONE_TOKENS, Batch,
)
from .vocab import ATTACKS, CARDS, DECISION_KINDS, ENERGY_CARDS, MAX_BENCH, OPTION_KINDS, OPTION_ZONES, SOURCES, VOCABULARIES, ZONES, names


@dataclass(frozen=True)
class NetConfig:
    # About 0.7M parameters. Inference cost grows with width² × layers × tokens, and collection runs
    # the network at every decision, so start small.
    width: int = 128
    layers: int = 3
    heads: int = 4
    feedforward: int = 4  # feed-forward width, as a multiple of `width`
    dropout: float = 0.0  # PPO generally does without
    # False: the numbers the heuristic computes (features.py) are read as 0, as if the network didn't
    # have them. For comparisons; a network trained without them must play without them.
    computed_features: bool = True
    card_attributes: bool = False  # opt in independently of the heuristic inputs


@dataclass(slots=True)
class Output:
    logits: torch.Tensor  # (B, O), -inf on padded options
    value: torch.Tensor  # (B,), in [-1, 1]


def _mlp(width: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, out))


class PolicyValueNet(nn.Module):
    def __init__(self, config: NetConfig = NetConfig()):
        super().__init__()
        self.config = config
        width = config.width
        # Index 0 is "none" in every vocabulary.
        self.card = nn.Embedding(len(CARDS) + 1, width, padding_idx=0)
        self.base = nn.Embedding(len(CARDS) + 1, width, padding_idx=0)
        self.zone = nn.Embedding(len(ZONES) + 1, width, padding_idx=0)
        self.owner = nn.Embedding(3, width, padding_idx=0)
        self.position = nn.Embedding(MAX_BENCH + 2, width, padding_idx=0)
        self.token_floats = nn.Linear(TOKEN_FLOATS, width)
        self.energy = nn.Embedding(len(ENERGY_CARDS) + 1, width, padding_idx=0)
        self.zone_card = nn.Embedding(len(CARDS) + 1, width, padding_idx=0)
        self.zone_total = nn.Linear(1, width)
        # Started at the scale of the linear layers they replace, which read the counts and the total
        # together, rather than at an embedding's N(0, 1).
        _uniform(self.energy.weight, TOKEN_FLOATS + len(ENERGY_CARDS), padding_row=True)
        _uniform(self.zone_card.weight, len(CARDS) + 1, padding_row=True)
        _uniform(self.zone_total.weight, len(CARDS) + 1)
        _uniform(self.zone_total.bias, len(CARDS) + 1)
        keep_tokens, keep_options = torch.ones(TOKEN_FLOATS), torch.ones(OPTION_FLOATS)
        if not config.computed_features:
            keep_tokens[TOKEN_FEATURES], keep_options[OPTION_FEATURES] = 0, 0
        self.register_buffer("keep_token_floats", keep_tokens, persistent=False)
        self.register_buffer("keep_option_floats", keep_options, persistent=False)
        self.register_buffer("zone_ids", torch.tensor([ZONES[zone] for _, zone in ZONE_TOKENS]), persistent=False)
        self.register_buffer("zone_owners", torch.tensor([owner for owner, _ in ZONE_TOKENS]), persistent=False)

        self.globals = nn.Linear(GLOBALS, width)
        self.decision_kind = nn.Embedding(len(DECISION_KINDS) + 1, width, padding_idx=0)
        self.source = nn.Embedding(len(SOURCES) + 1, width, padding_idx=0)
        self.subject = nn.Linear(width, width)

        layer = nn.TransformerEncoderLayer(
            width, config.heads, config.feedforward * width, config.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

        self.option_kind = nn.Embedding(len(OPTION_KINDS) + 1, width, padding_idx=0)
        self.attack = nn.Embedding(len(ATTACKS) + 1, width, padding_idx=0)
        self.option_zone = nn.Embedding(len(OPTION_ZONES) + 1, width, padding_idx=0)
        self.option_floats = nn.Linear(OPTION_FLOATS, width)
        self.target = nn.Linear(width, width)
        self.option_norm = nn.LayerNorm(width)
        self.score = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        self.value = nn.Sequential(_mlp(width, 1), nn.Tanh())
        self.attributes = CardAttributes(width) if config.card_attributes else None

    def forward(self, batch: dict[str, torch.Tensor]) -> Output:
        """`batch` holds the arrays of an encode.Batch as tensors (see `to_tensors`)."""
        cards, bases, zone_cards = self.card.weight, self.base.weight, self.zone_card.weight
        attached, sources = self.energy.weight, self.source.weight
        if self.attributes is not None:
            offsets = self.attributes()
            cards, bases, zone_cards = cards + offsets, bases + offsets, zone_cards + offsets
            attached = attached + offsets.index_select(0, self.attributes.attached)
            sources = sources + offsets.index_select(0, self.attributes.sources)
        card, base, zone, owner, position = batch["token_ints"].unbind(-1)
        pokemon = (
            nn.functional.embedding(card, cards, padding_idx=0)
            + nn.functional.embedding(base, bases, padding_idx=0)
            + self.zone(zone)
            + self.owner(owner)
            + self.position(position)
            + self.token_floats(batch["token_floats"] * self.keep_token_floats)
            + batch["token_energy"] @ attached[1:]  # Σ count / 4 × vector of the Energy card
        )
        decision_kind, source, subject = batch["decision"].unbind(-1)
        summary = self.globals(batch["globals"]) + self.decision_kind(decision_kind) + nn.functional.embedding(source, sources, padding_idx=0)
        counts = batch["zones"]  # count / 4 of each card
        zones = (
            counts @ zone_cards[1:]
            + self.zone_total(counts.sum(-1, keepdim=True) / 5)  # number of cards / 20
            + self.zone(self.zone_ids)
            + self.owner(self.zone_owners)
        )
        sequence = torch.cat([summary.unsqueeze(1), zones, pokemon], dim=1)  # (B, 1 + Z + T, W)
        size, always = sequence.shape[0], 1 + zones.shape[1]
        keep = torch.cat([torch.ones(size, always, dtype=torch.bool, device=sequence.device), batch["token_mask"]], dim=1)
        # No known top card means no extra attention input for pre-existing decks.
        keep[:, always - 1] = counts[:, -1].sum(-1) > 0
        encoded = self.norm(self.encoder(sequence, src_key_padding_mask=~keep))

        summary = encoded[:, 0] + self.subject(_gather(encoded, subject))  # pointer 0 reads the summary itself
        option_kind, option_card, attack, option_zone, target = batch["option_ints"].unbind(-1)
        options = self.option_norm(
            self.option_kind(option_kind)
            + nn.functional.embedding(option_card, cards, padding_idx=0)
            + self.attack(attack)
            + self.option_zone(option_zone)
            + self.option_floats(batch["option_floats"] * self.keep_option_floats)
            + self.target(_gather_many(encoded, target))
        )
        paired = torch.cat([options, summary.unsqueeze(1).expand_as(options)], dim=-1)
        logits = self.score(paired).squeeze(-1).masked_fill(~batch["option_mask"], float("-inf"))
        return Output(logits=logits, value=self.value(summary).squeeze(-1))

    def checkpoint(self) -> dict:
        """The sizes, the weights and the names of the embedding rows."""
        return {"config": asdict(self.config), "state": self.state_dict(), "vocab": current_vocab()}

    @classmethod
    def from_checkpoint(cls, checkpoint: dict) -> "PolicyValueNet":
        """The network of a checkpoint, its embedding rows moved to the current vocabularies."""
        net = cls(NetConfig(**checkpoint["config"]))
        net.load_state_dict(adapt_state(checkpoint["state"], checkpoint.get("vocab"), net.state_dict()))
        return net


# ---------------------------------------------------------------------------- loading older checkpoints

# The embedding tables whose rows are names, by the vocabulary that names them.
_TABLES = {
    "card.weight": "cards",
    "base.weight": "cards",
    "zone_card.weight": "cards",
    "attack.weight": "attacks",
    "source.weight": "sources",
    "energy.weight": "energy_cards",
    "decision_kind.weight": "decision_kinds",
    "option_kind.weight": "option_kinds",
    "zone.weight": "zones",
    "option_zone.weight": "option_zones",
}


# Linear layers whose inputs may grow at the end (the computed features were added this way).
_GROWING_INPUTS = ("token_floats.weight", "option_floats.weight")


def current_vocab() -> dict[str, list[str]]:
    return {name: names(vocabulary) for name, vocabulary in VOCABULARIES.items()}


def adapt_state(state: dict, vocab: dict[str, list[str]] | None, fresh: dict) -> dict:
    """`state`, saved with the vocabularies `vocab`, as weights for the current vocabularies.

    Each row of a table goes to the index of its name. Names the saved network didn't know keep their
    row of `fresh` (a new network's weights); names the current vocabularies dropped are left out.
    A checkpoint without `vocab` predates data/vocab.json: its vocabularies were the first names of the
    current ones (they only grow at the end), and two of its layers had another form (`_upgrade_layers`).
    Numbers added at the end of a token's or an option's inputs get zero weights: the loaded network
    computes what it did and learns to use them in training.
    """
    state = _upgrade_layers(dict(state))
    # The attribute projection stores one row per input, unlike the linear layers below.
    if "attributes.weight" in state and "attributes.weight" in fresh:
        weights = state["attributes.weight"]
        missing = fresh["attributes.weight"].shape[0] - weights.shape[0]
        if missing > 0:
            state["attributes.weight"] = nn.functional.pad(weights, (0, 0, 0, missing))
    # On the original computed-features branch there were no turn flags between
    # the base fields and the damage/Energy columns. Keep the latter aligned.
    floats = state["token_floats.weight"]
    if floats.shape[1] == TOKEN_FLOATS - len(SLOT_FLAGS):
        before, after = floats[:, :LEGACY_TOKEN_FLOATS], floats[:, LEGACY_TOKEN_FLOATS:]
        state["token_floats.weight"] = torch.cat([nn.functional.pad(before, (0, len(SLOT_FLAGS))), after], dim=1)
    for name in _GROWING_INPUTS:  # inputs added since: their columns start at 0, so they change nothing
        missing = fresh[name].shape[1] - state[name].shape[1]
        if missing > 0:
            state[name] = torch.cat([state[name], state[name].new_zeros(state[name].shape[0], missing)], dim=1)
    if vocab is None:
        vocab = {}
        for table, name in _TABLES.items():
            rows = state[table].shape[0] - 1
            if rows > len(VOCABULARIES[name]):
                raise ValueError(f"{table} has {rows} rows, more than the {len(VOCABULARIES[name])} names of {name}")
            vocab[name] = names(VOCABULARIES[name])[:rows]
    for table, name in _TABLES.items():
        saved, target = vocab[name], VOCABULARIES[name]
        if saved == names(target):
            continue
        old, rows = state[table], fresh[table].clone()
        rows[0] = old[0]
        for index, entry in enumerate(saved, start=1):
            if entry in target:
                rows[target[entry]] = old[index]
        state[table] = rows
    return state


def _upgrade_layers(state: dict) -> dict:
    """Before data/vocab.json, zone counts and attached Energy went through linear layers.

    `zone_counts` read [count / 4 of each card, total / 20]: its column for a card becomes that card's
    row of `zone_card`, its last column and bias become `zone_total`. `token_floats` read the attached
    Energy counts after its first 4 inputs: those columns become the rows of `energy`. The network
    computes exactly what it did.
    """
    if "zone_counts.weight" not in state:
        return state
    weight, bias = state.pop("zone_counts.weight"), state.pop("zone_counts.bias")
    padding = weight.new_zeros(1, weight.shape[0])
    state["zone_card.weight"] = torch.cat([padding, weight[:, :-1].T])
    state["zone_total.weight"] = weight[:, -1:].clone()
    state["zone_total.bias"] = bias
    floats = state["token_floats.weight"]
    old_layout = state["zone.weight"].shape[0] <= ZONES["deck_top"]
    energy_cards = floats.shape[1] - (LEGACY_TOKEN_FLOATS if old_layout else BASE_TOKEN_FLOATS)
    state["energy.weight"] = torch.cat([padding, floats[:, 4 : 4 + energy_cards].T])
    state["token_floats.weight"] = torch.cat([floats[:, :4], floats[:, 4 + energy_cards :]], dim=1)
    return state


def _uniform(parameter: torch.Tensor, fan_in: int, *, padding_row: bool = False) -> None:
    """The initialisation of nn.Linear for `fan_in` inputs. An embedding's row 0 ("none") stays zero."""
    bound = 1 / math.sqrt(fan_in)
    with torch.no_grad():
        parameter.uniform_(-bound, bound)
        if padding_row:
            parameter[0] = 0


def _gather(encoded: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """encoded[b, index[b]] for each row b: (B, S, W), (B,) -> (B, W)."""
    return encoded[torch.arange(encoded.shape[0], device=encoded.device), index]


def _gather_many(encoded: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """encoded[b, index[b, o]]: (B, S, W), (B, O) -> (B, O, W)."""
    return torch.gather(encoded, 1, index.unsqueeze(-1).expand(-1, -1, encoded.shape[-1]))


def to_tensors(batch: Batch, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(getattr(batch, name)).to(device) for name in Batch.__slots__}


def parameter_count(net: nn.Module) -> int:
    return sum(parameter.numel() for parameter in net.parameters())
