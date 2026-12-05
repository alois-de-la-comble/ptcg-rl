"""The policy/value network: a small transformer over the tokens of an observation, which scores each option.

1. Each Pokémon token is the sum of embeddings of its integer fields (card, Basic at the bottom of the
   stack, zone, owner, position) and a projection of its numbers. Each zone token is the embedding of
   its zone and owner plus a projection of its card counts.
2. A summary token is put first: the global numbers plus the decision's kind and source. The
   sequence is [summary, zone tokens, Pokémon tokens].
3. A transformer encoder lets every token look at every other one.
4. The Pokémon a decision is about (`subject`) is added to the summary after encoding.
5. Each option is the sum of embeddings of its kind, card, attack and zone, a projection of its
   numbers, and the encoded token its target points to. An MLP scores it against the summary.
   Options that don't exist get a score of -inf, so the softmax is over legal options only.
6. The value head reads the summary and predicts the outcome for the viewer, in [-1, 1].

Card embeddings are shared between tokens and options, so "Absol ex on my Bench" and "Bench Absol ex"
start from the same vector.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .encode import GLOBALS, OPTION_FLOATS, TOKEN_FLOATS, ZONE_FLOATS, ZONE_TOKENS, Batch
from .vocab import ATTACKS, CARDS, DECISION_KINDS, MAX_BENCH, OPTION_KINDS, OPTION_ZONES, SOURCES, ZONES


@dataclass(frozen=True)
class NetConfig:
    # About 0.7M parameters. Inference cost grows with width² × layers × tokens, and collection runs
    # the network at every decision, so start small.
    width: int = 128
    layers: int = 3
    heads: int = 4
    feedforward: int = 4  # feed-forward width, as a multiple of `width`
    dropout: float = 0.0  # PPO generally does without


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
        self.zone_counts = nn.Linear(ZONE_FLOATS, width)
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

    def forward(self, batch: dict[str, torch.Tensor]) -> Output:
        """`batch` holds the arrays of an encode.Batch as tensors (see `to_tensors`)."""
        card, base, zone, owner, position = batch["token_ints"].unbind(-1)
        pokemon = (
            self.card(card)
            + self.base(base)
            + self.zone(zone)
            + self.owner(owner)
            + self.position(position)
            + self.token_floats(batch["token_floats"])
        )
        decision_kind, source, subject = batch["decision"].unbind(-1)
        summary = self.globals(batch["globals"]) + self.decision_kind(decision_kind) + self.source(source)
        zones = self.zone_counts(batch["zones"]) + self.zone(self.zone_ids) + self.owner(self.zone_owners)
        sequence = torch.cat([summary.unsqueeze(1), zones, pokemon], dim=1)  # (B, 1 + Z + T, W)
        size, always = sequence.shape[0], 1 + zones.shape[1]
        keep = torch.cat([torch.ones(size, always, dtype=torch.bool, device=sequence.device), batch["token_mask"]], dim=1)
        encoded = self.norm(self.encoder(sequence, src_key_padding_mask=~keep))

        summary = encoded[:, 0] + self.subject(_gather(encoded, subject))  # pointer 0 reads the summary itself
        option_kind, option_card, attack, option_zone, target = batch["option_ints"].unbind(-1)
        options = self.option_norm(
            self.option_kind(option_kind)
            + self.card(option_card)
            + self.attack(attack)
            + self.option_zone(option_zone)
            + self.option_floats(batch["option_floats"])
            + self.target(_gather_many(encoded, target))
        )
        paired = torch.cat([options, summary.unsqueeze(1).expand_as(options)], dim=-1)
        logits = self.score(paired).squeeze(-1).masked_fill(~batch["option_mask"], float("-inf"))
        return Output(logits=logits, value=self.value(summary).squeeze(-1))

    def checkpoint(self) -> dict:
        return {"config": asdict(self.config), "state": self.state_dict()}

    @classmethod
    def from_checkpoint(cls, checkpoint: dict) -> "PolicyValueNet":
        net = cls(NetConfig(**checkpoint["config"]))
        net.load_state_dict(checkpoint["state"])
        return net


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
