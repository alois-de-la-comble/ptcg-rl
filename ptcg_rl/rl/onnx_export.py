"""Export and check desktop inference without changing the trainable network."""

from pathlib import Path

import numpy as np
import torch

from ptcg_rl.engine import Game, observe

from .encode import Batch, collate, encode
from .network import PolicyValueNet, to_tensors
from .onnx_policy import open_graph, predict


class _ForPlay(torch.nn.Module):
    """Expose the two tensors of Output, keeping the real forward pass."""

    def __init__(self, net: PolicyValueNet):
        super().__init__()
        self.net = net

    def forward(self, batch):
        output = self.net(batch)
        return output.logits, output.value


def _examples() -> tuple[Batch, Batch, Batch]:
    # The opening deal has no Pokémon in play. Trace on a larger position, so neither
    # dynamic dimension specializes to 1. Also exercise both masks with extra padding.
    game = Game(seed=42)
    opening = encode(observe(game, game.pending.player))
    while not game.done:
        item = encode(observe(game, game.pending.player))
        if len(item.token_ints) > 1 and item.options > opening.options:
            padded = collate([opening, item])
            return collate([item]), collate([opening]), Batch(*(getattr(padded, n)[:1] for n in Batch.__slots__))
        game.step(0)
    raise RuntimeError("No position with multiple Pokémon and options for ONNX export")


@torch.inference_mode()
def check_graph(net: PolicyValueNet, path: Path) -> None:
    session = open_graph(path.read_bytes())
    for batch in _examples():
        reference = net(to_tensors(batch))
        logits, value = predict(session, batch)
        if not np.isfinite(logits[batch.option_mask]).all() or not np.isfinite(value).all():
            raise ValueError("ONNX model returned non-finite legal logits or values")
        # Absolute FP32 budget, about twice the largest logit drift measured on mirror-v1.
        for actual, expected in ((logits, reference.logits), (value, reference.value)):
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-4, rtol=0, equal_nan=False)
        if not np.isneginf(logits[~batch.option_mask]).all():
            raise ValueError("ONNX model scores padded options")


def export_graph(net: PolicyValueNet, path: Path) -> None:
    """One position per call. The number of Pokémon and legal moves can change every turn."""
    net.eval()
    example, _, _ = _examples()
    shapes = {
        name: {1: torch.export.Dim.DYNAMIC} if name.startswith(("token_", "option_")) else {}
        for name in Batch.__slots__
    }
    program = torch.onnx.export(
        _ForPlay(net).eval(),
        kwargs={"batch": to_tensors(example)},
        input_names=list(Batch.__slots__),
        output_names=["logits", "value"],
        dynamic_shapes={"batch": shapes},
        dynamo=True,
    )
    # PyTorch embeds absolute paths from the export machine in per-node stack traces.
    for scope in (program.model.graph, *program.model.functions.values()):
        for node in scope.all_nodes():
            node.metadata_props.pop("pkg.torch.onnx.stack_trace", None)
    program.save(path, external_data=False)
    check_graph(net, path)
