"""EX Emerald."""

from ...engine.carddb import card_db
from .. import forward, registry


@registry.trainer("Scott", plan=True)
def scott(position, side, evaluate):
    wanted = [
        name for name, count in side.deck_pool.items()
        if count and (card_db()[name].is_supporter or card_db()[name].is_stadium)
    ]
    return [(1.0, [forward.search_best(position, side.index, wanted, 3, evaluate)])]
