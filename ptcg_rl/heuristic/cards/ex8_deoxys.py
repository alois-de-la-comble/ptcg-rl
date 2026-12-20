"""EX Deoxys."""

from .. import forward, registry


@registry.effect("Slugma", "Collect")
def collect(position, attacking, defending):
    forward.draw_unknown(attacking, 1)


@registry.power("Smooth Over", activated=True)
def smooth_over(position, side):
    # The next draw only changes the profile's known-top value. Try its best
    # candidate here. The actual search is scored over every legal card.
    candidates = [name for name, count in side.deck_pool.items() if count > 0]
    if candidates:
        side.deck_top = (max(candidates, key=lambda name: side.profile.card_value(name, side, position)),)
    return [position]


@registry.choice("search", "Smooth Over")
def arrange_top(position, decision, option, evaluate, ending_value):
    outcome = position.copy()
    outcome.me.deck_top = (option["card"],)
    return [outcome]


@registry.choice("choose_card", "Knock Over")
def remove_stadium(position, decision, option, evaluate, ending_value):
    outcome = position.copy()
    outcome.side(outcome.stadium_owner).discard.append(outcome.stadium)
    outcome.stadium = outcome.stadium_owner = None
    return [outcome]


registry.PRINTED_DAMAGE_ONLY["Magcargo", "Knock Over"] = "Resolve the optional Stadium discard at the live decision."
