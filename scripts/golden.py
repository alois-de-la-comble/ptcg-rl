"""Golden replays: recorded games that must replay identically (see tests/golden/README.md).

    uv run python scripts/golden.py check              # every recorded game, on every core (~2 min)
    uv run python scripts/golden.py check --quick      # the subset pytest replays
    uv run python scripts/golden.py show greedy-mirror 7 > before.txt   # every decision of one game
    uv run python scripts/golden.py record             # overwrite the recording, in a commit of its own
"""

import sys

from ptcg_rl.golden import main

if __name__ == "__main__":
    sys.exit(main())
