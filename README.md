<div align="center">

# Teaching an AI to play Pokémon TCG

**English** / [Français](README.fr.md)

**Play the Pokémon Trading Card Game in your browser against an AI that learns by playing,<br>and help it find the decks nobody has thought of yet.**

<a href="https://alois-de-la-comble.github.io/ptcg-rl/"><img alt="Read the docs" src="https://img.shields.io/badge/Read_the_docs-%E2%86%92-ffcb05?style=for-the-badge&labelColor=3c5aa6&logo=bookstack&logoColor=white" height="40"></a>

[Walkthrough](https://alois-de-la-comble.github.io/ptcg-rl/walkthrough.html) · [How the AI learns](https://alois-de-la-comble.github.io/ptcg-rl/ppo.html) · [Model zoo](#model-zoo) · [Archived bank experiments](docs/bank/README.md) · [What's next](#whats-next) · [Contribute](#contributing)

</div>

![A game of the Absolutions mirror in the browser: the board on the left, your choices on the right](docs/images/play.jpg)

## Why this project

**For players**, play anytime against a challenging opponent, discover new ways of playing with your robotic opponent.

**For builders**, it is a real problem to learn on. Pokémon TCG has hidden information, luck, long-term planning and hundreds of card effects. Building an AI for it touches machine learning (reinforcement learning, neural networks, search) and software engineering (rules engine, web app, training pipeline). There is a lot left to do, from [new decks to new formats](#whats-next), so don't hesitate to contribute or to propose a direction of your own :D

**The end goal** is to discover new decks, and a new way to improve as a Pokémon TCG player: an AI that finds the strong lines and the strong lists, then explains them to you while you play.

## Features

- 🎮 **An immersive interface, quick to play.** The real card images on a full board, the opponent's moves replayed one by one (pause with Space, skip with Esc). You can play a lot of games in very little time.
- 🧓 **Professor Oak's advice.** When you play against a trained model, it judges each of your moves. If it thinks a move is a mistake, Professor Oak steps in, tells you what the model would have played, and lets you take your move back. You can take back as many moves as you like, so you can replay a turn until you understand it.
- 🧪 **A playground for machine learning ideas.** A faithful simulator of the 2007 rules, tested card by card, where every player (a random one, a hand-written heuristic, a neural network, you) plays through the same interface and sees only what a player at the table sees. Plug in a new network, a new reward or a new training method, and measure it against the others in a match.
- 🤖 **Trained models, ready to play.** Pick a model from the [zoo](#model-zoo) in the Opponent menu. Releases include the models. When running from source, the game downloads each one on first use. Trained a better one? [Publishing it](docs/publishing-models.md) takes three commands, and puts your name next to it.

## Play without installing Python

[Download the latest release](https://github.com/alois-de-la-comble/ptcg-rl/releases/latest) for Windows x64, macOS Apple Silicon, or Linux x64 or ARM64. Extract the entire archive, then open `ptcg-play.app` on macOS, `ptcg-play.exe` on Windows or `ptcg-play` on Linux.

The game opens in your default browser. To play a trained model, select it under **Opponent** and click **New game**. Click **Quit** to stop the app. If you close the last tab, you have 30 seconds to reopen it before the game ends.

## Play from source in three commands

You need [uv](https://docs.astral.sh/uv/), which installs Python and everything else:

```bash
git clone https://github.com/alois-de-la-comble/ptcg-rl.git && cd ptcg-rl
uv sync
uv run python scripts/play.py
```

The game opens automatically at http://127.0.0.1:8000 by default. Add `--port 0` to use a free port or `--no-browser` to skip opening the browser. Press Ctrl+C in the terminal to stop the server. The card images download during your first game; after that, the page works offline.

To share the game with players who don't have Python, [build a Windows, macOS or Linux archive with the trained models](docs/build-play.md).

## Five puzzles from a checkpoint

The first command mines an Absolutions mirror pack and opens the game. The second reopens the saved pack without computation. Use `--no-play` to generate only, `--seed` to change the games and `--out` to keep multiple packs.

```bash
uv run create puzzles --checkpoint runs/ppo/latest.pt
uv run python scripts/play.py --puzzles runs/puzzles.json
```

Professor Oak compares all legal moves by **Q**, the mean result over 128 games per move (`--rollouts`), with paired hidden deals and the network in both seats. Wins score +1, losses −1 and draws 0. Oak also names the policy favourite if it differs. Only the first answer counts towards the score in this tab.

The miner excludes the seeds of all 15 evaluation puzzles. In each game it selects the decision with the largest gap between the best successor V and the policy-weighted mean V. It then plays out every move and requires a Q lead over the runner-up greater than 0.15, the evaluation set’s tolerance. The 128 simulations also follow that protocol. The limits of 2 to 5 distinct move labels and 3 batches of 10 games are uncalibrated practical choices. Estimates depend on the model and sampling luck.

## Model zoo

A model is taught to play a set of **matchups**, a matchup being one deck against another. It only plays the matchups it was trained on, and the browser offers it only for those. Today there is one matchup: the **Absolutions mirror**, [Tom Roos's Absolutions deck](https://www.ptcglegends.com/tournaments/2007_WORLDS/masters/Tom%20Roos-FI) from the 2007 World Championships against itself, the same 60 cards on both sides.

The models below are the ones listed in [`data/models.json`](data/models.json):

<!-- model-zoo:start -->
| Model | Author | Matchups (deck vs. opponent) | Notes |
|---|---|---|---|
| [`alois-destiny-mirror-v1`](https://huggingface.co/aloisDeLaComble/ptcg-rl-models/tree/787f3adb4bc029fafa34fd7551db969488871733/alois-destiny-mirror-v1) | [aloisDeLaComble](https://huggingface.co/aloisDeLaComble) | Absolutions vs. Absolutions | First try: PPO 5,450 iterations from the greedy clone with 2 reduce LR on plateau manually; 83% against greedy over 2,000 games |
<!-- model-zoo:end -->

These opponents need no download and play every deck: `random`, which picks a legal move at random, and `greedy`, the **heuristic**, a player written by hand with a Pokémon TCG player. The first bar for a trained model is to beat `greedy` more than 60 % of the time: `alois-destiny-mirror-v1` beats it 83 % of the time.

## What's next

### Objective 1: find a secret deck for the 2007 format

1. **Implement the decks of [Worlds 2007](https://www.ptcglegends.com/tournaments/2007_WORLDS/masters)**, one by one: the cards and their tests, then the heuristic for the new deck. Then train one model on all the matchups at once, and check that it stays as strong on each as a model trained on that matchup alone.
2. **Implement decks built around promising cards** that were legal in 2007 but absent from the Worlds 2007 lists: the raw material for a secret deck.
3. **Set up a learning algorithm for deck building.** Genetic algorithms? Something else? A review of the literature is part of the work.

### Objective 2: support more formats

1. **Separate the rules and the decks by format.** Today the engine follows the 2007 rules; each format should bring its own rules and card pool.
2. **Implement matchups of specific formats**, so that players of other eras get a training partner too.

### Objective 3: improve what exists

- **Machine learning research.** Give the network the numbers a player computes at a glance, compare agents fairly by replaying each deal with the seats swapped, try tree search. The [RL memo](docs/rl-memo.md) lists the measurements so far and the open ideas.
- **User experience.** Make the interface more helpful without making it more complex.
- **Engineering.** Refactor the code, make the engine and the training faster.
- **Documentation.** Help people learn better: if something was hard to understand, it is a bug too.

### Help improve PTCG Play

The [portable build](docs/build-play.md) bundles Python, the game and the trained models with PyInstaller.
The portable game runs models on CPU with ONNX Runtime. Training and playing from source still use PyTorch.
Try a trusted checkpoint directly with `uv run python scripts/play.py --agent policy:checkpoint=runs/ppo1/latest.pt`.
Use the `export` group when [publishing a model](docs/publishing-models.md).

- [ ] **Measure what takes up space on Windows and Linux.** Follow the [build guide](docs/build-play.md) and report compressed and extracted sizes, the largest libraries and the size of the model files.
- [ ] **Try a dedicated window with pywebview.** Reuse the [local server](ptcg_rl/web/server.py) and the existing interface. Keep the [browser launcher](scripts/play.py) as a fallback. Check that reloading preserves the game and that closing the window or choosing **Quit** stops the server.
- [ ] **Benchmark other CPUs.** Compare latency and top moves in PyTorch and ONNX Runtime on the same positions. Vary the number of legal options and report thread counts.
- [ ] **Test a signed installer on one platform.** Document installation, upgrades and removal on a machine without Python. Check that a player can still play a trained opponent offline and recover from an interrupted update.
- [ ] **Measure the cost of updates.** For a release that changes only the model, compare downloading the full archive with fetching just the updated model files. Report bytes transferred and peak disk usage. Check how the game handles an incompatible model or a failed integrity check.

Share the commit, OS, CPU architecture, reproduction steps and results in an issue or pull request. A comparison that supports keeping the current approach is useful too.

## Contributing

This project grows with the people who play it and the people who build it, and every kind of help counts:

- **Play, and report what feels wrong.** A rules bug is one click away from a test: use Export in the browser and attach the file to an issue.
- **Pick up a piece of the roadmap** above: a deck from Worlds 2007, a format, an ML idea, a UX fix.
- **Try [a desktop experiment](#help-improve-ptcg-play).** A size report for your platform is a good place to start.
- **Train and share a model**, and see it in the zoo.
- **Propose a new direction.** The roadmap is not closed: open an issue with your idea.

Open an issue to discuss, or a pull request directly. The [docs](https://alois-de-la-comble.github.io/ptcg-rl/) explain how the engine, the agents and the training work, and `uv run pytest` runs the tests before you send code.

## Acknowledgments

- [**PTCG Legends**](https://www.ptcglegends.com) for the decklists of past tournaments, Worlds 2007 included, and its rules by era. This website also sparked back the passion of retro for me, allowing me to access to a lot of decks I didn't know of !
- [**Pokémon TCG API**](https://pokemontcg.io) for the card data and the card images.
- [**PokéGym**](https://compendium.pokegym.net) for its compendium of rulings, which the engine follows (see [rulings](docs/rulings.md)). I spent so much time on this in the last years !
- [**Hugging Face**](https://huggingface.co) for hosting the shared models.
- **Tom Roos**, whose Absolutions deck is the first matchup the AI learned.
- [PyTorch](https://pytorch.org) and [uv](https://docs.astral.sh/uv/), on which everything runs.

---

<sub>This is an unofficial fan project for research and teaching. It is not affiliated with, endorsed or sponsored by Nintendo, The Pokémon Company, Game Freak or Creatures. Pokémon and the names of the cards are trademarks of their respective owners. The repository holds none of the card artwork: the play page downloads it on your machine.</sub>
