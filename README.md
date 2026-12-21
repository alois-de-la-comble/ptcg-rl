<div align="center">

# Teaching an AI to play Pokémon TCG

**English** / [Français](README.fr.md)

**Play the Pokémon Trading Card Game in your browser against an AI that learns by playing,<br>and help it find the decks nobody has thought of yet.**

<a href="https://alois-de-la-comble.github.io/ptcg-rl/"><img alt="Read the docs" src="https://img.shields.io/badge/Read_the_docs-%E2%86%92-ffcb05?style=for-the-badge&labelColor=3c5aa6&logo=bookstack&logoColor=white" height="40"></a>

[Walkthrough](https://alois-de-la-comble.github.io/ptcg-rl/walkthrough.html) · [How the AI learns](https://alois-de-la-comble.github.io/ptcg-rl/ppo.html) · [Model zoo](#model-zoo) · [What's next](#whats-next) · [Contribute](#contributing)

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

[Download the latest release](https://github.com/alois-de-la-comble/ptcg-rl/releases/latest) for Windows x64, macOS Apple Silicon, or Linux x64 or ARM64. Extract the entire archive and run `ptcg-play.exe` on Windows or `./ptcg-play` from the extracted folder in a terminal on macOS and Linux.

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and keep the terminal open while you play. To play a trained model, select it under **Opponent** and click **New game**. Press Ctrl+C in the terminal to stop the server.

## Play from source in three commands

You need [uv](https://docs.astral.sh/uv/), which installs Python and everything else:

```bash
git clone https://github.com/alois-de-la-comble/ptcg-rl.git && cd ptcg-rl
uv sync
uv run python scripts/play.py
```

Then open http://127.0.0.1:8000 in your browser. The card images download during your first game; after that, the page works offline.

To share the game with players who don't have Python, [build a Windows, macOS or Linux archive with the trained models](docs/build-play.md).

## Model zoo

A model is taught to play a set of **matchups**, a matchup being one deck against another. It only plays the matchups it was trained on, and the browser offers it only for those. Today there is one matchup: the **Absolutions mirror**, [Tom Roos's Absolutions deck](https://www.ptcglegends.com/tournaments/2007_WORLDS/masters/Tom%20Roos-FI) from the 2007 World Championships against itself, the same 60 cards on both sides.

The models below are the ones listed in [`data/models.json`](data/models.json):

<!-- model-zoo:start -->
| Model | Author | Matchups (deck vs. opponent) | Notes |
|---|---|---|---|
| [`alois-destiny-mirror-v1`](https://huggingface.co/aloisDeLaComble/ptcg-rl-models/tree/8ca3c1ac0d142f56dab262d6987be354b2892229/alois-destiny-mirror-v1) | [aloisDeLaComble](https://huggingface.co/aloisDeLaComble) | Absolutions vs. Absolutions | First try: PPO 5,450 iterations from the greedy clone with 2 reduce LR on plateau manually; 83% against greedy over 2,000 games |
<!-- model-zoo:end -->

These opponents need no download and play every deck: `random`, which picks a legal move at random, and `greedy`, the **heuristic**, a player written by hand with a Pokémon TCG player. The first bar for a trained model is to beat `greedy` more than 60 % of the time: `alois-destiny-mirror-v1` beats it 83 % of the time.

## Train with a bank of hard positions

`--bank` adds a **bank of hard positions** to PPO training. During self-play, the workers look for decisions where the policy disagrees with its own value head. They play each option of those decisions to the end of the game many times, reshuffling the cards the player cannot see. When another option is clearly better than the policy's choice, the position goes into the bank. Training then restarts some games from bank positions and adds a training row for each option it measured, until the policy plays a good move there.

These rows follow PPO's rules. Each one pulls as hard as one self-play row: `--bank-weight` counts in self-play rows, 1 by default. The update also stops its epochs when the policy at the bank's positions moves more than `target_kl`, and `metrics.jsonl` then logs `stopped_by_branch` 1. A first version gave each row the pull of 64 self-play rows and had no such stop, and the policy collapsed. [docs/bank.html](docs/bank.html) explains each step, with a diagram.

The 15 **puzzles** of [`data/puzzles`](data/puzzles) are positions the current model gets wrong; they are scored at every evaluation and never go into the bank.

To continue an existing run with the bank, and to compare it with the same run without it:

1. Start each new run in its own folder, with a copy of the old run's last checkpoint. `--resume` only needs `latest.pt`: it holds the weights, Adam's state, the snapshots and the iteration. The old folder is not touched.

   ```bash
   mkdir -p runs/bank-1 runs/control-1
   cp runs/<old-run>/latest.pt runs/bank-1/
   cp runs/<old-run>/latest.pt runs/control-1/
   ```

2. `--resume` does not bring back the old run's options: they come from the command line. Print the checkpoint's iteration and options, and repeat on the command line the ones that differ from the defaults, the learning rate first: without `--learning-rate`, the default one replaces the run's.

   ```bash
   uv run python -c "import torch; c = torch.load('runs/<old-run>/latest.pt', weights_only=False); print(c['iteration']); print(c['train_config'])"
   ```

3. Run the bank, then the control, one after the other so that their timings compare. `--iterations` is the total count, not the number of new iterations: for 1,000 more from a checkpoint at iteration 5,450, give 6,450.

   ```bash
   uv run python scripts/train.py --run runs/bank-1 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank 2>&1 | tee -a runs/bank-1.log
   ```

   ```bash
   uv run python scripts/train.py --run runs/control-1 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 2>&1 | tee -a runs/control-1.log
   ```

Each iteration line ends with the bank: its size, the positions added (`+`) and retired as solved (`s`) or too old (`a`), the candidates verified and accepted, and for the rejected ones whether the policy or the value head was right. Then the bank rows of the update, their clip fraction and their KL, with `stopped` when they stopped the update's epochs. Each evaluation also scores the puzzles. To compare the two runs' checkpoints on the puzzles:

```bash
uv run python scripts/puzzles.py --checkpoint runs/bank-1/latest.pt --checkpoint runs/control-1/latest.pt --details
```

### Start a bank run again

A bank run that went wrong is not resumed: its `latest.pt` holds the damaged network, and `--resume` would also reload its `bank.jsonl`. Pull the code, then start a new folder from the same checkpoint as the first time, with the same command and the folder's new name:

```bash
git pull && uv sync
mkdir -p runs/bank-2
cp runs/<old-run>/latest.pt runs/bank-2/
uv run python scripts/train.py --run runs/bank-2 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank 2>&1 | tee -a runs/bank-2.log
```

The control doesn't need running again if it went to the end: without `--bank`, the update is the same as before.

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

## Contributing

This project grows with the people who play it and the people who build it, and every kind of help counts:

- **Play, and report what feels wrong.** A rules bug is one click away from a test: use Export in the browser and attach the file to an issue.
- **Pick up a piece of the roadmap** above: a deck from Worlds 2007, a format, an ML idea, a UX fix.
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
