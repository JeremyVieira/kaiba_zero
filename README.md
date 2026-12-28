# kaiba_zero

kaiba_zero: a Yu-Gi-Oh! deck builder + duelist agent that trains on
the **real OCG engine** (`ocgcore.dll`), never a simulated ruleset.

## What it does

- **Plays duels** against the real engine using a PyTorch actor-critic policy
- **Trains via PPO** with self-play, random, and pass opponents
- **Optimizes decks** by hill-climbing on real-duel fitness
- **Evaluates** against pinned development and held-out decks with statistical
  confidence intervals
- **Persists** checkpoints, run manifests, and metrics so training can be
  interrupted and resumed

## Quick start

```powershell
# Run a single duel (Elfnote vs raw card IDs)
python -m kaiba_zero duel --deck-file decks/elfnote.ydk --opponent <40 card IDs> --games 8

# Train a PPO policy (self-play + random + pass opponents)
python -m kaiba_zero train --deck-file decks/elfnote.ydk --iterations 50 --checkpoint runs/my-run.pt

# Resume an interrupted run
python -m kaiba_zero train --deck-file decks/elfnote.ydk --iterations 50 `
    --resume runs/my-run.pt --checkpoint runs/my-run.pt

# Evaluate a checkpoint against the development deck
python -m kaiba_zero development-evaluate `
    --experiment-file decks/baseline-ppo-2026-12.json `
    --checkpoint runs/my-run.pt --report runs/eval.json

# Run the test suite
python -m pytest tests/
```

## Engine setup

The real OCG engine binaries (`ocgcore.dll`, `cards.cdb`) are not committed to git.
Place them in `ygopro/` before running any command:

```
ygopro/
  ocgcore.dll
  cards.cdb
  script/          # Lua scripts (optional, for full engine support)
```

Without `ocgcore.dll`, `python -m kaiba_zero` will fail to initialize the engine bridge.

## Core ideas

| Idea | What it means |
|------|---------------|
| Real engine only | Every duel runs through `ocgcore.dll` — summons, chains, effects, damage, win conditions. No stub ruleset. |
| Hidden information | The agent doesn't see the opponent's hand, facedown cards, or deck order — only public state. |
| Policy + deck builder are separate | The policy learns to play a fixed deck; the deck builder learns to build a deck for a fixed policy. They train in alternating rounds, never jointly. |
| Held-out decks are sacred | Invoked and Phantom Knights are evaluation-only. Never tune on them. |
| Promotion requires evidence | A challenger is promoted only when its paired 95% CI vs the incumbent is wholly above zero on held-out decks. |

## Project structure

```
kaiba_zero/          # Python package (policy, trainer, engine, CLI)
  agent/             # Policy network, neural policy adapter, PPO trainer
  engine/            # ocgcore.dll bridge, state encoding, action space
  cli.py             # CLI entry point
  cli_commands/      # Individual commands (duel, train, evaluate, etc.)
  deck.py            # Deck model + .ydk I/O
  format.py          # Dated restriction lists
  optimizer.py       # Deck hill-climbing
  experiment.py      # Versioned experiment configs
  evaluate.py        # Checkpoint comparison
  ...                # (metrics, heldout, fixed_suite, etc.)
decks/               # Checked-in YDK deck files + pool manifest
formats/             # Dated TCG restriction snapshots
ygopro/              # ocgcore.dll, cards.cdb, Lua scripts (not committed to git)
runs/                # Training outputs (checkpoints, metrics, charts) — gitignored
tests/               # 234 tests
```

## Key commands

| Command | Purpose |
|---------|---------|
| `duel` | Play N games between two decks/policies |
| `train` | PPO training with resumable checkpoints |
| `benchmark` | Compare two policies across opponents |
| `development-evaluate` | Evaluate a checkpoint on the Blitzclique dev deck |
| `league-evaluate` | Held-out promotion evaluation (Invoked + Phantom Knights) |
| `fixed-evaluate` / `fixed-compare` | Deterministic suite vs random/pass/frozen baselines |
| `optimize` | Hill-climb a deck by real-duel fitness |
| `loop` | Alternate policy training and deck optimization |
| `distill` | Distill bounded-search decisions into a student policy |
| `chart` | Render a training metrics PNG from a JSONL log |
| `heldout-create` | Create a versioned held-out deck manifest |

See `python -m kaiba_zero --help` for the full list.

## Testing

```powershell
python -m pytest tests/
```

## Roadmap

See [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) for milestones, the delivery order,
and the non-negotiable invariants (real-engine authority, hidden-information
masking, separate policy/deck loops, held-out protection).

## Publishing

This project is not yet on GitHub. To publish: `git init`, add a `LICENSE`, and
commit. Training outputs under `runs/`, the virtual environment `.venv/`, and the
large binaries in `ygopro/` are already gitignored.
