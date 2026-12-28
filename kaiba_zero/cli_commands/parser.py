"""Argument parser construction for the Yu-Gi-Oh AI CLI."""
from __future__ import annotations

import argparse

from ..agent.trainer import OpponentPool
from .distillation import cmd_distill, cmd_distill_evaluate
from .evaluation import (
    cmd_benchmark, cmd_development_compare, cmd_development_evaluate, cmd_duel,
    cmd_heldout_create, cmd_league_evaluate, cmd_search_benchmark,
    cmd_fixed_evaluate, cmd_fixed_compare,
)
from .tools import cmd_chart, cmd_loop, cmd_optimize
from .training import cmd_baseline_preflight, cmd_league_preflight, cmd_train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kaiba_zero")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--deck-file", type=str, default=None,
                        help="path to a .ydk file (overrides --deck)")
        sp.add_argument("--deck", nargs="*", type=int, default=None,
                        help="raw card id list for the main deck")
        sp.add_argument("--format-file", type=str, default=None,
                        help="dated format JSON used for deck legality checks")
        sp.add_argument("--seed", type=int, default=0)

    sp = sub.add_parser("duel")
    add_common(sp)
    sp.add_argument("--opponent-file", type=str, default=None,
                    help="path to a .ydk file for the opponent")
    sp.add_argument("--opponent", nargs="*", type=int, default=None)
    sp.add_argument("--games", type=int, default=4)
    sp.set_defaults(fn="cmd_duel")

    sp = sub.add_parser("benchmark")
    add_common(sp)
    sp.add_argument("--opponent-file", type=str, default=None,
                    help="path to a .ydk file for the opponent")
    sp.add_argument("--opponent", nargs="*", type=int, default=None)
    sp.add_argument("--opponent-files", nargs="+", default=None,
                    help="benchmark against each .ydk file in this list")
    sp.add_argument("--policy-a", type=str, default="pass",
                    help="pass, random, or a checkpoint path for deck A")
    sp.add_argument("--policy-b", type=str, default="pass",
                    help="pass, random, or a checkpoint path for deck B")
    sp.add_argument("--games", type=int, default=20)
    sp.set_defaults(fn="cmd_benchmark")

    sp = sub.add_parser("development-evaluate")
    sp.add_argument("--experiment-file", required=True)
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--games", type=int, default=20)
    sp.add_argument(
        "--opponent-policies", default="pass,random",
        help="comma-separated baseline opponent policies")
    sp.add_argument("--report", required=True)
    sp.set_defaults(fn="cmd_development_evaluate")

    sp = sub.add_parser("development-compare")
    sp.add_argument(
        "--candidate-report", required=True, nargs="+",
        help="one or more candidate development reports")
    sp.add_argument(
        "--reference-report", required=True, nargs="+",
        help="one or more reference development reports")
    sp.add_argument("--report", required=True)
    sp.set_defaults(fn="cmd_development_compare")

    sp = sub.add_parser("search-benchmark")
    add_common(sp)
    heldout_group = sp.add_mutually_exclusive_group(required=True)
    heldout_group.add_argument("--heldout-files", nargs="+",
                               help="held-out .ydk decks to evaluate")
    heldout_group.add_argument("--heldout-manifest",
                               help="versioned held-out suite manifest")
    sp.add_argument("--checkpoint", type=str, required=True,
                    help="trained policy checkpoint to compare")
    sp.add_argument("--games", type=int, default=20,
                    help="matched games per held-out deck")
    sp.add_argument("--top-k", type=int, default=3,
                    help="bounded-search root candidates")
    sp.add_argument("--prompt-budget", type=int, default=2,
                    help="additional policy prompts before value cutoff")
    sp.add_argument("--rollout-samples", type=int, default=1,
                    help="stochastic rollouts per bounded-search candidate (1 = deterministic greedy)")
    sp.add_argument("--stochastic-rollouts", action="store_true",
                    help="sample rollout actions instead of acting greedily during search rollouts")
    sp.add_argument("--opponent-policy", choices=("pass", "random"),
                    default="pass",
                    help="fixed opponent behavior used in both comparisons")
    sp.add_argument("--max-messages", type=int, default=200_000,
                    help="engine message cap per game (prevents long random-opponent duels)")
    sp.add_argument("--report", help="optional JSON evaluation report output")
    sp.set_defaults(fn="cmd_search_benchmark")

    sp = sub.add_parser("fixed-evaluate")
    sp.add_argument("--experiment-file", required=True)
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--frozen-baseline", default=None,
                    help="optional compatible frozen baseline checkpoint")
    sp.add_argument("--games-per-matchup", type=int, default=20,
                    help="even number of games per opponent/deck matchup")
    sp.add_argument("--seed", type=int, default=None,
                    help="override the experiment evaluation seed")
    sp.add_argument("--max-messages", type=int, default=200_000,
                    help="engine message cap per game")
    sp.add_argument("--report", required=True)
    sp.set_defaults(fn="cmd_fixed_evaluate")

    sp = sub.add_parser("fixed-compare")
    sp.add_argument("--experiment-file", required=True)
    sp.add_argument("--candidate", required=True)
    sp.add_argument("--reference", required=True)
    sp.add_argument("--frozen-baseline", default=None,
                    help="optional compatible frozen baseline checkpoint")
    sp.add_argument("--games-per-matchup", type=int, default=20)
    sp.add_argument("--seed", type=int, default=None,
                    help="override the experiment evaluation seed")
    sp.add_argument("--max-messages", type=int, default=200_000,
                    help="engine message cap per game")
    sp.add_argument("--report", required=True)
    sp.set_defaults(fn="cmd_fixed_compare")

    sp = sub.add_parser("league-evaluate")
    add_common(sp)
    heldout_group = sp.add_mutually_exclusive_group(required=True)
    heldout_group.add_argument("--heldout-files", nargs="+",
                               help="at least two distinct held-out .ydk decks")
    heldout_group.add_argument("--heldout-manifest",
                               help="versioned held-out suite manifest")
    sp.add_argument("--challenger", type=str, required=True,
                    help="candidate policy checkpoint to evaluate")
    sp.add_argument("--incumbent", type=str, required=True,
                    help="currently promoted policy checkpoint")
    sp.add_argument("--games-per-deck", type=int, default=20,
                    help="matched games per held-out deck (minimum: 2)")
    sp.add_argument("--opponent-policy", choices=("pass", "random"),
                    default="random",
                    help="fixed baseline behavior for both policies")
    sp.add_argument("--report", help="optional JSON evaluation report output")
    sp.set_defaults(fn="cmd_league_evaluate")

    sp = sub.add_parser("distill")
    add_common(sp)
    sp.add_argument("--opponent-file", type=str, default=None,
                    help="opponent .ydk file (overrides --opponent)")
    sp.add_argument("--opponent", nargs="*", type=int, default=None)
    sp.add_argument("--teacher-checkpoint", required=True,
                    help="policy checkpoint used by bounded-search teacher")
    sp.add_argument("--output", required=True,
                    help="student checkpoint output path")
    sp.add_argument("--data-output", default=None,
                    help="optional planner-demonstration output file")
    sp.add_argument("--data-input", default=None,
                    help="reuse an existing planner-demonstration file")
    sp.add_argument("--games", type=int, default=20,
                    help="real-engine duels used to collect demonstrations")
    sp.add_argument("--top-k", type=int, default=3,
                    help="planner candidates per teacher decision")
    sp.add_argument("--prompt-budget", type=int, default=2,
                    help="rollout prompts before value-head cutoff")
    sp.add_argument("--temperature", type=float, default=0.25,
                    help="soft-target temperature for candidate scores")
    sp.add_argument("--opponent-policy", choices=("pass", "random"),
                    default="random")
    sp.add_argument("--epochs", type=int, default=3)
    sp.add_argument("--batch-size", type=int, default=32)
    sp.add_argument("--learning-rate", type=float, default=1e-4)
    sp.add_argument("--value-coefficient", type=float, default=0.5)
    sp.set_defaults(fn="cmd_distill")

    sp = sub.add_parser("distill-evaluate")
    add_common(sp)
    heldout_group = sp.add_mutually_exclusive_group(required=True)
    heldout_group.add_argument("--heldout-files", nargs="+",
                               help="at least two distinct held-out .ydk decks")
    heldout_group.add_argument("--heldout-manifest",
                               help="versioned held-out suite manifest")
    sp.add_argument("--student", required=True,
                    help="distilled student checkpoint")
    sp.add_argument("--teacher", required=True,
                    help="bounded-search teacher checkpoint")
    sp.add_argument("--games-per-deck", type=int, default=20,
                    help="matched games per held-out deck (minimum: 2)")
    sp.add_argument("--opponent-policy", choices=("pass", "random"),
                    default="random")
    sp.add_argument("--top-k", type=int, default=3,
                    help="teacher planner candidates per decision")
    sp.add_argument("--prompt-budget", type=int, default=2,
                    help="teacher rollout prompts before value cutoff")
    sp.add_argument("--report", help="optional JSON evaluation report output")
    sp.set_defaults(fn="cmd_distill_evaluate")

    sp = sub.add_parser("league-preflight")
    sp.add_argument("--experiment-file", required=True)
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--run-manifest", required=True)
    sp.add_argument("--baseline-run-manifest", required=True)
    sp.add_argument("--probe-games", type=int, default=2)
    sp.add_argument("--report", required=True)
    sp.set_defaults(fn="cmd_league_preflight")

    sp = sub.add_parser("baseline-preflight")
    sp.add_argument("--experiment-file", required=True)
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--run-manifest", required=True)
    sp.add_argument("--report", required=True)
    sp.set_defaults(fn="cmd_baseline_preflight")

    sp = sub.add_parser("train")
    add_common(sp)
    sp.add_argument(
        "--experiment-file",
        help="versioned baseline experiment JSON; supplies deck, opponent, seed, and PPO settings",
    )
    sp.add_argument("--iterations", type=int, default=10)
    sp.add_argument(
        "--target-total-updates",
        type=int,
        default=None,
        help=(
            "bounded cumulative update target for this run; may be below the "
            "experiment's configured total to replay a checkpoint range"
        ),
    )
    sp.add_argument("--lr", type=float, default=3e-4)
    sp.add_argument("--rollout-episodes", type=int, default=4,
                    help="real duels collected per PPO update")
    sp.add_argument(
        "--rollout-workers", type=int, default=1,
        help="process workers used to collect each PPO rollout batch")
    sp.add_argument("--opponent-files", nargs="+", default=None,
                    help="additional training opponent decks in .ydk format")
    sp.add_argument(
        "--league-checkpoints", nargs="+", default=None,
        help="previously evaluated policy checkpoints frozen as opponents")
    sp.add_argument(
        "--opponent-policies", nargs="+",
        choices=OpponentPool.POLICIES,
        default=["self-play", "random", "pass"],
        help="opponent behaviors included in the deterministic training pool")
    heldout_group = sp.add_mutually_exclusive_group()
    heldout_group.add_argument(
        "--heldout-files", nargs="+", default=None,
        help="held-out .ydk decks evaluated only after training")
    heldout_group.add_argument(
        "--heldout-manifest",
        help="versioned held-out suite manifest for post-training evaluation")
    sp.add_argument("--eval-games", type=int, default=8,
                    help="games per held-out deck and baseline policy")
    sp.add_argument("--log", type=str, default="runs/train_metrics.jsonl",
                    help="JSONL metrics log path")
    sp.add_argument("--chart", type=str, default="runs/training_chart.png",
                    help="PNG chart output path (rendered after training)")
    sp.add_argument("--checkpoint", type=str, default=None,
                    help="optional path to save resumable policy and optimizer state")
    sp.add_argument("--resume", type=str, default=None,
                    help="resume from a PPO training checkpoint")
    sp.add_argument(
        "--run-manifest",
        type=str,
        default=None,
        help="immutable JSON run manifest output (required with --experiment-file)",
    )
    sp.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="save a resumable checkpoint every N updates (0 disables periodic saves)",
    )
    sp.add_argument(
        "--lr-decay-steps",
        type=int,
        default=None,
        help="optional cosine-annealing LR decay total steps; if set, LR decays over this many PPO updates",
    )
    sp.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="optional fixed seed for NeuralPolicy sampling reproducibility",
    )
    sp.add_argument(
        "--max-messages",
        type=int,
        default=200_000,
        help="engine message cap per game (prevents long random-opponent duels)",
    )
    sp.set_defaults(fn="cmd_train")

    sp = sub.add_parser("heldout-create")
    sp.add_argument("--output", required=True,
                    help="manifest output path")
    sp.add_argument("--format-file", type=str, default=None,
                    help="dated format JSON used for deck legality checks")
    sp.add_argument("--suite", required=True,
                    help="stable held-out suite name")
    sp.add_argument("--version", required=True,
                    help="version identifier for this exact deck set")
    sp.add_argument(
        "--deck-entry", action="append", nargs=3, required=True,
        metavar=("NAME", "ARCHETYPE", "YDK_PATH"),
        help="deck metadata; repeat for each held-out deck")
    sp.set_defaults(fn="cmd_heldout_create")

    sp = sub.add_parser("chart")
    sp.add_argument("--log", type=str, default="runs/train_metrics.jsonl",
                    help="JSONL metrics log to plot")
    sp.add_argument("--out", type=str, default="runs/training_chart.png",
                    help="PNG output path")
    sp.add_argument("--window", type=int, default=10,
                    help="rolling-mean window for the reward curve")
    sp.set_defaults(fn="cmd_chart")

    sp = sub.add_parser("optimize")
    add_common(sp)
    sp.add_argument("--opponent-file", type=str, default=None,
                    help="path to a .ydk file for the opponent")
    sp.add_argument("--opponent", nargs="*", type=int, default=None,
                    help="raw card id list for the opponent deck")
    sp.add_argument("--games", type=int, default=2)
    sp.add_argument("--steps", type=int, default=10)
    sp.add_argument("--patience", type=int, default=10,
                    help="stop after this many non-improving mutations")
    sp.add_argument("--no-early-stop", action="store_true",
                    help="disable convergence-based early stopping")
    sp.set_defaults(fn="cmd_optimize")

    sp = sub.add_parser("loop")
    add_common(sp)
    sp.add_argument("--opponent-file", type=str, default=None,
                    help="path to a .ydk file for the opponent")
    sp.add_argument("--opponent", nargs="*", type=int, default=None)
    sp.add_argument("--rounds", type=int, default=2)
    sp.add_argument("--train-iters", type=int, default=5)
    sp.add_argument("--opt-steps", type=int, default=5)
    sp.add_argument("--games", type=int, default=2)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--log", type=str, default=None, help="JSONL metrics log path")
    sp.set_defaults(fn="cmd_loop")

    return p

