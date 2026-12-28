"""Command-line entry point and dispatcher.

The command implementations live in :mod:`kaiba_zero.cli_commands`; this module
retains the public ``main`` entry point and compatibility aliases for callers
that patch dependencies through ``kaiba_zero.cli``.
"""
from __future__ import annotations

import os

from .agent.distillation import (
    collect_search_demonstrations, distill_search_policy,
    load_demonstrations, save_demonstrations,
)
from .agent.neural_policy import NeuralPolicy
from .agent.policy import PolicyNetwork
from .agent.trainer import (
    OpponentPool, PPOTrainer, architecture_fingerprint, policy_fingerprint,
)
from .deck import Deck
from .deck_search import DeckSearch
from .engine.ygopro import PassPolicy, RandomPolicy
from .evaluate import (
    benchmark_distillation, benchmark_matchup, benchmark_promotion,
    benchmark_search, load_checkpoint, save_checkpoint,
)
from .experiment import load_baseline_experiment
from .format import Format
from .heldout import (
    HeldoutDeck, HeldoutSuite, create_heldout_manifest, load_heldout_suite,
)
from .metrics import MetricsLog, plot_metrics
from .optimizer import evaluate_deck
from .cli_commands import common, distillation, evaluation, tools, training
from .cli_commands.distillation import cmd_distill, cmd_distill_evaluate
from .cli_commands.evaluation import (
    cmd_benchmark, cmd_development_compare, cmd_development_evaluate, cmd_duel,
    cmd_heldout_create, cmd_league_evaluate, cmd_search_benchmark,
    cmd_fixed_evaluate, cmd_fixed_compare,
)
from .cli_commands.parser import build_parser
from .cli_commands.tools import cmd_chart, cmd_loop, cmd_optimize
from .cli_commands.training import (
    cmd_baseline_preflight, cmd_league_preflight, cmd_train,
)

__all__ = ["main"]


def _sync_compatibility_patches() -> None:
    """Propagate dependency patches made through this legacy module.

    Tests and downstream integrations have historically monkeypatched names in
    ``kaiba_zero.cli``.  Command functions now own their dependencies, so copy
    any replaced compatibility alias into the owning module before dispatch.
    """
    modules = (common, distillation, evaluation, tools, training)
    for module in modules:
        for name in tuple(module.__dict__):
            if name in globals():
                module.__dict__[name] = globals()[name]


def _normalize_paths(args) -> None:
    # OCGCore chdirs into the ygopro dir, so resolve output paths up front.
    for attr in (
            "log", "chart", "out", "checkpoint", "resume",
            "challenger", "incumbent", "teacher_checkpoint", "output",
            "data_output", "data_input", "student", "teacher", "report",
            "heldout_manifest", "format_file", "experiment_file",
            "frozen_baseline", "candidate", "reference",
            "run_manifest", "baseline_run_manifest", "report"):
        val = getattr(args, attr, None)
        if val:
            setattr(args, attr, os.path.abspath(val))
    for attr in (
            "opponent_files", "heldout_files", "league_checkpoints",
            "candidate_report", "reference_report"):
        val = getattr(args, attr, None)
        if val:
            setattr(args, attr, [os.path.abspath(path) for path in val])
    if getattr(args, "deck_entry", None):
        args.deck_entry = [
            (name, archetype, os.path.abspath(path))
            for name, archetype, path in args.deck_entry
        ]
    for attr in ("policy_a", "policy_b"):
        val = getattr(args, attr, None)
        if val and val not in ("pass", "random"):
            setattr(args, attr, os.path.abspath(val))


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (hasattr(args, "deck_file") and not args.deck_file and not args.deck
            and not (args.cmd == "distill" and args.data_input)
            and not (args.cmd == "train" and args.experiment_file)):
        parser.error("provide --deck-file or --deck")
    if (hasattr(args, "opponent") and not args.opponent_file
            and not getattr(args, "opponent_files", None) and not args.opponent
            and not (args.cmd == "distill" and args.data_input)):
        parser.error("provide --opponent-file or --opponent")
    _normalize_paths(args)
    _sync_compatibility_patches()
    command = globals()[args.fn] if isinstance(args.fn, str) else args.fn
    command(args)


if __name__ == "__main__":
    main()

