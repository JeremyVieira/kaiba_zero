"""Training CLI commands."""
from __future__ import annotations

import json
import os
import time

import torch

from ..agent.neural_policy import NeuralPolicy
from ..agent.policy import PolicyNetwork
from ..agent.trainer import PPOTrainer, architecture_fingerprint, policy_fingerprint
from ..engine.ygopro import PassPolicy, RandomPolicy, YgoproEngine
from ..evaluate import benchmark_matchup, load_checkpoint
from ..experiment import load_baseline_experiment, resolved_experiment_hash
from ..metrics import MetricsLog, plot_metrics
from .common import (
    _deck_signature, _format_for, _load, _load_deck,
    _resolve_heldout_decks, _write_json_atomic, _write_json_immutable,
)


def cmd_league_preflight(args) -> None:
    """Validate a pinned league experiment without starting training."""
    if os.path.exists(args.report):
        raise ValueError(f"league preflight report already exists: {args.report}")
    experiment = load_baseline_experiment(args.experiment_file)
    planned_paths = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "run_manifest": os.path.abspath(args.run_manifest),
    }
    for label, path in planned_paths.items():
        if os.path.exists(path):
            raise ValueError(f"league {label} already exists: {path}")
    league_paths = [entry.path for entry in experiment.league_checkpoints]
    if not league_paths:
        raise ValueError("league preflight requires pinned league checkpoints")
    output_path = os.path.normcase(os.path.abspath(args.checkpoint))
    if any(os.path.normcase(os.path.abspath(path)) == output_path
           for path in league_paths):
        raise ValueError(
            "the output checkpoint must not overwrite a league opponent")
    league_models = [load_checkpoint(path) for path in league_paths]
    current_architecture = architecture_fingerprint(PolicyNetwork())
    opponents = []
    for entry, model in zip(experiment.league_checkpoints, league_models):
        opponents.append({
            "path": entry.path,
            "sha256": entry.sha256,
            "policy_fingerprint": policy_fingerprint(model),
            "architecture_fingerprint": current_architecture,
        })
    baseline_manifest = _read_manifest(args.baseline_run_manifest)
    if baseline_manifest.get("status") != "completed":
        raise ValueError("baseline run manifest must be completed")
    baseline_run = baseline_manifest.get("run", {})
    baseline_updates = int(baseline_run.get("updates", 0))
    baseline_games = int(baseline_run.get("games_played", 0))
    baseline_elapsed = float(baseline_run.get("elapsed_seconds", 0.0))
    if baseline_updates <= 0 or baseline_games <= 0 or baseline_elapsed <= 0:
        raise ValueError("baseline run manifest has no usable timing data")
    if baseline_updates != experiment.iterations:
        raise ValueError(
            "baseline run update count must match the league experiment")
    if baseline_games != experiment.iterations * experiment.rollout_episodes:
        raise ValueError(
            "baseline run game count must match the league experiment")
    historical_seconds_per_game = baseline_elapsed / baseline_games
    estimated_seconds = (
        historical_seconds_per_game * experiment.iterations
        * experiment.rollout_episodes)
    training_signature = _deck_signature(experiment.training_deck.deck)
    development_signature = _deck_signature(experiment.development_deck.deck)
    if training_signature == development_signature:
        raise ValueError("league training and development decks must be distinct")
    heldout_entries = [
        entry for entry in experiment.pool.decks if entry.role == "heldout"
    ]
    training_signatures = {training_signature, development_signature}
    for entry in heldout_entries:
        if _deck_signature(entry.deck) in training_signatures:
            raise ValueError(
                f"held-out deck {entry.name} appears in the league training pool")
    probe_games = args.probe_games
    if probe_games <= 0 or probe_games % 2 != 0:
        raise ValueError("--probe-games must be a positive even number")
    training_deck = experiment.training_deck.deck
    development_deck = experiment.development_deck.deck
    probe_seed = experiment.seed_for("evaluation")
    started = time.perf_counter()
    outcomes = []
    prompt_types = set()
    for game_index in range(probe_games):
        candidate_is_player0 = game_index % 2 == 0
        opponent = NeuralPolicy(league_models[0], greedy=True)
        if candidate_is_player0:
            engine = YgoproEngine(
                policy=NeuralPolicy(league_models[-1], greedy=True),
                opponent_policy=opponent)
            first_deck, second_deck = training_deck, development_deck
            candidate_player = 0
        else:
            engine = YgoproEngine(
                policy=opponent,
                opponent_policy=NeuralPolicy(league_models[-1], greedy=True))
            first_deck, second_deck = development_deck, training_deck
            candidate_player = 1
        result = engine.duel(
            first_deck, second_deck, seed=probe_seed + game_index,
            record_moves=True)
        prompt_types.update(
            move["type"] for move in result.moves
            if move.get("type", "").startswith("MSG_SELECT_"))
        outcome = "draw" if result.winner == -1 else (
            "win" if result.winner == candidate_player else "loss")
        outcomes.append({
            "seed": probe_seed + game_index,
            "outcome": outcome,
            "message_cap_hit": bool(result.message_cap_hit),
        })
    elapsed = time.perf_counter() - started
    report = {
        "schema": "yugioh-ai-league-preflight-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "ready",
        "training_started": False,
        "heldout_decks_consumed": False,
        "experiment": experiment.resolved_data(),
        "architecture_fingerprint": current_architecture,
        "league_opponents": opponents,
        "planned_outputs": {
            label: {"path": path, "exists": False}
            for label, path in planned_paths.items()
        },
        "planned_games": experiment.iterations * experiment.rollout_episodes,
        "planned_matchups": (
            len(experiment.opponent_policies) * 2
            + len(experiment.league_checkpoints) * 2),
        "planned_runtime": {
            "basis": "completed baseline elapsed seconds per game",
            "baseline_manifest": args.baseline_run_manifest,
            "baseline_updates": baseline_updates,
            "baseline_games": baseline_games,
            "baseline_elapsed_seconds": baseline_elapsed,
            "historical_seconds_per_game": historical_seconds_per_game,
            "estimated_seconds": estimated_seconds,
            "estimated_hours": estimated_seconds / 3600.0,
        },
        "training_opponent_decks": [experiment.development_deck.name],
        "heldout_decks_excluded": [
            {"name": entry.name, "sha256": entry.sha256}
            for entry in heldout_entries
        ],
        "probe": {
            "games": probe_games,
            "seed_start": probe_seed,
            "outcomes": list(outcomes),
            "wins": sum(row["outcome"] == "win" for row in outcomes),
            "draws": sum(row["outcome"] == "draw" for row in outcomes),
            "losses": sum(row["outcome"] == "loss" for row in outcomes),
            "message_cap_draws": sum(
                row["message_cap_hit"] for row in outcomes),
            "elapsed_seconds": elapsed,
            "prompt_types_observed": sorted(prompt_types),
        },
    }
    _write_json_immutable(args.report, report)
    print(
        f"league preflight passed: {probe_games} development probe games, "
        f"{experiment.iterations * experiment.rollout_episodes} planned duels")
    print(f"league preflight report saved to {args.report}")


def cmd_baseline_preflight(args) -> None:
    """Validate a pinned baseline without starting the training batch."""
    experiment = load_baseline_experiment(args.experiment_file)
    planned_paths = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "run_manifest": os.path.abspath(args.run_manifest),
    }
    for label, path in planned_paths.items():
        if os.path.exists(path):
            raise ValueError(f"baseline {label} already exists: {path}")
    training_signature = _deck_signature(experiment.training_deck.deck)
    development_signature = _deck_signature(experiment.development_deck.deck)
    if training_signature == development_signature:
        raise ValueError("baseline training and development decks must be distinct")
    heldout_entries = [
        entry for entry in experiment.pool.decks if entry.role == "heldout"
    ]
    training_signatures = {training_signature, development_signature}
    for entry in heldout_entries:
        if _deck_signature(entry.deck) in training_signatures:
            raise ValueError(
                f"held-out deck {entry.name} appears in the baseline training pool")
    architecture = architecture_fingerprint(PolicyNetwork())
    report = {
        "schema": "yugioh-ai-baseline-preflight-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "ready",
        "experiment": experiment.resolved_data(),
        "architecture_fingerprint": architecture,
        "planned_outputs": {
            label: {"path": path, "exists": False}
            for label, path in planned_paths.items()
        },
        "planned_games": experiment.iterations * experiment.rollout_episodes,
        "training_opponent_decks": [experiment.development_deck.name],
        "heldout_decks_excluded": [
            {"name": entry.name, "sha256": entry.sha256}
            for entry in heldout_entries
        ],
    }
    _write_json_immutable(args.report, report)
    print(
        f"baseline preflight passed: {experiment.iterations} updates, "
        f"{experiment.iterations * experiment.rollout_episodes} planned duels")
    print(f"baseline preflight report saved to {args.report}")


def _resume_accounting(path: str) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("trainer_state", {})
    return {
        "checkpoint_updates": int(state.get("updates", 0)),
        "checkpoint_games": int(checkpoint.get("games_played", 0)),
        "checkpoint_elapsed_seconds": float(state.get("elapsed_seconds", 0.0)),
    }


def _read_manifest(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as source:
            data = json.load(source)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _run_manifest(experiment, trainer, status: str, started: float) -> dict:
    attempt_elapsed = max(0.0, time.perf_counter() - started)
    target_reached = trainer.updates >= (
        trainer.requested_target_updates
        if trainer.requested_target_updates is not None
        else trainer.configured_total_updates
    )
    return {
        "schema": "yugioh-ai-run-manifest-v1",
        "status": status,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": {
            "configured_total_updates": trainer.configured_total_updates,
            "requested_target_updates": trainer.requested_target_updates,
            "replay_target_updates": trainer.replay_target_updates,
            "replay_start_updates": trainer.replay_start_updates,
            "target_reached": target_reached,
        },
        "experiment": experiment.resolved_data(),
        "resolved_semantics_sha256": resolved_experiment_hash(
            experiment.resolved_data()),
        "run": trainer.run_metadata(),
        "accounting": {
            "attempt": trainer.attempt,
            "original_attempt": trainer.original_attempt,
            "checkpoint_updates": trainer.checkpoint_updates,
            "discarded_post_checkpoint_iterations": (
                trainer.discarded_iterations),
            "replayed_games": trainer.replayed_games,
            "replayed_iterations": trainer.replayed_iterations,
            "cumulative_model_updates": trainer.updates,
            "cumulative_optimizer_updates": trainer.optimizer_updates,
            "cumulative_games_played": trainer.games_played,
            "checkpoint_elapsed_seconds": trainer.elapsed_seconds,
            "attempt_wall_clock_seconds": attempt_elapsed,
        },
    }


def cmd_train(args) -> None:
    experiment = None
    if getattr(args, "experiment_file", None):
        if not args.run_manifest:
            raise ValueError(
                "--run-manifest is required with --experiment-file")
        if os.path.exists(args.run_manifest) and not args.resume:
            raise ValueError(
                f"run manifest already exists: {args.run_manifest}")
        if args.checkpoint and os.path.exists(args.checkpoint) and not args.resume:
            raise ValueError(
                f"training checkpoint already exists: {args.checkpoint}")
        experiment = load_baseline_experiment(args.experiment_file)
        format = experiment.format
        deck = experiment.training_deck.deck
        opponent_decks = [experiment.development_deck.deck]
        args.seed = experiment.seed_for("training")
        args.iterations = experiment.iterations
        args.lr = experiment.learning_rate
        args.rollout_episodes = experiment.rollout_episodes
        args.rollout_workers = experiment.rollout_workers
        args.checkpoint_every = experiment.checkpoint_every
        args.opponent_policies = list(experiment.opponent_policies)
        if args.lr_decay_steps is None:
            args.lr_decay_steps = experiment.lr_decay_steps
    else:
        format = _format_for(args)
        deck = _load_deck(args)
        opponent_decks = [
            _load(path, None, format) for path in (args.opponent_files or [])
        ]
    league_paths = args.league_checkpoints or []
    if experiment is not None:
        pinned_league_paths = [
            entry.path for entry in experiment.league_checkpoints]
        if league_paths and [
                os.path.normcase(os.path.abspath(path))
                for path in league_paths] != [
                    os.path.normcase(path) for path in pinned_league_paths]:
            raise ValueError(
                "--league-checkpoints must match the pinned experiment "
                "league_checkpoints")
        league_paths = pinned_league_paths
    output_path = (
        os.path.normcase(os.path.abspath(args.checkpoint))
        if args.checkpoint else None
    )
    if output_path and any(
            os.path.normcase(os.path.abspath(path)) == output_path
            for path in league_paths):
        raise ValueError(
            "the output checkpoint must not overwrite a league opponent")
    league_models = [load_checkpoint(path) for path in league_paths]
    heldout_decks, heldout_suite = (
        _resolve_heldout_decks(
            args, deck, minimum=1, format_override=format)
        if args.heldout_files or args.heldout_manifest else ([], None)
    )
    training_signatures = {
        _deck_signature(training_deck)
        for training_deck in [deck, *opponent_decks]
    }
    for entry in heldout_decks:
        if _deck_signature(entry.deck) in training_signatures:
            raise ValueError(
                f"held-out deck {entry.path} also appears in the training pool")
    if heldout_decks and args.eval_games <= 0:
        raise ValueError("eval-games must be positive when held-out decks are set")

    torch.manual_seed(args.seed)
    net = PolicyNetwork()
    trainer = PPOTrainer(
        net, deck, lr=args.lr, rollout_episodes=args.rollout_episodes,
        gamma=experiment.gamma if experiment is not None else 0.99,
        gae_lambda=(
            experiment.gae_lambda if experiment is not None else 0.95),
        clip_ratio=(
            experiment.clip_ratio if experiment is not None else 0.2),
        value_coef=(
            experiment.value_coef if experiment is not None else 0.5),
        entropy_coef=(
            experiment.entropy_coef if experiment is not None else 0.01),
        ppo_epochs=(
            experiment.ppo_epochs if experiment is not None else 4),
        batch_size=(
            experiment.batch_size if experiment is not None else 128),
        max_grad_norm=(
            experiment.max_grad_norm if experiment is not None else 0.5),
        rollout_workers=args.rollout_workers,
        opponent_decks=opponent_decks,
        opponent_policies=args.opponent_policies,
        league_checkpoints=league_models,
        max_messages=args.max_messages,
        lr_decay_steps=args.lr_decay_steps,
    )
    if experiment is not None:
        trainer.experiment_metadata = experiment.resolved_data()
        trainer.configured_total_updates = experiment.iterations
    else:
        trainer.configured_total_updates = args.iterations
    requested_target = getattr(args, "target_total_updates", None)
    if requested_target is not None:
        if requested_target <= 0:
            raise ValueError("--target-total-updates must be positive")
        if requested_target > trainer.configured_total_updates:
            raise ValueError(
                "--target-total-updates cannot exceed the configured total")
        trainer.requested_target_updates = requested_target
        if args.resume:
            resume_updates = _resume_accounting(args.resume)[
                "checkpoint_updates"]
            if requested_target < resume_updates:
                raise ValueError(
                    "--target-total-updates cannot be below the resume "
                    "checkpoint's update count")
            if requested_target < trainer.configured_total_updates:
                trainer.replay_target_updates = requested_target
    if args.resume:
        resume_accounting = _resume_accounting(args.resume)
        trainer.load_checkpoint(args.resume)
        trainer.configured_total_updates = (
            experiment.iterations
            if experiment is not None else args.iterations
        )
        trainer.requested_target_updates = requested_target
        if requested_target is not None and requested_target < (
                trainer.configured_total_updates):
            trainer.replay_target_updates = requested_target
            trainer.replay_start_updates = trainer.updates
        trainer.original_attempt = max(1, trainer.original_attempt)
        trainer.attempt = trainer.original_attempt + 1
        trainer.checkpoint_updates = resume_accounting["checkpoint_updates"]
        trainer.discarded_iterations = 0
        trainer.replayed_games = 0
        trainer.replayed_iterations = 0
        if trainer.legacy_checkpoint_loaded:
            print(
                "resuming an older PPO checkpoint without opponent-pool "
                "metadata; using the configured pool")
    requested_iterations = (
        trainer.requested_target_updates
        if trainer.requested_target_updates is not None
        else args.iterations
    )
    if trainer.updates > requested_iterations:
        raise ValueError(
            "checkpoint already contains more updates than the requested total")
    remaining_iterations = requested_iterations - trainer.updates
    log = MetricsLog(args.log) if args.log else None
    if log is not None:
        print(f"logging metrics to {args.log}")
    print(
        f"training {remaining_iterations} PPO updates "
        f"({trainer.rollout_episodes} duels per update; "
        f"{len(trainer.opponent_pool.matchups)} deck-policy matchups):")
    seed_start = args.seed + trainer.games_played
    attempt_started = time.perf_counter()
    previous_manifest = (
        _read_manifest(args.run_manifest) if args.run_manifest else {})
    if previous_manifest:
        previous_run = previous_manifest.get("run", {})
        previous_updates = int(previous_run.get("updates", 0))
        previous_games = int(previous_run.get("games_played", 0))
        trainer.discarded_iterations = max(
            0, previous_updates - trainer.checkpoint_updates)
        trainer.replayed_games = max(
            0, previous_games - trainer.checkpoint_updates * trainer.rollout_episodes)
    if experiment is not None and args.run_manifest:
        manifest = _run_manifest(experiment, trainer, "in_progress", attempt_started)
        if previous_manifest:
            manifest["previous_attempt"] = previous_manifest.get(
                "accounting", previous_manifest.get("run", {}))
        _write_json_atomic(args.run_manifest, manifest)

    def persist_progress(current_trainer, checkpoint_saved):
        if experiment is None or not args.run_manifest:
            return
        if checkpoint_saved:
            current_trainer.checkpoint_updates = current_trainer.updates
        manifest = _run_manifest(
            experiment, current_trainer, "in_progress", attempt_started)
        if previous_manifest:
            manifest["previous_attempt"] = previous_manifest.get(
                "accounting", previous_manifest.get("run", {}))
        _write_json_atomic(args.run_manifest, manifest)

    try:
        history = trainer.train(
            iterations=remaining_iterations, seed_start=seed_start, log=log,
            verbose=True, every=max(1, args.iterations // 50),
            checkpoint_path=args.checkpoint,
            checkpoint_every=args.checkpoint_every,
            on_step=persist_progress)
    finally:
        trainer.close()
    if args.checkpoint:
        trainer.checkpoint_updates = trainer.updates
        trainer.save_checkpoint(args.checkpoint)
        print(f"training checkpoint saved to {args.checkpoint}")
    if experiment is not None:
        run_manifest = _run_manifest(
            experiment, trainer, "completed", attempt_started)
        run_manifest["accounting"]["checkpoint_updates"] = trainer.updates
        if previous_manifest:
            run_manifest["previous_attempt"] = previous_manifest.get(
                "accounting", previous_manifest.get("run", {}))
        _write_json_atomic(args.run_manifest, run_manifest)
        print(f"run manifest saved to {args.run_manifest}")
    if heldout_decks:
        evaluation_seed = (
            experiment.seed_for("evaluation")
            if experiment is not None else args.seed + 1_000_000
        )
        if heldout_suite is not None:
            print(
                f"held-out suite {heldout_suite.name} "
                f"v{heldout_suite.version} "
                f"(manifest sha256 {heldout_suite.manifest_sha256})")
        trained_policy = NeuralPolicy(net, greedy=True,
                                      random_seed=args.random_seed)
        for index, entry in enumerate(heldout_decks):
            for policy_index, policy_name in enumerate(("pass", "random")):
                opponent_policy = (
                    PassPolicy() if policy_name == "pass"
                    else RandomPolicy(evaluation_seed + 2_000_003 + index)
                )
                result = benchmark_matchup(
                    deck, entry.deck, trained_policy, opponent_policy,
                    n_games=args.eval_games,
                    seed=(
                        evaluation_seed
                        + (index * 2 + policy_index) * args.eval_games
                    ),
                )
                low, high = result["score_ci95"]
                print(
                    f"held-out {entry.name} vs {policy_name}: "
                    f"{result['wins']}/{result['draws']}/{result['losses']} "
                    f"(W/D/L), score={result['score']:.3f} "
                    f"(95% CI {low:.3f}-{high:.3f}), "
                    f"games={result['games']}, seats alternated")
    if log is not None and args.chart:
        out = plot_metrics(args.log, args.chart)
        print(f"chart saved to {out}")
    print(f"trained {len(history)} duels; recent agent scores: "
          f"{[round(r, 2) for r in history[-5:]]}")
