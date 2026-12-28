"""Evaluation and benchmark CLI commands."""
from __future__ import annotations

import hashlib
import json
import os
import time

from ..agent.neural_policy import NeuralPolicy
from ..agent.trainer import architecture_fingerprint, policy_fingerprint
from ..engine.ygopro import PassPolicy, RandomPolicy
from ..evaluate import (
    benchmark_matchup, benchmark_promotion, benchmark_search, load_checkpoint,
)
from ..experiment import load_baseline_experiment
from ..development_compare import compare_development_reports
from ..fixed_suite import (
    OpponentSpec, checkpoint_identity, compare_fixed_reports, run_fixed_suite,
)
from ..heldout import create_heldout_manifest
from ..optimizer import evaluate_deck
from .common import (
    _deck_signature, _format_for, _heldout_report_data, _load, _load_deck,
    _resolve_heldout_decks, _write_evaluation_report,
)


def cmd_heldout_create(args) -> None:
    suite = create_heldout_manifest(
        args.output, args.suite, args.version,
        [(name, archetype, path)
         for name, archetype, path in args.deck_entry],
        format=_format_for(args),
    )
    print(
        f"created held-out suite {suite.name} v{suite.version}: "
        f"{len(suite.decks)} decks, manifest SHA-256 "
        f"{suite.manifest_sha256}")

def cmd_duel(args) -> None:
    deck = _load_deck(args)
    opp = _load(
        getattr(args, 'opponent_file', None), args.opponent,
        _format_for(args))
    score = evaluate_deck(deck, opp, n_games=args.games, seed=args.seed)
    print(f"win rate vs opponent over {args.games} real duels: {score:.3f}")

def cmd_benchmark(args) -> None:
    format = _format_for(args)
    deck_a = _load(args.deck_file, args.deck, format)
    opponent_files = ([args.opponent_file] if args.opponent_file else [])
    opponent_files.extend(args.opponent_files or [])
    opponents = [(_load(path, None, format), path) for path in opponent_files]
    if not opponents:
        opponents = [(_load(None, args.opponent, format), "command-line deck")]

    def create_policy(spec: str, seed: int):
        if spec == "random":
            return RandomPolicy(seed)
        if spec == "pass":
            return PassPolicy()
        return NeuralPolicy(load_checkpoint(spec), greedy=True)

    for deck_b, label in opponents:
        policy_a = create_policy(args.policy_a, args.seed)
        policy_b = create_policy(args.policy_b, args.seed)
        result = benchmark_matchup(deck_a, deck_b, policy_a, policy_b,
                                   n_games=args.games, seed=args.seed)
        low, high = result["score_ci95"]
        print(f"opponent: {label}")
        print(f"wins/draws/losses: {result['wins']}/{result['draws']}/{result['losses']}")
        print(f"score: {result['score']:.3f} (95% CI {low:.3f}-{high:.3f})")
        print(f"games: {result['games']}, seeds: {result['seed_start']}.."
              f"{result['seed_start'] + result['games'] - 1}, seats alternated")

def cmd_development_evaluate(args) -> None:
    """Evaluate a candidate on the experiment's development deck only."""
    if os.path.exists(args.report):
        raise ValueError(f"development evaluation report already exists: {args.report}")
    experiment = load_baseline_experiment(args.experiment_file)
    candidate = load_checkpoint(args.checkpoint)
    candidate_net = candidate.eval()
    evaluation_seed = experiment.seed_for("evaluation")
    training_deck = experiment.training_deck.deck
    development_deck = experiment.development_deck.deck
    with open(args.checkpoint, "rb") as checkpoint_source:
        checkpoint_bytes = checkpoint_source.read()
    checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    policy_names = tuple(
        policy.strip() for policy in args.opponent_policies.split(",")
        if policy.strip())
    if not policy_names or any(
            policy not in ("pass", "random") for policy in policy_names):
        raise ValueError(
            "development evaluation opponent policies must be pass and/or random")
    results = []
    for policy_index, policy_name in enumerate(policy_names):
        def opponent_factory(game_seed, policy_name=policy_name):
            if policy_name == "pass":
                return PassPolicy()
            return RandomPolicy(game_seed + 2_000_003)

        result = benchmark_matchup(
            training_deck,
            development_deck,
            NeuralPolicy(candidate_net, greedy=True),
            n_games=args.games,
            seed=evaluation_seed + policy_index * args.games,
            policy_b_factory=opponent_factory,
        )
        results.append((policy_name, result))
        low, high = result["score_ci95"]
        print(
            f"development {experiment.development_deck.name} vs "
            f"{policy_name}: {result['wins']}/{result['draws']}/"
            f"{result['losses']} (W/D/L), score={result['score']:.3f} "
            f"(95% CI {low:.3f}-{high:.3f}), games={result['games']}, "
            f"seeds={result['seed_start']}.."
            f"{result['seed_start'] + result['games'] - 1}, seats alternated")
    report = {
        "schema": "yugioh-ai-development-evaluation-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "heldout_decks_used": [],
        "candidate_deck": {
            "name": experiment.training_deck.name,
            "archetype": experiment.training_deck.archetype,
            "sha256": experiment.training_deck.sha256,
        },
        "matchups": [
            {
                "candidate_deck": experiment.training_deck.name,
                "opponent_deck": experiment.development_deck.name,
                "opponent_policy": policy_name,
                "games": args.games,
                "seed_start": evaluation_seed + policy_index * args.games,
                "seed_end": evaluation_seed + policy_index * args.games
                + args.games - 1,
                "alternating_seats": True,
                **result,
            }
            for policy_index, (policy_name, result) in enumerate(results)
        ],
        "experiment": experiment.resolved_data(),
        "candidate": {
            "checkpoint": os.path.abspath(args.checkpoint),
            "sha256": checkpoint_sha256,
            "architecture_fingerprint": architecture_fingerprint(candidate_net),
            "model_fingerprint": policy_fingerprint(candidate_net),
        },
        "development_deck": {
            "name": experiment.development_deck.name,
            "archetype": experiment.development_deck.archetype,
            "sha256": experiment.development_deck.sha256,
        },
        "opponent_policies": list(experiment.opponent_policies),
        "evaluated_opponent_policies": list(policy_names),
        "games_per_matchup": args.games,
        "seed": evaluation_seed,
        "results": [
            {"opponent_policy": policy_name, "result": result}
            for policy_name, result in results
        ],
    }
    _write_evaluation_report(args.report, report)
    print(f"development evaluation report saved to {args.report}")


def cmd_development_compare(args) -> None:
    """Compare two development-only reports with paired per-game outcomes."""
    if os.path.exists(args.report):
        raise ValueError(f"development comparison report already exists: {args.report}")
    candidate_paths = _report_paths(args.candidate_report)
    reference_paths = _report_paths(args.reference_report)
    candidate = _load_report(candidate_paths[0])
    reference = _load_report(reference_paths[0])
    comparison = compare_development_reports(
        candidate,
        reference,
        candidate_reports=[_load_report(path) for path in candidate_paths[1:]],
        reference_reports=[_load_report(path) for path in reference_paths[1:]],
    )
    comparison["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    comparison["promotion_claim"] = (
        "No promotion claim: this is a development-only descriptive comparison."
    )
    _write_evaluation_report(args.report, comparison)
    summary = comparison["summary"]
    low, high = summary["paired_reward_difference_ci95"]
    print(
        f"development paired comparison: {summary['paired_games']} games, "
        f"delta={summary['mean_paired_reward_difference']:+.6f} "
        f"(95% CI {low:+.6f} to {high:+.6f})")
    print("No promotion claim: development results are descriptive only.")
    print(f"development comparison report saved to {args.report}")


def _report_paths(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    return list(value)


def _load_report(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as source:
        return json.load(source)


def _fixed_opponents(args, experiment) -> list[OpponentSpec]:
    opponents = [
        OpponentSpec(name="random", kind="random"),
        OpponentSpec(name="pass", kind="pass"),
    ]
    checkpoint = getattr(args, "frozen_baseline", None)
    if checkpoint:
        net = load_checkpoint(checkpoint).eval()
        opponents.append(OpponentSpec(
            name="frozen_baseline",
            kind="checkpoint",
            checkpoint_path=checkpoint,
            checkpoint_identity=checkpoint_identity(checkpoint, net),
            net=net,
        ))
    return opponents


def _fixed_candidate(args, experiment):
    net = load_checkpoint(args.checkpoint).eval()
    identity = checkpoint_identity(args.checkpoint, net)
    frozen = None
    if getattr(args, "frozen_baseline", None):
        baseline_net = load_checkpoint(args.frozen_baseline).eval()
        baseline_identity = checkpoint_identity(args.frozen_baseline, baseline_net)
        if baseline_identity["architecture_fingerprint"] != identity["architecture_fingerprint"]:
            raise ValueError(
                "frozen baseline checkpoint is incompatible with the candidate architecture")
        frozen = {
            "status": "available",
            "checkpoint": checkpoint_identity(args.frozen_baseline, baseline_net),
        }
    return net, identity, frozen


def cmd_fixed_evaluate(args) -> None:
    """Evaluate a candidate on the versioned fixed-opponent suite."""
    experiment = load_baseline_experiment(args.experiment_file)
    net, identity, frozen = _fixed_candidate(args, experiment)
    opponents = _fixed_opponents(args, experiment)
    evaluation_seed = (
        args.seed if args.seed is not None else experiment.seed_for("evaluation")
    )
    report = run_fixed_suite(
        experiment, net, identity, opponents,
        games_per_matchup=args.games_per_matchup,
        seed=evaluation_seed,
        max_messages=args.max_messages,
        frozen_baseline=frozen,
    )
    _write_evaluation_report(args.report, report)
    summary = report["summary"]
    print(
        f"fixed suite W/D/L: {summary['wins']}/{summary['draws']}/"
        f"{summary['losses']}, reward={summary['reward_mean']:.3f}, "
        f"games={summary['games']}, decisions={summary['candidate_decisions']}")
    print(
        "frozen baseline: available" if frozen is not None else
        "frozen baseline: not available; reference opponents are random/pass")
    if args.report:
        print(f"fixed evaluation report saved to {args.report}")


def cmd_fixed_compare(args) -> None:
    """Compare two compatible checkpoints under identical fixed-suite reports."""
    candidate = load_checkpoint(args.candidate).eval()
    reference = load_checkpoint(args.reference).eval()
    candidate_identity = checkpoint_identity(args.candidate, candidate)
    reference_identity = checkpoint_identity(args.reference, reference)
    if candidate_identity["architecture_fingerprint"] != reference_identity["architecture_fingerprint"]:
        raise ValueError("candidate and reference checkpoints have incompatible architectures")
    experiment = load_baseline_experiment(args.experiment_file)
    opponents = [
        OpponentSpec(name="random", kind="random"),
        OpponentSpec(name="pass", kind="pass"),
    ]
    if args.frozen_baseline:
        baseline_net = load_checkpoint(args.frozen_baseline).eval()
        baseline_identity = checkpoint_identity(args.frozen_baseline, baseline_net)
        if baseline_identity["architecture_fingerprint"] != candidate_identity["architecture_fingerprint"]:
            raise ValueError(
                "frozen baseline checkpoint is incompatible with the candidate architecture")
        opponents.append(OpponentSpec(
            name="frozen_baseline", kind="checkpoint",
            checkpoint_path=args.frozen_baseline,
            checkpoint_identity=baseline_identity,
            net=baseline_net,
        ))
    evaluation_seed = (
        args.seed if args.seed is not None else experiment.seed_for("evaluation")
    )
    candidate_report = run_fixed_suite(
        experiment, candidate, candidate_identity, opponents,
        games_per_matchup=args.games_per_matchup, seed=evaluation_seed,
        max_messages=args.max_messages)
    reference_report = run_fixed_suite(
        experiment, reference, reference_identity, opponents,
        games_per_matchup=args.games_per_matchup, seed=evaluation_seed,
        max_messages=args.max_messages)
    comparison = compare_fixed_reports(candidate_report, reference_report)
    comparison["candidate_report"] = candidate_report
    comparison["reference_report"] = reference_report
    _write_evaluation_report(args.report, comparison)
    summary = comparison["summary"]
    print(
        f"matched reward difference: {summary['mean_matched_reward_difference']:+.3f}")
    ci = summary["matched_reward_difference_ci95"]
    print("95% CI unavailable" if ci is None else
          f"95% CI {ci[0]:+.3f} to {ci[1]:+.3f}")
    print("descriptive sample comparison; no improvement claim established")
    if args.report:
        print(f"fixed comparison report saved to {args.report}")


def cmd_search_benchmark(args) -> None:
    deck = _load_deck(args)
    net = load_checkpoint(args.checkpoint)
    heldout, suite = _resolve_heldout_decks(args, deck)
    results = []
    for entry in heldout:
        result = benchmark_search(
            deck, entry.deck, net,
            n_games=args.games,
            seed=args.seed,
            top_k=args.top_k,
            prompt_budget=args.prompt_budget,
            rollout_samples=args.rollout_samples,
            stochastic_rollouts=args.stochastic_rollouts,
            opponent_policy=args.opponent_policy,
            max_messages=args.max_messages,
        )
        results.append({"deck": entry.name, "result": result})
        baseline = result["baseline"]
        search = result["search"]
        ci = result["paired_score_ci95"]
        ci_text = (
            "unavailable (requires at least two games)"
            if ci is None else f"{ci[0]:.3f}-{ci[1]:.3f}"
        )
        print(f"held-out opponent: {entry.name} ({entry.path})")
        print(
            f"baseline W/D/L: {baseline['wins']}/{baseline['draws']}/"
            f"{baseline['losses']}, score={baseline['score']:.3f}, "
            f"{baseline['seconds_per_game']:.3f}s/game")
        print(
            f"search W/D/L: {search['wins']}/{search['draws']}/"
            f"{search['losses']}, score={search['score']:.3f}, "
            f"{search['seconds_per_game']:.3f}s/game")
        print(
            f"paired score delta (search - baseline): "
            f"{result['paired_score_delta']:+.3f} "
            f"(95% CI {ci_text})")
        print(
            f"added time: {result['added_seconds_per_game']:+.3f}s/game; "
            f"games={result['games']}, seeds={result['seed_start']}.."
            f"{result['seed_start'] + result['games'] - 1}, "
            f"seats alternated")
    _write_evaluation_report(args.report, {
        "format": "yugioh-ai-evaluation-report-v1",
        "benchmark": "search-benchmark",
        "seed": args.seed,
        "checkpoints": {"policy": args.checkpoint},
        "parameters": {
            "games_per_deck": args.games,
            "top_k": args.top_k,
            "prompt_budget": args.prompt_budget,
            "rollout_samples": args.rollout_samples,
            "stochastic_rollouts": args.stochastic_rollouts,
            "opponent_policy": args.opponent_policy,
            "max_messages": args.max_messages,
        },
        "heldout": _heldout_report_data(heldout, suite),
        "results": results,
    })

def cmd_league_evaluate(args) -> None:
    deck = _load_deck(args)
    heldout, suite = _resolve_heldout_decks(args, deck)
    result = benchmark_promotion(
        deck,
        [entry.deck for entry in heldout],
        load_checkpoint(args.challenger),
        load_checkpoint(args.incumbent),
        n_games_per_deck=args.games_per_deck,
        seed=args.seed,
        opponent_policy=args.opponent_policy,
    )
    print(
        f"challenger W/D/L: {result['challenger']['wins']}/"
        f"{result['challenger']['draws']}/{result['challenger']['losses']}, "
        f"score={result['challenger']['score']:.3f}, "
        f"{result['challenger']['seconds_per_game']:.3f}s/game")
    print(
        f"incumbent W/D/L: {result['incumbent']['wins']}/"
        f"{result['incumbent']['draws']}/{result['incumbent']['losses']}, "
        f"score={result['incumbent']['score']:.3f}, "
        f"{result['incumbent']['seconds_per_game']:.3f}s/game")
    for row, entry in zip(result["per_deck"], heldout):
        print(
            f"held-out {entry.name}: "
            f"challenger={row['challenger_score']:.3f}, "
            f"incumbent={row['incumbent_score']:.3f}, "
            f"paired delta={row['paired_score_delta']:+.3f}")
    ci = result["paired_score_ci95"]
    ci_text = (
        "unavailable (requires multiple paired games)"
        if ci is None else f"{ci[0]:.3f}-{ci[1]:.3f}"
    )
    print(
        f"aggregate paired score delta (challenger - incumbent): "
        f"{result['paired_score_delta']:+.3f} "
        f"(95% CI {ci_text})")
    recommendation = (
        "PROMOTION RECOMMENDED" if result["promotion_recommended"]
        else "PROMOTION NOT RECOMMENDED"
    )
    print(
        f"{recommendation}; held-out decks={result['heldout_decks']}, "
        f"games={result['games']}, seeds={result['seed_start']}.."
        f"{result['seed_start'] + result['games'] - 1}, seats alternated")
    _write_evaluation_report(args.report, {
        "format": "yugioh-ai-evaluation-report-v1",
        "benchmark": "league-evaluate",
        "seed": args.seed,
        "checkpoints": {
            "challenger": args.challenger,
            "incumbent": args.incumbent,
        },
        "parameters": {
            "games_per_deck": args.games_per_deck,
            "opponent_policy": args.opponent_policy,
        },
        "heldout": _heldout_report_data(heldout, suite),
        "result": result,
    })
