"""Reproducible fixed-opponent evaluation suite using the real duel engine."""
from __future__ import annotations

import hashlib
import math
import os
import statistics
from dataclasses import dataclass
from typing import Any

from .agent.neural_policy import NeuralPolicy
from .agent.policy import PolicyNetwork
from .agent.trainer import architecture_fingerprint, policy_fingerprint
from .engine.ygopro import PassPolicy, RandomPolicy, YgoproEngine
from .experiment import BaselineExperiment, source_code_identity
from .evaluate import load_checkpoint


FIXED_SUITE_SCHEMA = "yugioh-ai-fixed-evaluation-v1"
FIXED_COMPARISON_SCHEMA = "yugioh-ai-fixed-comparison-v1"


@dataclass(frozen=True)
class SuiteDeck:
    name: str
    archetype: str
    role: str
    path: str
    sha256: str


@dataclass(frozen=True)
class OpponentSpec:
    name: str
    kind: str
    checkpoint_path: str | None = None
    checkpoint_identity: dict[str, Any] | None = None
    net: PolicyNetwork | None = None


class _CountingPolicy:
    """Count prompts without changing the policy's response or information view."""

    name = "counting"

    def __init__(self, policy):
        self.policy = policy
        self.decisions = 0
        self.inner_name = getattr(policy, "name", type(policy).__name__)
        self.name = self.inner_name

    def respond(self, core, msg):
        self.decisions += 1
        return self.policy.respond(core, msg)

    def respond_with_context(self, core, msg, context):
        self.decisions += 1
        responder = getattr(self.policy, "respond_with_context", None)
        if callable(responder):
            return responder(core, msg, context)
        return self.policy.respond(core, msg)


def checkpoint_identity(path: str, net: PolicyNetwork) -> dict[str, Any]:
    with open(path, "rb") as source:
        digest = hashlib.sha256(source.read()).hexdigest()
    return {
        "path": os.path.abspath(path),
        "sha256": digest,
        "architecture_fingerprint": architecture_fingerprint(net),
        "model_fingerprint": policy_fingerprint(net),
    }


def _seed_for(base_seed: int, *parts: object) -> int:
    label = "\x1f".join(str(part) for part in parts).encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(label).digest()[:8], "big")
    return base_seed + offset % 1_000_000_000


def _suite_decks(experiment: BaselineExperiment) -> list[SuiteDeck]:
    return [
        SuiteDeck(
            name=entry.name,
            archetype=entry.archetype,
            role=entry.role,
            path=entry.path,
            sha256=entry.sha256,
        )
        for entry in experiment.pool.decks
        if entry.role in ("development", "heldout")
    ]


def _empty_summary() -> dict[str, Any]:
    return {
        "games": 0,
        "wins": 0,
        "draws": 0,
        "message_cap_draws": 0,
        "losses": 0,
        "reward_total": 0.0,
        "candidate_decisions": 0,
        "opponent_decisions": 0,
    }


def _merge_summary(summary: dict[str, Any], row: dict[str, Any]) -> None:
    summary["games"] += row["games"]
    for key in ("wins", "draws", "message_cap_draws", "losses"):
        summary[key] += row[key]
    summary["reward_total"] += row["reward_total"]
    summary["candidate_decisions"] += row["candidate_decisions"]
    summary["opponent_decisions"] += row["opponent_decisions"]


def _finish_summary(summary: dict[str, Any]) -> dict[str, Any]:
    games = summary["games"]
    result = dict(summary)
    result["reward_mean"] = summary["reward_total"] / games if games else None
    result["score"] = result["reward_mean"]
    return result


def _opponent_policy(spec: OpponentSpec, seed: int):
    if spec.kind == "random":
        return RandomPolicy(seed)
    if spec.kind == "pass":
        return PassPolicy()
    if spec.kind == "checkpoint":
        if spec.net is None:
            raise ValueError("checkpoint opponent has no loaded network")
        return NeuralPolicy(spec.net, greedy=True)
    raise ValueError(f"unsupported fixed opponent kind: {spec.kind}")


def _play_matchup(
    candidate_net: PolicyNetwork,
    candidate_deck,
    target_deck,
    opponent: OpponentSpec,
    games: int,
    seat: str,
    seed_start: int,
    max_messages: int,
) -> dict[str, Any]:
    candidate_policy = _CountingPolicy(NeuralPolicy(candidate_net, greedy=True))
    wins = draws = message_cap_draws = losses = 0
    reward_total = 0.0
    opponent_decisions = 0
    game_seeds = []
    game_outcomes = []
    for index in range(games):
        duel_seed = seed_start + index
        game_seeds.append(duel_seed)
        opponent_agent = _CountingPolicy(_opponent_policy(opponent, duel_seed))
        if seat == "candidate_first":
            engine = YgoproEngine(
                max_messages=max_messages,
                policy=candidate_policy, opponent_policy=opponent_agent)
            first_deck, second_deck = candidate_deck, target_deck
            candidate_player = 0
        else:
            engine = YgoproEngine(
                max_messages=max_messages,
                policy=opponent_agent, opponent_policy=candidate_policy)
            first_deck, second_deck = target_deck, candidate_deck
            candidate_player = 1
        result = engine.duel(first_deck, second_deck, seed=duel_seed)
        if result.winner == -1:
            reward = 0.5
            draws += 1
            if result.message_cap_hit:
                message_cap_draws += 1
        elif result.winner == candidate_player:
            reward = 1.0
            wins += 1
        elif result.winner in (0, 1):
            reward = 0.0
            losses += 1
        else:
            raise ValueError(f"unexpected duel winner value: {result.winner}")
        reward_total += reward
        opponent_decisions += opponent_agent.decisions
        game_outcomes.append({
            "seed": duel_seed,
            "reward": reward,
            "outcome": (
                "draw" if result.winner == -1
                else "win" if result.winner == candidate_player else "loss"
            ),
            "message_cap_hit": bool(result.message_cap_hit),
        })
    return {
        "games": games,
        "wins": wins,
        "draws": draws,
        "message_cap_draws": message_cap_draws,
        "losses": losses,
        "reward_total": reward_total,
        "reward_mean": reward_total / games,
        "score": reward_total / games,
        "candidate_decisions": candidate_policy.decisions,
        "opponent_decisions": opponent_decisions,
        "seat": seat,
        "seed_start": seed_start,
        "seed_end": seed_start + games - 1,
        "seeds": game_seeds,
        "game_outcomes": game_outcomes,
    }


def run_fixed_suite(
    experiment: BaselineExperiment,
    candidate_net: PolicyNetwork,
    candidate_identity: dict[str, Any],
    opponents: list[OpponentSpec],
    games_per_matchup: int,
    seed: int,
    max_messages: int = 200_000,
    frozen_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate on fixed decks, opponents, seats, and seeds."""
    if games_per_matchup < 2 or games_per_matchup % 2:
        raise ValueError("games per matchup must be an even number of at least 2")
    if not opponents:
        raise ValueError("at least one fixed opponent is required")
    decks = _suite_decks(experiment)
    if not decks:
        raise ValueError("the suite has no development or held-out decks")

    rows = []
    overall = _empty_summary()
    per_opponent: dict[str, dict[str, Any]] = {}
    per_deck: dict[str, dict[str, Any]] = {}
    per_seat: dict[str, dict[str, Any]] = {}
    for opponent in opponents:
        for deck in decks:
            for seat in ("candidate_first", "candidate_second"):
                games = games_per_matchup // 2
                seed_start = _seed_for(
                    seed, opponent.name, deck.name, deck.role, seat)
                row = _play_matchup(
                    candidate_net,
                    experiment.training_deck.deck,
                    experiment.pool.decks[[
                        entry.name for entry in experiment.pool.decks
                    ].index(deck.name)].deck,
                    opponent,
                    games,
                    seat,
                    seed_start,
                    max_messages,
                )
                row["opponent"] = {
                    "name": opponent.name,
                    "kind": opponent.kind,
                    "checkpoint": opponent.checkpoint_identity,
                }
                row["deck"] = {
                    "name": deck.name,
                    "archetype": deck.archetype,
                    "role": deck.role,
                    "sha256": deck.sha256,
                    "heldout": deck.role == "heldout",
                    "tuning_use": (
                        "evaluation_only_do_not_tune_or_promote"
                        if deck.role == "heldout" else "development"
                    ),
                }
                rows.append(row)
                _merge_summary(overall, row)
                for key, value in (
                    (per_opponent, opponent.name),
                    (per_deck, deck.name),
                    (per_seat, seat),
                ):
                    summary = key.setdefault(value, _empty_summary())
                    _merge_summary(summary, row)

    return {
        "schema": FIXED_SUITE_SCHEMA,
        "candidate": candidate_identity,
        "frozen_baseline": frozen_baseline or {
            "status": "not_available",
            "reason": "no compatible frozen baseline checkpoint was supplied",
        },
        "suite": {
            "experiment": {
                "name": experiment.name,
                "version": experiment.version,
                "config_path": experiment.config_path,
                "config_sha256": experiment.config_sha256,
            },
            "format": {
                "identifier": experiment.format.identifier,
                "sha256": experiment.format.sha256,
            },
            "deck_pool": {
                "name": experiment.pool.name,
                "version": experiment.pool.version,
                "sha256": experiment.pool.manifest_sha256,
            },
            "candidate_deck": {
                "name": experiment.training_deck.name,
                "archetype": experiment.training_deck.archetype,
                "sha256": experiment.training_deck.sha256,
            },
            "target_decks": [deck.__dict__ for deck in decks],
        },
        "configuration": {
            "games_per_matchup": games_per_matchup,
            "games_per_seat_per_matchup": games_per_matchup // 2,
            "base_seed": seed,
            "max_messages": max_messages,
            "seed_derivation": (
                "base_seed + SHA256(opponent|deck|role|seat) modulo 1000000000"
            ),
            "both_seats": True,
            "opponents": [
                {
                    "name": opponent.name,
                    "kind": opponent.kind,
                    "checkpoint": opponent.checkpoint_identity,
                }
                for opponent in opponents
            ],
        },
        "summary": _finish_summary(overall),
        "per_opponent": {
            key: _finish_summary(value) for key, value in per_opponent.items()
        },
        "per_deck": {
            key: _finish_summary(value) for key, value in per_deck.items()
        },
        "per_seat": {
            key: _finish_summary(value) for key, value in per_seat.items()
        },
        "results": rows,
        "source_code": source_code_identity(),
        "interpretation": {
            "strength_claim": False,
            "note": (
                "Results describe this fixed sample only. Held-out rows are "
                "evaluation-only and must not be used for tuning or promotion."
            ),
        },
    }


def compare_fixed_reports(
    candidate: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Compare two fixed-suite reports evaluated with identical matchups."""
    if candidate["configuration"] != reference["configuration"]:
        raise ValueError("fixed-suite comparison requires identical configurations")
    reference_rows = {
        (row["opponent"]["name"], row["deck"]["name"], row["seat"]): row
        for row in reference["results"]
    }
    differences = []
    values = []
    paired_outcomes = []
    for row in candidate["results"]:
        key = (row["opponent"]["name"], row["deck"]["name"], row["seat"])
        other = reference_rows.get(key)
        if other is None:
            raise ValueError("fixed-suite comparison matchups do not align")
        delta = row["reward_mean"] - other["reward_mean"]
        values.append(delta)
        differences.append({
            "opponent": row["opponent"]["name"],
            "deck": row["deck"]["name"],
            "deck_role": row["deck"]["role"],
            "seat": row["seat"],
            "candidate_reward": row["reward_mean"],
            "reference_reward": other["reward_mean"],
            "reward_difference": delta,
        })
        candidate_games = row.get("game_outcomes", [])
        reference_games = other.get("game_outcomes", [])
        if candidate_games or reference_games:
            if len(candidate_games) != len(reference_games):
                raise ValueError(
                    "fixed-suite comparison requires aligned per-game outcomes")
            reference_by_seed = {
                game.get("seed"): game for game in reference_games
            }
            for game in candidate_games:
                paired = reference_by_seed.get(game.get("seed"))
                if paired is None:
                    raise ValueError(
                        "fixed-suite comparison requires identical game seeds")
                paired_outcomes.append({
                    "opponent": row["opponent"]["name"],
                    "deck": row["deck"]["name"],
                    "deck_role": row["deck"]["role"],
                    "seat": row["seat"],
                    "seed": game["seed"],
                    "candidate_reward": game["reward"],
                    "reference_reward": paired["reward"],
                    "reward_difference": game["reward"] - paired["reward"],
                })
    mean = sum(values) / len(values) if values else 0.0
    paired_values = [
        outcome["reward_difference"] for outcome in paired_outcomes
    ]
    paired_mean = (
        sum(paired_values) / len(paired_values) if paired_values else None
    )
    paired_margin = (
        1.96 * statistics.stdev(paired_values) / math.sqrt(len(paired_values))
        if len(paired_values) > 1 else None
    )
    paired_ci = (
        None if paired_margin is None
        else [paired_mean - paired_margin, paired_mean + paired_margin]
    )
    margin = (
        1.96 * statistics.stdev(values) / math.sqrt(len(values))
        if len(values) > 1 else None
    )
    ci = None if margin is None else [mean - margin, mean + margin]
    return {
        "schema": FIXED_COMPARISON_SCHEMA,
        "candidate": candidate["candidate"],
        "reference": reference["candidate"],
        "configuration": candidate["configuration"],
        "summary": {
            "matched_matchups": len(differences),
            "candidate_reward": candidate["summary"]["reward_mean"],
            "reference_reward": reference["summary"]["reward_mean"],
            "reward_difference": candidate["summary"]["reward_mean"]
            - reference["summary"]["reward_mean"],
            "mean_matched_reward_difference": mean,
            "matched_reward_difference_ci95": ci,
            "paired_games": len(paired_outcomes),
            "mean_paired_game_reward_difference": paired_mean,
            "paired_game_reward_difference_ci95": paired_ci,
            "improvement_established": False,
        },
        "per_matchup": differences,
        "per_game": paired_outcomes,
        "uncertainty": (
            "The normal-approximation interval is descriptive. A positive "
            "point estimate alone does not establish improvement, and the "
            "interval is not a promotion decision on held-out decks."
        ),
    }
