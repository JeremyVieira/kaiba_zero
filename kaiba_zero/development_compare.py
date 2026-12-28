"""Paired comparison of development-only evaluation reports."""
from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any


def _mean_ci(values: list[float]) -> tuple[float | None, list[float] | None]:
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, None
    margin = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, [mean - margin, mean + margin]


def compare_development_reports(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    candidate_reports: list[dict[str, Any]] | None = None,
    reference_reports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare two development reports aligned by opponent policy and seed.

    Additional reports may be supplied to combine reports that each contain a
    subset of the same opponent policies.
    """
    candidate_documents = [candidate] + list(candidate_reports or [])
    reference_documents = [reference] + list(reference_reports or [])
    for document in candidate_documents + reference_documents:
        if document.get("heldout_decks_used") != []:
            raise ValueError("development reports must not use held-out decks")
    if candidate.get("development_deck") != reference.get("development_deck"):
        raise ValueError("development reports must use the same development deck")
    if candidate.get("experiment") != reference.get("experiment"):
        raise ValueError("development reports must use the same experiment")

    candidate_rows = {}
    for document in candidate_documents:
        for row in document.get("matchups", []):
            policy_name = row["opponent_policy"]
            if policy_name in candidate_rows:
                raise ValueError("duplicate development opponent policy")
            candidate_rows[policy_name] = row
    reference_rows = {}
    for document in reference_documents:
        for row in document.get("matchups", []):
            policy_name = row["opponent_policy"]
            if policy_name in reference_rows:
                raise ValueError("duplicate development opponent policy")
            reference_rows[policy_name] = row
    if candidate_rows.keys() != reference_rows.keys():
        raise ValueError("development reports must use identical opponent policies")

    per_policy = []
    all_differences = []
    for policy_name in sorted(candidate_rows):
        candidate_row = candidate_rows[policy_name]
        reference_row = reference_rows[policy_name]
        candidate_games = candidate_row.get("game_outcomes", [])
        reference_games = reference_row.get("game_outcomes", [])
        if not candidate_games or not reference_games:
            raise ValueError("development comparison requires per-game outcomes")
        reference_by_seed = {game["seed"]: game for game in reference_games}
        if len(reference_by_seed) != len(reference_games):
            raise ValueError("reference report contains duplicate game seeds")
        paired = []
        for game in candidate_games:
            other = reference_by_seed.get(game["seed"])
            if other is None:
                raise ValueError("development reports require identical game seeds")
            if game.get("candidate_seat") != other.get("candidate_seat"):
                raise ValueError("development reports require identical seats")
            difference = game["reward"] - other["reward"]
            paired.append({
                "seed": game["seed"],
                "candidate_seat": game["candidate_seat"],
                "candidate_outcome": game["outcome"],
                "reference_outcome": other["outcome"],
                "candidate_reward": game["reward"],
                "reference_reward": other["reward"],
                "reward_difference": difference,
            })
        differences = [row["reward_difference"] for row in paired]
        mean, ci = _mean_ci(differences)
        transition_counts = Counter(
            "improved" if row["reward_difference"] > 0
            else "worsened" if row["reward_difference"] < 0
            else "tied"
            for row in paired
        )
        per_policy.append({
            "opponent_policy": policy_name,
            "paired_games": len(paired),
            "seed_start": min(row["seed"] for row in paired),
            "seed_end": max(row["seed"] for row in paired),
            "candidate_wdl": _wdl(candidate_games),
            "reference_wdl": _wdl(reference_games),
            "paired_transitions": {
                "improved": transition_counts["improved"],
                "tied": transition_counts["tied"],
                "worsened": transition_counts["worsened"],
            },
            "reward_difference_counts": {
                "-1": sum(value == -1 for value in differences),
                "0": sum(value == 0 for value in differences),
                "+1": sum(value == 1 for value in differences),
            },
            "mean_paired_reward_difference": mean,
            "paired_reward_difference_ci95": ci,
            "paired_games_detail": paired,
        })
        all_differences.extend(differences)

    mean, ci = _mean_ci(all_differences)
    return {
        "schema": "yugioh-ai-development-comparison-v1",
        "candidate": candidate["candidate"],
        "reference": reference["candidate"],
        "configuration": {
            "development_deck": candidate["development_deck"],
            "experiment_evaluation_seed": candidate["seed"],
            "opponent_policies": sorted(candidate_rows),
            "games_per_policy": candidate["games_per_matchup"],
            "identical_seed_ranges": True,
            "random_opponent_seeded_per_game": True,
            "alternating_seats": True,
            "heldout_decks_used": [],
        },
        "summary": {
            "paired_games": len(all_differences),
            "candidate_wdl": _wdl_from_policies(candidate_rows),
            "reference_wdl": _wdl_from_policies(reference_rows),
            "mean_paired_reward_difference": mean,
            "paired_reward_difference_ci95": ci,
            "improvement_established": False,
        },
        "per_policy": per_policy,
        "uncertainty": (
            "The paired normal-approximation 95% interval is descriptive only. "
            "Development results do not establish improvement and do not "
            "support a promotion claim; the paired held-out promotion gate "
            "remains required."
        ),
    }


def _wdl(games: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(game["outcome"] for game in games)
    return {
        "wins": counts["win"],
        "draws": counts["draw"],
        "losses": counts["loss"],
    }


def _wdl_from_policies(rows: dict[str, dict[str, Any]]) -> dict[str, int]:
    counts = Counter()
    for row in rows.values():
        for key, value in _wdl(row["game_outcomes"]).items():
            counts[key] += value
    return {"wins": counts["wins"], "draws": counts["draws"], "losses": counts["losses"]}
