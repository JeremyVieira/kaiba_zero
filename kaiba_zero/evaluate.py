"""Evaluation: trained policy vs baselines over real duels (Phase 4 step 2)."""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable

import torch

from .agent.neural_policy import NeuralPolicy
from .agent.policy import PolicyNetwork
from .agent.search import BoundedSearchPolicy
from .deck import Deck
from .engine.ygopro import PassPolicy, RandomPolicy, YgoproEngine


def save_checkpoint(net: PolicyNetwork, path: str) -> None:
    torch.save(net.state_dict(), path)


def load_checkpoint(path: str, net: PolicyNetwork | None = None) -> PolicyNetwork:
    net = net or PolicyNetwork()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    incompatible = net.load_state_dict(state, strict=False)
    compatible_missing_keys = {
        key for key in net.state_dict()
        if key.startswith(("candidate_head.", "value_head."))
    }
    if incompatible.unexpected_keys or not set(incompatible.missing_keys).issubset(
            compatible_missing_keys):
        raise RuntimeError(
            "checkpoint is incompatible with the current policy architecture: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}")
    return net


def win_rate(deck: Deck, opponent: Deck, policy, n_games: int = 8,
             seed: int = 0, opponent_policy=None) -> float:
    """Mean score when deck uses policy against an independently controlled opponent."""
    return benchmark_matchup(
        deck, opponent, policy, opponent_policy or policy,
        n_games=n_games, seed=seed,
    )["score"]


def benchmark_matchup(deck_a: Deck, deck_b: Deck, policy_a=None, policy_b=None,
                      n_games: int = 20, seed: int = 0,
                      policy_b_factory=None) -> dict:
    """Compare two deck-policy pairs with alternating seats and paired seeds.

    ``policy_b_factory`` may create a fresh opponent policy for each game.
    This is required for genuinely pairable random-opponent evaluations.
    """
    if n_games <= 0:
        raise ValueError("n_games must be positive")
    policy_a = policy_a or PassPolicy()
    policy_b = policy_b or PassPolicy()
    scores = []
    game_outcomes = []
    wins = draws = losses = message_cap_draws = 0
    for i in range(n_games):
        duel_seed = seed + i
        if policy_b_factory is not None:
            policy_b = policy_b_factory(duel_seed)
        a_is_player0 = i % 2 == 0
        if a_is_player0:
            engine = YgoproEngine(policy=policy_a, opponent_policy=policy_b)
            result = engine.duel(deck_a, deck_b, seed=duel_seed)
            a_player = 0
        else:
            engine = YgoproEngine(policy=policy_b, opponent_policy=policy_a)
            result = engine.duel(deck_b, deck_a, seed=duel_seed)
            a_player = 1
        if result.winner == -1:
            score = 0.5
            draws += 1
            if result.message_cap_hit:
                message_cap_draws += 1
        elif result.winner == a_player:
            score = 1.0
            wins += 1
        elif result.winner in (0, 1):
            score = 0.0
            losses += 1
        else:
            raise ValueError(f"unexpected duel winner value: {result.winner}")
        scores.append(score)
        game_outcomes.append({
            "seed": duel_seed,
            "reward": score,
            "outcome": (
                "draw" if result.winner == -1
                else "win" if result.winner == a_player else "loss"
            ),
            "message_cap_hit": bool(result.message_cap_hit),
            "candidate_seat": "first" if a_is_player0 else "second",
        })
    mean = sum(scores) / n_games
    margin = (1.96 * statistics.stdev(scores) / math.sqrt(n_games)
              if n_games > 1 else 0.0)
    return {
        "games": n_games,
        "wins": wins,
        "draws": draws,
        "message_cap_draws": message_cap_draws,
        "losses": losses,
        "win_rate": wins / n_games,
        "draw_rate": draws / n_games,
        "loss_rate": losses / n_games,
        "score": mean,
        "score_ci95": [max(0.0, mean - margin), min(1.0, mean + margin)],
        "seed_start": seed,
        "alternated_seats": True,
        "game_outcomes": game_outcomes,
    }


def benchmark_search(
    deck: Deck,
    opponent: Deck,
    net: PolicyNetwork,
    n_games: int = 20,
    seed: int = 0,
    top_k: int = 3,
    prompt_budget: int = 2,
    opponent_policy: str = "pass",
    rollout_samples: int = 1,
    stochastic_rollouts: bool = False,
    max_messages: int = 200_000,
) -> dict:
    """Compare greedy and bounded-search policies on matched real duels."""
    if n_games <= 0:
        raise ValueError("n_games must be positive")
    if top_k < 1:
        raise ValueError("top_k must be at least one")
    if prompt_budget < 0:
        raise ValueError("prompt_budget cannot be negative")
    if opponent_policy not in ("pass", "random"):
        raise ValueError("opponent_policy must be 'pass' or 'random'")
    if rollout_samples < 1:
        raise ValueError("rollout_samples must be at least one")
    if max_messages < 1:
        raise ValueError("max_messages must be positive")

    baseline_scores = []
    search_scores = []
    baseline_seconds = 0.0
    search_seconds = 0.0

    for index in range(n_games):
        deck_is_player0 = index % 2 == 0
        duel_seed = seed + index
        variants = ("baseline", "search") if index % 2 == 0 else (
            "search", "baseline")

        for variant in variants:
            target_policy = (
                NeuralPolicy(net, greedy=True)
                if variant == "baseline"
                else BoundedSearchPolicy(
                    net, greedy=True, top_k=top_k,
                    prompt_budget=prompt_budget,
                    rollout_samples=rollout_samples,
                    stochastic_rollouts=stochastic_rollouts)
            )
            opponent_agent = (
                PassPolicy() if opponent_policy == "pass"
                else RandomPolicy(seed + 2_000_003 + index)
            )
            if deck_is_player0:
                engine = YgoproEngine(
                    max_messages=max_messages,
                    policy=target_policy, opponent_policy=opponent_agent)
                first_deck, second_deck = deck, opponent
                target_player = 0
            else:
                engine = YgoproEngine(
                    max_messages=max_messages,
                    policy=opponent_agent, opponent_policy=target_policy)
                first_deck, second_deck = opponent, deck
                target_player = 1

            started = time.perf_counter()
            result = engine.duel(first_deck, second_deck, seed=duel_seed)
            duration = time.perf_counter() - started
            if result.winner == -1:
                score = 0.5
            elif result.winner == target_player:
                score = 1.0
            elif result.winner in (0, 1):
                score = 0.0
            else:
                raise ValueError(f"unexpected duel winner value: {result.winner}")

            if variant == "baseline":
                baseline_scores.append(score)
                baseline_seconds += duration
            else:
                search_scores.append(score)
                search_seconds += duration

    differences = [
        search_score - baseline_score
        for baseline_score, search_score in zip(
            baseline_scores, search_scores)
    ]
    paired_delta = sum(differences) / n_games
    if n_games > 1:
        margin = 1.96 * statistics.stdev(differences) / math.sqrt(n_games)
        paired_ci95 = [paired_delta - margin, paired_delta + margin]
    else:
        paired_ci95 = None

    def summarize(scores: list[float], elapsed: float) -> dict:
        wins = scores.count(1.0)
        draws = scores.count(0.5)
        losses = scores.count(0.0)
        return {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": sum(scores) / n_games,
            "seconds_per_game": elapsed / n_games,
        }

    baseline = summarize(baseline_scores, baseline_seconds)
    search = summarize(search_scores, search_seconds)
    return {
        "games": n_games,
        "seed_start": seed,
        "alternated_seats": True,
        "opponent_policy": opponent_policy,
        "top_k": top_k,
        "prompt_budget": prompt_budget,
        "rollout_samples": rollout_samples,
        "stochastic_rollouts": stochastic_rollouts,
        "max_messages": max_messages,
        "baseline": baseline,
        "search": search,
        "paired_score_delta": paired_delta,
        "paired_score_ci95": paired_ci95,
        "added_seconds_per_game": (
            search["seconds_per_game"] - baseline["seconds_per_game"]),
    }


def _benchmark_paired_policies(
    deck: Deck,
    heldout_opponents: list[Deck],
    candidate_net: PolicyNetwork,
    reference_net: PolicyNetwork,
    candidate_policy: Callable[[PolicyNetwork], object],
    reference_policy: Callable[[PolicyNetwork], object],
    n_games_per_deck: int,
    seed: int,
    opponent_policy: str,
) -> dict:
    if len(heldout_opponents) < 2:
        raise ValueError("paired evaluation requires at least two held-out decks")
    signatures = [
        (tuple(sorted(opponent.main)), tuple(sorted(opponent.extra)))
        for opponent in heldout_opponents
    ]
    if len(set(signatures)) != len(signatures):
        raise ValueError("held-out evaluation decks must be distinct")
    if n_games_per_deck < 2:
        raise ValueError(
            "paired evaluation requires at least two games per deck")
    if opponent_policy not in ("pass", "random"):
        raise ValueError("opponent_policy must be 'pass' or 'random'")

    candidate_scores: list[float] = []
    reference_scores: list[float] = []
    per_deck = []
    candidate_seconds = 0.0
    reference_seconds = 0.0

    def play(
        target_policy,
        opponent_deck: Deck,
        game_index: int,
        deck_is_player0: bool,
        duel_seed: int,
    ) -> tuple[float, float]:
        opponent_agent = (
            PassPolicy() if opponent_policy == "pass"
            else RandomPolicy(seed + 2_000_003 + game_index)
        )
        if deck_is_player0:
            engine = YgoproEngine(
                policy=target_policy, opponent_policy=opponent_agent)
            first_deck, second_deck = deck, opponent_deck
            target_player = 0
        else:
            engine = YgoproEngine(
                policy=opponent_agent, opponent_policy=target_policy)
            first_deck, second_deck = opponent_deck, deck
            target_player = 1

        started = time.perf_counter()
        result = engine.duel(first_deck, second_deck, seed=duel_seed)
        elapsed = time.perf_counter() - started
        if result.winner == -1:
            score = 0.5
        elif result.winner == target_player:
            score = 1.0
        elif result.winner in (0, 1):
            score = 0.0
        else:
            raise ValueError(f"unexpected duel winner value: {result.winner}")
        return score, elapsed

    for deck_index, opponent_deck in enumerate(heldout_opponents):
        deck_candidate_scores = []
        deck_reference_scores = []
        for game_index in range(n_games_per_deck):
            global_index = deck_index * n_games_per_deck + game_index
            duel_seed = seed + global_index
            deck_is_player0 = game_index % 2 == 0
            variants = (
                (("candidate", candidate_policy(candidate_net)),
                 ("reference", reference_policy(reference_net)))
                if game_index % 2 == 0 else
                (("reference", reference_policy(reference_net)),
                 ("candidate", candidate_policy(candidate_net)))
            )
            game_scores = {}
            for name, target in variants:
                score, elapsed = play(
                    target, opponent_deck, global_index,
                    deck_is_player0, duel_seed)
                game_scores[name] = score
                if name == "candidate":
                    candidate_seconds += elapsed
                else:
                    reference_seconds += elapsed
            deck_candidate_scores.append(game_scores["candidate"])
            deck_reference_scores.append(game_scores["reference"])

        candidate_scores.extend(deck_candidate_scores)
        reference_scores.extend(deck_reference_scores)
        per_deck.append({
            "deck_index": deck_index,
            "games": n_games_per_deck,
            "candidate_score": sum(deck_candidate_scores) / n_games_per_deck,
            "reference_score": sum(deck_reference_scores) / n_games_per_deck,
            "paired_score_delta": sum(
                candidate - reference
                for candidate, reference in zip(
                    deck_candidate_scores, deck_reference_scores)
            ) / n_games_per_deck,
        })

    differences = [
        candidate - reference
        for candidate, reference in zip(candidate_scores, reference_scores)
    ]
    paired_delta = sum(differences) / len(differences)
    if len(differences) > 1:
        margin = 1.96 * statistics.stdev(differences) / math.sqrt(
            len(differences))
        paired_ci95 = [paired_delta - margin, paired_delta + margin]
    else:
        paired_ci95 = None

    def summarize(scores: list[float], elapsed: float) -> dict:
        return {
            "wins": scores.count(1.0),
            "draws": scores.count(0.5),
            "losses": scores.count(0.0),
            "score": sum(scores) / len(scores),
            "seconds_per_game": elapsed / len(scores),
        }

    return {
        "heldout_decks": len(heldout_opponents),
        "games_per_deck": n_games_per_deck,
        "games": len(differences),
        "seed_start": seed,
        "alternated_seats": True,
        "opponent_policy": opponent_policy,
        "candidate": summarize(candidate_scores, candidate_seconds),
        "reference": summarize(reference_scores, reference_seconds),
        "per_deck": per_deck,
        "paired_score_delta": paired_delta,
        "paired_score_ci95": paired_ci95,
    }


def benchmark_promotion(
    deck: Deck,
    heldout_opponents: list[Deck],
    challenger: PolicyNetwork,
    incumbent: PolicyNetwork,
    n_games_per_deck: int = 20,
    seed: int = 0,
    opponent_policy: str = "pass",
) -> dict:
    """Compare challenger and incumbent over paired held-out real duels."""
    result = _benchmark_paired_policies(
        deck, heldout_opponents, challenger, incumbent,
        lambda net: NeuralPolicy(net, greedy=True),
        lambda net: NeuralPolicy(net, greedy=True),
        n_games_per_deck, seed, opponent_policy,
    )
    result["challenger"] = result.pop("candidate")
    result["incumbent"] = result.pop("reference")
    for row in result["per_deck"]:
        row["challenger_score"] = row.pop("candidate_score")
        row["incumbent_score"] = row.pop("reference_score")
    result["promotion_recommended"] = (
        result["paired_score_ci95"] is not None
        and result["paired_score_ci95"][0] > 0.0
    )
    return result


def benchmark_distillation(
    deck: Deck,
    heldout_opponents: list[Deck],
    student: PolicyNetwork,
    teacher: PolicyNetwork,
    n_games_per_deck: int = 20,
    seed: int = 0,
    opponent_policy: str = "random",
    top_k: int = 3,
    prompt_budget: int = 2,
) -> dict:
    """Compare greedy student to bounded-search teacher on paired duels."""
    if top_k < 1:
        raise ValueError("top_k must be at least one")
    if prompt_budget < 0:
        raise ValueError("prompt_budget cannot be negative")
    result = _benchmark_paired_policies(
        deck, heldout_opponents, student, teacher,
        lambda net: NeuralPolicy(net, greedy=True),
        lambda net: BoundedSearchPolicy(
            net, greedy=True, top_k=top_k, prompt_budget=prompt_budget),
        n_games_per_deck, seed, opponent_policy,
    )
    result["student"] = result.pop("candidate")
    result["planner"] = result.pop("reference")
    student_seconds = result["student"]["seconds_per_game"]
    planner_seconds = result["planner"]["seconds_per_game"]
    result["student_planner_speedup"] = (
        planner_seconds / student_seconds if student_seconds > 0 else None)
    result["top_k"] = top_k
    result["prompt_budget"] = prompt_budget
    return result


def evaluate(net: PolicyNetwork, deck: Deck, opponent: Deck,
             n_games: int = 8, seed: int = 0) -> dict:
    """Compare trained (greedy) policy vs pass baseline, all on the real core."""
    trained = win_rate(deck, opponent, NeuralPolicy(net, greedy=True),
                       n_games=n_games, seed=seed, opponent_policy=PassPolicy())
    baseline = win_rate(deck, opponent, PassPolicy(), n_games=n_games,
                        seed=seed, opponent_policy=PassPolicy())
    return {"trained": trained, "pass_baseline": baseline, "games": n_games}
