"""Deck optimizer scored by real duels (Phase 3 step 1).

Fitness of a deck = mean score over N real duels on ocgcore.dll against a
fixed opponent deck, driven by a fixed policy. No stub, no heuristic —
the core decides every game.
"""
from __future__ import annotations

from .agent.neural_policy import NeuralPolicy
from .agent.policy import PolicyNetwork
from .deck import Deck
from .engine.ygopro import YgoproEngine


def evaluate_deck(deck: Deck, opponent: Deck, n_games: int = 4, seed: int = 0,
                  net: PolicyNetwork | None = None) -> float:
    """Play n_games real duels (deck as player 0) and return mean score."""
    engine = YgoproEngine(policy=NeuralPolicy(net or PolicyNetwork(), greedy=True))
    total = 0.0
    for i in range(n_games):
        result = engine.duel(deck, opponent, seed=seed + i)
        total += result.score
    return total / n_games
