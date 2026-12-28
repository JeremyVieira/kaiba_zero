"""Integration: run a full real duel driven by the neural policy."""
import os

import pytest
import torch

from kaiba_zero.agent.neural_policy import NeuralPolicy
from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.deck import Deck
from kaiba_zero.engine.ygopro import YgoproEngine

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK = [32864] * 40


def _choose_progressing_action(state_vec, legal, greedy=False,
                               action_features=None):
    action = 7 if 7 in legal else 3 if 3 in legal else legal[0]
    return action, torch.tensor(0.0)


def test_neural_policy_completes_real_duel(monkeypatch):
    net = PolicyNetwork()
    monkeypatch.setattr(net, "act", _choose_progressing_action)
    engine = YgoproEngine(policy=NeuralPolicy(net))
    result = engine.duel(Deck(main=DECK), Deck(main=DECK), seed=3,
                         record_moves=True)
    assert result.winner in (0, 1, -1)
    assert result.moves
    assert result.moves[-1]["type"] == "win"


def test_greedy_neural_policy_deterministic(monkeypatch):
    net = PolicyNetwork()
    monkeypatch.setattr(net, "act", _choose_progressing_action)
    engine = YgoproEngine(policy=NeuralPolicy(net, greedy=True))
    r1 = engine.duel(Deck(main=DECK), Deck(main=DECK), seed=11)
    r2 = engine.duel(Deck(main=DECK), Deck(main=DECK), seed=11)
    assert r1.winner == r2.winner

