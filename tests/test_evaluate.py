"""Tests for evaluation + checkpointing (Phase 4 step 2)."""
import os

import pytest
import torch

from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.deck import Deck
from kaiba_zero.evaluate import (benchmark_matchup, evaluate, load_checkpoint,
                                save_checkpoint)

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK = [32864] * 40
OPP = [89631139] * 40


def test_checkpoint_roundtrip(tmp_path):
    net = PolicyNetwork()
    path = str(tmp_path / "ckpt.pt")
    save_checkpoint(net, path)
    loaded = load_checkpoint(path)
    for a, b in zip(net.parameters(), loaded.parameters()):
        assert torch.equal(a, b)


def test_legacy_checkpoint_loads_with_candidate_head_defaults(tmp_path):
    net = PolicyNetwork()
    legacy = {key: value for key, value in net.state_dict().items()
              if not key.startswith(("candidate_head.", "value_head."))}
    path = str(tmp_path / "legacy.pt")
    torch.save(legacy, path)

    loaded = load_checkpoint(path)

    assert torch.equal(net.net[0].weight, loaded.net[0].weight)
    assert torch.count_nonzero(loaded.candidate_head[-1].weight) == 0
    assert loaded.value(torch.zeros(928)).ndim == 0


def test_checkpoint_rejects_incompatible_candidate_feature_width(tmp_path):
    net = PolicyNetwork()
    state = net.state_dict()
    state["candidate_head.0.weight"] = state["candidate_head.0.weight"][:, :-4]
    path = str(tmp_path / "old-candidate-head.pt")
    torch.save(state, path)

    with pytest.raises(RuntimeError, match="size mismatch"):
        load_checkpoint(path)


def test_evaluate_returns_both_scores(monkeypatch):
    calls = []

    def fake_win_rate(deck, opponent, policy, n_games, seed, opponent_policy):
        calls.append((policy, n_games, seed, opponent_policy))
        return 0.75 if len(calls) == 1 else 0.5

    monkeypatch.setattr("kaiba_zero.evaluate.win_rate", fake_win_rate)
    result = evaluate(PolicyNetwork(), Deck(main=DECK), Deck(main=OPP),
                      n_games=2, seed=42)
    assert set(result.keys()) == {"trained", "pass_baseline", "games"}
    assert 0.0 <= result["trained"] <= 1.0
    assert 0.0 <= result["pass_baseline"] <= 1.0
    assert result["games"] == 2
    assert len(calls) == 2
    assert [call[1:3] for call in calls] == [(2, 42), (2, 42)]
    assert all(call[3] is not None for call in calls)


def test_benchmark_alternates_seats_and_reports_outcomes(monkeypatch):
    from kaiba_zero.engine.base import DuelResult

    deck_a, deck_b = Deck(main=DECK), Deck(main=OPP)
    policy_a, policy_b = object(), object()
    calls = []

    def fake_duel(self, first, second, seed):
        calls.append((self.policy, self.opponent_policy, first, second, seed))
        if len(calls) == 1:
            return DuelResult(winner=0, turns=1)
        return DuelResult(
            winner=-1, turns=1, message_cap_hit=True)

    monkeypatch.setattr("kaiba_zero.evaluate.YgoproEngine.duel", fake_duel)
    result = benchmark_matchup(deck_a, deck_b, policy_a, policy_b,
                               n_games=2, seed=10)
    assert calls == [
        (policy_a, policy_b, deck_a, deck_b, 10),
        (policy_b, policy_a, deck_b, deck_a, 11),
    ]
    assert result["wins"] == 1 and result["losses"] == 0
    assert result["draws"] == 1 and result["message_cap_draws"] == 1
    assert result["score"] == 0.75
    assert result["score_ci95"][0] == pytest.approx(0.26)
    assert result["score_ci95"][1] == pytest.approx(1.0)
    assert result["game_outcomes"] == [
        {"seed": 10, "reward": 1.0, "outcome": "win",
         "message_cap_hit": False, "candidate_seat": "first"},
        {"seed": 11, "reward": 0.5, "outcome": "draw",
         "message_cap_hit": True, "candidate_seat": "second"},
    ]

