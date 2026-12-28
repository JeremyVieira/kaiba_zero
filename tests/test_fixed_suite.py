"""Focused tests for the reproducible fixed-opponent evaluation suite."""
import json

import pytest

from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.cli import main
from kaiba_zero.engine.base import DuelResult
from kaiba_zero.experiment import PROJECT_ROOT, load_baseline_experiment
from kaiba_zero.fixed_suite import (
    OpponentSpec, compare_fixed_reports, run_fixed_suite,
)


EXPERIMENT = str(PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json")


def _identity():
    return {"path": "candidate.pt", "sha256": "0" * 64,
            "architecture_fingerprint": "a" * 64,
            "model_fingerprint": "b" * 64}


def _fake_duel_factory(calls):
    def fake_duel(self, first, second, seed):
        calls.append((self.policy.name, self.opponent_policy.name, seed))
        if len(calls) == 2:
            return DuelResult(winner=-1, turns=1, message_cap_hit=True)
        return DuelResult(
            winner=0 if len(calls) % 2 else 1,
            turns=1,
        )
    return fake_duel


def test_fixed_suite_is_deterministic_and_marks_heldout(monkeypatch):
    from kaiba_zero.engine.base import DuelResult
    calls = []
    monkeypatch.setattr(
        "kaiba_zero.fixed_suite.YgoproEngine.duel", _fake_duel_factory(calls))
    experiment = load_baseline_experiment(EXPERIMENT)
    opponents = [OpponentSpec("random", "random"), OpponentSpec("pass", "pass")]

    first = run_fixed_suite(
        experiment, PolicyNetwork(), _identity(), opponents,
        games_per_matchup=2, seed=17)
    first_calls = list(calls)
    calls.clear()
    second = run_fixed_suite(
        experiment, PolicyNetwork(), _identity(), opponents,
        games_per_matchup=2, seed=17)

    assert first == second
    assert first_calls == calls
    assert first["configuration"]["both_seats"] is True
    assert set(first["per_seat"]) == {"candidate_first", "candidate_second"}
    assert set(first["per_opponent"]) == {"random", "pass"}
    heldout = [row for row in first["results"]
               if row["deck"]["role"] == "heldout"]
    assert heldout
    assert all(row["deck"]["heldout"] for row in heldout)
    assert all("do_not_tune" in row["deck"]["tuning_use"]
               for row in heldout)
    assert first["summary"]["message_cap_draws"] == 1
    assert first["frozen_baseline"]["status"] == "not_available"


def test_fixed_suite_rejects_unpaired_game_count(monkeypatch):
    experiment = load_baseline_experiment(EXPERIMENT)
    with pytest.raises(ValueError, match="even number"):
        run_fixed_suite(
            experiment, PolicyNetwork(), _identity(),
            [OpponentSpec("pass", "pass")], games_per_matchup=3, seed=1)


def test_fixed_comparison_aligns_matched_matchups():
    common = {
        "candidate": _identity(),
        "configuration": {"games_per_matchup": 2, "base_seed": 1},
        "summary": {"reward_mean": 0.6},
    }
    candidate = {
        **common,
        "results": [{
            "opponent": {"name": "pass"}, "deck": {"name": "D", "role": "heldout"},
            "seat": "candidate_first", "reward_mean": 0.75,
        }],
    }
    reference = {
        **common,
        "candidate": {**_identity(), "sha256": "1" * 64},
        "summary": {"reward_mean": 0.5},
        "results": [{
            "opponent": {"name": "pass"}, "deck": {"name": "D", "role": "heldout"},
            "seat": "candidate_first", "reward_mean": 0.5,
        }],
    }
    comparison = compare_fixed_reports(candidate, reference)
    assert comparison["summary"]["mean_matched_reward_difference"] == 0.25
    assert comparison["summary"]["improvement_established"] is False
    assert "descriptive" in comparison["uncertainty"]


def test_fixed_comparison_retains_paired_per_game_outcomes():
    common = {
        "candidate": _identity(),
        "configuration": {"games_per_matchup": 2, "base_seed": 1},
        "summary": {"reward_mean": 0.6},
    }
    row = {
        "opponent": {"name": "pass"}, "deck": {"name": "D", "role": "heldout"},
        "seat": "candidate_first", "reward_mean": 0.75,
    }
    candidate = {
        **common,
        "results": [{**row, "game_outcomes": [
            {"seed": 10, "reward": 1.0, "outcome": "win"},
            {"seed": 11, "reward": 0.0, "outcome": "loss"},
        ]}],
    }
    reference = {
        **common,
        "candidate": {**_identity(), "sha256": "1" * 64},
        "summary": {"reward_mean": 0.5},
        "results": [{**row, "reward_mean": 0.5, "game_outcomes": [
            {"seed": 10, "reward": 0.0, "outcome": "loss"},
            {"seed": 11, "reward": 0.0, "outcome": "loss"},
        ]}],
    }
    comparison = compare_fixed_reports(candidate, reference)
    assert comparison["summary"]["paired_games"] == 2
    assert comparison["summary"]["mean_paired_game_reward_difference"] == 0.5
    assert len(comparison["per_game"]) == 2


def test_fixed_evaluate_cli_writes_report(monkeypatch, tmp_path):
    calls = []

    def fake_run(experiment, net, identity, opponents, **kwargs):
        calls.append((experiment, opponents, kwargs))
        return {
            "schema": "yugioh-ai-fixed-evaluation-v1",
            "candidate": identity,
            "frozen_baseline": {"status": "not_available"},
            "configuration": {"games_per_matchup": kwargs["games_per_matchup"]},
            "summary": {
                "wins": 1, "draws": 0, "losses": 1, "message_cap_draws": 0,
                "reward_mean": 0.5, "games": 2, "candidate_decisions": 12,
            },
            "per_opponent": {}, "per_deck": {}, "per_seat": {}, "results": [],
        }

    monkeypatch.setattr("kaiba_zero.cli.load_checkpoint", lambda path: PolicyNetwork())
    monkeypatch.setattr(
        "kaiba_zero.cli_commands.evaluation.checkpoint_identity",
        lambda path, net: _identity())
    monkeypatch.setattr("kaiba_zero.cli_commands.evaluation.run_fixed_suite", fake_run)
    report_path = tmp_path / "report.json"
    main([
        "fixed-evaluate", "--experiment-file", EXPERIMENT,
        "--checkpoint", "candidate.pt", "--games-per-matchup", "2",
        "--seed", "5", "--report", str(report_path),
    ])

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "yugioh-ai-fixed-evaluation-v1"
    assert calls[0][2] == {"games_per_matchup": 2, "seed": 5,
                           "max_messages": 200_000, "frozen_baseline": None}
    assert [opponent.kind for opponent in calls[0][1]] == ["random", "pass"]

