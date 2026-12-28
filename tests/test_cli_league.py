import json

import pytest

from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.agent.trainer import PPOTrainer
from kaiba_zero.cli import main


def test_train_cli_loads_frozen_league_checkpoints(tmp_path, monkeypatch):
    checkpoint = tmp_path / "past-policy.pt"
    loaded_policy = PolicyNetwork()
    loaded_paths = []
    trainers = []

    def fake_load_checkpoint(path):
        loaded_paths.append(path)
        return loaded_policy

    def tracking_trainer(*args, **kwargs):
        trainer = PPOTrainer(*args, **kwargs)
        trainers.append(trainer)
        return trainer

    monkeypatch.setattr("kaiba_zero.cli.load_checkpoint", fake_load_checkpoint)
    monkeypatch.setattr("kaiba_zero.cli.PPOTrainer", tracking_trainer)

    main([
        "train", "--deck", *[str(code) for code in range(1, 41)],
        "--iterations", "0", "--rollout-episodes", "1",
        "--opponent-policies", "pass",
        "--league-checkpoints", str(checkpoint),
        "--log", "", "--chart", "",
    ])

    assert loaded_paths == [str(checkpoint.resolve())]
    assert len(trainers) == 1
    league = trainers[0].opponent_pool.league_models
    assert len(league) == 1
    assert league[0] is not loaded_policy
    assert all(not parameter.requires_grad for parameter in league[0].parameters())


def test_league_preflight_reports_without_starting_training(
        tmp_path, monkeypatch):
    from kaiba_zero.experiment import PROJECT_ROOT

    experiment_path = (
        PROJECT_ROOT / "decks" / "league-ppo-2026-12.json")
    report = tmp_path / "league.preflight.json"
    baseline_manifest = (
        PROJECT_ROOT / "runs" / "frozen-final-update-1000"
        / "tcg-ppo-baseline.run.json")
    trainer_calls = []

    def forbidden_trainer(*args, **kwargs):
        trainer_calls.append((args, kwargs))
        raise AssertionError("preflight must not construct a trainer")

    monkeypatch.setattr("kaiba_zero.cli_commands.training.PPOTrainer",
                        forbidden_trainer)
    main([
        "league-preflight", "--experiment-file", str(experiment_path),
        "--checkpoint", str(tmp_path / "league.pt"),
        "--run-manifest", str(tmp_path / "league.run.json"),
        "--baseline-run-manifest", str(baseline_manifest),
        "--probe-games", "2", "--report", str(report),
    ])

    data = json.loads(report.read_text(encoding="utf-8"))
    assert trainer_calls == []
    assert data["schema"] == "yugioh-ai-league-preflight-v1"
    assert data["status"] == "ready"
    assert data["training_started"] is False
    assert data["heldout_decks_consumed"] is False
    assert data["planned_games"] == 32_000
    assert len(data["league_opponents"]) == 2
    assert data["probe"]["games"] == 2
    assert len(data["probe"]["outcomes"]) == 2

    with pytest.raises(ValueError, match="report already exists"):
        main([
            "league-preflight", "--experiment-file", str(experiment_path),
            "--checkpoint", str(tmp_path / "league.pt"),
            "--run-manifest", str(tmp_path / "league.run.json"),
            "--baseline-run-manifest", str(baseline_manifest),
            "--probe-games", "2", "--report", str(report),
        ])


def test_train_cli_prevents_overwriting_a_league_checkpoint(tmp_path):
    checkpoint = tmp_path / "policy.pt"
    ids = [str(code) for code in range(1, 41)]

    with pytest.raises(ValueError, match="must not overwrite a league opponent"):
        main([
            "train", "--deck", *ids, "--iterations", "0",
            "--league-checkpoints", str(checkpoint),
            "--checkpoint", str(checkpoint), "--log", "", "--chart", "",
        ])

