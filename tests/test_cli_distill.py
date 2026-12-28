import os

import pytest

from kaiba_zero.agent.distillation import SearchDemonstration
from kaiba_zero.agent.policy import ACTION_FEATURE_DIM, STATE_DIM, PolicyNetwork
from kaiba_zero.cli import main


def test_distill_cli_collects_trains_and_saves_checkpoint_and_data(
        tmp_path, monkeypatch, capsys):
    teacher_path = tmp_path / "teacher.pt"
    output_path = tmp_path / "student.pt"
    data_path = tmp_path / "teacher-data.pt"
    teacher = PolicyNetwork()
    calls = {}
    example = SearchDemonstration(
        state=[0.0] * STATE_DIM,
        actions=[0, 1],
        action_features=[[0.0] * ACTION_FEATURE_DIM] * 2,
        feature_mask=[True, True],
        target_probabilities=[0.25, 0.75],
        value_target=0.8,
        dynamic_actions=False,
    )

    def fake_collect(deck, opponent, net, **kwargs):
        calls["collect"] = deck.main[0], opponent.main[0], net, kwargs
        return [example]

    def fake_distill(net, demonstrations, **kwargs):
        calls["distill"] = net, demonstrations, kwargs
        return {
            "examples": 1, "policy_examples": 1, "epochs": 2,
            "policy_loss": 0.2, "value_loss": 0.1,
        }

    monkeypatch.setattr("kaiba_zero.cli.load_checkpoint", lambda path: teacher)
    monkeypatch.setattr(
        "kaiba_zero.cli.collect_search_demonstrations", fake_collect)
    monkeypatch.setattr("kaiba_zero.cli.distill_search_policy", fake_distill)
    monkeypatch.setattr(
        "kaiba_zero.cli.save_checkpoint",
        lambda net, path: calls.update(saved=(net, path)))
    monkeypatch.setattr(
        "kaiba_zero.cli.save_demonstrations",
        lambda examples, path: calls.update(data=(examples, path)))

    main([
        "distill",
        "--deck", *[str(code) for code in range(1, 41)],
        "--opponent", *[str(code) for code in range(101, 141)],
        "--teacher-checkpoint", str(teacher_path),
        "--output", str(output_path),
        "--data-output", str(data_path),
        "--games", "4", "--seed", "12", "--top-k", "2",
        "--prompt-budget", "1", "--temperature", "0.5",
        "--opponent-policy", "pass", "--epochs", "2",
        "--batch-size", "8", "--learning-rate", "0.001",
        "--value-coefficient", "0.25",
    ])

    collect = calls["collect"]
    assert collect[:2] == (1, 101)
    assert collect[2] is teacher
    assert collect[3] == {
        "games": 4, "seed": 12, "top_k": 2,
        "prompt_budget": 1, "temperature": 0.5,
        "opponent_policy": "pass",
    }
    distilled_net, examples, options = calls["distill"]
    assert distilled_net is calls["saved"][0]
    assert distilled_net is not teacher
    assert examples == [example]
    assert options == {
        "epochs": 2, "batch_size": 8, "learning_rate": 0.001,
        "value_coefficient": 0.25,
    }
    assert calls["saved"][1] == os.path.abspath(output_path)
    assert calls["data"] == ([example], os.path.abspath(data_path))
    assert "distilled 1 planner decisions" in capsys.readouterr().out


def test_distill_cli_rejects_overwriting_teacher_checkpoint(tmp_path):
    teacher_path = tmp_path / "same.pt"
    ids = [str(code) for code in range(1, 41)]

    with pytest.raises(ValueError, match="paths must be different"):
        main([
            "distill",
            "--deck", *ids, "--opponent", *ids,
            "--teacher-checkpoint", str(teacher_path),
            "--output", str(teacher_path),
        ])


def test_distill_cli_reuses_saved_demonstrations_without_decks(
        tmp_path, monkeypatch):
    teacher_path = tmp_path / "teacher.pt"
    data_path = tmp_path / "demonstrations.pt"
    output_path = tmp_path / "student.pt"
    teacher = PolicyNetwork()
    example = SearchDemonstration(
        state=[0.0] * STATE_DIM,
        actions=[0],
        action_features=[[0.0] * ACTION_FEATURE_DIM],
        feature_mask=[True],
        target_probabilities=[1.0],
        value_target=0.5,
        dynamic_actions=False,
    )
    calls = {}

    monkeypatch.setattr("kaiba_zero.cli.load_checkpoint", lambda path: teacher)
    monkeypatch.setattr(
        "kaiba_zero.cli.load_demonstrations",
        lambda path: calls.update(loaded=path) or [example])
    monkeypatch.setattr(
        "kaiba_zero.cli.distill_search_policy",
        lambda net, demonstrations, **kwargs: calls.update(
            examples=demonstrations) or {
                "examples": 1, "epochs": 1,
                "policy_examples": 1,
                "policy_loss": 0.0, "value_loss": 0.0,
            })
    monkeypatch.setattr(
        "kaiba_zero.cli.save_checkpoint",
        lambda net, path: calls.update(saved=path))

    main([
        "distill", "--data-input", str(data_path),
        "--teacher-checkpoint", str(teacher_path),
        "--output", str(output_path),
    ])

    assert calls["loaded"] == os.path.abspath(data_path)
    assert calls["examples"] == [example]
    assert calls["saved"] == os.path.abspath(output_path)

