"""Smoke tests for the CLI (Phase 4 step 1)."""
import json
import os

import pytest

from kaiba_zero.cli import main

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK = [str(32864)] * 40
OPP = [str(89631139)] * 40


def test_cli_duel(capsys, monkeypatch):
    monkeypatch.setattr("kaiba_zero.cli.evaluate_deck", lambda *args, **kwargs: 0.5)
    main(["duel", "--deck", *DECK, "--opponent", *OPP, "--games", "1", "--seed", "1"])
    out = capsys.readouterr().out
    assert "win rate" in out


def test_cli_benchmark_reports_matchup_statistics(capsys, monkeypatch):
    monkeypatch.setattr(
        "kaiba_zero.cli.benchmark_matchup",
        lambda *args, **kwargs: {
            "wins": 2, "draws": 1, "losses": 1, "score": 0.625,
            "score_ci95": [0.2, 0.9], "games": 4, "seed_start": 3,
        },
    )
    main(["benchmark", "--deck", *DECK, "--opponent", *OPP,
          "--games", "4", "--seed", "3"])
    out = capsys.readouterr().out
    assert "wins/draws/losses: 2/1/1" in out
    assert "95% CI 0.200-0.900" in out


def test_cli_benchmark_runs_all_opponent_files(tmp_path, monkeypatch, capsys):
    from kaiba_zero.deck import Deck

    own = tmp_path / "own.ydk"
    opp1 = tmp_path / "opp1.ydk"
    opp2 = tmp_path / "opp2.ydk"
    own.write_text(Deck(main=list(range(1, 41))).to_ydk())
    opp1.write_text(Deck(main=list(range(101, 141))).to_ydk())
    opp2.write_text(Deck(main=list(range(201, 241))).to_ydk())
    calls = []

    def fake_benchmark(deck_a, deck_b, policy_a, policy_b, n_games, seed):
        calls.append((deck_b.main[0], policy_a.name, policy_b.name))
        return {
            "wins": 0, "draws": 1, "losses": 0, "score": 0.5,
            "score_ci95": [0.5, 0.5], "games": 1, "seed_start": seed,
        }

    monkeypatch.setattr("kaiba_zero.cli.benchmark_matchup", fake_benchmark)
    main(["benchmark", "--deck-file", str(own), "--opponent-files",
          str(opp1), str(opp2), "--policy-a", "random", "--games", "1"])
    assert calls == [(101, "random", "pass"), (201, "random", "pass")]
    assert capsys.readouterr().out.count("opponent:") == 2


def test_cli_train(capsys, monkeypatch):
    from kaiba_zero.engine.base import DuelResult
    monkeypatch.setattr(
        "kaiba_zero.agent.trainer.PPOTrainer._play_one",
        lambda self, seed, matchup, agent_player: (
            [], DuelResult(winner=0, turns=1)),
    )
    main([
        "train", "--deck", *DECK, "--iterations", "1", "--seed", "2",
        "--log", "", "--chart", "",
    ])
    out = capsys.readouterr().out
    assert "trained 4 duels" in out


def test_cli_train_uses_opponent_pool_and_evaluates_heldout_decks(
        tmp_path, monkeypatch, capsys):
    from kaiba_zero.deck import Deck
    from kaiba_zero.engine.base import DuelResult

    training_file = tmp_path / "training.ydk"
    opponent_file = tmp_path / "opponent.ydk"
    heldout_file = tmp_path / "heldout.ydk"
    training_file.write_text(Deck(main=list(range(1, 41))).to_ydk())
    opponent_file.write_text(Deck(main=list(range(101, 141))).to_ydk())
    heldout_file.write_text(Deck(main=list(range(201, 241))).to_ydk())

    pool_calls = []
    evaluation_calls = []

    def fake_play_one(self, seed, matchup, agent_player):
        pool_calls.append((
            None if matchup.deck is None else matchup.deck.main[0],
            matchup.policy, agent_player,
        ))
        winner = agent_player
        return [], DuelResult(winner=winner, turns=1)

    def fake_benchmark(deck, heldout, policy_a, policy_b, n_games, seed):
        evaluation_calls.append((heldout.main[0], policy_b.name, n_games))
        return {
            "wins": 1, "draws": 0, "losses": 1, "score": 0.5,
            "score_ci95": [0.1, 0.9], "games": n_games, "seed_start": seed,
        }

    monkeypatch.setattr(
        "kaiba_zero.agent.trainer.PPOTrainer._play_one", fake_play_one)
    monkeypatch.setattr("kaiba_zero.cli.benchmark_matchup", fake_benchmark)
    main([
        "train", "--deck-file", str(training_file),
        "--opponent-files", str(opponent_file),
        "--opponent-policies", "pass",
        "--heldout-files", str(heldout_file),
        "--eval-games", "2", "--iterations", "1",
        "--rollout-episodes", "4", "--log", "", "--chart",
        "",
    ])

    assert pool_calls == [
        (None, "pass", 0), (None, "pass", 1),
        (101, "pass", 0), (101, "pass", 1),
    ]
    assert evaluation_calls == [
        (201, "pass", 2), (201, "random", 2),
    ]
    assert capsys.readouterr().out.count("held-out") == 2


def test_cli_development_evaluate_uses_only_development_deck(
        tmp_path, monkeypatch):
    import json
    import torch
    from kaiba_zero.agent.policy import PolicyNetwork
    from kaiba_zero.experiment import PROJECT_ROOT, load_baseline_experiment

    experiment_path = PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json"
    experiment = load_baseline_experiment(experiment_path)
    checkpoint = tmp_path / "candidate.pt"
    torch.save(PolicyNetwork().state_dict(), checkpoint)
    report_path = tmp_path / "development.json"
    calls = []

    def fake_benchmark(
            deck_a, deck_b, policy_a, policy_b=None, n_games=0, seed=0,
            policy_b_factory=None):
        calls.append((deck_a, deck_b, n_games, seed, policy_b_factory))
        outcomes = []
        for index in range(n_games):
            duel_seed = seed + index
            opponent = policy_b_factory(duel_seed)
            outcomes.append({
                "seed": duel_seed,
                "reward": 1.0,
                "outcome": "win",
                "message_cap_hit": False,
                "candidate_seat": "first" if index % 2 == 0 else "second",
            })
        return {
            "wins": n_games, "draws": 0, "losses": 0, "score": 1.0,
            "score_ci95": [1.0, 1.0], "games": n_games,
            "seed_start": seed, "message_cap_draws": 0,
            "game_outcomes": outcomes,
        }

    monkeypatch.setattr("kaiba_zero.cli.benchmark_matchup", fake_benchmark)
    main([
        "development-evaluate", "--experiment-file", str(experiment_path),
        "--checkpoint", str(checkpoint), "--report", str(report_path),
        "--games", "2",
    ])

    assert len(calls) == 2
    assert all(
        call[0].main == experiment.training_deck.deck.main for call in calls)
    assert all(
        call[1].main == experiment.development_deck.deck.main for call in calls)
    assert all(
        call[1].main != experiment.training_deck.deck.main for call in calls)
    assert calls[0][3] == experiment.seed_for("evaluation")
    assert calls[1][3] == experiment.seed_for("evaluation") + 2
    assert calls[0][4](10).name == "pass"
    assert calls[1][4](12).name == "random"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "yugioh-ai-development-evaluation-v1"
    assert report["development_deck"]["name"] == "Blitzclique"
    assert report["experiment"]["heldout_decks_excluded"]
    assert len(report["results"]) == 2
    assert report["results"][0]["result"]["message_cap_draws"] == 0
    assert report["matchups"][0]["alternating_seats"] is True
    assert report["matchups"][0]["seed_start"] == experiment.seed_for("evaluation")
    assert report["matchups"][0]["seed_end"] == (
        experiment.seed_for("evaluation") + 1)
    assert report["heldout_decks_used"] == []
    assert report["candidate"]["architecture_fingerprint"]
    assert report["candidate"]["model_fingerprint"]
    assert not list(tmp_path.glob("*.tmp"))


def test_cli_development_compare_accepts_multiple_reports(tmp_path):
    base = {
        "candidate": {"candidate": "candidate"},
        "development_deck": {"name": "Development"},
        "experiment": {"name": "experiment"},
        "heldout_decks_used": [],
        "games_per_matchup": 2,
        "seed": 10,
    }

    def report(policy, reward):
        return {
            **base,
            "matchups": [{
                "opponent_policy": policy,
                "game_outcomes": [{
                    "seed": 10 + index,
                    "reward": reward,
                    "outcome": "win" if reward == 1.0 else "draw",
                    "candidate_seat": "first" if index % 2 == 0 else "second",
                } for index in range(2)],
            }],
        }

    candidate_reports = []
    reference_reports = []
    for index, policy in enumerate(("pass", "random")):
        candidate_path = tmp_path / f"candidate-{policy}.json"
        reference_path = tmp_path / f"reference-{policy}.json"
        candidate_path.write_text(json.dumps(report(policy, 1.0)), encoding="utf-8")
        reference_path.write_text(json.dumps(report(policy, 0.5)), encoding="utf-8")
        candidate_reports.append(str(candidate_path))
        reference_reports.append(str(reference_path))
    output = tmp_path / "comparison.json"

    main([
        "development-compare",
        "--candidate-report", *candidate_reports,
        "--reference-report", *reference_reports,
        "--report", str(output),
    ])

    comparison = json.loads(output.read_text(encoding="utf-8"))
    assert comparison["summary"]["paired_games"] == 4
    assert comparison["summary"]["mean_paired_reward_difference"] == 0.5
    assert {row["opponent_policy"] for row in comparison["per_policy"]} == {
        "pass", "random"}
    assert comparison["summary"]["improvement_established"] is False


def test_cli_baseline_preflight_validates_pinned_roles_and_outputs(tmp_path):
    import json
    from kaiba_zero.experiment import PROJECT_ROOT

    experiment_path = (
        PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json")
    checkpoint = tmp_path / "baseline.pt"
    manifest = tmp_path / "baseline.run.json"
    report = tmp_path / "baseline.preflight.json"
    main([
        "baseline-preflight", "--experiment-file", str(experiment_path),
        "--checkpoint", str(checkpoint), "--run-manifest", str(manifest),
        "--report", str(report),
    ])

    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["schema"] == "yugioh-ai-baseline-preflight-v1"
    assert data["status"] == "ready"
    assert data["planned_games"] == 32_000
    assert data["training_opponent_decks"] == ["Blitzclique"]
    assert data["architecture_fingerprint"]
    assert len(data["heldout_decks_excluded"]) == 2
    assert data["experiment"]["training_deck"]["name"] == "Elfnote"
    assert data["experiment"]["development_deck"]["name"] == "Blitzclique"
    assert data["planned_outputs"]["checkpoint"]["exists"] is False
    assert data["planned_outputs"]["run_manifest"]["exists"] is False

    with pytest.raises(ValueError, match="immutable JSON output already exists"):
        main([
            "baseline-preflight", "--experiment-file", str(experiment_path),
            "--checkpoint", str(checkpoint), "--run-manifest", str(manifest),
            "--report", str(report),
        ])


def test_cli_baseline_preflight_rejects_existing_planned_output(tmp_path):
    from kaiba_zero.experiment import PROJECT_ROOT

    experiment_path = (
        PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json")
    checkpoint = tmp_path / "baseline.pt"
    checkpoint.write_bytes(b"existing")
    with pytest.raises(ValueError, match="baseline checkpoint already exists"):
        main([
            "baseline-preflight", "--experiment-file", str(experiment_path),
            "--checkpoint", str(checkpoint),
            "--run-manifest", str(tmp_path / "baseline.run.json"),
            "--report", str(tmp_path / "baseline.preflight.json"),
        ])


def test_cli_experiment_requires_run_manifest():
    from kaiba_zero.experiment import PROJECT_ROOT

    with pytest.raises(ValueError, match="--run-manifest is required"):
        main([
            "train", "--experiment-file", str(
                PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json"),
        ])


def test_cli_experiment_uses_pool_roles_and_writes_run_manifest(
        tmp_path, monkeypatch):
    import json
    import tempfile
    from kaiba_zero.engine.base import DuelResult
    from kaiba_zero.experiment import PROJECT_ROOT

    source_config = json.loads(
        (PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json").read_text(
            encoding="utf-8"))
    source_config["training"]["iterations"] = 1
    source_config["format"]["path"] = "../../formats/tcg-2026-10-19.json"
    source_config["deck_pool"]["path"] = "../pool-2026-12.json"
    config_directory = tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "decks")
    config_path = PROJECT_ROOT / "decks" / config_directory.name / "experiment.json"
    config_path.write_text(json.dumps(source_config), encoding="utf-8")

    training_calls = []
    evaluation_calls = []

    def fake_play_one(self, seed, matchup, agent_player):
        training_calls.append((
            None if matchup.deck is None else matchup.deck.main[0],
            matchup.policy,
            agent_player,
        ))
        return [], DuelResult(winner=agent_player, turns=1)

    def fake_benchmark(deck, heldout, policy_a, policy_b, n_games, seed):
        evaluation_calls.append((heldout.main[0], policy_b.name, seed))
        return {
            "wins": 1, "draws": 0, "losses": 0, "score": 1.0,
            "score_ci95": [1.0, 1.0], "games": n_games,
            "seed_start": seed, "message_cap_draws": 0,
        }

    monkeypatch.setattr(
        "kaiba_zero.agent.trainer.PPOTrainer._play_one", fake_play_one)
    monkeypatch.setattr("kaiba_zero.cli.benchmark_matchup", fake_benchmark)
    checkpoint = tmp_path / "checkpoint.pt"
    manifest = tmp_path / "run.json"
    main([
        "train", "--experiment-file", str(config_path),
        "--run-manifest", str(manifest),
        "--checkpoint", str(checkpoint),
        "--eval-games", "2", "--log", "", "--chart", "",
    ])

    experiment = json.loads(manifest.read_text(encoding="utf-8"))
    assert experiment["schema"] == "yugioh-ai-run-manifest-v1"
    assert experiment["experiment"]["training_deck"]["name"] == "Elfnote"
    assert experiment["experiment"]["development_deck"]["name"] == "Blitzclique"
    assert experiment["experiment"]["seeds"]["training"] == 20261207
    assert experiment["experiment"]["seeds"]["evaluation"] == 21261207
    assert experiment["run"]["games_played"] == 32
    assert experiment["run"]["outcome_counts"]["wins"] == 32
    assert experiment["run"]["architecture_fingerprint"]
    assert experiment["run"]["model_fingerprint"]

    checkpoint_data = __import__("torch").load(
        checkpoint, map_location="cpu", weights_only=True)
    assert checkpoint_data["experiment_metadata"]["name"] == "tcg-ppo-baseline"
    assert evaluation_calls == []
    config_directory.cleanup()


def test_cli_experiment_bounded_target_records_target_and_accounting(
        tmp_path, monkeypatch):
    import json
    import tempfile
    from kaiba_zero.experiment import PROJECT_ROOT

    source_config = json.loads(
        (PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json").read_text(
            encoding="utf-8"))
    source_config["training"]["iterations"] = 2
    source_config["format"]["path"] = "../../formats/tcg-2026-10-19.json"
    source_config["deck_pool"]["path"] = "../pool-2026-12.json"
    config_directory = tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "decks")
    config_path = PROJECT_ROOT / "decks" / config_directory.name / "experiment.json"
    config_path.write_text(json.dumps(source_config), encoding="utf-8")

    observed = {}

    def fake_train(self, *args, **kwargs):
        observed["iterations"] = kwargs.get("iterations", args[0] if args else None)
        self.updates = 1
        self.games_played = self.rollout_episodes
        return []

    monkeypatch.setattr(
        "kaiba_zero.cli_commands.training.PPOTrainer.train", fake_train)
    manifest = tmp_path / "run.json"
    checkpoint = tmp_path / "checkpoint.pt"
    main([
        "train", "--experiment-file", str(config_path),
        "--run-manifest", str(manifest), "--checkpoint", str(checkpoint),
        "--target-total-updates", "1", "--log", "", "--chart", "",
    ])

    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert observed["iterations"] == 1
    assert data["status"] == "completed"
    assert data["target"] == {
        "configured_total_updates": 2,
        "requested_target_updates": 1,
        "replay_target_updates": None,
        "replay_start_updates": None,
        "target_reached": True,
    }
    checkpoint_data = __import__("torch").load(
        checkpoint, map_location="cpu", weights_only=True)
    assert checkpoint_data["trainer_state"]["requested_target_updates"] == 1
    assert checkpoint_data["trainer_state"]["configured_total_updates"] == 2
    config_directory.cleanup()


def test_cli_experiment_replays_update_50_to_bounded_target(
        tmp_path, monkeypatch):
    import json
    from kaiba_zero.agent.policy import PolicyNetwork
    from kaiba_zero.agent.trainer import PPOTrainer
    from kaiba_zero.experiment import PROJECT_ROOT, load_baseline_experiment

    experiment = load_baseline_experiment(
        PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json")
    source = PPOTrainer(
        PolicyNetwork(), experiment.training_deck.deck,
        opponent_decks=[experiment.development_deck.deck],
        opponent_policies=list(experiment.opponent_policies))
    source.experiment_metadata = experiment.resolved_data()
    source.updates = 50
    source.games_played = 50 * experiment.rollout_episodes
    source.history = [0.5] * 50
    source.checkpoint_updates = 50
    resume = tmp_path / "update-50.pt"
    source.save_checkpoint(str(resume))

    observed = {}

    def fake_train(self, *args, **kwargs):
        observed["iterations"] = kwargs.get(
            "iterations", args[0] if args else None)
        self.updates = 57
        self.games_played += 7 * self.rollout_episodes
        return []

    monkeypatch.setattr(
        "kaiba_zero.cli_commands.training.PPOTrainer.train", fake_train)
    manifest = tmp_path / "replay.run.json"
    checkpoint = tmp_path / "replay.pt"
    main([
        "train", "--experiment-file", str(
            PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json"),
        "--run-manifest", str(manifest), "--resume", str(resume),
        "--checkpoint", str(checkpoint), "--target-total-updates", "57",
        "--log", "", "--chart", "",
    ])

    assert observed["iterations"] == 7
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["status"] == "completed"
    assert data["target"]["configured_total_updates"] == 1000
    assert data["target"]["requested_target_updates"] == 57
    assert data["target"]["replay_target_updates"] == 57
    assert data["target"]["replay_start_updates"] == 50
    assert data["target"]["target_reached"] is True
    checkpoint_data = __import__("torch").load(
        checkpoint, map_location="cpu", weights_only=True)
    assert checkpoint_data["trainer_state"]["updates"] == 57
    assert checkpoint_data["trainer_state"]["requested_target_updates"] == 57
    assert checkpoint_data["trainer_state"]["replay_start_updates"] == 50


def test_cli_experiment_rejects_target_above_configured_total(tmp_path):
    from kaiba_zero.experiment import PROJECT_ROOT

    with pytest.raises(ValueError, match="cannot exceed the configured total"):
        main([
            "train", "--experiment-file", str(
                PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json"),
            "--run-manifest", str(tmp_path / "run.json"),
            "--target-total-updates", "1001",
        ])


def test_cli_experiment_checkpoint_with_zero_periodic_cadence(
        tmp_path, monkeypatch):
    from kaiba_zero.engine.base import DuelResult
    from kaiba_zero.experiment import PROJECT_ROOT

    monkeypatch.setattr(
        "kaiba_zero.agent.trainer.PPOTrainer._play_one",
        lambda self, seed, matchup, agent_player: (
            [], DuelResult(winner=agent_player, turns=1)))
    checkpoint = tmp_path / "checkpoint.pt"
    manifest = tmp_path / "run.json"
    main([
        "train", "--experiment-file", str(
            PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json"),
        "--run-manifest", str(manifest), "--checkpoint", str(checkpoint),
        "--checkpoint-every", "0", "--log", "", "--chart", "",
    ])
    assert checkpoint.exists()
    assert json.loads(manifest.read_text(encoding="utf-8"))["status"] == "completed"


def test_cli_experiment_persists_in_progress_manifest_before_training(
        tmp_path, monkeypatch):
    from kaiba_zero.experiment import PROJECT_ROOT

    manifest = tmp_path / "run.json"
    observed = {}

    def fake_train(self, *args, **kwargs):
        observed["during_training"] = json.loads(
            manifest.read_text(encoding="utf-8"))
        return []

    monkeypatch.setattr(
        "kaiba_zero.cli_commands.training.PPOTrainer.train", fake_train)
    main([
        "train", "--experiment-file", str(
            PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json"),
        "--run-manifest", str(manifest), "--log", "", "--chart", "",
    ])

    during_training = observed["during_training"]
    assert during_training["status"] == "in_progress"
    assert during_training["accounting"]["attempt"] == 1
    assert during_training["accounting"]["original_attempt"] == 1
    assert during_training["accounting"]["checkpoint_updates"] == 0
    final = json.loads(manifest.read_text(encoding="utf-8"))
    assert final["status"] == "completed"
    assert final["accounting"]["cumulative_model_updates"] == 0


def test_cli_rejects_training_deck_as_heldout(tmp_path):
    from kaiba_zero.deck import Deck

    deck_file = tmp_path / "deck.ydk"
    heldout_file = tmp_path / "heldout.ydk"
    deck_file.write_text(Deck(main=list(range(1, 41))).to_ydk())
    heldout_file.write_text(
        Deck(main=list(range(1, 41)), side=[999]).to_ydk())

    with pytest.raises(ValueError, match="also appears in the training pool"):
        main([
            "train", "--deck-file", str(deck_file),
            "--heldout-files", str(heldout_file),
        ])


def test_cli_format_file_rejects_illegal_deck(tmp_path):
    from kaiba_zero.deck import Deck, DeckError
    from kaiba_zero.format import DEFAULT_FORMAT_PATH

    deck_file = tmp_path / "illegal.ydk"
    legal_ids = [
        483, 2511, 10000, 27551, 32864, 35699, 39015, 41777, 44818,
        50755, 56889, 59080, 62121, 96540, 98905, 102380, 102381,
        102382, 111280, 114932, 122520, 123709, 126218, 128454, 131182,
        132308, 135598, 164710, 168917, 176392, 191749, 197042, 59438930,
        209710, 212652, 213326, 218704,
    ]
    deck_file.write_text(Deck(main=[69015963] * 3 + legal_ids).to_ydk())

    with pytest.raises(DeckError, match="Cyber-Stein"):
        main([
            "duel", "--deck-file", str(deck_file),
            "--opponent", *OPP,
            "--format-file", str(DEFAULT_FORMAT_PATH),
        ])


def test_cli_optimize(capsys, monkeypatch):
    monkeypatch.setattr("kaiba_zero.deck_search.evaluate_deck", lambda *args, **kwargs: 0.5)
    main(["optimize", "--deck", *DECK, "--opponent", *OPP,
          "--games", "1", "--steps", "1", "--seed", "3"])
    out = capsys.readouterr().out
    assert "optimized deck fitness" in out
    assert "#main" in out

