"""Tests for versioned PPO experiment configuration."""
import json
import os
import tempfile
from pathlib import Path

import pytest

from kaiba_zero.experiment import (
    PROJECT_ROOT,
    ExperimentError,
    load_baseline_experiment,
)


BASELINE = PROJECT_ROOT / "decks" / "baseline-ppo-2026-12.json"
LEAGUE = PROJECT_ROOT / "decks" / "league-ppo-2026-12.json"


@pytest.fixture
def config_dir():
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "decks") as directory:
        yield Path(directory)


def test_baseline_experiment_resolves_formatted_pool_and_seeds():
    experiment = load_baseline_experiment(BASELINE)

    assert experiment.name == "tcg-ppo-baseline"
    assert experiment.version == "2026-12-v1"
    assert experiment.training_deck.name == "Elfnote"
    assert experiment.development_deck.name == "Blitzclique"
    assert experiment.training_deck.role == "training"
    assert experiment.development_deck.role == "development"
    assert experiment.seed_for("training") == 20261207
    assert experiment.seed_for("evaluation") == 21261207
    assert experiment.opponent_policies == ("self-play", "random", "pass")
    assert experiment.format.identifier == "yugioh-ai-tcg-2026-10-19-v1"
    assert len(experiment.pool.decks) == 4

    resolved = experiment.resolved_data()
    assert resolved["format"]["sha256"] == experiment.format.sha256
    assert resolved["deck_pool"]["sha256"] == experiment.pool.manifest_sha256
    assert resolved["training_deck"]["sha256"] == experiment.training_deck.sha256
    assert resolved["seeds"]["training"] != resolved["seeds"]["evaluation"]
    assert len(resolved["heldout_decks_excluded"]) == 2


def test_league_experiment_resolves_pinned_checkpoint_hashes():
    experiment = load_baseline_experiment(LEAGUE)

    assert len(experiment.league_checkpoints) == 2
    assert all(Path(entry.path).is_absolute() for entry in experiment.league_checkpoints)
    assert all(len(entry.sha256) == 64 for entry in experiment.league_checkpoints)
    resolved = experiment.resolved_data()
    assert len(resolved["league_checkpoints"]) == 2


def _write_mutated_config(config_dir: Path, mutate) -> Path:
    data = json.loads(BASELINE.read_text(encoding="utf-8"))
    mutate(data)
    path = config_dir / "experiment.json"
    original = json.loads(BASELINE.read_text(encoding="utf-8"))
    for section in ("format", "deck_pool"):
        if data[section]["path"] == original[section]["path"]:
            source = (BASELINE.parent / data[section]["path"]).resolve()
            data[section]["path"] = os.path.relpath(source, config_dir)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_experiment_rejects_league_checkpoint_hash_mismatch(config_dir):
    data = json.loads(LEAGUE.read_text(encoding="utf-8"))
    data["league_checkpoints"][0]["sha256"] = "0" * 64
    for section in ("format", "deck_pool"):
        source = (LEAGUE.parent / data[section]["path"]).resolve()
        data[section]["path"] = os.path.relpath(source, config_dir)
    for entry in data["league_checkpoints"]:
        source = (LEAGUE.parent / entry["path"]).resolve()
        entry["path"] = os.path.relpath(source, config_dir)
    path = config_dir / "league-experiment.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ExperimentError, match="league checkpoint SHA-256"):
        load_baseline_experiment(path)


def test_experiment_rejects_format_hash_mismatch(config_dir):
    path = _write_mutated_config(
        config_dir, lambda data: data["format"].update(sha256="0" * 64))

    with pytest.raises(ExperimentError, match="format SHA-256"):
        load_baseline_experiment(path)


def test_experiment_rejects_pool_hash_mismatch(config_dir):
    path = _write_mutated_config(
        config_dir, lambda data: data["deck_pool"].update(sha256="0" * 64))

    with pytest.raises(ExperimentError, match="deck pool SHA-256"):
        load_baseline_experiment(path)


def test_experiment_rejects_invalid_role_selection(config_dir):
    path = _write_mutated_config(
        config_dir, lambda data: data["roles"].update(training="Missing"))

    with pytest.raises(ExperimentError, match="roles must select"):
        load_baseline_experiment(path)


def test_experiment_rejects_duplicate_seed_namespaces(config_dir):
    path = _write_mutated_config(
        config_dir,
        lambda data: data["seeds"]["offsets"].update(evaluation=0),
    )

    with pytest.raises(ExperimentError, match="seed namespaces must differ"):
        load_baseline_experiment(path)


def test_experiment_rejects_unsupported_opponent_policy(config_dir):
    path = _write_mutated_config(
        config_dir,
        lambda data: data.update(opponent_policies=["self-play", "invalid"]),
    )

    with pytest.raises(ExperimentError, match="invalid opponent policies"):
        load_baseline_experiment(path)


def test_experiment_rejects_invalid_training_parameters(config_dir):
    path = _write_mutated_config(
        config_dir,
        lambda data: data["training"].update(ppo_epochs=0),
    )

    with pytest.raises(ExperimentError, match="invalid training parameter"):
        load_baseline_experiment(path)


def test_experiment_rejects_absolute_and_escaping_paths(config_dir):
    absolute_path = _write_mutated_config(
        config_dir,
        lambda data: data["format"].update(
            path=str(BASELINE.parent.parent / "formats" / "tcg-2026-10-19.json")),
    )
    with pytest.raises(ExperimentError, match="must be relative"):
        load_baseline_experiment(absolute_path)

    escaping_path = _write_mutated_config(
        config_dir,
        lambda data: data["format"].update(path="../../../outside.json"),
    )
    with pytest.raises(ExperimentError, match="within the project"):
        load_baseline_experiment(escaping_path)

