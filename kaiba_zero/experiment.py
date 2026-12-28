"""Versioned, reproducible PPO experiment configuration."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent.trainer import OpponentPool
from .deck_pool import DeckPool, PoolDeck, load_deck_pool
from .format import Format


EXPERIMENT_SCHEMA = "yugioh-ai-experiment-v1"
SEED_NAMESPACES = ("training", "evaluation")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_IDENTITY_FILES = (
    "kaiba_zero/agent/trainer.py",
    "kaiba_zero/agent/policy.py",
    "kaiba_zero/agent/neural_policy.py",
    "kaiba_zero/engine/actions.py",
    "kaiba_zero/engine/state.py",
    "kaiba_zero/engine/ygopro.py",
    "kaiba_zero/evaluate.py",
    "kaiba_zero/experiment.py",
    "kaiba_zero/fixed_suite.py",
    "kaiba_zero/metrics.py",
)


def source_code_identity() -> dict[str, str]:
    """Hash directly relevant source files, excluding generated artifacts."""
    identities = {}
    for relative_path in SOURCE_IDENTITY_FILES:
        path = PROJECT_ROOT / relative_path
        identities[relative_path] = hashlib.sha256(
            path.read_bytes()).hexdigest()
    return identities


def resolved_experiment_identity(data: dict[str, Any]) -> dict[str, Any]:
    """Return the stable semantic identity of a resolved experiment."""
    identity = json.loads(json.dumps(data, sort_keys=True))
    identity.pop("config_path", None)
    if not identity.get("league_checkpoints"):
        identity.pop("league_checkpoints", None)
    if identity.get("training", {}).get("rollout_workers") == 1:
        identity["training"].pop("rollout_workers", None)
    identity.pop("source_code", None)
    identity.pop("resolved_semantics_sha256", None)
    return identity


def resolved_experiment_hash(data: dict[str, Any]) -> str:
    encoded = json.dumps(
        resolved_experiment_identity(data), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ExperimentError(ValueError):
    pass


@dataclass(frozen=True)
class LeagueCheckpoint:
    path: str
    sha256: str


@dataclass(frozen=True)
class BaselineExperiment:
    name: str
    version: str
    config_path: str
    config_sha256: str
    format: Format
    pool: DeckPool
    training_deck: PoolDeck
    development_deck: PoolDeck
    opponent_policies: tuple[str, ...]
    league_checkpoints: tuple[LeagueCheckpoint, ...]
    base_seed: int
    seed_offsets: dict[str, int]
    iterations: int
    rollout_episodes: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_ratio: float
    value_coef: float
    entropy_coef: float
    ppo_epochs: int
    batch_size: int
    max_grad_norm: float
    rollout_workers: int
    checkpoint_every: int = 0
    lr_decay_steps: int | None = None

    def seed_for(self, namespace: str) -> int:
        if namespace not in SEED_NAMESPACES:
            raise ValueError(f"unsupported seed namespace {namespace!r}")
        return self.base_seed + self.seed_offsets[namespace]

    def resolved_data(self) -> dict[str, Any]:
        data = {
            "schema": "yugioh-ai-resolved-experiment-v1",
            "name": self.name,
            "version": self.version,
            "config_path": self.config_path,
            "config_sha256": self.config_sha256,
            "format": {
                "identifier": self.format.identifier,
                "sha256": self.format.sha256,
            },
            "deck_pool": {
                "name": self.pool.name,
                "version": self.pool.version,
                "sha256": self.pool.manifest_sha256,
            },
            "training_deck": {
                "name": self.training_deck.name,
                "archetype": self.training_deck.archetype,
                "sha256": self.training_deck.sha256,
            },
            "development_deck": {
                "name": self.development_deck.name,
                "archetype": self.development_deck.archetype,
                "sha256": self.development_deck.sha256,
            },
            "heldout_decks_excluded": [
                {"name": entry.name, "sha256": entry.sha256}
                for entry in self.pool.decks if entry.role == "heldout"
            ],
            "opponent_policies": list(self.opponent_policies),
            "seeds": {
                "base": self.base_seed,
                "offsets": dict(self.seed_offsets),
                "training": self.seed_for("training"),
                "evaluation": self.seed_for("evaluation"),
            },
            "training": {
                "iterations": self.iterations,
                "rollout_episodes": self.rollout_episodes,
                "learning_rate": self.learning_rate,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_ratio": self.clip_ratio,
                "value_coef": self.value_coef,
                "entropy_coef": self.entropy_coef,
                "ppo_epochs": self.ppo_epochs,
                "batch_size": self.batch_size,
                "max_grad_norm": self.max_grad_norm,
                "rollout_workers": self.rollout_workers,
                "checkpoint_every": self.checkpoint_every,
                "lr_decay_steps": self.lr_decay_steps,
            },
        }
        data["league_checkpoints"] = [
            {"path": self.league_checkpoints[index].path,
             "sha256": self.league_checkpoints[index].sha256}
            for index in range(len(self.league_checkpoints))
        ]
        data["source_code"] = source_code_identity()
        data["resolved_semantics_sha256"] = resolved_experiment_hash(data)
        return data


def _read_hashed_json(path: Path) -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentError(f"cannot load experiment {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ExperimentError(f"experiment {path} must contain a JSON object")
    return data, hashlib.sha256(raw).hexdigest()


def _resolve_hashed_path(
    config_root: Path,
    section: Any,
    label: str,
) -> tuple[Path, str]:
    if (not isinstance(section, dict)
            or not isinstance(section.get("path"), str)
            or not isinstance(section.get("sha256"), str)
            or len(section["sha256"]) != 64):
        raise ExperimentError(f"experiment {label} metadata is invalid")
    candidate = Path(section["path"])
    if candidate.is_absolute():
        raise ExperimentError(f"experiment {label} path must be relative")
    resolved = (config_root / candidate).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ExperimentError(
            f"experiment {label} path must stay within the project") from exc
    try:
        raw = resolved.read_bytes()
    except OSError as exc:
        raise ExperimentError(f"cannot read experiment {label} {resolved}") from exc
    actual = hashlib.sha256(raw).hexdigest()
    if actual != section["sha256"].lower():
        raise ExperimentError(f"experiment {label} SHA-256 does not match")
    return resolved, actual


def load_baseline_experiment(path: str | Path) -> BaselineExperiment:
    config_path = Path(path).resolve()
    data, config_sha256 = _read_hashed_json(config_path)
    if data.get("schema") != EXPERIMENT_SCHEMA:
        raise ExperimentError(f"{config_path} is not a supported experiment")
    name = data.get("name")
    version = data.get("version")
    if (not isinstance(name, str) or not name.strip()
            or not isinstance(version, str) or not version.strip()):
        raise ExperimentError(f"{config_path} has invalid experiment identity")

    config_root = config_path.parent
    format_path, format_sha256 = _resolve_hashed_path(
        config_root, data.get("format"), "format")
    try:
        fmt = Format.load(format_path)
    except ValueError as exc:
        raise ExperimentError(f"cannot load experiment format: {exc}") from exc
    if fmt.sha256 != format_sha256:
        raise ExperimentError("experiment format SHA-256 does not match")

    pool_path, pool_sha256 = _resolve_hashed_path(
        config_root, data.get("deck_pool"), "deck pool")
    try:
        pool = load_deck_pool(pool_path, fmt)
    except ValueError as exc:
        raise ExperimentError(f"cannot load experiment deck pool: {exc}") from exc
    if pool.manifest_sha256 != pool_sha256:
        raise ExperimentError("experiment deck pool SHA-256 does not match")

    roles = data.get("roles")
    if (not isinstance(roles, dict)
            or not isinstance(roles.get("training"), str)
            or not isinstance(roles.get("development"), str)):
        raise ExperimentError(f"{config_path} has invalid experiment roles")
    training = [entry for entry in pool.decks
                if entry.role == "training" and entry.name == roles["training"]]
    development = [entry for entry in pool.decks
                   if entry.role == "development"
                   and entry.name == roles["development"]]
    if len(training) != 1 or len(development) != 1:
        raise ExperimentError(
            "experiment training and development roles must select one pool deck")

    policies = data.get("opponent_policies")
    if (not isinstance(policies, list) or not policies
            or any(not isinstance(policy, str) for policy in policies)
            or len(set(policies)) != len(policies)
            or any(policy not in OpponentPool.POLICIES for policy in policies)):
        raise ExperimentError(f"{config_path} has invalid opponent policies")
    raw_league = data.get("league_checkpoints", [])
    if not isinstance(raw_league, list):
        raise ExperimentError(f"{config_path} has invalid league checkpoints")
    league_checkpoints = []
    for entry in raw_league:
        if (not isinstance(entry, dict)
                or not isinstance(entry.get("path"), str)
                or not isinstance(entry.get("sha256"), str)
                or len(entry["sha256"]) != 64):
            raise ExperimentError(f"{config_path} has invalid league checkpoint")
        candidate = Path(entry["path"])
        if candidate.is_absolute():
            raise ExperimentError(
                f"{config_path} league checkpoint path must be relative")
        resolved = (config_root / candidate).resolve()
        try:
            resolved.relative_to(PROJECT_ROOT)
        except ValueError as exc:
            raise ExperimentError(
                f"{config_path} league checkpoint must stay within the project"
            ) from exc
        try:
            raw = resolved.read_bytes()
        except OSError as exc:
            raise ExperimentError(
                f"cannot load league checkpoint {resolved}") from exc
        actual = hashlib.sha256(raw).hexdigest()
        if actual != entry["sha256"].lower():
            raise ExperimentError(
                f"league checkpoint SHA-256 does not match: {resolved}")
        league_checkpoints.append(LeagueCheckpoint(
            path=str(resolved), sha256=actual))

    seeds = data.get("seeds")
    if (not isinstance(seeds, dict)
            or not isinstance(seeds.get("base"), int)
            or not isinstance(seeds.get("offsets"), dict)):
        raise ExperimentError(f"{config_path} has invalid seed configuration")
    offsets = seeds["offsets"]
    if (set(offsets) != set(SEED_NAMESPACES)
            or any(not isinstance(value, int) for value in offsets.values())):
        raise ExperimentError(f"{config_path} has invalid seed namespaces")
    base_seed = seeds["base"]
    training_seed = base_seed + offsets["training"]
    evaluation_seed = base_seed + offsets["evaluation"]
    if training_seed == evaluation_seed:
        raise ExperimentError("training and evaluation seed namespaces must differ")

    raw_training_config = data.get("training")
    if not isinstance(raw_training_config, dict):
        raise ExperimentError(f"{config_path} has invalid training configuration")
    training_config = dict(raw_training_config)
    iterations = training_config.get("iterations")
    rollout_episodes = training_config.get("rollout_episodes")
    learning_rate = training_config.get("learning_rate")
    if (not isinstance(iterations, int) or iterations <= 0
            or not isinstance(rollout_episodes, int) or rollout_episodes <= 0
            or not isinstance(learning_rate, (int, float))
            or learning_rate <= 0):
        raise ExperimentError(f"{config_path} has invalid training configuration")

    numeric_parameters = {
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_ratio": 0.2,
        "value_coef": 0.5,
        "entropy_coef": 0.01,
        "max_grad_norm": 0.5,
    }
    rollout_workers = training_config.get("rollout_workers", 1)
    if not isinstance(rollout_workers, int) or isinstance(rollout_workers, bool) or rollout_workers <= 0:
        raise ExperimentError(f"{config_path} has invalid training parameter 'rollout_workers'")
    training_config["rollout_workers"] = rollout_workers

    checkpoint_every = training_config.get("checkpoint_every", 0)
    if not isinstance(checkpoint_every, int) or isinstance(checkpoint_every, bool) or checkpoint_every < 0:
        raise ExperimentError(f"{config_path} has invalid training parameter 'checkpoint_every'")
    training_config["checkpoint_every"] = checkpoint_every

    lr_decay_steps = training_config.get("lr_decay_steps")
    if lr_decay_steps is not None:
        if not isinstance(lr_decay_steps, int) or isinstance(lr_decay_steps, bool) or lr_decay_steps <= 0:
            raise ExperimentError(f"{config_path} has invalid training parameter 'lr_decay_steps'")
    training_config["lr_decay_steps"] = lr_decay_steps

    for parameter, default in numeric_parameters.items():
        value = training_config.get(parameter, default)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ExperimentError(
                f"{config_path} has invalid training parameter {parameter!r}")
        training_config[parameter] = value
    integer_parameters = {"ppo_epochs": 4, "batch_size": 128}
    for parameter, default in integer_parameters.items():
        value = training_config.get(parameter, default)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ExperimentError(
                f"{config_path} has invalid training parameter {parameter!r}")
        training_config[parameter] = value
    if not 0 <= training_config["gamma"] <= 1:
        raise ExperimentError(f"{config_path} has invalid gamma")
    if not 0 <= training_config["gae_lambda"] <= 1:
        raise ExperimentError(f"{config_path} has invalid gae_lambda")
    if training_config["clip_ratio"] <= 0:
        raise ExperimentError(f"{config_path} has invalid clip_ratio")
    if (training_config["value_coef"] < 0
            or training_config["entropy_coef"] < 0):
        raise ExperimentError(f"{config_path} has invalid loss coefficients")
    if training_config["max_grad_norm"] <= 0:
        raise ExperimentError(f"{config_path} has invalid max_grad_norm")

    return BaselineExperiment(
        name=name.strip(),
        version=version.strip(),
        config_path=str(config_path),
        config_sha256=config_sha256,
        format=fmt,
        pool=pool,
        training_deck=training[0],
        development_deck=development[0],
        opponent_policies=tuple(policies),
        league_checkpoints=tuple(league_checkpoints),
        base_seed=base_seed,
        seed_offsets={key: offsets[key] for key in SEED_NAMESPACES},
        iterations=iterations,
        rollout_episodes=rollout_episodes,
        learning_rate=float(learning_rate),
        gamma=float(training_config["gamma"]),
        gae_lambda=float(training_config["gae_lambda"]),
        clip_ratio=float(training_config["clip_ratio"]),
        value_coef=float(training_config["value_coef"]),
        entropy_coef=float(training_config["entropy_coef"]),
        ppo_epochs=training_config["ppo_epochs"],
        batch_size=training_config["batch_size"],
        max_grad_norm=float(training_config["max_grad_norm"]),
        rollout_workers=rollout_workers,
        checkpoint_every=checkpoint_every,
        lr_decay_steps=training_config["lr_decay_steps"],
    )

