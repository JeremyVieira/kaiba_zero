"""Policy training on real-engine self-play rollouts.

Both the compatibility REINFORCE trainer and PPO collect experience from
real duels on ocgcore.dll.
"""
from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
import time
from typing import Any

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from ..deck import Deck
from ..engine.base import DuelResult
from ..engine.actions import action_candidate_features, legal_actions, response_for_action
from ..engine.state import encode_duel
from ..engine.ygopro import PassPolicy, RandomPolicy, YgoproEngine
from .neural_policy import NeuralPolicy
from .policy import (PolicyNetwork, _action_distribution_index,
                     compositional_action_entropy, compositional_action_log_prob,
                     flatten_state, sample_compositional_action)


class _RecordingPolicy(NeuralPolicy):
    """NeuralPolicy that records (state_vec, log_prob) per decision."""

    def __init__(self, net: PolicyNetwork):
        super().__init__(net)
        self.trajectory: list[tuple[torch.Tensor, torch.Tensor, int]] = []

    def respond(self, core, msg) -> int:
        state_vec = torch.tensor(
            flatten_state(encode_duel(core, perspective=msg.player), msg=msg),
            dtype=torch.float32)
        action, log_prob = sample_compositional_action(self.net, state_vec, msg)
        self.trajectory.append((state_vec, log_prob, msg.player))
        return response_for_action(core, msg, action)


class SelfPlayTrainer:
    def __init__(self, net: PolicyNetwork, deck: Deck, lr: float = 1e-3,
                 gamma: float = 0.99, opponent_deck: Deck | None = None):
        self.net = net
        self.deck = deck
        self.opponent_deck = opponent_deck  # None -> true self-play
        self.gamma = gamma
        self.opt = Adam(net.parameters(), lr=lr)
        self.history: list[float] = []

    def _play_one(self, seed: int) -> tuple[list, DuelResult]:
        """Play one self-play duel; return (trajectory, DuelResult)."""
        policy = _RecordingPolicy(self.net)
        engine = YgoproEngine(policy=policy)
        deck_b = self.opponent_deck or self.deck
        result = engine.duel(self.deck, deck_b, seed=seed, record_moves=True)
        return policy.trajectory, result

    def train_step(self, seed: int) -> float:
        """One self-play duel + one gradient update. Returns player-0 reward."""
        trajectory, result = self._play_one(seed)
        reward = result.score
        if not trajectory:
            self.history.append(reward)
            self.last_loss = 0.0
            self.last_decisions = 0
            self.last_winner = result.winner
            self.last_reason = result.reason
            return reward
        returns = [0.0] * len(trajectory)
        for player in (0, 1):
            player_indices = [
                index for index, record in enumerate(trajectory)
                if (record[2] if len(record) > 2 else 0) == player
            ]
            player_reward = reward if player == 0 else 1.0 - reward
            g = 0.0
            for index in reversed(player_indices):
                terminal_reward = (
                    player_reward if index == player_indices[-1] else 0.0)
                g = terminal_reward + self.gamma * g
                returns[index] = g
        loss = torch.zeros((), dtype=torch.float32)
        for record, ret in zip(trajectory, returns):
            state_vec, logp = record[0], record[1]
            loss = loss - logp * (ret - 0.5)  # baseline 0.5 (draw value)
        loss = loss / len(trajectory)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.history.append(reward)
        self.last_loss = float(loss.item())
        self.last_decisions = len(trajectory)
        self.last_winner = result.winner
        self.last_reason = result.reason
        return reward

    def train(self, iterations: int, seed_start: int = 0,
              log=None, verbose: bool = True,
              every: int = 1) -> list[float]:
        for i in range(iterations):
            reward = self.train_step(seed_start + i)
            if log is not None:
                log.record(iteration=len(self.history) - 1, reward=reward,
                           loss=getattr(self, "last_loss", 0.0),
                           decisions=getattr(self, "last_decisions", 0),
                           winner=getattr(self, "last_winner", None),
                           reason=getattr(self, "last_reason", None))
            if verbose and (i % every == 0 or i == iterations - 1):
                print(f"  iter {i + 1}/{iterations}  reward={reward:.2f}  "
                      f"loss={getattr(self, 'last_loss', 0.0):.4f}  "
                      f"decisions={getattr(self, 'last_decisions', 0)}  "
                      f"winner={getattr(self, 'last_winner', -1)}", flush=True)
        return self.history


@dataclass
class _PPODecision:
    state: torch.Tensor
    action: int
    legal: list[int]
    action_features: dict[int, list[float]]
    player: int
    old_log_prob: float
    old_value: float
    prompt: object | None = None


@dataclass
class _ParallelRolloutSpec:
    seed: int
    matchup: OpponentMatchup
    agent_player: int
    model_state: dict
    training_deck: Deck
    opponent_deck: Deck
    league_model_state: dict | None = None
    max_messages: int = 200_000


@dataclass(frozen=True)
class OpponentMatchup:
    deck: Deck | None
    policy: str
    league_index: int | None = None


def _policy_fingerprint(net: PolicyNetwork) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _architecture_fingerprint(net: PolicyNetwork) -> str:
    digest = hashlib.sha256()
    digest.update(type(net).__qualname__.encode("utf-8"))
    for name, value in sorted(net.state_dict().items()):
        tensor = value.detach().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
    return digest.hexdigest()


def policy_fingerprint(net: PolicyNetwork) -> str:
    return _policy_fingerprint(net)


def architecture_fingerprint(net: PolicyNetwork) -> str:
    return _architecture_fingerprint(net)


class OpponentPool:
    """Deterministic deck/policy schedule with paired seat rotation."""

    POLICIES = ("self-play", "random", "pass")

    def __init__(
        self,
        opponent_decks: list[Deck] | None = None,
        policies: list[str] | None = None,
        league_checkpoints: list[PolicyNetwork] | None = None,
    ):
        self.opponent_decks = list(opponent_decks or [])
        self.policies = list(self.POLICIES if policies is None else policies)
        self.league_models = []
        for checkpoint in league_checkpoints or []:
            frozen = copy.deepcopy(checkpoint).eval()
            frozen.requires_grad_(False)
            self.league_models.append(frozen)
        if not self.policies:
            raise ValueError("opponent pool must include at least one policy")
        if len(set(self.policies)) != len(self.policies):
            raise ValueError("opponent policies must not contain duplicates")
        unsupported = set(self.policies) - set(self.POLICIES)
        if unsupported:
            raise ValueError(
                f"unsupported opponent policies: {sorted(unsupported)}")
        self.matchups = [
            OpponentMatchup(deck, policy)
            for deck in [None, *self.opponent_decks]
            for policy in self.policies
        ] + [
            OpponentMatchup(deck, "league", index)
            for deck in [None, *self.opponent_decks]
            for index in range(len(self.league_models))
        ]

    def select(self, game_index: int) -> tuple[OpponentMatchup, int]:
        if game_index < 0:
            raise ValueError("game_index must not be negative")
        matchup = self.matchups[(game_index // 2) % len(self.matchups)]
        return matchup, game_index % 2

    def state_dict(self, training_deck: Deck) -> dict:
        return {
            "policies": list(self.policies),
            "training_deck": {
                "main": list(training_deck.main),
                "extra": list(training_deck.extra),
                "side": list(training_deck.side),
            },
            "opponent_decks": [
                {
                    "main": list(deck.main),
                    "extra": list(deck.extra),
                    "side": list(deck.side),
                }
                for deck in self.opponent_decks
            ],
            "league_checkpoints": [
                _policy_fingerprint(model) for model in self.league_models
            ],
        }


@dataclass
class _PPORollout:
    trajectory: list[_PPODecision]
    result: DuelResult
    agent_player: int
    train_both_players: bool


_WORKER_TRAINING_NET: PolicyNetwork | None = None
_WORKER_LEAGUE_NETS: dict[int, PolicyNetwork] = {}


def _parallel_rollout_worker(spec: _ParallelRolloutSpec):
    global _WORKER_TRAINING_NET
    torch.set_num_threads(1)
    torch.manual_seed(spec.seed)
    net = _WORKER_TRAINING_NET
    if net is None:
        net = PolicyNetwork()
        _WORKER_TRAINING_NET = net
    net.load_state_dict(spec.model_state, strict=True)
    net.eval()
    policy = _PPORecordingPolicy(net)
    policy.set_seed(spec.seed)
    opponent_deck = spec.opponent_deck
    if spec.matchup.policy == "self-play":
        engine = YgoproEngine(policy=policy, opponent_policy=policy,
                              max_messages=spec.max_messages)
        deck_a, deck_b = (
            (spec.training_deck, opponent_deck) if spec.agent_player == 0
            else (opponent_deck, spec.training_deck)
        )
    else:
        if spec.matchup.policy == "random":
            opponent_policy = RandomPolicy(spec.seed + 1_000_003)
        elif spec.matchup.policy == "pass":
            opponent_policy = PassPolicy()
        elif spec.matchup.policy == "league":
            if spec.matchup.league_index is None:
                raise ValueError("invalid league checkpoint matchup")
            league_net = _WORKER_LEAGUE_NETS.get(spec.matchup.league_index)
            if league_net is None:
                league_net = PolicyNetwork()
                league_net.load_state_dict(
                    spec.league_model_state or {}, strict=True)
                _WORKER_LEAGUE_NETS[spec.matchup.league_index] = league_net
            league_net.eval()
            opponent_policy = NeuralPolicy(league_net, greedy=True)
        else:
            raise ValueError(f"unsupported opponent policy: {spec.matchup.policy}")
        if spec.agent_player == 0:
            engine = YgoproEngine(policy=policy, opponent_policy=opponent_policy,
                                  max_messages=spec.max_messages)
            deck_a, deck_b = spec.training_deck, opponent_deck
        else:
            engine = YgoproEngine(policy=opponent_policy, opponent_policy=policy,
                                  max_messages=spec.max_messages)
            deck_a, deck_b = opponent_deck, spec.training_deck
    result = engine.duel(deck_a, deck_b, seed=spec.seed, record_moves=False)
    return policy.trajectory, result


class _PPORecordingPolicy(NeuralPolicy):
    """Collect on-policy decisions, including the legal set for PPO replay."""

    def __init__(self, net: PolicyNetwork):
        super().__init__(net)
        self.device = next(net.parameters()).device
        self.trajectory: list[_PPODecision] = []
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(torch.initial_seed()))

    def set_seed(self, seed: int) -> None:
        self.generator.manual_seed(seed)

    def respond(self, core, msg) -> int:
        state = torch.tensor(
            flatten_state(encode_duel(core, perspective=msg.player), msg=msg),
            dtype=torch.float32, device=self.device)
        legal = legal_actions(core, msg)
        try:
            action_features = action_candidate_features(msg, legal)
        except (NotImplementedError, ValueError):
            action_features = {}
        with torch.no_grad():
            action, log_prob = sample_compositional_action(
                self.net, state, msg, generator=self.generator)
            old_log_prob = float(log_prob.item())
            old_value = float(self.net.value(state).item())
        self.trajectory.append(_PPODecision(
            state=state.detach(),
            action=action,
            legal=legal,
            action_features=action_features,
            prompt=msg,
            player=msg.player,
            old_log_prob=old_log_prob,
            old_value=old_value,
        ))
        return response_for_action(core, msg, action)


class PPOTrainer:
    """Clipped actor-critic training from real-engine opponent-pool rollouts."""

    CHECKPOINT_FORMAT = "yugioh-ai-ppo-v4"
    PREVIOUS_CHECKPOINT_FORMAT = "yugioh-ai-ppo-v2"
    LEGACY_CHECKPOINT_FORMAT = "yugioh-ai-ppo-v1"
    COMPATIBLE_CHECKPOINT_FORMATS = (
        CHECKPOINT_FORMAT,
        "yugioh-ai-ppo-v3",
        PREVIOUS_CHECKPOINT_FORMAT,
        LEGACY_CHECKPOINT_FORMAT,
    )

    def __init__(
        self,
        net: PolicyNetwork,
        deck: Deck,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        ppo_epochs: int = 4,
        batch_size: int = 128,
        rollout_episodes: int = 4,
        max_grad_norm: float = 0.5,
        rollout_workers: int = 1,
        opponent_deck: Deck | None = None,
        opponent_decks: list[Deck] | None = None,
        opponent_policies: list[str] | None = None,
        league_checkpoints: list[PolicyNetwork] | None = None,
        lr_decay_steps: int | None = None,
        max_messages: int = 200_000,
    ):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        if not 0 <= gae_lambda <= 1:
            raise ValueError("gae_lambda must be between 0 and 1")
        if clip_ratio <= 0 or value_coef < 0 or entropy_coef < 0:
            raise ValueError("clip_ratio must be positive; loss coefficients non-negative")
        if ppo_epochs <= 0 or batch_size <= 0 or rollout_episodes <= 0:
            raise ValueError("ppo_epochs, batch_size, and rollout_episodes must be positive")
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if rollout_workers <= 0:
            raise ValueError("rollout_workers must be positive")

        self.net = net
        self.deck = deck
        self.opponent_deck = opponent_deck
        pool_decks = list(opponent_decks or [])
        if opponent_deck is not None:
            pool_decks.insert(0, opponent_deck)
        self.opponent_pool = OpponentPool(
            pool_decks, opponent_policies, league_checkpoints)
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.rollout_episodes = rollout_episodes
        self.max_grad_norm = max_grad_norm
        self.rollout_workers = rollout_workers
        self.max_messages = max_messages
        self.opt = Adam(net.parameters(), lr=lr)
        self.lr_decay_steps = lr_decay_steps
        self.lr_scheduler = (
            CosineAnnealingLR(self.opt, T_max=lr_decay_steps)
            if lr_decay_steps is not None and lr_decay_steps > 0
            else None
        )
        self.history: list[float] = []
        self.updates = 0
        self.games_played = 0
        self.legacy_checkpoint_loaded = False
        self.last_loss = 0.0
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0
        self.last_entropy = 0.0
        self.last_approx_kl = 0.0
        self.last_clip_fraction = 0.0
        self.last_decisions = 0
        self.last_winner: int | None = None
        self.last_reason: int | None = None
        self.outcome_counts = {"wins": 0, "draws": 0, "losses": 0}
        self.message_cap_draws = 0
        self.elapsed_seconds = 0.0
        self.experiment_metadata: dict | None = None
        self.last_matchup_metrics: dict[str, dict[str, Any]] = {}
        self.optimizer_updates = 0
        self.optimizer_updates_available = True
        self.attempt = 1
        self.original_attempt = 1
        self.checkpoint_updates = 0
        self.discarded_iterations = 0
        self.replayed_games = 0
        self.replayed_iterations = 0
        self.configured_total_updates: int | None = None
        self.requested_target_updates: int | None = None
        self.replay_target_updates: int | None = None
        self.replay_start_updates: int | None = None
        self._rollout_executor: ProcessPoolExecutor | None = None
        self._rollout_thread_environment: dict[str, str | None] | None = None

    def _play_one(
        self, seed: int, matchup: OpponentMatchup, agent_player: int,
    ) -> tuple[list[_PPODecision], DuelResult]:
        policy = _PPORecordingPolicy(self.net)
        policy.set_seed(seed)
        opponent_deck = matchup.deck or self.deck
        if matchup.policy == "self-play":
            engine = YgoproEngine(policy=policy, opponent_policy=policy,
                                  max_messages=self.max_messages)
            deck_a, deck_b = (
                (self.deck, opponent_deck) if agent_player == 0
                else (opponent_deck, self.deck)
            )
        else:
            if matchup.policy == "random":
                opponent_policy = RandomPolicy(seed + 1_000_003)
            elif matchup.policy == "pass":
                opponent_policy = PassPolicy()
            elif matchup.policy == "league":
                if (matchup.league_index is None
                        or not 0 <= matchup.league_index
                        < len(self.opponent_pool.league_models)):
                    raise ValueError("invalid league checkpoint matchup")
                opponent_policy = NeuralPolicy(
                    self.opponent_pool.league_models[matchup.league_index],
                    greedy=True,
                )
            else:
                raise ValueError(
                    f"unsupported opponent policy: {matchup.policy}")
            if agent_player == 0:
                engine = YgoproEngine(
                    policy=policy, opponent_policy=opponent_policy,
                    max_messages=self.max_messages)
                deck_a, deck_b = self.deck, opponent_deck
            else:
                engine = YgoproEngine(
                    policy=opponent_policy, opponent_policy=policy,
                    max_messages=self.max_messages)
                deck_a, deck_b = opponent_deck, self.deck
        result = engine.duel(deck_a, deck_b, seed=seed, record_moves=False)
        return policy.trajectory, result

    def _training_samples(
        self, rollouts: list[_PPORollout | tuple[list[_PPODecision], DuelResult]]
    ) -> tuple[list[_PPODecision], torch.Tensor, torch.Tensor]:
        decisions: list[_PPODecision] = []
        advantages: list[float] = []
        returns: list[float] = []
        for rollout in rollouts:
            if isinstance(rollout, _PPORollout):
                trajectory = rollout.trajectory
                result = rollout.result
                players = (
                    (0, 1) if rollout.train_both_players
                    else (rollout.agent_player,)
                )
            else:
                trajectory, result = rollout
                players = (0, 1)
            score = float(result.score)
            for player in players:
                player_steps = [
                    decision for decision in trajectory
                    if decision.player == player
                ]
                if not player_steps:
                    continue
                player_reward = score if player == 0 else 1.0 - score
                player_advantages = [0.0] * len(player_steps)
                gae = 0.0
                next_value = 0.0
                for index in range(len(player_steps) - 1, -1, -1):
                    terminal = index == len(player_steps) - 1
                    reward = player_reward if terminal else 0.0
                    value = player_steps[index].old_value
                    delta = reward + (
                        0.0 if terminal else self.gamma * next_value
                    ) - value
                    gae = delta + (
                        0.0 if terminal else self.gamma * self.gae_lambda * gae
                    )
                    player_advantages[index] = gae
                    next_value = value
                decisions.extend(player_steps)
                advantages.extend(player_advantages)
                returns.extend(
                    advantage + decision.old_value
                    for advantage, decision in zip(
                        player_advantages, player_steps)
                )

        if not decisions:
            empty = torch.empty(0, dtype=torch.float32)
            return decisions, empty, empty
        advantage_tensor = torch.tensor(
            advantages, dtype=torch.float32, device=decisions[0].state.device)
        if advantage_tensor.numel() > 1:
            std = advantage_tensor.std(unbiased=False)
            if float(std.item()) > 1e-8:
                advantage_tensor = (
                    advantage_tensor - advantage_tensor.mean()
                ) / (std + 1e-8)
        return (
            decisions,
            advantage_tensor,
            torch.tensor(
                returns, dtype=torch.float32, device=decisions[0].state.device),
        )

    def _update_policy(
        self,
        decisions: list[_PPODecision],
        advantages: torch.Tensor,
        returns: torch.Tensor,
    ) -> None:
        device = decisions[0].state.device
        old_log_probs = torch.tensor(
            [decision.old_log_prob for decision in decisions],
            dtype=torch.float32, device=device)
        metrics = []
        for _ in range(self.ppo_epochs):
            order = torch.randperm(len(decisions), device=device)
            for start in range(0, len(decisions), self.batch_size):
                indices = order[start:start + self.batch_size].tolist()
                log_probs = []
                entropies = []
                values = []
                for index in indices:
                    decision = decisions[index]
                    if decision.prompt is not None:
                        log_probs.append(compositional_action_log_prob(
                            self.net, decision.state, decision.prompt,
                            decision.action))
                        entropies.append(compositional_action_entropy(
                            self.net, decision.state, decision.prompt,
                            decision.action))
                        values.append(self.net.value(decision.state))
                        continue
                    logits = self.net.action_logits(
                        decision.state, decision.legal,
                        decision.action_features)
                    distribution = torch.distributions.Categorical(logits=logits)
                    action_index = torch.tensor(
                        _action_distribution_index(
                            decision.action, decision.legal),
                        dtype=torch.long, device=device)
                    log_probs.append(distribution.log_prob(action_index))
                    entropies.append(distribution.entropy())
                    values.append(self.net.value(decision.state))

                batch_indices = torch.tensor(indices, dtype=torch.long, device=device)
                new_log_probs = torch.stack(log_probs)
                entropy = torch.stack(entropies).mean()
                value = torch.stack(values)
                ratio = torch.exp(new_log_probs - old_log_probs[batch_indices])
                batch_advantages = advantages[batch_indices]
                policy_loss = -torch.minimum(
                    ratio * batch_advantages,
                    torch.clamp(
                        ratio, 1.0 - self.clip_ratio,
                        1.0 + self.clip_ratio) * batch_advantages,
                ).mean()
                value_loss = 0.5 * torch.nn.functional.mse_loss(
                    value, returns[batch_indices])
                loss = (
                    policy_loss + self.value_coef * value_loss
                    - self.entropy_coef * entropy
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite PPO loss")
                self.opt.zero_grad()
                loss.backward()
                for parameter in self.net.parameters():
                    if (parameter.grad is not None
                            and not torch.isfinite(parameter.grad).all()):
                        self.opt.zero_grad()
                        raise FloatingPointError("non-finite PPO gradient")
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.net.parameters(), self.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    self.opt.zero_grad()
                    raise FloatingPointError("non-finite PPO gradient norm")
                self.opt.step()
                self.optimizer_updates += 1
                with torch.no_grad():
                    approx_kl = (
                        old_log_probs[batch_indices] - new_log_probs
                    ).mean()
                    clip_fraction = (
                        (ratio - 1.0).abs() > self.clip_ratio
                    ).float().mean()
                metrics.append((
                    float(loss.item()), float(policy_loss.item()),
                    float(value_loss.item()), float(entropy.item()),
                    float(approx_kl.item()), float(clip_fraction.item()),
                ))

        means = [sum(row[column] for row in metrics) / len(metrics)
                 for column in range(6)]
        (self.last_loss, self.last_policy_loss, self.last_value_loss,
         self.last_entropy, self.last_approx_kl,
         self.last_clip_fraction) = means

    def _rollout_specs(self, seed: int) -> list[_ParallelRolloutSpec]:
        specs = []
        for offset in range(self.rollout_episodes):
            game_index = self.games_played + offset
            matchup, agent_player = self.opponent_pool.select(game_index)
            league_model_state = None
            if matchup.policy == "league":
                if (matchup.league_index is None
                        or not 0 <= matchup.league_index
                        < len(self.opponent_pool.league_models)):
                    raise ValueError("invalid league checkpoint matchup")
                league_model_state = {
                    name: value.detach().cpu().clone()
                    for name, value in self.opponent_pool.league_models[
                        matchup.league_index].state_dict().items()
                }
            specs.append(_ParallelRolloutSpec(
                seed=seed + offset,
                matchup=matchup,
                agent_player=agent_player,
                model_state={
                    name: value.detach().cpu().clone()
                    for name, value in self.net.state_dict().items()
                },
                training_deck=self.deck,
                opponent_deck=matchup.deck or self.deck,
                league_model_state=league_model_state,
            ))
        return specs

    def _parallel_rollouts(self, seed: int):
        specs = self._rollout_specs(seed)
        thread_variables = (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        )
        if self._rollout_executor is None:
            self._rollout_thread_environment = {
                name: os.environ.get(name) for name in thread_variables
            }
            for name in thread_variables:
                os.environ[name] = "1"
            self._rollout_executor = ProcessPoolExecutor(
                max_workers=self.rollout_workers)
        return list(self._rollout_executor.map(_parallel_rollout_worker, specs))

    def train_step(self, seed: int) -> float:
        started = time.perf_counter()
        self.last_matchup_metrics = {}
        if self.rollout_workers > 1:
            collected = self._parallel_rollouts(seed)
        else:
            collected = []
            for offset in range(self.rollout_episodes):
                matchup, agent_player = self.opponent_pool.select(
                    self.games_played + offset)
                trajectory, result = self._play_one(
                    seed + offset, matchup, agent_player)
                collected.append((trajectory, result, matchup, agent_player))
        rollouts = []
        for index, item in enumerate(collected):
            if self.rollout_workers > 1:
                trajectory, result = item
                matchup, agent_player = self.opponent_pool.select(
                    self.games_played + index)
            else:
                trajectory, result, matchup, agent_player = item
            rollouts.append(_PPORollout(
                trajectory=trajectory,
                result=result,
                agent_player=agent_player,
                train_both_players=matchup.policy == "self-play",
            ))
            opponent_deck = matchup.deck or self.deck
            deck_digest = hashlib.sha256(json.dumps({
                "main": list(opponent_deck.main),
                "extra": list(opponent_deck.extra),
                "side": list(opponent_deck.side),
            }, sort_keys=True).encode("utf-8")).hexdigest()[:12]
            matchup_key = "|".join((
                matchup.policy,
                "self" if matchup.deck is None else deck_digest,
                f"seat={agent_player}",
            ))
            matchup_metrics = self.last_matchup_metrics.setdefault(
                matchup_key,
                {"games": 0, "reward_total": 0.0, "decisions": 0,
                 "wins": 0, "draws": 0, "losses": 0},
            )
            matchup_metrics["games"] += 1
            matchup_metrics["decisions"] += len(trajectory)
            score = float(result.score)
            matchup_metrics["reward_total"] += (
                score if agent_player == 0 else 1.0 - score)
            if result.winner == -1:
                self.outcome_counts["draws"] += 1
                matchup_metrics["draws"] += 1
                if result.message_cap_hit:
                    self.message_cap_draws += 1
            elif result.winner == agent_player:
                self.outcome_counts["wins"] += 1
                matchup_metrics["wins"] += 1
            else:
                self.outcome_counts["losses"] += 1
                matchup_metrics["losses"] += 1
            self.games_played += 1
        rewards = []
        for rollout in rollouts:
            score = float(rollout.result.score)
            rewards.append(
                score if rollout.agent_player == 0 else 1.0 - score)
        self.history.extend(rewards)
        decisions, advantages, returns = self._training_samples(rollouts)
        self.last_decisions = len(decisions)
        winners = {rollout.result.winner for rollout in rollouts}
        reasons = {rollout.result.reason for rollout in rollouts}
        self.last_winner = winners.pop() if len(winners) == 1 else None
        self.last_reason = reasons.pop() if len(reasons) == 1 else None
        if decisions:
            self._update_policy(decisions, advantages, returns)
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
        else:
            self.last_loss = 0.0
            self.last_policy_loss = 0.0
            self.last_value_loss = 0.0
            self.last_entropy = 0.0
            self.last_approx_kl = 0.0
            self.last_clip_fraction = 0.0
        self.updates += 1
        self.elapsed_seconds += time.perf_counter() - started
        return sum(rewards) / len(rewards)

    def train(self, iterations: int, seed_start: int = 0,
              log=None, verbose: bool = True,
              every: int = 1, checkpoint_path: str | None = None,
              checkpoint_every: int = 0, on_step=None) -> list[float]:
        if iterations < 0:
            raise ValueError("iterations must not be negative")
        if checkpoint_every < 0:
            raise ValueError("checkpoint_every must not be negative")
        for index in range(iterations):
            counts_before = dict(self.outcome_counts)
            message_cap_draws_before = self.message_cap_draws
            reward = self.train_step(
                seed_start + index * self.rollout_episodes)
            if self.attempt > 1:
                self.replayed_iterations += 1
                self.replayed_games += self.rollout_episodes
            iteration_counts = {
                name: self.outcome_counts[name] - counts_before[name]
                for name in ("wins", "draws", "losses")
            }
            iteration_message_cap_draws = (
                self.message_cap_draws - message_cap_draws_before
            )
            if log is not None:
                log.record(
                    iteration=self.updates - 1, reward=reward,
                    loss=self.last_loss, decisions=self.last_decisions,
                    winner=self.last_winner, reason=self.last_reason,
                    policy_loss=self.last_policy_loss,
                    value_loss=self.last_value_loss,
                    entropy=self.last_entropy,
                    approx_kl=self.last_approx_kl,
                    clip_fraction=self.last_clip_fraction,
                    games=self.rollout_episodes,
                    wins=iteration_counts["wins"],
                    losses=iteration_counts["losses"],
                    draws=iteration_counts["draws"],
                    message_cap_draws=iteration_message_cap_draws,
                    matchup_metrics={
                        key: dict(value)
                        for key, value in self.last_matchup_metrics.items()
                    },
                )
            checkpoint_saved = False
            if checkpoint_path and checkpoint_every > 0 and (
                    index == 0 or self.updates % checkpoint_every == 0):
                self.checkpoint_updates = self.updates
                self.save_checkpoint(checkpoint_path)
                checkpoint_saved = True
                if verbose:
                    print(
                        f"  resumable checkpoint saved at update {self.updates}",
                        flush=True)
            if on_step is not None:
                on_step(self, checkpoint_saved)
            if verbose and (index % every == 0 or index == iterations - 1):
                print(
                    f"  update {self.updates}  reward={reward:.2f}  "
                    f"loss={self.last_loss:.4f}  "
                    f"decisions={self.last_decisions}  "
                    f"games={self.rollout_episodes}",
                    flush=True)
        return self.history

    def close(self) -> None:
        if self._rollout_executor is not None:
            self._rollout_executor.shutdown(wait=True)
            self._rollout_executor = None
        if self._rollout_thread_environment is not None:
            for name, value in self._rollout_thread_environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            self._rollout_thread_environment = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def run_metadata(self) -> dict:
        return {
            "architecture_fingerprint": _architecture_fingerprint(self.net),
            "model_fingerprint": _policy_fingerprint(self.net),
            "games_played": self.games_played,
            "updates": self.updates,
            "outcome_counts": dict(self.outcome_counts),
            "message_cap_draws": self.message_cap_draws,
            "elapsed_seconds": self.elapsed_seconds,
            "optimizer_updates": (
                self.optimizer_updates
                if self.optimizer_updates_available else None),
            "attempt": self.attempt,
            "original_attempt": self.original_attempt,
            "checkpoint_updates": self.checkpoint_updates,
            "discarded_iterations": self.discarded_iterations,
            "replayed_games": self.replayed_games,
            "replayed_iterations": self.replayed_iterations,
            "rollout_workers": self.rollout_workers,
            "lr_decay_steps": self.lr_decay_steps,
            "configured_total_updates": self.configured_total_updates,
            "requested_target_updates": self.requested_target_updates,
            "replay_target_updates": self.replay_target_updates,
            "replay_start_updates": self.replay_start_updates,
        }

    def save_checkpoint(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        temporary_path = path + ".tmp"
        checkpoint = {
            "format": self.CHECKPOINT_FORMAT,
            "model_state": self.net.state_dict(),
            "optimizer_state": self.opt.state_dict(),
            "scheduler_state": (
                self.lr_scheduler.state_dict()
                if self.lr_scheduler is not None else None
            ),
            "opponent_pool": self.opponent_pool.state_dict(self.deck),
            "league_model_states": [
                {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                for model in self.opponent_pool.league_models
            ],
            "games_played": self.games_played,
            "architecture_fingerprint": _architecture_fingerprint(self.net),
            "model_fingerprint": _policy_fingerprint(self.net),
            "experiment_metadata": self.experiment_metadata,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else None
            ),
            "trainer_state": {
                "lr": self.lr,
                "lr_decay_steps": self.lr_decay_steps,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_ratio": self.clip_ratio,
                "value_coef": self.value_coef,
                "entropy_coef": self.entropy_coef,
                "ppo_epochs": self.ppo_epochs,
                "batch_size": self.batch_size,
                "rollout_episodes": self.rollout_episodes,
                "rollout_workers": self.rollout_workers,
                "max_grad_norm": self.max_grad_norm,
                "updates": self.updates,
                "history": self.history,
                "outcome_counts": dict(self.outcome_counts),
                "message_cap_draws": self.message_cap_draws,
                "elapsed_seconds": self.elapsed_seconds,
                "optimizer_updates": (
                    self.optimizer_updates
                    if self.optimizer_updates_available else None),
                "attempt": self.attempt,
                "original_attempt": self.original_attempt,
                "checkpoint_updates": self.checkpoint_updates,
                "discarded_iterations": self.discarded_iterations,
                "replayed_games": self.replayed_games,
                "replayed_iterations": self.replayed_iterations,
                "configured_total_updates": self.configured_total_updates,
                "requested_target_updates": self.requested_target_updates,
                "replay_target_updates": self.replay_target_updates,
                "replay_start_updates": self.replay_start_updates,
            },
        }
        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    @staticmethod
    def _experiment_identity(metadata: dict | None) -> dict | None:
        if not isinstance(metadata, dict):
            return None
        keys = (
            "schema", "name", "version", "config_sha256", "format",
            "deck_pool", "training_deck", "development_deck",
            "heldout_decks_excluded", "opponent_policies", "seeds", "training",
        )
        return {key: metadata.get(key) for key in keys}

    def _validate_experiment_identity(self, path: str, metadata) -> None:
        expected = self._experiment_identity(self.experiment_metadata)
        actual = self._experiment_identity(metadata)
        if expected is None or actual is None:
            return
        if expected != actual:
            raise ValueError(
                f"{path} was produced by a different experiment identity; "
                "resume requires matching config hash, format, deck hashes, "
                "opponent pool, seeds, and hyperparameters")

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError(f"{path} is not a compatible PPO training checkpoint")
        checkpoint_format = checkpoint.get("format")
        if checkpoint_format not in self.COMPATIBLE_CHECKPOINT_FORMATS:
            raise ValueError(f"{path} is not a compatible PPO training checkpoint")
        self._validate_experiment_identity(
            path, checkpoint.get("experiment_metadata"))
        trainer_state = checkpoint.get("trainer_state")
        if not isinstance(trainer_state, dict):
            raise ValueError(f"{path} has no PPO trainer state")
        if checkpoint_format in (
                self.CHECKPOINT_FORMAT, "yugioh-ai-ppo-v3",
                self.PREVIOUS_CHECKPOINT_FORMAT):
            saved_pool = checkpoint.get("opponent_pool")
            if not isinstance(saved_pool, dict):
                raise ValueError(f"{path} has no opponent-pool state")
            saved_pool = dict(saved_pool)
            saved_fingerprints = saved_pool.pop("league_checkpoints", [])
            current_pool = self.opponent_pool.state_dict(self.deck)
            current_fingerprints = current_pool.pop("league_checkpoints", [])
            if saved_pool != current_pool:
                raise ValueError(
                    f"{path} uses a different training deck or opponent pool; "
                    "resume with the same training decks and opponent policies")
            if current_fingerprints:
                if current_fingerprints != saved_fingerprints:
                    raise ValueError(
                        f"{path} uses different league checkpoints")
            elif saved_fingerprints:
                model_states = checkpoint.get("league_model_states")
                if (not isinstance(model_states, list)
                        or len(model_states) != len(saved_fingerprints)):
                    raise ValueError(
                        f"{path} is missing its frozen league models")
                restored_models = []
                for state in model_states:
                    model = PolicyNetwork()
                    model.load_state_dict(state, strict=True)
                    model.eval()
                    model.requires_grad_(False)
                    restored_models.append(model)
                self.opponent_pool = OpponentPool(
                    self.opponent_pool.opponent_decks,
                    self.opponent_pool.policies,
                    restored_models,
                )
                if self.opponent_pool.state_dict(self.deck).get(
                        "league_checkpoints") != saved_fingerprints:
                    raise ValueError(
                        f"{path} contains corrupted league model state")
        saved_architecture = checkpoint.get("architecture_fingerprint")
        if (saved_architecture is not None
                and saved_architecture != _architecture_fingerprint(self.net)):
            raise ValueError(f"{path} uses an incompatible model architecture")
        self.net.load_state_dict(checkpoint["model_state"], strict=True)
        self.opt.load_state_dict(checkpoint["optimizer_state"])
        optimizer_steps = [
            int(state.get("step", 0))
            for state in self.opt.state.values()
            if isinstance(state, dict) and "step" in state
        ]
        if optimizer_steps:
            self.optimizer_updates = max(optimizer_steps)
            self.optimizer_updates_available = True
        if checkpoint_format in (
                self.CHECKPOINT_FORMAT, "yugioh-ai-ppo-v3",
                self.PREVIOUS_CHECKPOINT_FORMAT):
            self.games_played = int(checkpoint["games_played"])
        self.legacy_checkpoint_loaded = (
            checkpoint_format == self.LEGACY_CHECKPOINT_FORMAT)
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        cuda_rng_state = checkpoint.get("cuda_rng_state")
        if cuda_rng_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng_state)
        for name in (
            "lr", "lr_decay_steps", "gamma", "gae_lambda", "clip_ratio",
            "value_coef", "entropy_coef", "ppo_epochs", "batch_size",
            "rollout_episodes", "rollout_workers", "max_grad_norm",
        ):
            setattr(self, name, trainer_state.get(name, getattr(self, name)))
        self.updates = int(trainer_state["updates"])
        if self.lr_decay_steps is not None and self.lr_decay_steps > 0:
            self.lr_scheduler = CosineAnnealingLR(self.opt, T_max=self.lr_decay_steps)
            saved_scheduler = checkpoint.get("scheduler_state")
            if isinstance(saved_scheduler, dict):
                self.lr_scheduler.load_state_dict(saved_scheduler)
        if checkpoint_format == self.LEGACY_CHECKPOINT_FORMAT:
            self.games_played = self.updates * self.rollout_episodes
        self.history = [float(reward) for reward in trainer_state["history"]]
        saved_counts = trainer_state.get("outcome_counts")
        if isinstance(saved_counts, dict):
            self.outcome_counts = {
                name: int(saved_counts.get(name, 0))
                for name in ("wins", "draws", "losses")
            }
        else:
            self.outcome_counts = {"wins": 0, "draws": 0, "losses": 0}
        self.message_cap_draws = int(trainer_state.get("message_cap_draws", 0))
        self.elapsed_seconds = float(trainer_state.get("elapsed_seconds", 0.0))
        saved_optimizer_updates = trainer_state.get("optimizer_updates")
        self.optimizer_updates_available = saved_optimizer_updates is not None
        self.optimizer_updates = int(saved_optimizer_updates or 0)
        for name in (
            "attempt", "original_attempt", "checkpoint_updates",
            "discarded_iterations", "replayed_games", "replayed_iterations",
        ):
            setattr(self, name, int(trainer_state.get(name, 0)))
        for name in (
            "configured_total_updates", "requested_target_updates",
            "replay_target_updates", "replay_start_updates",
        ):
            value = trainer_state.get(name)
            setattr(self, name, int(value) if value is not None else None)
        metadata = checkpoint.get("experiment_metadata")
        loaded_metadata = metadata if isinstance(metadata, dict) else None
        if self.experiment_metadata is None:
            self.experiment_metadata = loaded_metadata
