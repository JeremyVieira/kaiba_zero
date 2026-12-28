"""Opt-in bounded replay search using fresh real-engine duels."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Protocol

import torch

from ..engine.actions import (Action, action_candidate_features,
                              bounded_complete_actions, compositional_action_path,
                              response_for_action)
from ..engine.base import DuelContext, DuelResponse
from ..engine.ocgcore import OCGCore
from ..engine.protocol import Message
from ..engine.state import encode_duel
from ..engine.ygopro import PassPolicy, RandomPolicy, YgoproEngine
from .neural_policy import NeuralPolicy
from .policy import PolicyNetwork, flatten_state


class _RespondPolicy(Protocol):
    def respond(self, core: OCGCore, msg: Message) -> int | bytes:
        ...


class _SearchCutoff(Exception):
    def __init__(self, score: float):
        self.score = score


@dataclass
class _ReplayState:
    history: tuple[DuelResponse, ...]
    root_index: int
    root_type: int
    root_player: int
    root_raw: bytes
    root_action: Action
    prompt_budget: int
    network: PolicyNetwork
    rollout_policies: tuple[_RespondPolicy, _RespondPolicy]
    prompt_index: int = 0
    rollout_prompts: int = 0

    def _verify_prompt(self, msg: Message, expected: DuelResponse) -> None:
        if (msg.type, msg.player, msg.raw) != (
                expected.prompt_type, expected.player, expected.raw):
            raise RuntimeError(
                f"fresh-duel replay diverged at prompt {self.prompt_index - 1}")

    def _cutoff(self, core: OCGCore, msg: Message) -> None:
        state = torch.tensor(
            flatten_state(encode_duel(core, perspective=msg.player), msg=msg),
            dtype=torch.float32,
            device=next(self.network.parameters()).device,
        )
        with torch.no_grad():
            score = float(self.network.value(state).item())
        if msg.player != self.root_player:
            score = 1.0 - score
        raise _SearchCutoff(score)

    def respond(self, core: OCGCore, msg: Message) -> int | bytes:
        index = self.prompt_index
        self.prompt_index += 1

        if index < self.root_index:
            if index >= len(self.history):
                raise RuntimeError("fresh-duel replay history ended before root")
            expected = self.history[index]
            self._verify_prompt(msg, expected)
            return expected.response

        if index == self.root_index:
            if (msg.type, msg.player, msg.raw) != (
                    self.root_type, self.root_player, self.root_raw):
                raise RuntimeError("fresh-duel replay did not reach the root prompt")
            try:
                compositional_action_path(msg, self.root_action)
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    f"root action {self.root_action} is no longer legal on replay"
                ) from error
            return response_for_action(core, msg, self.root_action)


        if self.rollout_prompts >= self.prompt_budget:
            self._cutoff(core, msg)
        self.rollout_prompts += 1
        return self.rollout_policies[msg.player].respond(core, msg)


class _ReplayPolicy:
    def __init__(self, state: _ReplayState):
        self.state = state

    def respond(self, core: OCGCore, msg: Message) -> int | bytes:
        return self.state.respond(core, msg)


def _clone_rollout_policy(policy: object, greedy: bool = True) -> _RespondPolicy | None:
    if isinstance(policy, NeuralPolicy):
        return NeuralPolicy(policy.net, greedy=greedy)
    if type(policy) is PassPolicy:
        return PassPolicy()
    if type(policy) is RandomPolicy:
        clone = RandomPolicy()
        clone.rng.setstate(policy.rng.getstate())
        return clone
    return None


class BoundedSearchPolicy(NeuralPolicy):
    """Rank top policy actions with bounded, deterministic fresh-duel replays.

    The value head evaluates each replay after ``prompt_budget`` additional
    policy decisions. Terminal results reached before the cutoff take
    precedence. Search is opt-in and limited to a small number of prompts per
    duel by default because each candidate replays from the opening state.

    ``rollout_samples`` runs multiple stochastic rollouts per candidate and
    averages their scores, which gives more stable value estimates under
    hidden information when the rollout policy samples instead of acting greedily.
    """

    def __init__(
        self,
        net: PolicyNetwork,
        greedy: bool = True,
        top_k: int = 3,
        prompt_budget: int = 2,
        max_searches_per_duel: int = 1,
        rollout_samples: int = 1,
        stochastic_rollouts: bool = False,
    ):
        super().__init__(net, greedy=greedy)
        if top_k < 1:
            raise ValueError("top_k must be at least one")
        if prompt_budget < 0:
            raise ValueError("prompt_budget cannot be negative")
        if max_searches_per_duel < 1:
            raise ValueError("max_searches_per_duel must be at least one")
        if rollout_samples < 1:
            raise ValueError("rollout_samples must be at least one")
        self.top_k = top_k
        self.prompt_budget = prompt_budget
        self.max_searches_per_duel = max_searches_per_duel
        self.rollout_samples = rollout_samples
        self.stochastic_rollouts = stochastic_rollouts
        self._active_seed: int | None = None
        self._search_count = 0
        self._warned_unsupported_policy = False
        self.last_search_scores: dict[Action, float] = {}
        self.last_search_cutoffs: dict[Action, bool] = {}
        self.last_selected_action: Action | None = None

    def _fallback(self, core: OCGCore, msg: Message, reason: str) -> int | bytes:
        if not self._warned_unsupported_policy:
            warnings.warn(
                f"bounded search is using the ordinary policy: {reason}",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_unsupported_policy = True
        return super().respond(core, msg)

    def _evaluate_action(
        self,
        action: Action,
        msg: Message,
        context: DuelContext,
        rollout_policies: tuple[_RespondPolicy, _RespondPolicy],
    ) -> tuple[float, bool]:
        scores: list[float] = []
        cut_off = False
        for _ in range(self.rollout_samples):
            state = _ReplayState(
                history=context.history,
                root_index=context.prompt_index,
                root_type=msg.type,
                root_player=msg.player,
                root_raw=msg.raw,
                root_action=action,
                prompt_budget=self.prompt_budget,
                network=self.net,
                rollout_policies=rollout_policies,
            )
            replay_policy = _ReplayPolicy(state)
            try:
                result = YgoproEngine(
                    max_messages=context.max_messages + 10_000,
                    policy=replay_policy,
                    opponent_policy=replay_policy,
                ).duel(context.deck_a, context.deck_b, seed=context.seed)
            except _SearchCutoff as cutoff:
                scores.append(cutoff.score)
                cut_off = True
                continue
            if result.reason == -1:
                raise RuntimeError(
                    "fresh-duel replay hit its message limit before a terminal "
                    "result or value cutoff")
            score = result.score if msg.player == 0 else 1.0 - result.score
            scores.append(score)
        return sum(scores) / len(scores), cut_off

    def respond_with_context(
        self, core: OCGCore, msg: Message, context: DuelContext
    ) -> int | bytes:
        if context.prompt_index == 0 or self._active_seed != context.seed:
            self._active_seed = context.seed
            self._search_count = 0
        self.last_search_scores = {}
        self.last_search_cutoffs: dict[Action, bool] = {}
        self.last_selected_action = None
        if self._search_count >= self.max_searches_per_duel:
            return super().respond(core, msg)
        if len(context.history) != context.prompt_index:
            raise ValueError("duel context has incomplete prompt-response history")

        rollout_a = _clone_rollout_policy(context.policy_a, greedy=not self.stochastic_rollouts)
        rollout_b = _clone_rollout_policy(context.policy_b, greedy=not self.stochastic_rollouts)
        if rollout_a is None or rollout_b is None:
            return self._fallback(
                core, msg, "one or more policies cannot be safely replayed")

        legal = bounded_complete_actions(msg)
        if not legal:
            raise NotImplementedError(
                f"no legal action mapping for engine prompt {msg.name}")
        features = action_candidate_features(msg, legal)
        state = torch.tensor(
            flatten_state(encode_duel(core, perspective=msg.player), msg=msg),
            dtype=torch.float32,
            device=next(self.net.parameters()).device,
        )
        with torch.no_grad():
            logits = self.net.action_logits(state, legal, features)
            scores = logits.detach().cpu().tolist()
            ranked_indices = sorted(
                range(len(legal)),
                key=lambda index: (-scores[index], index),
            )[:self.top_k]

        rollout_policies: tuple[_RespondPolicy, _RespondPolicy] = (
            rollout_a, rollout_b)
        self._search_count += 1
        for index in ranked_indices:
            action = legal[index]
            score, cut_off = self._evaluate_action(
                action, msg, context, rollout_policies)
            self.last_search_scores[action] = score
            self.last_search_cutoffs[action] = cut_off

        best_action = max(
            (legal[index] for index in ranked_indices),
            key=lambda action: self.last_search_scores[action],
        )
        self.last_selected_action = best_action
        return response_for_action(core, msg, best_action)
