"""Collect and train on decisions made by bounded real-engine search."""
from __future__ import annotations

import os
from dataclasses import dataclass
import math

import torch
from torch.optim import Adam

from ..deck import Deck
from ..engine.actions import action_candidate_features, bounded_complete_actions
from ..engine.ocgcore import OCGCore
from ..engine.protocol import Message
from ..engine.state import encode_duel
from ..engine.ygopro import PassPolicy, RandomPolicy, YgoproEngine
from .policy import (ACTION_DIM, ACTION_FEATURE_DIM, PolicyNetwork,
                     STATE_DIM, action_to_index, flatten_state)
from .search import BoundedSearchPolicy


DEMONSTRATION_FORMAT = "yugioh-ai-search-demonstrations-v2"


@dataclass(frozen=True)
class SearchDemonstration:
    state: list[float]
    actions: list
    action_features: list[list[float]]
    feature_mask: list[bool]
    target_probabilities: list[float]
    value_target: float
    dynamic_actions: bool


class SearchDemonstrationPolicy(BoundedSearchPolicy):
    """Bounded search policy that stores root choices and score targets."""

    def __init__(
        self,
        net: PolicyNetwork,
        top_k: int = 3,
        prompt_budget: int = 2,
        temperature: float = 0.25,
    ):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        super().__init__(
            net, greedy=True, top_k=top_k, prompt_budget=prompt_budget)
        self.temperature = temperature
        self.demonstrations: list[SearchDemonstration] = []

    def respond_with_context(self, core: OCGCore, msg: Message, context):
        should_search = self._search_count < self.max_searches_per_duel
        if should_search:
            legal = bounded_complete_actions(msg)
            features = action_candidate_features(msg, legal)
            state = flatten_state(
                encode_duel(core, perspective=msg.player), msg=msg)
        response = super().respond_with_context(core, msg, context)

        if should_search and self.last_search_scores:
            actions = list(self.last_search_scores)
            action_features = [
                list(features.get(
                    action, [0.0] * ACTION_FEATURE_DIM))
                for action in actions
            ]
            feature_mask = [action in features for action in actions]
            scores = torch.tensor(
                [self.last_search_scores[action] for action in actions],
                dtype=torch.float64,
            )
            target_probabilities = torch.softmax(
                scores / self.temperature, dim=0).tolist()
            selected = self.last_selected_action
            if selected is None or selected not in self.last_search_scores:
                raise RuntimeError("search completed without selecting a legal action")
            self.demonstrations.append(SearchDemonstration(
                state=list(state),
                actions=actions,
                action_features=action_features,
                feature_mask=feature_mask,
                target_probabilities=target_probabilities,
                value_target=self.last_search_scores[selected],
                dynamic_actions=(len(legal) >= ACTION_DIM
                                 or any(isinstance(action, tuple)
                                        for action in legal)),
            ))
        return response


def collect_search_demonstrations(
    deck: Deck,
    opponent: Deck,
    net: PolicyNetwork,
    games: int = 20,
    seed: int = 0,
    top_k: int = 3,
    prompt_budget: int = 2,
    temperature: float = 0.25,
    opponent_policy: str = "pass",
) -> list[SearchDemonstration]:
    if games <= 0:
        raise ValueError("games must be positive")
    if opponent_policy not in ("pass", "random"):
        raise ValueError("opponent_policy must be 'pass' or 'random'")

    demonstrations = []
    for game_index in range(games):
        teacher = SearchDemonstrationPolicy(
            net, top_k=top_k, prompt_budget=prompt_budget,
            temperature=temperature)
        baseline = (
            PassPolicy() if opponent_policy == "pass"
            else RandomPolicy(seed + 2_000_003 + game_index)
        )
        if game_index % 2 == 0:
            engine = YgoproEngine(policy=teacher, opponent_policy=baseline)
            first_deck, second_deck = deck, opponent
        else:
            engine = YgoproEngine(policy=baseline, opponent_policy=teacher)
            first_deck, second_deck = opponent, deck
        engine.duel(first_deck, second_deck, seed=seed + game_index)
        demonstrations.extend(teacher.demonstrations)
    if not demonstrations:
        raise RuntimeError("search produced no demonstrations")
    return demonstrations


def _validate_demonstration(example: SearchDemonstration) -> None:
    count = len(example.actions)
    if count == 0:
        raise ValueError("demonstration must include searched actions")
    if len(example.state) != STATE_DIM:
        raise ValueError(f"demonstration state must have length {STATE_DIM}")
    if any(not math.isfinite(float(value)) for value in example.state):
        raise ValueError("demonstration state must contain finite values")
    if not (
        len(example.action_features) == count
        and len(example.feature_mask) == count
        and len(example.target_probabilities) == count
    ):
        raise ValueError("demonstration candidate arrays have inconsistent lengths")
    if len(set(example.actions)) != count:
        raise ValueError("demonstration actions must be unique")
    if not 0.0 <= example.value_target <= 1.0:
        raise ValueError("demonstration value target must be in [0, 1]")
    if (any(not math.isfinite(probability)
            or probability < 0 for probability in example.target_probabilities)
            or abs(sum(example.target_probabilities) - 1.0) > 1e-5):
        raise ValueError("demonstration probabilities must sum to one")
    if any(len(features) != ACTION_FEATURE_DIM
           for features in example.action_features):
        raise ValueError(
            f"action feature vectors must have length {ACTION_FEATURE_DIM}")
    if any(not math.isfinite(value)
           for features in example.action_features for value in features):
        raise ValueError("action features must contain finite values")
    if example.dynamic_actions and not all(example.feature_mask):
        raise ValueError("dynamic action demonstrations require all features")
    if any(isinstance(action, tuple) for action in example.actions):
        if not example.dynamic_actions:
            raise ValueError("structured actions require a dynamic distribution")
    elif not example.dynamic_actions and any(
            not 0 <= action_to_index(action) < ACTION_DIM
            for action in example.actions):
        raise ValueError("fixed action demonstration contains an unsupported action")


def save_demonstrations(
    demonstrations: list[SearchDemonstration], path: str
) -> None:
    if not demonstrations:
        raise ValueError("at least one search demonstration is required")
    for example in demonstrations:
        _validate_demonstration(example)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary_path = path + ".tmp"
    payload = {
        "format": DEMONSTRATION_FORMAT,
        "examples": [
            {
                "state": example.state,
                "actions": example.actions,
                "action_features": example.action_features,
                "feature_mask": example.feature_mask,
                "target_probabilities": example.target_probabilities,
                "value_target": example.value_target,
                "dynamic_actions": example.dynamic_actions,
            }
            for example in demonstrations
        ],
    }
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def load_demonstrations(path: str) -> list[SearchDemonstration]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict)
            or payload.get("format") != DEMONSTRATION_FORMAT
            or not isinstance(payload.get("examples"), list)):
        raise ValueError(f"{path} is not a compatible search demonstration file")
    demonstrations = []
    for row in payload["examples"]:
        if not isinstance(row, dict):
            raise ValueError(f"{path} contains an invalid demonstration")
        try:
            example = SearchDemonstration(
                state=list(row["state"]),
                actions=[tuple(action) if isinstance(action, list) else action
                         for action in row["actions"]],
                action_features=[
                    list(features) for features in row["action_features"]],
                feature_mask=list(row["feature_mask"]),
                target_probabilities=list(row["target_probabilities"]),
                value_target=float(row["value_target"]),
                dynamic_actions=bool(row["dynamic_actions"]),
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"{path} contains an invalid demonstration") from error
        if not all(type(action) is int
                   or (type(action) is tuple
                       and all(type(value) is int for value in action))
                   for action in example.actions):
            raise ValueError(
                f"{path} contains an invalid demonstration action")
        _validate_demonstration(example)
        demonstrations.append(example)
    if not demonstrations:
        raise ValueError(f"{path} contains no demonstrations")
    return demonstrations


def _student_candidate_logits(
    net: PolicyNetwork,
    example: SearchDemonstration,
    device: torch.device,
) -> torch.Tensor:
    state = torch.tensor(example.state, dtype=torch.float32, device=device)
    features = torch.tensor(
        example.action_features, dtype=torch.float32, device=device)
    repeated_state = state.unsqueeze(0).expand(len(example.actions), -1)
    candidate_scores = net.candidate_head(
        torch.cat((repeated_state, features), dim=1)
    ).squeeze(1)
    if example.dynamic_actions:
        return candidate_scores

    base_logits = net.net(state)
    indexes = torch.tensor(
        [action_to_index(action) for action in example.actions],
        dtype=torch.long, device=device)
    logits = base_logits[indexes]
    feature_mask = torch.tensor(
        example.feature_mask, dtype=torch.bool, device=device)
    return logits + candidate_scores * feature_mask.to(logits.dtype)


def distill_search_policy(
    net: PolicyNetwork,
    demonstrations: list[SearchDemonstration],
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    value_coefficient: float = 0.5,
) -> dict[str, float | int]:
    if not demonstrations:
        raise ValueError("at least one search demonstration is required")
    policy_examples = sum(
        len(example.actions) > 1 for example in demonstrations)
    if policy_examples == 0:
        raise ValueError(
            "distillation requires at least one decision with multiple searched actions")
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if learning_rate <= 0 or value_coefficient < 0:
        raise ValueError("learning_rate must be positive and value coefficient non-negative")
    for example in demonstrations:
        _validate_demonstration(example)

    device = next(net.parameters()).device
    optimizer = Adam(net.parameters(), lr=learning_rate)
    net.train()
    policy_losses = []
    value_losses = []
    for _ in range(epochs):
        order = torch.randperm(len(demonstrations)).tolist()
        for start in range(0, len(order), batch_size):
            batch = [demonstrations[index]
                     for index in order[start:start + batch_size]]
            policy_batch_losses = []
            value_batch_losses = []
            for example in batch:
                student_logits = _student_candidate_logits(net, example, device)
                target = torch.tensor(
                    example.target_probabilities,
                    dtype=student_logits.dtype, device=device)
                policy_batch_losses.append(
                    -(target * torch.log_softmax(student_logits, dim=0)).sum())
                state = torch.tensor(
                    example.state, dtype=torch.float32, device=device)
                value_target = torch.tensor(
                    example.value_target, dtype=torch.float32, device=device)
                value_batch_losses.append(
                    torch.nn.functional.mse_loss(net.value(state), value_target))

            policy_loss = torch.stack(policy_batch_losses).mean()
            value_loss = torch.stack(value_batch_losses).mean()
            loss = policy_loss + value_coefficient * value_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite distillation loss")
            optimizer.zero_grad()
            loss.backward()
            for parameter in net.parameters():
                if parameter.grad is not None and not torch.isfinite(
                        parameter.grad).all():
                    optimizer.zero_grad()
                    raise FloatingPointError("non-finite distillation gradient")
            optimizer.step()
            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))

    net.eval()
    return {
        "examples": len(demonstrations),
        "policy_examples": policy_examples,
        "epochs": epochs,
        "policy_loss": sum(policy_losses) / len(policy_losses),
        "value_loss": sum(value_losses) / len(value_losses),
    }
