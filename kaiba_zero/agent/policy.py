"""Policy and value networks for duel decisions (Phase 2 step 1).

A small MLP over a fixed-size state vector with a masked softmax head over a
fixed action space, a candidate-conditioned head, and a bounded value head.
Pure PyTorch, CPU-friendly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..engine.actions import (
    ACTION_FEATURE_DIM,
    ActionSelection,
    action_candidate_features,
    compositional_action_path,
    compositional_prefixes,
    legal_actions,
)
from ..engine.ocgcore import MSG_SELECT_SUM

# Fixed action space: action IDs are small ints; -1 (decline chain) maps to 0,
# real ids 0..ACTION_DIM-1 shift by +1.
ACTION_DIM = 512  # idle/battle ctype + candidate index, card selections, and phase actions

FIELD_DIM = 2 * 7 * 8 * 8
PROMPT_DIM = 32
STATE_DIM = FIELD_DIM + PROMPT_DIM  # field cards + prompt context
CARD_FEATURE_SCALES = (
    100_000_000, 8, 4_294_967_295, 13,
    255, 4_294_967_295, 10_000, 10_000,
)


def _scaled(value: float, scale: float) -> float:
    return max(-1.0, min(1.0, float(value) / scale))


def action_to_index(action: int) -> int:
    return 0 if action == -1 else action + 1


def index_to_action(index: int) -> int:
    return -1 if index == 0 else index - 1


def _uses_dynamic_action_distribution(legal: list) -> bool:
    return len(legal) >= ACTION_DIM or any(
        isinstance(action, tuple) for action in legal)


def _action_distribution_index(action, legal: list) -> int:
    if _uses_dynamic_action_distribution(legal):
        try:
            return legal.index(action)
        except ValueError as exc:
            raise ValueError(f"action {action} is not legal") from exc
    return action_to_index(action)


def _distribution_action(index: int, legal: list[int]) -> int:
    if _uses_dynamic_action_distribution(legal):
        if not 0 <= index < len(legal):
            raise ValueError(f"action index {index} is out of range")
        return legal[index]
    return index_to_action(index)


def flatten_state(state: dict, msg=None) -> list[float]:
    """Flatten and scale encode_duel() output into a fixed-length vector.

    Uses numpy vectorized operations over the field-card feature blocks
    instead of Python loops over cards and scales.
    """
    vec = np.zeros(STATE_DIM, dtype=np.float64)
    offset = 0
    ZONES = ("deck", "hand", "mzone", "szone", "grave", "removed", "extra")
    scales = np.array(CARD_FEATURE_SCALES, dtype=np.float64)
    for player in (0, 1):
        player_state = state.get(player, {})
        for zone in ZONES:
            cards = player_state.get(zone, [])
            for i in range(8):  # up to 8 cards per zone
                if i >= len(cards):
                    offset += 8
                    continue
                card = cards[i]
                values = np.array([float(card[j]) for j in range(8)],
                                  dtype=np.float64)
                values[2] = float(int(card[2]) & 0xffffffff)
                values[5] = float(int(card[5]) & 0xffffffff)
                scaled = np.clip(values / scales, -1.0, 1.0)
                vec[offset:offset + 8] = scaled
                offset += 8

    prompt_offset = FIELD_DIM
    if msg is not None:
        fields = getattr(msg, "fields", {}) or {}
        vec[prompt_offset + 0] = _scaled(getattr(msg, "type", 0), 255)
        vec[prompt_offset + 1] = float(getattr(msg, "player", 0))
        vec[prompt_offset + 2] = _scaled(fields.get("count", 0), 64)
        vec[prompt_offset + 3] = _scaled(fields.get("min", 0), 64)
        vec[prompt_offset + 4] = _scaled(fields.get("max", 0), 64)
        vec[prompt_offset + 5] = _scaled(fields.get("acc", 0), 4_294_967_295)
        vec[prompt_offset + 6] = _scaled(fields.get("required", 0),
                                         4_294_967_295)
        vec[prompt_offset + 7] = _scaled(
            fields.get("available", 0) & 0xffffffff, 4_294_967_295)
        vec[prompt_offset + 8] = float(bool(fields.get("cancelable", False)))
    for player in (0, 1):
        player_state = state.get(player, {})
        vec[prompt_offset + 9 + player] = _scaled(player_state.get("lp", 0), 8000)
        counts = player_state.get("counts", {})
        for zone_index, zone in enumerate(ZONES):
            vec[prompt_offset + 11 + player * 7 + zone_index] = (
                float(counts.get(zone, len(player_state.get(zone, [])))) / 60.0
            )
        vec[prompt_offset + 29 + player] = _scaled(
            player_state.get("extra_p_count", 0), 15)
    if msg is not None:
        fields = getattr(msg, "fields", {}) or {}
        vec[prompt_offset + 25] = _scaled(fields.get("turn_number", 0), 100)
        vec[prompt_offset + 26] = _scaled(fields.get("turn_player", -1) + 1, 2)
        vec[prompt_offset + 27] = _scaled(fields.get("phase", 0), 64)
        vec[prompt_offset + 31] = float(bool(fields.get("forced", False)))
    vec[prompt_offset + 28] = _scaled(
        max(state.get(player, {}).get("chain_count", 0) for player in (0, 1)),
        8,
    )
    return vec.tolist()


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden: int = 256):
        super().__init__()
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )
        self.candidate_head = nn.Sequential(
            nn.Linear(state_dim + ACTION_FEATURE_DIM, max(1, hidden // 2)),
            nn.ReLU(),
            nn.Linear(max(1, hidden // 2), 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.candidate_head[-1].weight)
        nn.init.zeros_(self.candidate_head[-1].bias)

    def forward(self, state_vec: torch.Tensor,
                action_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Logits over actions; action_mask (bool, True = legal) zeroes illegal."""
        logits = self.net(state_vec)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, float("-inf"))
        return logits

    def action_logits(self, state_vec: torch.Tensor, legal: list,
                      action_features: dict | None = None
                      ) -> torch.Tensor:
        """Score legal actions using state logits plus candidate-conditioned values."""
        if _uses_dynamic_action_distribution(legal):
            if action_features is None or any(
                    action not in action_features for action in legal):
                raise ValueError(
                    "dynamic action sets require features for every candidate")
            features = torch.tensor(
                [action_features[action] for action in legal],
                dtype=state_vec.dtype,
                device=state_vec.device,
            )
            repeated_state = state_vec.unsqueeze(0).expand(len(legal), -1)
            return self.candidate_head(
                torch.cat((repeated_state, features), dim=1)
            ).squeeze(1)

        logits = self.net(state_vec.unsqueeze(0))[0]
        if action_features:
            choices = [(action, action_features[action]) for action in legal
                       if action in action_features]
            if choices:
                features = torch.tensor(
                    [feature for _, feature in choices],
                    dtype=state_vec.dtype,
                    device=state_vec.device,
                )
                repeated_state = state_vec.unsqueeze(0).expand(len(choices), -1)
                candidate_scores = self.candidate_head(
                    torch.cat((repeated_state, features), dim=1)
                ).squeeze(1)
                indexes = torch.tensor(
                    [action_to_index(action) for action, _ in choices],
                    dtype=torch.long,
                    device=state_vec.device,
                )
                logits = logits.scatter_add(0, indexes, candidate_scores)
        mask = torch.zeros(self.action_dim, dtype=torch.bool, device=state_vec.device)
        for action in legal:
            index = action_to_index(action)
            if not 0 <= index < self.action_dim:
                raise ValueError(f"action {action} exceeds action dimension {self.action_dim}")
            mask[index] = True
        return logits.masked_fill(~mask, float("-inf"))

    def value(self, state_vec: torch.Tensor) -> torch.Tensor:
        """Estimate expected terminal score from the acting player's perspective."""
        return torch.sigmoid(self.value_head(state_vec).squeeze(-1))

    def act(self, state_vec: torch.Tensor, legal: list,
            greedy: bool = False,
            action_features: dict | None = None
            ) -> tuple:
        """Sample (or greedily pick) an action from legal action IDs.

        Returns (action_id, log_probs) for policy-gradient training.
        """
        with torch.no_grad():
            logits = self.action_logits(state_vec, legal, action_features)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs=probs)
        if greedy:
            idx = int(torch.argmax(probs))
        else:
            idx = int(dist.sample())
        return (_distribution_action(idx, legal),
                dist.log_prob(torch.tensor(idx)))


def sample_compositional_action(
    net: PolicyNetwork, state_vec: torch.Tensor, msg,
    greedy: bool = False,
    generator: torch.Generator | None = None,
) -> tuple:
    """Sample a complete response and sum its component log-probabilities.

    The initial scalar action distribution is retained for ordinary prompts.
    Each tuple component is evaluated at the same prompt state, conditioned
    on the selected prefix and that component's card/counter details.
    """
    action = None
    log_prob = torch.zeros((), dtype=state_vec.dtype, device=state_vec.device)
    for _ in range(258):
        legal = compositional_prefixes(msg, action)
        if not legal:
            if action is None:
                raise NotImplementedError(
                    f"no legal action mapping for engine prompt {msg.name}")
            return tuple(action) if isinstance(action, tuple) else action, log_prob
        logits = net.action_logits(
            state_vec, legal, action_candidate_features(msg, legal))
        distribution = torch.distributions.Categorical(logits=logits)
        index = int(torch.argmax(distribution.probs).item()) if greedy else int(
            torch.multinomial(
                distribution.probs, 1, generator=generator).item())
        action = _distribution_action(index, legal)
        distribution_index = (
            index if _uses_dynamic_action_distribution(legal)
            else action_to_index(action)
        )
        log_prob = log_prob + distribution.log_prob(
            torch.tensor(distribution_index, dtype=torch.long, device=state_vec.device))
    raise RuntimeError(f"compositional action exceeded its depth limit for {msg.name}")


def _legacy_scalar_sum_action(msg, action) -> bool:
    return (
        msg.type == MSG_SELECT_SUM
        and msg.fields.get("max", 0) != 0
        and not isinstance(action, tuple)
    )


def compositional_action_entropy(
    net: PolicyNetwork, state_vec: torch.Tensor, msg, action,
) -> torch.Tensor:
    """Sum component entropies along a recorded action's prefix path."""
    path = compositional_action_path(msg, action)
    legacy_scalar_sum = _legacy_scalar_sum_action(msg, action)
    prefix = None
    entropy = torch.zeros((), dtype=state_vec.dtype, device=state_vec.device)
    for component in path:
        legal = (legal_actions(None, msg) if legacy_scalar_sum
                 else compositional_prefixes(msg, prefix))
        distribution = torch.distributions.Categorical(logits=net.action_logits(
            state_vec, legal, action_candidate_features(msg, legal)))
        entropy = entropy + distribution.entropy()
        prefix = component
    return entropy


def compositional_action_log_prob(
    net: PolicyNetwork, state_vec: torch.Tensor, msg, action,
) -> torch.Tensor:
    """Evaluate the sequential probability of a recorded complete response."""
    path = compositional_action_path(msg, action)
    legacy_scalar_sum = _legacy_scalar_sum_action(msg, action)
    prefix = None
    log_prob = torch.zeros((), dtype=state_vec.dtype, device=state_vec.device)
    for component in path:
        legal = (legal_actions(None, msg) if legacy_scalar_sum
                 else compositional_prefixes(msg, prefix))
        matches = [
            index for index, candidate in enumerate(legal)
            if isinstance(candidate, ActionSelection)
            and isinstance(component, ActionSelection)
            and candidate.count == component.count
            and tuple(candidate) == tuple(component)
        ] if isinstance(component, ActionSelection) else [
            index for index, candidate in enumerate(legal)
            if candidate == component
        ]
        if len(matches) != 1:
            raise ValueError(f"action {action!r} was not offered by the core")
        distribution = torch.distributions.Categorical(logits=net.action_logits(
            state_vec, legal, action_candidate_features(msg, legal)))
        index = action_to_index(component) if legacy_scalar_sum else matches[0]
        if not legacy_scalar_sum and not _uses_dynamic_action_distribution(legal):
            index = action_to_index(component)
        log_prob = log_prob + distribution.log_prob(
            torch.tensor(index, dtype=torch.long, device=state_vec.device))
        prefix = component
    return log_prob
