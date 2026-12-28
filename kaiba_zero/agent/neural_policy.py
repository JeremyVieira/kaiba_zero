"""Policy adapter: run a PolicyNetwork inside a real duel (Phase 2 step 2).

NeuralPolicy implements the same respond(core, msg) -> int interface as
PassPolicy, so YgoproEngine can use it unchanged. State comes from the real
core via encode_field; actions are sampled as compositional prefixes; the
completed response is converted back with response_for_action.
"""
from __future__ import annotations

import random

import torch

from ..engine.actions import response_for_action
from ..engine.ocgcore import OCGCore
from ..engine.protocol import Message
from ..engine.state import encode_duel
from .policy import PolicyNetwork, flatten_state, sample_compositional_action


class NeuralPolicy:
    name = "neural"

    def __init__(self, net: PolicyNetwork, greedy: bool = False,
                 random_seed: int | None = None):
        self.net = net
        self.greedy = greedy
        self.last_logp: torch.Tensor | None = None
        self._random_seed = random_seed
        self._rng = random.Random(random_seed) if random_seed is not None else None

    def respond(self, core: OCGCore, msg: Message) -> int:
        state_vec = torch.tensor(
            flatten_state(encode_duel(core, perspective=msg.player), msg=msg),
            dtype=torch.float32)
        generator = None
        if self._rng is not None:
            # Derive a per-call torch generator from the seeded RNG for
            # reproducible sampling without resetting global torch state.
            generator = torch.Generator()
            generator.manual_seed(self._rng.randrange(2**31 - 1))
        with torch.no_grad():
            action, logp = sample_compositional_action(
                self.net, state_vec, msg, greedy=self.greedy,
                generator=generator)
        self.last_logp = logp
        return response_for_action(core, msg, action)
