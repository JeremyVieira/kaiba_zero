"""High-level duel engine on the real ocgcore.dll.

Step 3 of the real-engine bridge: YgoproEngine implements DuelEngine by driving
a full duel on the actual core — load decks, pump the message loop, answer
prompts with a policy, and return a DuelResult with a move log. No rule
semantics are re-implemented here; the core is the single source of truth.
"""
from __future__ import annotations

import random

from ..deck import Deck
from .base import DuelContext, DuelEngine, DuelResponse, DuelResult
from .ocgcore import (LOCATION_EXTRA, OCGCore, MSG_SELECT_BATTLECMD, MSG_SELECT_CARD,
                      MSG_SELECT_CHAIN, MSG_SELECT_DISFIELD, MSG_SELECT_IDLECMD,
                      MSG_SELECT_PLACE, MSG_SELECT_SUM, MSG_WIN, MSG_RETRY,
                      MSG_SELECT_POSITION, MSG_SELECT_OPTION, MSG_SELECT_YESNO,
                      MSG_SELECT_EFFECTYN, MSG_SORT_CARD, MSG_ANNOUNCE_CARD,
                      MSG_SELECT_UNSELECT_CARD, MSG_SELECT_TRIBUTE,
                      MSG_SELECT_COUNTER, MSG_ANNOUNCE_ATTRIB, MSG_ANNOUNCE_RACE,
                      MSG_ANNOUNCE_NUMBER, MSG_NEW_TURN, MSG_NEW_PHASE)
from .protocol import Message, parse_message

# IDLECMD/BATTLECMD responses pack (sel << 16) | ctype (ocgcore playerop.cpp).
IDLECMD_END_PHASE = (0 << 16) | 7   # ctype 7 = end phase (valid when to_ep)
IDLECMD_TO_BATTLE = (0 << 16) | 6   # ctype 6 = to battle phase (valid in M1 when to_bp)
BATTLECMD_TO_EP = (0 << 16) | 3     # ctype 3 = to end phase (valid when to_ep)


class PassPolicy:
    """Trivial policy: never summon/attack, always pass to end phase.

    Phase 2 will replace this with a learned policy; for step 3 it exercises
    the full duel loop and guarantees termination (deck-out ends the duel).
    """

    name = "pass"

    def respond(self, core: OCGCore, msg: Message) -> int | bytes:
        from .actions import (complete_compositional_action, legal_actions,
                              response_for_action)
        t = msg.type
        if t in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE, MSG_SELECT_COUNTER):
            action = complete_compositional_action(msg)
        elif t == MSG_SELECT_SUM and msg.fields.get("max", 0) != 0:
            action = complete_compositional_action(msg)
        else:
            legal = legal_actions(core, msg)
            if not legal:
                raise NotImplementedError(
                    f"no legal action mapping for engine prompt {msg.name}")
            if t == MSG_SELECT_IDLECMD:
                action = 7 if 7 in legal else 6 if 6 in legal else legal[0]
            elif t == MSG_SELECT_BATTLECMD:
                action = 3 if 3 in legal else 2 if 2 in legal else legal[0]
            elif t == MSG_SELECT_CHAIN:
                action = -1 if -1 in legal else legal[0]
            elif t == MSG_SELECT_UNSELECT_CARD:
                action = -1 if -1 in legal else legal[0]
            elif t in (MSG_SELECT_YESNO, MSG_SELECT_EFFECTYN):
                action = 0
            else:
                action = legal[0]
        return response_for_action(core, msg, action)


class RandomPolicy:
    """Seeded baseline that randomizes menu choices and keeps structured picks valid."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def respond(self, core: OCGCore, msg: Message) -> int | bytes:
        from .actions import (complete_compositional_action, legal_actions,
                              response_for_action)
        if msg.type in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE, MSG_SELECT_COUNTER):
            action = complete_compositional_action(
                msg, lambda candidates: self.rng.choice(candidates))
        elif msg.type == MSG_SELECT_SUM and msg.fields.get("max", 0) != 0:
            action = complete_compositional_action(
                msg, lambda candidates: self.rng.choice(candidates))
        else:
            legal = legal_actions(core, msg)
            if not legal:
                raise NotImplementedError(
                    f"no legal action mapping for engine prompt {msg.name}")
            if msg.type in (MSG_SELECT_SUM, MSG_SELECT_UNSELECT_CARD):
                action = legal[0]
            else:
                action = self.rng.choice(legal)
        return response_for_action(core, msg, action)


class YgoproEngine(DuelEngine):
    """DuelEngine backed by the real ygopro core."""

    name = "ygopro"

    def __init__(self, max_messages: int = 200_000, policy=None,
                 opponent_policy=None):
        self.max_messages = max_messages
        self.policy = policy  # None -> PassPolicy
        self.opponent_policy = opponent_policy

    def duel(self, deck_a: Deck, deck_b: Deck, seed: int | None = None,
             record_moves: bool = False) -> DuelResult:
        policy_a = self.policy or PassPolicy()
        policy_b = self.opponent_policy or policy_a
        moves: list = []
        turns = 0
        turn_number = 0
        turn_player = -1
        phase = 0
        winner = -1
        reason = -1
        message_cap_hit = False
        duel_seed = seed or 0
        prompt_index = 0
        response_history: list[DuelResponse] = []
        core = OCGCore(seed=duel_seed)
        try:
            core.set_player_info(0)
            core.set_player_info(1)
            for i, code in enumerate(deck_a.main):
                core.new_card(code, 0, 0x1, i)
            for i, code in enumerate(deck_a.extra):
                core.new_card(code, 0, LOCATION_EXTRA, i)
            for i, code in enumerate(deck_b.main):
                core.new_card(code, 1, 0x1, i)
            for i, code in enumerate(deck_b.extra):
                core.new_card(code, 1, LOCATION_EXTRA, i)
            core.start()

            n = 0
            while n < self.max_messages:
                core.process()
                raw = core.get_message()
                if not raw:
                    continue
                n += 1
                msg = parse_message(raw)
                if msg.type == MSG_WIN:
                    winner = msg.fields.get("winner", -1)
                    reason = msg.fields.get("reason", -1)
                    if record_moves:
                        moves.append({"type": "win", "winner": winner, "reason": reason})
                    break
                if msg.type == MSG_RETRY:
                    previous = response_history[-1] if response_history else None
                    previous_response = (
                        previous.response.hex() if isinstance(previous.response, bytes)
                        else str(previous.response) if previous is not None else ""
                    )
                    raise RuntimeError(
                        "ocgcore rejected the previous response "
                        f"(prompt={previous.prompt_type if previous is not None else 'unknown'}, "
                        f"player={previous.player if previous is not None else -1}, "
                        f"response={previous_response})"
                    )
                if msg.type == MSG_NEW_TURN:
                    turn_number += 1
                    turn_player = msg.fields["turn_player"]
                elif msg.type == MSG_NEW_PHASE:
                    phase = msg.fields["phase"]
                if msg.is_prompt:
                    msg.fields.update({
                        "turn_number": turn_number,
                        "turn_player": turn_player,
                        "phase": phase,
                    })
                    policy = policy_a if msg.player == 0 else policy_b
                    respond_with_context = getattr(
                        policy, "respond_with_context", None)
                    if callable(respond_with_context):
                        resp = respond_with_context(
                            core, msg, DuelContext(
                                deck_a=deck_a,
                                deck_b=deck_b,
                                seed=duel_seed,
                                policy_a=policy_a,
                                policy_b=policy_b,
                                prompt_index=prompt_index,
                                max_messages=self.max_messages,
                                history=tuple(response_history),
                            ))
                    else:
                        resp = policy.respond(core, msg)
                    prompt_index += 1
                    if isinstance(resp, (bytes, bytearray)):
                        response = bytes(resp)
                        core.set_responseb(response)
                    else:
                        response = int(resp)
                        core.set_responsei(response)
                    response_history.append(DuelResponse(
                        prompt_type=msg.type,
                        player=msg.player,
                        raw=msg.raw,
                        response=response,
                    ))
                    if msg.type == MSG_SELECT_IDLECMD and msg.player == 0:
                        turns += 1
                    if record_moves:
                        from .actions import action_space_for_logging
                        from .state import encode_field
                        action_space, action_space_mode = action_space_for_logging(
                            core, msg)
                        moves.append({
                            "type": msg.name, "player": msg.player,
                            "response": resp,
                            "action_space": action_space,
                            "action_space_mode": action_space_mode,
                            "state": encode_field(
                                core, msg.player, perspective=msg.player),
                            "turn_number": turn_number,
                            "turn_player": turn_player,
                            "phase": phase,
                        })
            else:
                winner = -1  # hit message cap: treat as draw
                message_cap_hit = True
        finally:
            core.end()
        return DuelResult(
            winner=winner,
            turns=turns,
            moves=moves,
            reason=reason,
            message_cap_hit=message_cap_hit,
        )
