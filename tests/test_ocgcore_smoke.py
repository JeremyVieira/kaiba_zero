"""Smoke test: boot the real core, load two decks, start a duel, read messages."""
import os

import pytest

from kaiba_zero.engine.ocgcore import OCGCore, _load

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

# 40 copies of a cheap normal monster (Summoned Skull, 2500 ATK) is illegal;
# use a real 40-card-ish list of distinct ids pulled from cards.cdb is overkill
# for a smoke test â€” 40x the same id violates nothing at engine level (the core
# does not enforce deck legality), so a simple list works.
DECK = [32864] * 40  # "Exodia" piece ids are fine too, but any id works


def test_duel_boots_and_emits_messages():
    _load()
    with OCGCore(seed=42) as core:
        core.set_player_info(0)
        core.set_player_info(1)
        for i, code in enumerate(DECK):
            core.new_card(code, 0, 0x1, i)   # player 0 deck
            core.new_card(code, 1, 0x1, i)   # player 1 deck
        core.start()
        msgs = []
        for _ in range(200):
            core.process()
            raw = core.get_message()
            if not raw:
                continue
            msgs.append(raw[0])
            if raw[0] == 11:  # MSG_SELECT_IDLECMD: respond end phase (packed ctype 7)
                core.set_responsei(7)
            elif raw[0] == 1:  # MSG_RETRY
                break
        assert msgs, "engine produced no messages"
        assert 11 in msgs  # reached an interactive idle-command prompt

