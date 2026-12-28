"""Tests for the message interpreter and cards.cdb reader."""
import os

import pytest

from kaiba_zero.engine.protocol import (
    CDB_PATH, MSG_SELECT_IDLECMD, MSG_SELECT_CARD, MSG_SELECT_SUM,
    MSG_SELECT_CHAIN, MSG_SELECT_TRIBUTE, MSG_SELECT_POSITION,
    MSG_SELECT_COUNTER, MSG_SELECT_PLACE, MSG_ANNOUNCE_ATTRIB,
    MSG_ANNOUNCE_CARD, MSG_ANNOUNCE_NUMBER, MSG_WIN, CardDB, CardInfo,
    parse_message,
)
from kaiba_zero.engine.actions import (
    _is_declarable, action_candidate_features, legal_actions,
    response_for_action,
)


def test_parse_win_message():
    msg = parse_message(bytes([MSG_WIN, 1, 2]))
    assert msg.type == MSG_WIN
    assert msg.fields["winner"] == 1
    assert not msg.is_prompt


def test_parse_idlecmd_is_prompt():
    raw = bytes([MSG_SELECT_IDLECMD, 0]) + b"\x00" * 20
    msg = parse_message(raw)
    assert msg.is_prompt
    assert msg.player == 0
    assert msg.name == "MSG_SELECT_IDLECMD"


def test_parse_idlecmd_uses_eleven_byte_activation_entries():
    raw = bytearray([MSG_SELECT_IDLECMD, 0])
    raw += bytes([0, 0, 0, 0, 0])
    raw += bytes([1])
    raw += (1234).to_bytes(4, "little")
    raw += bytes([0, 4, 1])
    raw += (9).to_bytes(4, "little")
    raw += bytes([1, 0, 0])
    msg = parse_message(bytes(raw))

    assert msg.fields["commands"][5] == [{
        "code": 1234,
        "controller": 0,
        "location": 4,
        "sequence": 1,
    }]
    assert msg.fields["to_battle"] is True
    assert msg.fields["to_end_phase"] is False
    assert msg.fields["can_shuffle"] is False


def test_parse_card_selection_fields():
    raw = bytes([MSG_SELECT_CARD, 0, 1, 2, 3, 5]) + b"\x00" * 40
    msg = parse_message(raw)
    assert msg.is_prompt
    assert msg.fields["cancelable"] is True
    assert msg.fields["min"] == 2
    assert msg.fields["max"] == 3
    assert msg.fields["count"] == 5


def test_parse_announcement_fields():
    raw = bytes([MSG_ANNOUNCE_ATTRIB, 0, 2]) + (0x3F).to_bytes(4, "little")
    msg = parse_message(raw)
    assert msg.is_prompt
    assert msg.fields["count"] == 2
    assert msg.fields["available"] == 0x3F


def test_card_announcement_predicate_supports_stack_and_card_properties():
    card = CardInfo(
        id=5, name="Test", type=0x1, atk=0, def_=0, level=4,
        attribute=0x10, race=0x2, alias=0, setcode=0x1ABC, rule_code=0,
    )
    opcodes = {
        "add": 0x40000000,
        "and": 0x40000004,
        "iscode": 0x40000100,
        "issetcard": 0x40000101,
        "istype": 0x40000102,
        "isattribute": 0x40000104,
    }

    assert _is_declarable(card, [2, 3, opcodes["add"], opcodes["iscode"]])
    assert _is_declarable(card, [
        0x1ABC, opcodes["issetcard"], 0x1, opcodes["istype"],
        opcodes["and"],
    ])
    assert _is_declarable(card, [
        0x10, opcodes["isattribute"], 5, opcodes["iscode"],
        0x40000005,
    ])
    assert not _is_declarable(card, [6, opcodes["iscode"]])
    with pytest.raises(ValueError, match="malformed"):
        _is_declarable(card, [opcodes["add"]])


@pytest.mark.skipif(not os.path.exists(CDB_PATH), reason="cards.cdb missing")
def test_card_announcement_enumerates_and_returns_matching_card_codes():
    is_monster = bytes([MSG_ANNOUNCE_CARD, 0, 2])
    is_monster += (0x1).to_bytes(4, "little")
    is_monster += (0x40000102).to_bytes(4, "little")
    msg = parse_message(is_monster)

    actions = legal_actions(None, msg)
    features = action_candidate_features(msg, actions)

    assert len(actions) > 512
    assert actions == list(range(len(actions)))
    assert len(features) == len(actions)
    assert response_for_action(None, msg, 0) == msg.fields["_declarable_cards"][0].id
    with pytest.raises(ValueError, match="invalid card-announcement action"):
        response_for_action(None, msg, len(actions))


@pytest.mark.skipif(not os.path.exists(CDB_PATH), reason="cards.cdb missing")
def test_card_announcement_can_select_an_exact_declared_code():
    raw = bytes([MSG_ANNOUNCE_CARD, 0, 2])
    raw += (46986414).to_bytes(4, "little")
    raw += (0x40000100).to_bytes(4, "little")
    msg = parse_message(raw)

    assert legal_actions(None, msg) == [0]
    assert response_for_action(None, msg, 0) == 46986414


def test_legacy_core_message_ids_match_prompt_formats():
    chain = parse_message(bytes([16, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
    tribute = parse_message(bytes([20, 1, 0, 1, 2, 1]) +
                            (123).to_bytes(4, "little") +
                            bytes([1, 4, 2, 1]))
    position = parse_message(bytes([19, 0]) + (123).to_bytes(4, "little") +
                             bytes([5]))
    assert chain.type == MSG_SELECT_CHAIN and chain.is_prompt
    assert chain.fields["count"] == 0
    assert tribute.type == MSG_SELECT_TRIBUTE and tribute.is_prompt
    assert tribute.fields["min"] == 1
    assert tribute.fields["cards"][0]["release_param"] == 1
    assert position.type == MSG_SELECT_POSITION and position.is_prompt
    assert position.fields["positions"] == 5


def test_parse_chain_candidate_and_forced_flag():
    raw = bytes([MSG_SELECT_CHAIN, 0, 1, 0]) + bytes(8)
    raw += bytes([0, 1]) + (123).to_bytes(4, "little") + bytes(4) + (9).to_bytes(4, "little")
    msg = parse_message(raw)
    assert msg.fields["count"] == 1
    assert msg.fields["forced"] is True
    assert msg.fields["chains"][0]["description"] == 9


def test_parse_sum_candidates():
    mandatory = (
        (123).to_bytes(4, "little") + bytes([0, 4, 1])
        + (0x00010002).to_bytes(4, "little")
    )
    candidate = (
        (456).to_bytes(4, "little") + bytes([1, 2, 3])
        + (0x00030004).to_bytes(4, "little")
    )
    raw = bytes([MSG_SELECT_SUM, 0, 1]) + (3).to_bytes(4, "little")
    raw += bytes([1, 2, 1]) + mandatory + bytes([2]) + candidate + candidate
    msg = parse_message(raw)
    assert msg.fields["acc"] == 3
    assert msg.fields["must_count"] == 1
    assert msg.fields["count"] == 2
    assert msg.fields["must_cards"][0] == {
        "code": 123,
        "controller": 0,
        "location": 4,
        "sequence": 1,
        "sum_param": 0x00010002,
    }
    assert msg.fields["cards"][0] == {
        "code": 456,
        "controller": 1,
        "location": 2,
        "sequence": 3,
        "sum_param": 0x00030004,
    }
    assert msg.fields["cards"][1] == msg.fields["cards"][0]


def test_parse_counter_candidates_and_number_options():
    counter = bytes([MSG_SELECT_COUNTER, 0]) + (5).to_bytes(2, "little")
    counter += (4).to_bytes(2, "little") + bytes([2])
    counter += (123).to_bytes(4, "little") + bytes([0, 4, 1]) + (2).to_bytes(2, "little")
    counter += (456).to_bytes(4, "little") + bytes([0, 4, 2]) + (3).to_bytes(2, "little")
    number = bytes([MSG_ANNOUNCE_NUMBER, 0, 2]) + (3).to_bytes(4, "little") + (7).to_bytes(4, "little")
    counter_msg = parse_message(counter)
    number_msg = parse_message(number)
    assert counter_msg.fields["required"] == 4
    assert counter_msg.fields["cards"][1]["amount"] == 3
    assert number_msg.fields["options"] == [3, 7]


@pytest.mark.skipif(not os.path.exists(CDB_PATH), reason="cards.cdb missing")
def test_card_db_loads_real_cards():
    db = CardDB()
    cards = db.load()
    assert len(cards) > 10000
    dark_magician = db.get(46986414)
    assert dark_magician is not None
    assert dark_magician.is_monster
    assert dark_magician.atk == 2500
    assert "Monster" in dark_magician.type_names()


@pytest.mark.skipif(not os.path.exists(CDB_PATH), reason="cards.cdb missing")
def test_card_db_extra_deck_detection():
    db = CardDB()
    stardust = db.get(44508094)  # Stardust Dragon, Synchro
    assert stardust is not None and stardust.is_extra and not stardust.is_monster is False


@pytest.mark.skipif(not os.path.exists(CDB_PATH), reason="cards.cdb missing")
def test_card_db_extra_deck_detection_uses_ocgcore_type_bits():
    db = CardDB()
    synchro = db.get(29301450)  # S:P Little Knight, Synchro
    link = db.get(146746)  # Overload the Cyberdark, Link
    pendulum = db.get(41546)  # DD Magician Thomas, Pendulum

    assert synchro is not None and synchro.is_extra
    assert link is not None and link.is_extra
    assert pendulum is not None and not pendulum.is_extra

