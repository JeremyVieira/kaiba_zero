"""Tests for the state encoder and action space (step 4)."""
import os
import struct

import pytest

from kaiba_zero.deck import Deck
from kaiba_zero.engine.ocgcore import (LOCATION_HAND, LOCATION_MZONE,
                                      LOCATION_SZONE, OCGCore,
                                      MSG_SELECT_BATTLECMD,
                                      MSG_SELECT_CARD, MSG_SORT_CARD,
                                      MSG_SELECT_PLACE, MSG_SELECT_POSITION,
                                      MSG_SELECT_COUNTER,
                                      MSG_SELECT_SUM,
                                      MSG_ANNOUNCE_NUMBER, _load)
from kaiba_zero.engine.protocol import (MSG_SELECT_IDLECMD,
                                       MSG_SELECT_UNSELECT_CARD, Message,
                                       parse_message)
from kaiba_zero.engine.state import N_FEATURES, encode_duel, encode_field
from kaiba_zero.engine.ygopro import PassPolicy, RandomPolicy, YgoproEngine
from kaiba_zero.agent.distillation import SearchDemonstrationPolicy
from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.agent.search import BoundedSearchPolicy
from kaiba_zero.engine.base import DuelContext
from kaiba_zero.engine.actions import (ACTION_FEATURE_DIM,
                                      action_candidate_features,
                                      action_space_for_logging,
                                      compositional_action_path,
                                      compositional_prefixes, legal_actions,
                                      bounded_complete_actions,
                                      response_for_action)

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK = [32864] * 40


def _select_sum_message(acc, minimum, maximum, must_cards, cards):
    raw = bytearray([MSG_SELECT_SUM, 0, 0])
    raw.extend(acc.to_bytes(4, "little"))
    raw.extend((minimum, maximum, len(must_cards)))
    for card in must_cards:
        raw.extend(card["code"].to_bytes(4, "little"))
        raw.extend(bytes([0, card["location"], 0]))
        raw.extend(card["sum_param"].to_bytes(4, "little"))
    raw.append(len(cards))
    for card in cards:
        raw.extend(card["code"].to_bytes(4, "little"))
        raw.extend(bytes([0, card["location"], 0]))
        raw.extend(card["sum_param"].to_bytes(4, "little"))
    return parse_message(bytes(raw))


def _booted_core(start: bool = False):
    _load()
    core = OCGCore(seed=5)
    core.set_player_info(0)
    core.set_player_info(1)
    for i, c in enumerate(DECK):
        core.new_card(c, 0, 0x1, i)
        core.new_card(c, 1, 0x1, i)
    if start:
        core.start()
    return core


def test_encode_field_shape():
    core = _booted_core()
    try:
        # encode before start(): the core only serves queries pre-duel
        state = encode_duel(core)
        assert set(state.keys()) == {0, 1}
        p0 = state[0]
        assert p0["deck"] and len(p0["deck"][0]) == N_FEATURES
        assert p0["hand"] == []  # nothing drawn yet
        assert p0["deck"][0] == [0] * N_FEATURES
        assert p0["counts"]["deck"] == 40
        assert p0["lp"] == 8000
    finally:
        core.end()


def test_core_rejects_card_ids_missing_from_database():
    core = _booted_core()
    try:
        with pytest.raises(ValueError, match="missing from"):
            core.new_card(0, 0, 0x1, 0)
    finally:
        core.end()


def test_encode_duel_masks_hidden_cards_from_opponent():
    core = _booted_core()
    alternate = _booted_core()
    try:
        core.new_card(32864, 0, LOCATION_HAND, 0)
        core.new_card(89631139, 1, LOCATION_HAND, 0)
        alternate.new_card(32864, 0, LOCATION_HAND, 0)
        alternate.new_card(32864, 1, LOCATION_HAND, 0)
        state = encode_duel(core, perspective=0)
        alternate_state = encode_duel(alternate, perspective=0)

        assert state[0]["hand"][0][0] == 32864
        assert state[1]["hand"][0] == [0] * N_FEATURES
        assert state[1]["hand"] == alternate_state[1]["hand"]
        assert state[0]["deck"][0] == [0] * N_FEATURES
        assert state[1]["deck"][0] == [0] * N_FEATURES
        assert state[0]["counts"]["hand"] == 1
        assert state[1]["counts"]["hand"] == 1
        assert state[0]["counts"]["deck"] == 40
        assert state[1]["counts"]["deck"] == 40
        assert state[0]["chain_count"] == 0
    finally:
        core.end()
        alternate.end()


def test_encode_duel_masks_facedown_opponent_field_cards():
    core = _booted_core()
    try:
        core.new_card(32864, 1, LOCATION_MZONE, 0, position=0x8)
        core.new_card(89631139, 1, LOCATION_MZONE, 1, position=0x1)
        state = encode_duel(core, perspective=0)
        facedown = state[1]["mzone"][0]

        assert facedown == [0, 0x8, 0, 0, 0, 0, 0, 0]
        assert state[1]["mzone"][1][0] == 89631139
        assert state[1]["mzone"][1][1] == 0x1
        assert state[1]["counts"]["mzone"] == 2
    finally:
        core.end()


def test_parse_turn_and_phase_events():
    turn = parse_message(bytes([40, 1]))
    phase = parse_message(bytes([41, 4, 0, 2, 1, 0]))

    assert turn.fields["turn_player"] == 1
    assert phase.player == -1
    assert phase.fields["phase"] == 4


def test_action_space_on_idlecmd():
    core = _booted_core(start=True)
    try:
        # run until first idle command for player 0
        for _ in range(300):
            core.process()
            raw = core.get_message()
            if not raw:
                continue
            msg = parse_message(raw)
            if msg.type == MSG_SELECT_IDLECMD and msg.player == 0:
                actions = legal_actions(core, msg)
                # only ctypes actually offered (7=end phase always available here)
                assert 7 in actions
                assert all(0 <= a < 392 for a in actions)
                resp = response_for_action(core, msg, 7)  # end phase
                assert resp == (0 << 16) | 7
                core.set_responsei(resp)
                break
        else:
            pytest.fail("never reached MSG_SELECT_IDLECMD")
    finally:
        core.end()


def test_idle_command_actions_include_each_candidate():
    raw = bytearray([MSG_SELECT_IDLECMD, 0, 2])
    raw += (1234).to_bytes(4, "little") + bytes([0, LOCATION_HAND, 0])
    raw += (5678).to_bytes(4, "little") + bytes([0, LOCATION_HAND, 1])
    raw += bytes([0, 0, 0, 0, 0, 1, 1, 0])
    msg = parse_message(bytes(raw))

    actions = legal_actions(None, msg)
    features = action_candidate_features(msg, actions)

    assert actions == [8, 9, 6, 7]
    assert response_for_action(None, msg, 9) == 1 << 16
    assert features[8][2] == 1234 / 100_000_000
    assert features[9][2] == 5678 / 100_000_000


def test_idle_command_does_not_offer_battle_transition_outside_main_phase():
    raw = bytearray([MSG_SELECT_IDLECMD, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
    msg = parse_message(bytes(raw))
    msg.fields["phase"] = 256

    assert legal_actions(None, msg) == [7]


def test_idle_command_activation_entry_keeps_phase_flags_aligned():
    raw = bytearray([MSG_SELECT_IDLECMD, 0])
    raw += bytes([0, 0, 0, 0, 0, 1])
    raw += (1234).to_bytes(4, "little")
    raw += bytes([0, 4, 1])
    raw += (9).to_bytes(4, "little")
    raw += bytes([1, 0, 0])
    msg = parse_message(bytes(raw))
    msg.fields["phase"] = 4

    assert legal_actions(None, msg) == [328, 6]


def test_battle_command_actions_include_each_candidate():
    raw = bytearray([MSG_SELECT_BATTLECMD, 1, 1])
    raw += (1234).to_bytes(4, "little") + bytes([1, LOCATION_MZONE, 0])
    raw += (9).to_bytes(4, "little")
    raw += bytes([2])
    raw += (5678).to_bytes(4, "little") + bytes([1, LOCATION_MZONE, 1, 0])
    raw += (9012).to_bytes(4, "little") + bytes([1, LOCATION_MZONE, 2, 1])
    raw += bytes([1, 1])
    msg = parse_message(bytes(raw))

    actions = legal_actions(None, msg)
    features = action_candidate_features(msg, actions)

    assert actions == [8, 72, 73, 2, 3]
    assert response_for_action(None, msg, 73) == (1 << 16) | 1
    assert features[72][2] == 5678 / 100_000_000
    assert features[73][2] == 9012 / 100_000_000


def test_card_selection_response_uses_real_candidate_indexes():
    raw = bytes([MSG_SELECT_CARD, 0, 1, 2, 3, 5]) + b"\x00" * 40
    msg = parse_message(raw)
    core = _booted_core()
    try:
        actions = legal_actions(core, msg)
        assert (0, 1) in actions
        assert (3, 4) in actions
        assert -1 in actions
        response = response_for_action(core, msg, (3, 4))
        assert response == bytes([2, 3, 4])
    finally:
        core.end()


def test_card_selection_accepts_non_ascending_unique_subset():
    raw = bytes([MSG_SELECT_CARD, 0, 0, 2, 2, 3]) + b"\x00" * 24
    msg = parse_message(raw)

    assert (2, 0) in legal_actions(None, msg)
    path = compositional_action_path(msg, (2, 0))
    assert [tuple(component) for component in path] == [(2,), (2, 0)]
    assert response_for_action(None, msg, (2, 0)) == bytes([2, 2, 0])


def test_card_selection_exposes_different_sizes_and_serializes_exactly():
    raw = bytes([MSG_SELECT_CARD, 0, 0, 0, 1, 3]) + b"\x00" * 24
    msg = parse_message(raw)
    actions = legal_actions(None, msg)

    assert () in actions
    assert (0,) in actions
    assert (2,) in actions
    assert -1 not in actions
    assert response_for_action(None, msg, ()) == b"\x00"
    assert response_for_action(None, msg, (2,)) == bytes([1, 2])
    with pytest.raises(ValueError, match="not offered"):
        response_for_action(None, msg, (0, 1))
    features = action_candidate_features(msg, actions)
    assert all(len(values) == ACTION_FEATURE_DIM
               for values in features.values())
    assert features[(2,)][13] != features[()][13]


def test_card_selection_only_allows_cancellation_when_offered():
    raw = bytes([MSG_SELECT_CARD, 0, 0, 1, 1, 1]) + b"\x00" * 8
    msg = parse_message(raw)

    assert legal_actions(None, msg) == [(0,)]
    with pytest.raises(ValueError, match="structured action"):
        response_for_action(None, msg, -1)


def test_compositional_path_accepts_offered_card_cancellation():
    raw = bytes([MSG_SELECT_CARD, 0, 1, 1, 1, 1]) + b"\x00" * 8
    msg = parse_message(raw)

    assert compositional_action_path(msg, -1) == [-1]


def test_card_selection_rejects_oversized_flat_action_space():
    raw = bytes([MSG_SELECT_CARD, 0, 0, 1, 20, 20]) + b"\x00" * 160
    msg = parse_message(raw)

    with pytest.raises(NotImplementedError, match="compositional"):
        legal_actions(None, msg)


def test_move_log_action_space_uses_bounded_compositional_prefixes():
    raw = bytes([MSG_SELECT_CARD, 0, 0, 1, 20, 20]) + b"\x00" * 160
    msg = parse_message(raw)

    actions, mode = action_space_for_logging(None, msg)

    assert mode == "compositional"
    assert len(actions) == 20
    assert all(isinstance(action, tuple) for action in actions)
    assert all(action.count == 20 for action in actions)


def test_baseline_policies_handle_oversized_card_selection_compositionally():
    raw = bytes([MSG_SELECT_CARD, 0, 0, 1, 20, 20]) + b"\x00" * 160
    msg = parse_message(raw)

    pass_response = PassPolicy().respond(None, msg)
    random_response = RandomPolicy(seed=123).respond(None, msg)

    assert pass_response == bytes([1, 0])
    assert isinstance(random_response, bytes)
    assert 1 <= random_response[0] <= 20
    selected = tuple(random_response[1:])
    assert len(selected) == random_response[0]
    assert len(set(selected)) == len(selected)


def test_baseline_policies_handle_compositional_counter_allocation():
    raw = bytes([MSG_SELECT_COUNTER, 0, 0, 0, 3, 0, 2])
    for code, amount in ((123, 2), (456, 3)):
        raw += code.to_bytes(4, "little") + bytes(3) + bytes([amount, 0])
    msg = parse_message(raw)

    assert PassPolicy().respond(None, msg) == struct.pack("<hh", 0, 3)
    assert RandomPolicy(seed=123).respond(None, msg) in (
        struct.pack("<hh", 0, 3), struct.pack("<hh", 1, 2),
        struct.pack("<hh", 2, 1))


def test_baseline_policies_handle_exact_sum_compositionally():
    msg = _select_sum_message(
        acc=7,
        minimum=1,
        maximum=2,
        must_cards=[{"code": 1, "location": LOCATION_HAND, "sum_param": 2}],
        cards=[
            {"code": 2, "location": LOCATION_HAND, "sum_param": 2},
            {"code": 3, "location": LOCATION_HAND, "sum_param": 5},
            {"code": 4, "location": LOCATION_HAND, "sum_param": 3},
            {"code": 5, "location": LOCATION_HAND, "sum_param": 4},
        ],
    )

    assert PassPolicy().respond(None, msg) == bytes([3, 0, 0, 2])
    assert RandomPolicy(seed=123).respond(None, msg) in (
        bytes([2, 0, 0]), bytes([2, 0, 1]), bytes([2, 0, 2]),
        bytes([2, 0, 3]), bytes([3, 0, 0, 1]), bytes([3, 0, 0, 2]),
        bytes([3, 0, 0, 3]), bytes([3, 0, 1, 2]),
        bytes([3, 0, 1, 3]), bytes([3, 0, 2, 3]))


def test_baseline_policies_handle_compositional_tribute_selection():
    raw = bytes([20, 0, 0, 2, 2, 2])
    for code, sequence in ((123, 0), (456, 1)):
        raw += code.to_bytes(4, "little") + bytes([0, LOCATION_MZONE, sequence, 1])
    msg = parse_message(raw)

    assert PassPolicy().respond(None, msg) == bytes([2, 0, 1])
    assert RandomPolicy(seed=123).respond(None, msg) == bytes([2, 0, 1])


def test_baseline_policies_handle_alternate_exact_sum_contribution():
    msg = _select_sum_message(
        acc=7,
        minimum=2,
        maximum=2,
        must_cards=[],
        cards=[
            {"code": 1, "location": LOCATION_HAND,
             "sum_param": (4 << 16) | 2},
            {"code": 2, "location": LOCATION_HAND, "sum_param": 3},
        ],
    )

    assert PassPolicy().respond(None, msg) == bytes([2, 0, 1])
    assert RandomPolicy(seed=123).respond(None, msg) == bytes([2, 0, 1])


def test_unselect_actions_include_selected_cards_and_finish_option():
    raw = bytes([MSG_SELECT_UNSELECT_CARD, 0, 1, 0, 2, 2, 2])
    raw += (123).to_bytes(4, "little") + bytes(4)
    raw += (456).to_bytes(4, "little") + bytes(4)
    raw += bytes([1]) + (789).to_bytes(4, "little") + bytes(4)
    msg = parse_message(raw)
    core = _booted_core()
    try:
        actions = legal_actions(core, msg)
        assert actions == [0, 1, 2, -1]
        assert response_for_action(core, msg, 2) == bytes([1, 2])
        assert response_for_action(core, msg, -1) == -1
        features = action_candidate_features(msg, actions)
        assert features[2][2] == 789 / 100_000_000
    finally:
        core.end()


def test_tribute_response_respects_minimum_card_count():
    raw = bytes([20, 0, 0, 2, 2, 2])
    for code, sequence in ((123, 0), (456, 1)):
        raw += code.to_bytes(4, "little") + bytes([0, LOCATION_MZONE, sequence, 1])
    msg = parse_message(raw)
    core = _booted_core()
    try:
        assert response_for_action(core, msg, (0, 1)) == bytes([2, 0, 1])
    finally:
        core.end()


def test_counter_allocations_are_distinct_and_serialize_exactly():
    raw = bytes([MSG_SELECT_COUNTER, 0, 0, 0, 3, 0, 2])
    for code, amount in ((123, 2), (456, 3)):
        raw += code.to_bytes(4, "little") + bytes(3) + bytes([amount, 0])
    msg = parse_message(raw)
    actions = legal_actions(None, msg)

    assert (1, 2) in actions
    assert (2, 1) in actions
    assert response_for_action(None, msg, (1, 2)) == struct.pack("<hh", 1, 2)
    assert response_for_action(None, msg, (2, 1)) == struct.pack("<hh", 2, 1)
    with pytest.raises(ValueError, match="not offered"):
        response_for_action(None, msg, (3, 0))


def test_select_sum_finds_valid_combination_including_mandatory_cards():
    msg = _select_sum_message(
        acc=7,
        minimum=1,
        maximum=2,
        must_cards=[{"code": 1, "location": LOCATION_HAND, "sum_param": 2}],
        cards=[
            {"code": 2, "location": LOCATION_HAND, "sum_param": 2},
            {"code": 3, "location": LOCATION_HAND, "sum_param": 5},
            {"code": 4, "location": LOCATION_HAND, "sum_param": 3},
            {"code": 5, "location": LOCATION_HAND, "sum_param": 4},
        ],
    )

    assert legal_actions(None, msg) == [0, 1, 2]
    assert response_for_action(None, msg, 1) == bytes([2, 0, 1])
    assert response_for_action(None, msg, 0) == bytes([3, 0, 0, 2])


def test_select_sum_uses_alternate_card_contribution():
    msg = _select_sum_message(
        acc=7,
        minimum=2,
        maximum=2,
        must_cards=[],
        cards=[
            {"code": 1, "location": LOCATION_HAND,
             "sum_param": (4 << 16) | 2},
            {"code": 2, "location": LOCATION_HAND, "sum_param": 3},
        ],
    )

    assert legal_actions(None, msg) == [0, 1]
    assert response_for_action(None, msg, 0) == bytes([2, 0, 1])


def test_exact_select_sum_exposes_completable_prefixes_and_early_completion():
    msg = _select_sum_message(
        acc=7,
        minimum=1,
        maximum=2,
        must_cards=[{"code": 1, "location": LOCATION_HAND, "sum_param": 2}],
        cards=[
            {"code": 2, "location": LOCATION_HAND, "sum_param": 2},
            {"code": 3, "location": LOCATION_HAND, "sum_param": 5},
            {"code": 4, "location": LOCATION_HAND, "sum_param": 3},
            {"code": 5, "location": LOCATION_HAND, "sum_param": 4},
        ],
    )

    prefixes = compositional_prefixes(msg)
    assert [tuple(action) for action in prefixes] == [(0,), (1,)]
    assert compositional_prefixes(msg, prefixes[0]) == [
        (0, 2),
    ]
    path = compositional_action_path(msg, (1,))
    assert len(path) == 2
    assert path[-1].count == 1
    assert response_for_action(None, msg, (1,)) == bytes([2, 0, 1])
    assert response_for_action(None, msg, (0, 2)) == bytes([3, 0, 0, 2])


def test_exact_select_sum_prefixes_preserve_alternate_contributions():
    msg = _select_sum_message(
        acc=7,
        minimum=2,
        maximum=2,
        must_cards=[],
        cards=[
            {"code": 1, "location": LOCATION_HAND,
             "sum_param": (4 << 16) | 2},
            {"code": 2, "location": LOCATION_HAND, "sum_param": 3},
        ],
    )

    first = compositional_prefixes(msg)
    assert [tuple(action) for action in first] == [(0,)]
    assert [tuple(action) for action in compositional_prefixes(msg, first[0])] == [
        (0, 1),
    ]
    assert response_for_action(None, msg, (0, 1)) == bytes([2, 0, 1])


def test_exact_select_sum_allows_empty_mandatory_only_response():
    msg = _select_sum_message(
        acc=7,
        minimum=0,
        maximum=1,
        must_cards=[
            {"code": 1, "location": LOCATION_HAND,
             "sum_param": (7 << 16) | 5},
        ],
        cards=[{"code": 2, "location": LOCATION_HAND, "sum_param": 3}],
    )

    assert compositional_prefixes(msg) == [-1]
    assert compositional_prefixes(msg, -1) == []
    assert response_for_action(None, msg, -1) == b"\x01\x00"


def test_bounded_complete_actions_avoids_complete_subset_enumeration():
    msg = Message(
        type=MSG_SELECT_CARD,
        raw=bytes([MSG_SELECT_CARD, 0]),
        player=0,
        is_prompt=True,
        fields={
            "cards": [{"code": index + 1, "location": LOCATION_HAND}
                      for index in range(20)],
            "min": 1,
            "max": 20,
            "count": 20,
            "cancelable": False,
        },
    )

    with pytest.raises(NotImplementedError, match="exceeds"):
        legal_actions(None, msg)

    actions = bounded_complete_actions(msg)
    assert actions
    assert len(actions) <= 20
    assert all(isinstance(action, tuple) for action in actions)
    for action in actions:
        assert compositional_action_path(msg, action)
        assert response_for_action(None, msg, action)


def test_search_and_distillation_use_bounded_oversized_candidates(monkeypatch):
    from kaiba_zero.agent import distillation as distillation_module
    from kaiba_zero.agent import search as search_module
    from kaiba_zero.engine import actions as actions_module

    msg = Message(
        type=MSG_SELECT_CARD,
        raw=bytes([MSG_SELECT_CARD, 0]),
        player=0,
        is_prompt=True,
        fields={
            "cards": [{"code": index + 1, "location": LOCATION_HAND}
                      for index in range(20)],
            "min": 1,
            "max": 20,
            "count": 20,
            "cancelable": False,
        },
    )

    def reject_complete_enumeration(*args, **kwargs):
        raise AssertionError("complete structured action enumeration was attempted")

    monkeypatch.setattr(actions_module, "legal_actions", reject_complete_enumeration)
    monkeypatch.setattr(search_module, "encode_duel", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        distillation_module, "encode_duel", lambda *args, **kwargs: {})

    net = PolicyNetwork()
    deck_a = Deck(main=[32864] * 40)
    deck_b = Deck(main=[32864] * 40)
    context = DuelContext(
        deck_a=deck_a,
        deck_b=deck_b,
        seed=13,
        policy_a=PassPolicy(),
        policy_b=PassPolicy(),
        prompt_index=1,
        max_messages=10_000,
        history=(object(),),
    )

    search_policy = BoundedSearchPolicy(net, top_k=2, prompt_budget=0)
    search_policy._evaluate_action = lambda *args, **kwargs: (0.5, False)
    response = search_policy.respond_with_context(None, msg, context)
    assert isinstance(response, bytes)
    assert len(search_policy.last_search_scores) == 2
    assert all(isinstance(action, tuple)
               for action in search_policy.last_search_scores)

    teacher = SearchDemonstrationPolicy(net, top_k=2, prompt_budget=0)
    teacher._evaluate_action = lambda *args, **kwargs: (0.5, False)
    response = teacher.respond_with_context(None, msg, context)
    assert isinstance(response, bytes)
    assert teacher.demonstrations
    assert all(isinstance(action, tuple)
               for action in teacher.demonstrations[0].actions)
    assert teacher.demonstrations[0].dynamic_actions


def test_select_sum_rejects_unsatisfied_exact_prompt():
    exact = _select_sum_message(
        acc=9,
        minimum=1,
        maximum=1,
        must_cards=[],
        cards=[
            {"code": 1, "location": LOCATION_HAND, "sum_param": 2},
            {"code": 2, "location": LOCATION_HAND, "sum_param": 3},
        ],
    )
    with pytest.raises(ValueError, match="no supported legal response"):
        legal_actions(None, exact)


def test_range_select_sum_finds_a_valid_subset():
    ranged = _select_sum_message(
        acc=6,
        minimum=1,
        maximum=0,
        must_cards=[],
        cards=[
            {"code": 1, "location": LOCATION_HAND,
             "sum_param": (2 << 16) | 1},
            {"code": 2, "location": LOCATION_HAND,
             "sum_param": (5 << 16) | 3},
            {"code": 3, "location": LOCATION_HAND, "sum_param": 10},
        ],
    )

    assert legal_actions(None, ranged) == [0, 1, 2]
    assert response_for_action(None, ranged, 0) == bytes([2, 0, 1])
    assert response_for_action(None, ranged, 2) == bytes([1, 2])


def test_range_select_sum_filters_candidates_without_a_valid_subset():
    ranged = _select_sum_message(
        acc=6,
        minimum=1,
        maximum=0,
        must_cards=[],
        cards=[
            {"code": 1, "location": LOCATION_HAND, "sum_param": 1},
            {"code": 2, "location": LOCATION_HAND, "sum_param": 10},
        ],
    )

    assert legal_actions(None, ranged) == [1]
    assert response_for_action(None, ranged, 1) == bytes([1, 1])


def test_range_select_sum_allows_empty_optional_selection_when_valid():
    ranged = _select_sum_message(
        acc=6,
        minimum=1,
        maximum=0,
        must_cards=[
            {"code": 1, "location": LOCATION_HAND,
             "sum_param": (7 << 16) | 1},
        ],
        cards=[{"code": 2, "location": LOCATION_HAND, "sum_param": 2}],
    )

    assert legal_actions(None, ranged) == [0, -1]
    assert response_for_action(None, ranged, -1) == b"\x01\x00"


def test_range_select_sum_rejects_unsatisfied_prompt():
    ranged = _select_sum_message(
        acc=11,
        minimum=1,
        maximum=0,
        must_cards=[],
        cards=[
            {"code": 1, "location": LOCATION_HAND, "sum_param": 5},
            {"code": 2, "location": LOCATION_HAND, "sum_param": 5},
        ],
    )

    with pytest.raises(ValueError, match="no supported legal response"):
        legal_actions(None, ranged)


def test_sort_card_response_is_a_permutation():
    raw = bytes([MSG_SORT_CARD, 0]) + (4).to_bytes(4, "little")
    msg = parse_message(raw)
    core = _booted_core()
    try:
        response = response_for_action(core, msg, 1)
        assert response == bytes([3, 2, 1, 0])
    finally:
        core.end()


def test_place_response_uses_player_location_and_sequence_triplet():
    available = (1 << 0) | (1 << 8)
    unavailable = 0xFFFFFFFF ^ available
    raw = bytes([MSG_SELECT_PLACE, 0, 1]) + unavailable.to_bytes(4, "little")
    msg = parse_message(raw)
    core = _booted_core()
    try:
        assert legal_actions(core, msg) == [0, 8]
        assert response_for_action(core, msg, 8) == bytes([0, LOCATION_SZONE, 0])
    finally:
        core.end()


def test_place_selection_rejects_prompt_with_no_available_zones():
    raw = bytes([MSG_SELECT_PLACE, 0, 1]) + (0xFFFFFFFF).to_bytes(4, "little")
    msg = parse_message(raw)

    with pytest.raises(ValueError, match="no available zones"):
        legal_actions(None, msg)


def test_position_selection_rejects_empty_position_mask():
    msg = Message(
        type=MSG_SELECT_POSITION,
        raw=bytes([MSG_SELECT_POSITION, 0, 0, 0, 0, 0, 0]),
        player=0,
        is_prompt=True,
    )

    with pytest.raises(ValueError, match="no available positions"):
        legal_actions(None, msg)


def test_counter_and_announce_number_responses_use_core_formats():
    counter = bytes([MSG_SELECT_COUNTER, 0]) + (5).to_bytes(2, "little")
    counter += (3).to_bytes(2, "little") + bytes([2])
    counter += (123).to_bytes(4, "little") + bytes([0, LOCATION_MZONE, 1]) + (2).to_bytes(2, "little")
    counter += (456).to_bytes(4, "little") + bytes([0, LOCATION_MZONE, 2]) + (3).to_bytes(2, "little")
    number = bytes([MSG_ANNOUNCE_NUMBER, 0, 2]) + (3).to_bytes(4, "little") + (7).to_bytes(4, "little")
    counter_msg = parse_message(counter)
    number_msg = parse_message(number)
    core = _booted_core()
    try:
        assert response_for_action(core, counter_msg, (1, 2)) == struct.pack("<hh", 1, 2)
        assert response_for_action(core, number_msg, 1) == 1
    finally:
        core.end()


def test_move_log_contains_state_and_action_space():
    engine = YgoproEngine()
    result = engine.duel(Deck(main=DECK), Deck(main=DECK), seed=9,
                         record_moves=True)
    assert result.moves
    prompts = [m for m in result.moves if m["type"] != "win"]
    if prompts:
        m = prompts[0]
        assert "state" in m and "action_space" in m
        assert set(m["state"].keys()) == {
            "lp", "extra_p_count", "chain_count", "counts",
            "deck", "hand", "mzone", "szone", "grave", "removed", "extra"}
        assert "turn_number" in m and "phase" in m
        assert m["turn_number"] >= 1
        assert m["turn_player"] in (0, 1)
        assert m["phase"] > 0

