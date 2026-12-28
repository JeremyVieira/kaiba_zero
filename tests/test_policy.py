"""Tests for the policy network (Phase 2 step 1)."""
import pytest
import torch

from kaiba_zero.agent.policy import (ACTION_DIM, ACTION_FEATURE_DIM, STATE_DIM, PolicyNetwork,
                                    _action_distribution_index,
                                    _distribution_action,
                                    action_to_index,
                                    compositional_action_entropy,
                                    compositional_action_log_prob, flatten_state,
                                    index_to_action, sample_compositional_action)
from kaiba_zero.engine.protocol import (MSG_SELECT_OPTION, MSG_SELECT_SUM,
                                       parse_message)
from kaiba_zero.engine.ygopro import RandomPolicy


def test_action_index_roundtrip():
    assert index_to_action(action_to_index(-1)) == -1
    assert index_to_action(action_to_index(5)) == 5
    assert action_to_index(-1) == 0
    assert action_to_index(ACTION_DIM - 2) == ACTION_DIM - 1


def test_flatten_state_fixed_size():
    state = {p: {z: [[1] * 8] * 3 for z in
                 ("deck", "hand", "mzone", "szone", "grave", "removed", "extra")}
             for p in (0, 1)}
    vec = flatten_state(state)
    assert len(vec) == STATE_DIM


def test_flatten_state_includes_duel_context():
    state = {
        0: {"lp": 4000, "counts": {"deck": 30}, "chain_count": 2},
        1: {"lp": 8000, "counts": {"hand": 5}, "chain_count": 2},
    }
    msg = parse_message(bytes([MSG_SELECT_OPTION, 0, 3]) + bytes(12))
    msg.fields.update({
        "turn_number": 4,
        "turn_player": 1,
        "phase": 8,
    })

    vec = flatten_state(state, msg=msg)
    prompt_start = STATE_DIM - 32

    assert vec[prompt_start + 9] == 0.5
    assert vec[prompt_start + 10] == 1.0
    assert vec[prompt_start + 11] == 0.5
    assert vec[prompt_start + 19] == 5 / 60
    assert vec[prompt_start + 25] == 0.04
    assert vec[prompt_start + 26] == 1.0
    assert vec[prompt_start + 27] == 0.125
    assert vec[prompt_start + 28] == 0.25


def test_flatten_state_scales_card_features():
    state = {
        0: {"deck": [[100_000_000, 8, 2**31, 13, 128,
                      -(2**31), 8000, -5000]]},
        1: {},
    }

    vec = flatten_state(state)

    assert vec[:8] == pytest.approx(
        [1.0, 1.0, 0.5, 1.0, 128 / 255, 0.5, 0.8, -0.5])
    assert max(abs(value) for value in vec) <= 1.0


def test_policy_act_respects_mask():
    net = PolicyNetwork()
    state_vec = torch.zeros(STATE_DIM)
    legal = [3, 10, -1]
    for _ in range(20):
        action, logp = net.act(state_vec, legal)
        assert action in legal
        assert torch.isfinite(logp)


def test_policy_greedy_picks_legal():
    net = PolicyNetwork()
    state_vec = torch.randn(STATE_DIM)
    legal = [7]
    action, _ = net.act(state_vec, legal, greedy=True)
    assert action == 7


def test_policy_scores_dynamic_action_sets_larger_than_fixed_head():
    net = PolicyNetwork()
    for parameter in net.net.parameters():
        torch.nn.init.zeros_(parameter)
    for parameter in net.candidate_head.parameters():
        torch.nn.init.zeros_(parameter)
    with torch.no_grad():
        net.candidate_head[0].weight[0, STATE_DIM] = 1.0
        net.candidate_head[2].weight[0, 0] = 1.0

    legal = list(range(ACTION_DIM + 1))
    features = {
        action: [action / len(legal)] + [0.0] * (ACTION_FEATURE_DIM - 1)
        for action in legal
    }
    action, _ = net.act(
        torch.zeros(STATE_DIM), legal, greedy=True,
        action_features=features)

    assert action == legal[-1]
    assert _action_distribution_index(action, legal) == len(legal) - 1
    assert _distribution_action(len(legal) - 1, legal) == action


def test_policy_gradient_flows():
    net = PolicyNetwork()
    state_vec = torch.randn(STATE_DIM)
    logits = net(state_vec)
    logits.sum().backward()
    assert any(p.grad is not None for p in net.parameters())


def test_policy_value_is_a_bounded_terminal_score():
    net = PolicyNetwork()
    value = net.value(torch.full((STATE_DIM,), 1.0))
    assert 0.0 <= float(value.detach().item()) <= 1.0


def test_prompt_candidate_features_can_change_action_scores():
    net = PolicyNetwork()
    for parameter in net.net.parameters():
        torch.nn.init.zeros_(parameter)
    for parameter in net.candidate_head.parameters():
        torch.nn.init.zeros_(parameter)
    with torch.no_grad():
        net.candidate_head[0].weight[0, STATE_DIM] = 1.0
        net.candidate_head[2].weight[0, 0] = 1.0

    features = {
        0: [0.0] * ACTION_FEATURE_DIM,
        1: [1.0] + [0.0] * (ACTION_FEATURE_DIM - 1),
    }
    action, _ = net.act(torch.zeros(STATE_DIM), [0, 1], greedy=True,
                        action_features=features)

    assert action == 1


def test_policy_samples_structured_actions_with_log_probabilities():
    net = PolicyNetwork()
    legal = [(0, 2), (1, 2), -1]
    features = {action: [float(index)] * ACTION_FEATURE_DIM
                for index, action in enumerate(legal)}
    state = torch.zeros(STATE_DIM)

    for greedy in (False, True):
        action, logp = net.act(
            state, legal, greedy=greedy, action_features=features)
        index = _action_distribution_index(action, legal)
        expected = torch.softmax(
            net.action_logits(state, legal, features), dim=0)[index].log()
        assert _distribution_action(index, legal) == action
        assert logp.item() == pytest.approx(expected.item())


def test_policy_samples_and_replays_scalar_action_probability():
    msg = parse_message(bytes([MSG_SELECT_OPTION, 0, 3]) + bytes(12))
    net = PolicyNetwork()
    state = torch.zeros(STATE_DIM)
    action, logp = sample_compositional_action(net, state, msg, greedy=True)
    replayed = compositional_action_log_prob(net, state, msg, action)

    assert torch.isfinite(logp)
    assert torch.isfinite(replayed)
    assert replayed.item() == pytest.approx(logp.item())


def test_policy_samples_and_replays_exact_sum_prefixes():
    raw = bytearray([MSG_SELECT_SUM, 0, 0])
    raw.extend((3).to_bytes(4, "little"))
    raw.extend((1, 2, 0))
    raw.append(3)
    for code, contribution in ((1, 1), (2, 2), (3, 3)):
        raw.extend(code.to_bytes(4, "little"))
        raw.extend(bytes([0, 0, 0]))
        raw.extend(contribution.to_bytes(4, "little"))
    msg = parse_message(bytes(raw))

    net = PolicyNetwork()
    for parameter in net.parameters():
        torch.nn.init.zeros_(parameter)
    state = torch.zeros(STATE_DIM)
    action, logp = sample_compositional_action(
        net, state, msg, greedy=True)

    assert action == (0, 1)
    assert logp.item() == pytest.approx(
        compositional_action_log_prob(net, state, msg, action).item())
    assert torch.isfinite(compositional_action_entropy(
        net, state, msg, action))
    assert torch.isfinite(compositional_action_log_prob(
        net, state, msg, 0))
    assert torch.isfinite(compositional_action_entropy(net, state, msg, 0))


def test_random_policy_is_seeded_and_returns_legal_option():
    msg = parse_message(bytes([MSG_SELECT_OPTION, 0, 3]) +
                        bytes(12))
    first = RandomPolicy(seed=123).respond(None, msg)
    second = RandomPolicy(seed=123).respond(None, msg)
    assert first == second
    assert first in (0, 1, 2)

