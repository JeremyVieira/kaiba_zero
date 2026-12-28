import os

import pytest
import torch

from kaiba_zero.agent.distillation import (
    SearchDemonstration, distill_search_policy, load_demonstrations,
    save_demonstrations,
)
from kaiba_zero.agent.policy import (ACTION_DIM, ACTION_FEATURE_DIM, STATE_DIM,
                                    PolicyNetwork)


def _example(actions, dynamic=False):
    features = [[0.0] * ACTION_FEATURE_DIM for _ in actions]
    return SearchDemonstration(
        state=[0.0] * STATE_DIM,
        actions=actions,
        action_features=features,
        feature_mask=[True] * len(actions),
        target_probabilities=[1.0 / len(actions)] * len(actions),
        value_target=0.75,
        dynamic_actions=dynamic,
    )


def test_distillation_updates_policy_and_value_for_fixed_and_dynamic_actions():
    torch.manual_seed(7)
    net = PolicyNetwork()
    before_policy = net.net[-1].weight.detach().clone()
    before_value = net.value_head[-1].weight.detach().clone()

    metrics = distill_search_policy(
        net, [
            _example([1, 2]),
            _example([1000, 2000], dynamic=True),
            _example([(0, 2), (1, 2)], dynamic=True),
        ],
        epochs=2, batch_size=3)

    assert metrics["examples"] == 3
    assert metrics["epochs"] == 2
    assert metrics["policy_loss"] > 0
    assert metrics["value_loss"] > 0
    assert not torch.equal(before_policy, net.net[-1].weight)
    assert not torch.equal(before_value, net.value_head[-1].weight)
    assert not net.training


def test_distillation_requires_at_least_one_multi_action_decision():
    with pytest.raises(ValueError, match="multiple searched actions"):
        distill_search_policy(
            PolicyNetwork(), [_example([1])], epochs=1)


def test_demonstrations_roundtrip_and_reject_invalid_actions(tmp_path):
    path = str(tmp_path / "teacher-data.pt")
    examples = [
        _example([1, 2]),
        _example([1000, 2000], dynamic=True),
        _example([(0, 2), (1, 2)], dynamic=True),
    ]

    save_demonstrations(examples, path)
    loaded = load_demonstrations(path)

    assert loaded == examples
    assert all(type(action) is int for action in loaded[0].actions)
    with pytest.raises(ValueError, match="unsupported action"):
        save_demonstrations([_example([ACTION_DIM])], path)
    with pytest.raises(ValueError, match="dynamic distribution"):
        save_demonstrations([_example([(0, 1)])], path)


def test_demonstration_loader_rejects_legacy_file_format(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save({
        "format": "yugioh-ai-search-demonstrations-v1",
        "examples": [],
    }, path)

    with pytest.raises(ValueError, match="not a compatible"):
        load_demonstrations(str(path))


def test_demonstration_loader_rejects_unknown_file_format(tmp_path):
    path = tmp_path / "unknown.pt"
    torch.save({"format": "other", "examples": []}, path)

    with pytest.raises(ValueError, match="not a compatible"):
        load_demonstrations(str(path))


@pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)
def test_collect_search_demonstrations_from_real_engine():
    from kaiba_zero.agent.distillation import collect_search_demonstrations
    from kaiba_zero.deck import Deck

    deck = Deck(main=[32864] * 40)
    examples = collect_search_demonstrations(
        deck, deck, PolicyNetwork(), games=1, seed=13,
        top_k=1, prompt_budget=0)

    assert len(examples) == 1
    example = examples[0]
    assert len(example.actions) == 1
    assert sum(example.target_probabilities) == pytest.approx(1.0)
    assert 0.0 <= example.value_target <= 1.0

