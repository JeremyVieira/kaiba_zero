"""Tests for the PPO and REINFORCE trainers on the real engine."""
import os

import pytest
import torch

from kaiba_zero.agent.policy import (ACTION_DIM, PolicyNetwork, STATE_DIM,
                                    action_to_index)
from kaiba_zero.agent.trainer import (
    OpponentPool, PPOTrainer, SelfPlayTrainer, _PPODecision, _PPORollout,
)
from kaiba_zero.deck import Deck
from kaiba_zero.engine.base import DuelResult

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK = [32864] * 40


def test_train_step_updates_weights():
    torch.manual_seed(0)
    net = PolicyNetwork()
    before = [p.clone() for p in net.parameters()]
    trainer = SelfPlayTrainer(net, Deck(main=DECK))
    # inject a synthetic trajectory so the gradient path is deterministic
    from kaiba_zero.agent.policy import STATE_DIM
    state_vec = torch.randn(STATE_DIM)
    logp = net(state_vec).sum() * 0 + torch.log_softmax(net(state_vec), -1)[5]
    from kaiba_zero.engine.base import DuelResult
    result = DuelResult(winner=0, turns=1, reason=1)
    trainer._play_one = lambda seed: ([(state_vec, logp.requires_grad_(True))], result)
    reward = trainer.train_step(seed=1)
    assert reward == 1.0
    after = list(net.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


def test_train_runs_multiple_iterations():
    torch.manual_seed(1)
    trainer = SelfPlayTrainer(PolicyNetwork(), Deck(main=DECK))
    from kaiba_zero.engine.base import DuelResult
    trainer._play_one = lambda seed: ([], DuelResult(winner=0, turns=1))
    history = trainer.train(iterations=3, seed_start=10)
    assert len(history) == 3
    assert all(r in (0.0, 0.5, 1.0) for r in history)


def _decision(net, player, state):
    legal = [0, 1]
    with torch.no_grad():
        logits = net.action_logits(state, legal)
        distribution = torch.distributions.Categorical(logits=logits)
        action = 0
        log_prob = distribution.log_prob(torch.tensor(action_to_index(action)))
        value = net.value(state)
    return _PPODecision(
        state=state,
        action=action,
        legal=legal,
        action_features={},
        player=player,
        old_log_prob=float(log_prob.item()),
        old_value=float(value.item()),
    )


def test_ppo_returns_are_separated_by_player():
    from kaiba_zero.engine.base import DuelResult

    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), gamma=0.5, gae_lambda=1.0)
    state = torch.zeros(STATE_DIM)
    trajectory = [
        _decision(trainer.net, 0, state),
        _decision(trainer.net, 1, state),
        _decision(trainer.net, 0, state),
        _decision(trainer.net, 1, state),
    ]
    for decision in trajectory:
        decision.old_value = 0.0
    decisions, _, returns = trainer._training_samples([
        (trajectory, DuelResult(winner=0, turns=1))
    ])

    assert [decision.player for decision in decisions] == [0, 0, 1, 1]
    assert torch.allclose(returns, torch.tensor([0.5, 1.0, 0.0, 0.0]))


def test_ppo_gae_discounts_between_same_player_decisions():
    from kaiba_zero.engine.base import DuelResult

    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), gamma=0.5, gae_lambda=1.0)
    state = torch.zeros(STATE_DIM)
    trajectory = [
        _decision(trainer.net, 0, state),
        _decision(trainer.net, 1, state),
        _decision(trainer.net, 0, state),
        _decision(trainer.net, 1, state),
    ]
    trajectory[0].old_value = 0.0
    trajectory[1].old_value = 0.0
    trajectory[2].old_value = 0.5
    trajectory[3].old_value = 0.0
    _, _, returns = trainer._training_samples([
        (trajectory, DuelResult(winner=0, turns=1))
    ])
    assert torch.allclose(returns, torch.tensor([0.5, 1.0, 0.0, 0.0]))


def test_ppo_update_replays_dynamic_candidate_action_index():
    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), ppo_epochs=1, batch_size=1)
    state = torch.zeros(STATE_DIM)
    legal = list(range(ACTION_DIM + 1))
    features = {
        action: [action / len(legal)] + [0.0] * 15
        for action in legal
    }
    with torch.no_grad():
        logits = trainer.net.action_logits(state, legal, features)
        distribution = torch.distributions.Categorical(logits=logits)
        old_log_prob = distribution.log_prob(torch.tensor(len(legal) - 1))
        value = trainer.net.value(state)
    decision = _PPODecision(
        state=state,
        action=legal[-1],
        legal=legal,
        action_features=features,
        player=0,
        old_log_prob=float(old_log_prob.item()),
        old_value=float(value.item()),
    )

    trainer._update_policy(
        [decision], torch.ones(1), torch.ones(1))


def test_opponent_pool_cycles_matchups_and_rotates_seats():
    opponent_deck = Deck(main=list(range(100, 140)))
    pool = OpponentPool(
        opponent_decks=[opponent_deck],
        policies=["random", "pass"],
    )

    matchups = [pool.select(index) for index in range(8)]

    assert [(matchup.policy, seat) for matchup, seat in matchups] == [
        ("random", 0), ("random", 1),
        ("pass", 0), ("pass", 1),
        ("random", 0), ("random", 1),
        ("pass", 0), ("pass", 1),
    ]
    assert matchups[0][0].deck is None
    assert matchups[4][0].deck is opponent_deck


def test_opponent_pool_schedules_frozen_league_versions_with_seat_rotation():
    league = [PolicyNetwork(), PolicyNetwork()]
    pool = OpponentPool(policies=["pass"], league_checkpoints=league)

    matchups = [pool.select(index) for index in range(6)]

    assert [(matchup.policy, matchup.league_index, seat)
            for matchup, seat in matchups] == [
        ("pass", None, 0), ("pass", None, 1),
        ("league", 0, 0), ("league", 0, 1),
        ("league", 1, 0), ("league", 1, 1),
    ]
    assert all(not parameter.requires_grad
               for model in pool.league_models
               for parameter in model.parameters())


def test_ppo_training_samples_only_agent_side_against_pool_opponents():
    from kaiba_zero.engine.base import DuelResult

    trainer = PPOTrainer(PolicyNetwork(), Deck(main=DECK))
    state = torch.zeros(STATE_DIM)
    trajectory = [
        _decision(trainer.net, 0, state),
        _decision(trainer.net, 1, state),
    ]
    for decision in trajectory:
        decision.old_value = 0.0
    rollout = _PPORollout(
        trajectory=trajectory,
        result=DuelResult(winner=0, turns=1),
        agent_player=1,
        train_both_players=False,
    )

    decisions, _, returns = trainer._training_samples([rollout])

    assert [decision.player for decision in decisions] == [1]
    assert torch.equal(returns, torch.tensor([0.0]))


@pytest.mark.parametrize("agent_player", [0, 1])
def test_ppo_play_one_assigns_the_agent_to_the_selected_seat(
        agent_player, monkeypatch):
    from kaiba_zero.agent.trainer import OpponentMatchup
    from kaiba_zero.engine.base import DuelResult
    from kaiba_zero.engine.ygopro import PassPolicy

    training_deck = Deck(main=DECK)
    opponent_deck = Deck(main=list(range(100, 140)))
    calls = {}

    class FakeEngine:
        def __init__(self, policy, opponent_policy):
            calls["policies"] = policy, opponent_policy

        def duel(self, deck_a, deck_b, seed, record_moves):
            calls["decks"] = deck_a, deck_b
            calls["options"] = seed, record_moves
            return DuelResult(winner=0, turns=1)

    monkeypatch.setattr("kaiba_zero.agent.trainer.YgoproEngine", FakeEngine)
    trainer = PPOTrainer(PolicyNetwork(), training_deck)
    trajectory, _ = trainer._play_one(
        31, OpponentMatchup(opponent_deck, "pass"), agent_player)

    policy_a, policy_b = calls["policies"]
    agent_policy = policy_a if agent_player == 0 else policy_b
    opponent_policy = policy_b if agent_player == 0 else policy_a
    assert agent_policy.net is trainer.net
    assert isinstance(opponent_policy, PassPolicy)
    assert calls["decks"] == (
        (training_deck, opponent_deck) if agent_player == 0
        else (opponent_deck, training_deck)
    )
    assert calls["options"] == (31, False)
    assert trajectory == []


def test_ppo_play_one_uses_frozen_league_checkpoint_for_opponent(monkeypatch):
    from kaiba_zero.agent.trainer import OpponentMatchup
    from kaiba_zero.agent.neural_policy import NeuralPolicy
    from kaiba_zero.engine.base import DuelResult

    training_deck = Deck(main=DECK)
    checkpoint = PolicyNetwork()
    trainer = PPOTrainer(
        PolicyNetwork(), training_deck, opponent_policies=["pass"],
        league_checkpoints=[checkpoint])
    calls = {}

    class FakeEngine:
        def __init__(self, policy, opponent_policy):
            calls["policies"] = policy, opponent_policy

        def duel(self, deck_a, deck_b, seed, record_moves):
            calls["decks"] = deck_a, deck_b
            return DuelResult(winner=0, turns=1)

    monkeypatch.setattr("kaiba_zero.agent.trainer.YgoproEngine", FakeEngine)
    trajectory, _ = trainer._play_one(
        19, OpponentMatchup(None, "league", 0), agent_player=1)

    opponent = calls["policies"][0]
    agent = calls["policies"][1]
    assert agent.net is trainer.net
    assert isinstance(opponent, NeuralPolicy)
    assert opponent.net is trainer.opponent_pool.league_models[0]
    assert opponent.greedy
    assert calls["decks"] == (training_deck, training_deck)
    assert trajectory == []


def test_parallel_rollouts_preserve_schedule_and_worker_count():
    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), rollout_episodes=4,
        rollout_workers=2, opponent_policies=["pass"])
    specs = trainer._rollout_specs(31)

    assert [spec.seed for spec in specs] == [31, 32, 33, 34]
    assert [spec.agent_player for spec in specs] == [0, 1, 0, 1]
    assert all(spec.matchup.policy == "pass" for spec in specs)


def test_parallel_rollouts_reuse_the_worker_pool(monkeypatch):
    created = []

    class FakeExecutor:
        def __init__(self, max_workers):
            self.max_workers = max_workers
            self.map_calls = 0
            created.append(self)

        def map(self, function, specs):
            self.map_calls += 1
            return [([], DuelResult(0, 0, 0, False)) for _ in specs]

        def shutdown(self, wait=True):
            pass

    monkeypatch.setattr(
        "kaiba_zero.agent.trainer.ProcessPoolExecutor", FakeExecutor)
    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=[69247929] * 40), rollout_episodes=2,
        rollout_workers=2, opponent_policies=["pass"])

    trainer._parallel_rollouts(31)
    trainer._parallel_rollouts(33)
    trainer.close()

    assert len(created) == 1
    assert created[0].map_calls == 2
    assert trainer._rollout_executor is None


def test_parallel_rollout_specs_attach_only_the_selected_league_model():
    league_model = PolicyNetwork()
    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=[69247929] * 40), rollout_episodes=2,
        rollout_workers=2, opponent_policies=["pass"],
        league_checkpoints=[league_model])
    league_model.requires_grad_(False)

    specs = trainer._rollout_specs(31)
    for spec in specs:
        if spec.matchup.policy == "league":
            assert spec.league_model_state is not None
            assert spec.league_model_state
        else:
            assert spec.league_model_state is None


def test_parallel_rollout_worker_returns_real_engine_trajectory():
    from kaiba_zero.agent.trainer import (
        _parallel_rollout_worker, _ParallelRolloutSpec, OpponentMatchup,
    )

    torch.manual_seed(9)
    net = PolicyNetwork()
    spec = _ParallelRolloutSpec(
        seed=9,
        matchup=OpponentMatchup(None, "pass"),
        agent_player=0,
        model_state={
            name: value.detach().cpu().clone()
            for name, value in net.state_dict().items()
        },
        training_deck=Deck(main=[69247929] * 40),
        opponent_deck=Deck(main=[69247929] * 40),
        league_model_state=None,
    )

    trajectory, result = _parallel_rollout_worker(spec)

    assert result.winner in (0, 1, -1)
    assert trajectory
    assert all(
        torch.isfinite(torch.tensor(decision.old_log_prob))
        for decision in trajectory)


def test_parallel_rollout_matches_serial_for_multiple_seeded_duels():
    from kaiba_zero.agent.trainer import (
        _parallel_rollout_worker, _ParallelRolloutSpec, OpponentMatchup,
    )

    torch.manual_seed(23)
    net = PolicyNetwork()
    trainer = PPOTrainer(
        net, Deck(main=[69247929] * 40), opponent_policies=["pass"])
    for seed in (23, 24, 25):
        matchup = OpponentMatchup(None, "pass")
        serial_trajectory, serial_result = trainer._play_one(
            seed, matchup, agent_player=0)
        spec = _ParallelRolloutSpec(
            seed=seed,
            matchup=matchup,
            agent_player=0,
            model_state={
                name: value.detach().cpu().clone()
                for name, value in net.state_dict().items()
            },
            training_deck=trainer.deck,
            opponent_deck=trainer.deck,
            league_model_state=None,
        )
        parallel_trajectory, parallel_result = _parallel_rollout_worker(spec)

        assert parallel_result == serial_result
        assert len(parallel_trajectory) == len(serial_trajectory)
        assert [decision.action for decision in parallel_trajectory] == [
            decision.action for decision in serial_trajectory]
        assert [decision.old_log_prob for decision in parallel_trajectory] == [
            decision.old_log_prob for decision in serial_trajectory]
        assert all(
            torch.isfinite(torch.tensor(decision.old_log_prob))
            for decision in parallel_trajectory)


def test_ppo_trains_on_a_real_engine_duel():
    torch.manual_seed(123)
    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=[69247929] * 40),
        ppo_epochs=1, batch_size=64, rollout_episodes=1)

    reward = trainer.train_step(seed=123)

    assert reward in (0.0, 0.5, 1.0)
    assert trainer.last_decisions > 0
    assert torch.isfinite(torch.tensor(trainer.last_loss))
    assert 0.0 <= trainer.last_value_loss <= 1.0
    assert trainer.last_entropy >= 0.0


def test_ppo_train_log_records_per_iteration_aggregate_outcomes(tmp_path):
    from kaiba_zero.engine.base import DuelResult
    from kaiba_zero.metrics import MetricsLog

    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), rollout_episodes=3)
    outcomes = iter(("win", "loss", "draw"))

    def fake_play_one(seed, matchup, agent_player):
        outcome = next(outcomes)
        if outcome == "win":
            result = DuelResult(winner=agent_player, turns=1)
        elif outcome == "loss":
            result = DuelResult(winner=1 - agent_player, turns=1)
        else:
            result = DuelResult(
                winner=-1, turns=1, message_cap_hit=True)
        return [], result

    trainer._play_one = fake_play_one
    log_path = str(tmp_path / "metrics.jsonl")
    trainer.train(iterations=1, log=MetricsLog(log_path), verbose=False)

    row = MetricsLog.load(log_path)[0]
    assert row["games"] == 3
    assert row["wins"] == 1
    assert row["losses"] == 1
    assert row["draws"] == 1
    assert row["message_cap_draws"] == 1


def test_ppo_train_periodically_saves_resumable_checkpoint(tmp_path):
    from kaiba_zero.engine.base import DuelResult

    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), rollout_episodes=1)
    trainer._play_one = lambda seed, matchup, agent_player: (
        [], DuelResult(winner=agent_player, turns=1))
    checkpoint_path = str(tmp_path / "periodic.pt")

    trainer.train(
        iterations=2, checkpoint_path=checkpoint_path, checkpoint_every=1,
        verbose=False)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["trainer_state"]["updates"] == 2
    assert checkpoint["games_played"] == 2


def test_ppo_train_saves_early_checkpoint_before_cadence_interval(tmp_path):
    from kaiba_zero.engine.base import DuelResult

    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), rollout_episodes=1)
    trainer._play_one = lambda seed, matchup, agent_player: (
        [], DuelResult(winner=agent_player, turns=1))
    checkpoint_path = str(tmp_path / "early-periodic.pt")

    trainer.train(
        iterations=2, checkpoint_path=checkpoint_path, checkpoint_every=50,
        verbose=False)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["trainer_state"]["updates"] == 1
    assert checkpoint["trainer_state"]["checkpoint_updates"] == 1
    assert checkpoint["games_played"] == 1


def test_ppo_train_allows_zero_checkpoint_interval(tmp_path):
    trainer = PPOTrainer(PolicyNetwork(), Deck(main=DECK))
    path = str(tmp_path / "unused.pt")
    trainer.train(iterations=0, checkpoint_path=path, verbose=False)
    assert not os.path.exists(path)


def test_ppo_resume_rejects_mismatched_experiment_identity(tmp_path):
    trainer = PPOTrainer(PolicyNetwork(), Deck(main=DECK))
    trainer.experiment_metadata = {
        "name": "experiment", "config_sha256": "a" * 64,
        "training": {"gamma": 0.99},
    }
    path = str(tmp_path / "mismatch.pt")
    trainer.save_checkpoint(path)
    other = PPOTrainer(PolicyNetwork(), Deck(main=DECK))
    other.experiment_metadata = {
        "name": "experiment", "config_sha256": "b" * 64,
        "training": {"gamma": 0.99},
    }
    with pytest.raises(ValueError, match="different experiment identity"):
        other.load_checkpoint(path)


def test_ppo_resume_keeps_current_experiment_metadata(tmp_path):
    trainer = PPOTrainer(PolicyNetwork(), Deck(main=DECK))
    trainer.experiment_metadata = {
        "name": "experiment", "config_sha256": "a" * 64,
        "training": {"gamma": 0.99},
    }
    path = str(tmp_path / "matching.pt")
    trainer.save_checkpoint(path)

    resumed = PPOTrainer(PolicyNetwork(), Deck(main=DECK))
    resumed.experiment_metadata = {
        "name": "experiment", "config_sha256": "a" * 64,
        "training": {"gamma": 0.99},
    }
    resumed.load_checkpoint(path)
    assert resumed.experiment_metadata == {
        "name": "experiment", "config_sha256": "a" * 64,
        "training": {"gamma": 0.99},
    }


def test_ppo_update_and_training_checkpoint_roundtrip(tmp_path):
    from kaiba_zero.engine.base import DuelResult
    from kaiba_zero.evaluate import load_checkpoint

    torch.manual_seed(7)
    net = PolicyNetwork()
    trainer = PPOTrainer(
        net, Deck(main=DECK), ppo_epochs=2, batch_size=4,
        rollout_episodes=2)
    before_policy = net.net[0].weight.detach().clone()
    before_value = net.value_head[0].weight.detach().clone()
    rollouts = []
    for winner in (0, 0, 1, 1):
        state = torch.randn(STATE_DIM)
        trajectory = [
            _decision(net, 0, state),
            _decision(net, 1, torch.randn(STATE_DIM)),
        ]
        rollouts.append((trajectory, DuelResult(winner=winner, turns=1)))
    decisions, advantages, returns = trainer._training_samples(rollouts)
    trainer._update_policy(decisions, advantages, returns)
    assert not torch.equal(before_policy, net.net[0].weight)
    assert not torch.equal(before_value, net.value_head[0].weight)
    assert torch.isfinite(torch.tensor([
        trainer.last_loss, trainer.last_policy_loss, trainer.last_value_loss,
        trainer.last_entropy, trainer.last_approx_kl,
        trainer.last_clip_fraction,
    ])).all()

    trainer.updates = 3
    trainer.games_played = 7
    trainer.history = [0.5, 1.0, 0.0]
    trainer.outcome_counts = {"wins": 2, "draws": 3, "losses": 2}
    trainer.message_cap_draws = 3
    trainer.elapsed_seconds = 12.5
    trainer.experiment_metadata = {"schema": "test-experiment-v1"}
    path = str(tmp_path / "ppo.pt")
    trainer.save_checkpoint(path)
    saved_rng = torch.load(path, map_location="cpu", weights_only=True)[
        "torch_rng_state"]
    torch.set_rng_state(saved_rng)
    expected_random = torch.rand(4)
    torch.set_rng_state(saved_rng)
    resumed = PPOTrainer(PolicyNetwork(), Deck(main=DECK))
    resumed.load_checkpoint(path)
    assert resumed.updates == 3
    assert resumed.history == trainer.history
    assert resumed.rollout_episodes == 2
    assert resumed.games_played == 7
    assert resumed.outcome_counts == trainer.outcome_counts
    assert resumed.message_cap_draws == 3
    assert resumed.elapsed_seconds == pytest.approx(12.5)
    assert resumed.experiment_metadata == {"schema": "test-experiment-v1"}
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["format"] == "yugioh-ai-ppo-v4"
    assert checkpoint["architecture_fingerprint"]
    assert checkpoint["model_fingerprint"]
    assert all(torch.equal(a, b) for a, b in zip(
        net.parameters(), resumed.net.parameters()))
    source_optimizer = trainer.opt.state_dict()
    resumed_optimizer = resumed.opt.state_dict()
    assert source_optimizer["state"].keys() == resumed_optimizer["state"].keys()
    for parameter_id, state in source_optimizer["state"].items():
        for key, value in state.items():
            other = resumed_optimizer["state"][parameter_id][key]
            if torch.is_tensor(value):
                assert torch.equal(value, other)
            else:
                assert value == other
    assert torch.equal(expected_random, torch.rand(4))
    inference_net = load_checkpoint(path)
    assert all(torch.equal(a, b) for a, b in zip(
        net.parameters(), inference_net.parameters()))
    mismatched_pool = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), opponent_policies=["pass"])
    with pytest.raises(ValueError, match="different training deck or opponent pool"):
        mismatched_pool.load_checkpoint(path)

    legacy_path = str(tmp_path / "ppo-v1.pt")
    legacy_checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    legacy_checkpoint["format"] = PPOTrainer.LEGACY_CHECKPOINT_FORMAT
    legacy_checkpoint.pop("opponent_pool")
    legacy_checkpoint.pop("games_played")
    torch.save(legacy_checkpoint, legacy_path)
    legacy_resumed = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), rollout_episodes=2)
    legacy_resumed.load_checkpoint(legacy_path)
    assert legacy_resumed.legacy_checkpoint_loaded
    assert legacy_resumed.games_played == 6


def test_ppo_resumes_v3_checkpoint_with_accounting_defaults(tmp_path):
    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), opponent_policies=["pass"])
    path = str(tmp_path / "v4.pt")
    trainer.save_checkpoint(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint["format"] = "yugioh-ai-ppo-v3"
    checkpoint["trainer_state"].pop("outcome_counts", None)
    checkpoint["trainer_state"].pop("message_cap_draws", None)
    checkpoint["trainer_state"].pop("elapsed_seconds", None)
    checkpoint.pop("experiment_metadata", None)
    previous_path = str(tmp_path / "v3.pt")
    torch.save(checkpoint, previous_path)

    resumed = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), opponent_policies=["pass"])
    resumed.load_checkpoint(previous_path)

    assert resumed.games_played == trainer.games_played
    assert resumed.outcome_counts == {"wins": 0, "draws": 0, "losses": 0}
    assert resumed.message_cap_draws == 0
    assert resumed.elapsed_seconds == 0.0
    assert resumed.experiment_metadata is None


def test_ppo_checkpoint_embeds_and_restores_frozen_league_models(tmp_path):
    source_league = PolicyNetwork()
    with torch.no_grad():
        source_league.net[0].weight.fill_(0.125)
    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK),
        opponent_policies=["pass"],
        league_checkpoints=[source_league])
    path = str(tmp_path / "league.pt")
    trainer.save_checkpoint(path)

    resumed = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), opponent_policies=["pass"])
    resumed.load_checkpoint(path)

    assert len(resumed.opponent_pool.league_models) == 1
    restored = resumed.opponent_pool.league_models[0]
    assert torch.equal(
        source_league.net[0].weight, restored.net[0].weight)
    assert all(not parameter.requires_grad
               for parameter in restored.parameters())
    assert (resumed.opponent_pool.state_dict(resumed.deck)
            == trainer.opponent_pool.state_dict(trainer.deck))

    incompatible = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), opponent_policies=["pass"],
        league_checkpoints=[PolicyNetwork()])
    with pytest.raises(ValueError, match="different league checkpoints"):
        incompatible.load_checkpoint(path)


def test_ppo_resumes_previous_v2_checkpoint_without_league_models(tmp_path):
    trainer = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), opponent_policies=["pass"])
    path = str(tmp_path / "current.pt")
    trainer.save_checkpoint(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint["format"] = PPOTrainer.PREVIOUS_CHECKPOINT_FORMAT
    checkpoint["opponent_pool"].pop("league_checkpoints")
    checkpoint.pop("league_model_states")
    previous_path = str(tmp_path / "previous.pt")
    torch.save(checkpoint, previous_path)

    resumed = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), opponent_policies=["pass"])
    resumed.load_checkpoint(previous_path)

    assert resumed.games_played == trainer.games_played


def test_ppo_lr_decay_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(7)
    net = PolicyNetwork()
    trainer = PPOTrainer(
        net, Deck(main=DECK), lr_decay_steps=100,
        ppo_epochs=1, batch_size=4, rollout_episodes=2,
        opponent_policies=["pass"])
    path = str(tmp_path / "lr_decay.pt")
    trainer.save_checkpoint(path)

    resumed = PPOTrainer(
        PolicyNetwork(), Deck(main=DECK), lr_decay_steps=100,
        opponent_policies=["pass"])
    resumed.load_checkpoint(path)

    assert resumed.lr_decay_steps == 100
    assert resumed.lr_scheduler is not None
    # Scheduler state should persist exactly, not be recreated by stepping.
    source_state = trainer.lr_scheduler.state_dict()
    resumed_state = resumed.lr_scheduler.state_dict()
    assert source_state.keys() == resumed_state.keys()
    for key in source_state:
        assert source_state[key] == resumed_state[key], key

