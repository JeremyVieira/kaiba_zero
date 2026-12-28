import pytest

from kaiba_zero.agent.neural_policy import NeuralPolicy
from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.deck import Deck
from kaiba_zero.evaluate import benchmark_promotion
from kaiba_zero.engine.ygopro import RandomPolicy


def test_promotion_benchmark_pairs_models_seeds_seats_and_opponent_rng(
        monkeypatch):
    from kaiba_zero.engine.base import DuelResult

    deck = Deck(main=[1])
    heldout = [Deck(main=[2]), Deck(main=[3])]
    challenger = PolicyNetwork()
    incumbent = PolicyNetwork()
    calls = []

    def fake_duel(self, first, second, seed):
        target = self.policy if isinstance(self.policy, NeuralPolicy) else (
            self.opponent_policy)
        challenger_game = target.net is challenger
        target_player = 0 if self.policy is target else 1
        calls.append((
            challenger_game, seed, target_player, first, second,
            self.policy if isinstance(self.policy, RandomPolicy)
            else self.opponent_policy,
        ))
        winner = target_player if challenger_game else 1 - target_player
        return DuelResult(winner=winner, turns=1)

    monkeypatch.setattr("kaiba_zero.evaluate.YgoproEngine.duel", fake_duel)
    result = benchmark_promotion(
        deck, heldout, challenger, incumbent, n_games_per_deck=2,
        seed=40, opponent_policy="random")

    assert [(call[0], call[1], call[2]) for call in calls] == [
        (True, 40, 0), (False, 40, 0),
        (False, 41, 1), (True, 41, 1),
        (True, 42, 0), (False, 42, 0),
        (False, 43, 1), (True, 43, 1),
    ]
    assert all(
        calls[index][3:5] == calls[index + 1][3:5]
        and calls[index][5].rng.getstate()
        == calls[index + 1][5].rng.getstate()
        for index in (0, 2, 4, 6)
    )
    assert result["challenger"]["wins"] == 4
    assert result["incumbent"]["losses"] == 4
    assert result["paired_score_delta"] == 1.0
    assert result["paired_score_ci95"] == [1.0, 1.0]
    assert result["promotion_recommended"]
    assert [row["paired_score_delta"] for row in result["per_deck"]] == [
        1.0, 1.0]


def test_promotion_requires_two_decks_and_will_not_recommend_ties():
    with pytest.raises(ValueError, match="at least two held-out decks"):
        benchmark_promotion(
            Deck(main=[1]), [Deck(main=[2])],
            PolicyNetwork(), PolicyNetwork())


def test_promotion_benchmark_does_not_recommend_without_positive_lower_bound(
        monkeypatch):
    from kaiba_zero.engine.base import DuelResult

    monkeypatch.setattr(
        "kaiba_zero.evaluate.YgoproEngine.duel",
        lambda *args, **kwargs: DuelResult(winner=-1, turns=1))
    result = benchmark_promotion(
        Deck(main=[1]), [Deck(main=[2]), Deck(main=[3])],
        PolicyNetwork(), PolicyNetwork(), n_games_per_deck=2)

    assert result["paired_score_delta"] == 0.0
    assert result["paired_score_ci95"] == [0.0, 0.0]
    assert not result["promotion_recommended"]

