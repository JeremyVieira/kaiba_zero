from kaiba_zero.agent.neural_policy import NeuralPolicy
from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.agent.search import BoundedSearchPolicy
from kaiba_zero.deck import Deck
from kaiba_zero.evaluate import benchmark_distillation
from kaiba_zero.engine.ygopro import RandomPolicy


def test_distillation_benchmark_pairs_student_and_planner(
        monkeypatch):
    from kaiba_zero.engine.base import DuelResult

    deck = Deck(main=[1])
    heldout = [Deck(main=[2]), Deck(main=[3])]
    student = PolicyNetwork()
    teacher = PolicyNetwork()
    calls = []

    def fake_duel(self, first, second, seed):
        target = self.policy if not isinstance(
            self.policy, RandomPolicy) else self.opponent_policy
        is_planner = isinstance(target, BoundedSearchPolicy)
        player = 0 if self.policy is target else 1
        random_opponent = (
            self.opponent_policy if player == 0 else self.policy)
        calls.append((
            is_planner, seed, player, first, second, random_opponent,
            target.top_k if is_planner else None,
            target.prompt_budget if is_planner else None,
        ))
        winner = player if is_planner else 1 - player
        return DuelResult(winner=winner, turns=1)

    monkeypatch.setattr("kaiba_zero.evaluate.YgoproEngine.duel", fake_duel)
    result = benchmark_distillation(
        deck, heldout, student, teacher, n_games_per_deck=2,
        seed=70, opponent_policy="random", top_k=2, prompt_budget=1)

    assert [(call[0], call[1], call[2]) for call in calls] == [
        (False, 70, 0), (True, 70, 0),
        (True, 71, 1), (False, 71, 1),
        (False, 72, 0), (True, 72, 0),
        (True, 73, 1), (False, 73, 1),
    ]
    assert all(
        calls[index][3:5] == calls[index + 1][3:5]
        and calls[index][5].rng.getstate()
        == calls[index + 1][5].rng.getstate()
        for index in (0, 2, 4, 6)
    )
    assert all(
        call[6:] == ((2, 1) if call[0] else (None, None))
        for call in calls)
    assert result["student"]["wins"] == 0
    assert result["planner"]["wins"] == 4
    assert result["paired_score_delta"] == -1.0
    assert result["paired_score_ci95"] == [-1.0, -1.0]
    assert all(
        "candidate_score" in row and "reference_score" in row
        for row in result["per_deck"])
    assert result["student_planner_speedup"] is not None

