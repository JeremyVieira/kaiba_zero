from kaiba_zero.agent.neural_policy import NeuralPolicy
from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.agent.search import BoundedSearchPolicy
from kaiba_zero.deck import Deck
from kaiba_zero.evaluate import benchmark_search
from kaiba_zero.engine.ygopro import RandomPolicy


def test_benchmark_search_pairs_seed_and_seat_and_reports_cost(monkeypatch):
    from kaiba_zero.engine.base import DuelResult

    deck = Deck(main=[1])
    opponent = Deck(main=[2])
    calls = []

    def fake_duel(self, first, second, seed):
        target_player = (
            0 if isinstance(self.policy, (NeuralPolicy, BoundedSearchPolicy))
            else 1
        )
        target_policy = self.policy if target_player == 0 else self.opponent_policy
        is_search = isinstance(target_policy, BoundedSearchPolicy)
        calls.append((
            is_search, target_player, first, second, seed,
            self.policy if isinstance(self.policy, RandomPolicy)
            else self.opponent_policy,
        ))
        winner = target_player if is_search else 1 - target_player
        return DuelResult(winner=winner, turns=1)

    monkeypatch.setattr("kaiba_zero.evaluate.YgoproEngine.duel", fake_duel)
    result = benchmark_search(
        deck, opponent, PolicyNetwork(), n_games=4, seed=20,
        top_k=2, prompt_budget=1, opponent_policy="random")

    assert [(call[0], call[1], call[4]) for call in calls] == [
        (False, 0, 20), (True, 0, 20),
        (True, 1, 21), (False, 1, 21),
        (False, 0, 22), (True, 0, 22),
        (True, 1, 23), (False, 1, 23),
    ]
    assert all(call[2:4] == (deck, opponent) if call[1] == 0
               else call[2:4] == (opponent, deck) for call in calls)
    assert all(calls[index][5].rng.getstate()
               == calls[index + 1][5].rng.getstate()
               for index in (0, 2, 4, 6))
    assert result["baseline"]["wins"] == 0
    assert result["baseline"]["losses"] == 4
    assert result["search"]["wins"] == 4
    assert result["search"]["losses"] == 0
    assert result["paired_score_delta"] == 1.0
    assert result["paired_score_ci95"] == [1.0, 1.0]
    assert result["added_seconds_per_game"] >= -result["baseline"][
        "seconds_per_game"]


def test_benchmark_search_omits_ci_for_single_game(monkeypatch):
    from kaiba_zero.engine.base import DuelResult

    monkeypatch.setattr(
        "kaiba_zero.evaluate.YgoproEngine.duel",
        lambda *args, **kwargs: DuelResult(winner=-1, turns=1))

    result = benchmark_search(
        Deck(main=[1]), Deck(main=[2]), PolicyNetwork(), n_games=1)

    assert result["paired_score_delta"] == 0.0
    assert result["paired_score_ci95"] is None


def test_benchmark_search_stochastic_rollouts_uses_seed_namespace(monkeypatch):
    from kaiba_zero.engine.base import DuelResult

    deck = Deck(main=[1])
    opponent = Deck(main=[2])
    calls = []

    def fake_duel(self, first, second, seed):
        target_player = (
            0 if isinstance(self.policy, (NeuralPolicy, BoundedSearchPolicy))
            else 1
        )
        target_policy = self.policy if target_player == 0 else self.opponent_policy
        is_search = isinstance(target_policy, BoundedSearchPolicy)
        calls.append((is_search, target_player, seed))
        winner = target_player if is_search else 1 - target_player
        return DuelResult(winner=winner, turns=1)

    monkeypatch.setattr("kaiba_zero.evaluate.YgoproEngine.duel", fake_duel)
    benchmark_search(
        deck, opponent, PolicyNetwork(), n_games=2, seed=50,
        top_k=2, prompt_budget=1, rollout_samples=3,
        stochastic_rollouts=True, opponent_policy="random")

    # Every duel call shares the experiment seed namespace across base/search
    # and seats: seed starts at 50 for game 0 and increments by 1 per game.
    seeds = [call[2] for call in calls]
    assert seeds == [50, 50, 51, 51]


def test_benchmark_search_prompt_budget_zero_cuts_immediately(monkeypatch):
    from kaiba_zero.engine.base import DuelResult

    deck = Deck(main=[1])
    opponent = Deck(main=[2])
    cutoffs = 0

    def fake_duel(self, first, second, seed):
        nonlocal cutoffs
        target_player = (
            0 if isinstance(self.policy, (NeuralPolicy, BoundedSearchPolicy))
            else 1
        )
        target_policy = self.policy if target_player == 0 else self.opponent_policy
        is_search = isinstance(target_policy, BoundedSearchPolicy)
        if is_search:
            cutoffs += 1
        winner = target_player if is_search else 1 - target_player
        return DuelResult(winner=winner, turns=1)

    monkeypatch.setattr("kaiba_zero.evaluate.YgoproEngine.duel", fake_duel)
    result = benchmark_search(
        deck, opponent, PolicyNetwork(), n_games=2, seed=5,
        top_k=2, prompt_budget=0, opponent_policy="pass")

    assert cutoffs == 2
    assert result["search"]["wins"] == 2
    assert result["search"]["losses"] == 0

