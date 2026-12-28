"""Tests for hill-climbing deck search (Phase 3 step 2)."""
import os

import pytest

from kaiba_zero.deck import Deck
from kaiba_zero.deck_search import DeckSearch

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK = [32864] * 40
OPP = [89631139] * 40


def test_deck_search_step_keeps_40_cards(monkeypatch):
    monkeypatch.setattr("kaiba_zero.deck_search.evaluate_deck", lambda *args, **kwargs: 0.5)
    search = DeckSearch(Deck(main=DECK), Deck(main=OPP), n_games=1,
                        seed=5, pool=[32864, 89631139, 44508094])
    search.step(seed=50)
    assert len(search.deck.main) == 40
    assert search.iterations == 1


def test_deck_search_run_returns_valid_deck(monkeypatch):
    monkeypatch.setattr("kaiba_zero.deck_search.evaluate_deck", lambda *args, **kwargs: 0.5)
    search = DeckSearch(Deck(main=DECK), Deck(main=OPP), n_games=1,
                        seed=5, pool=[32864, 89631139, 44508094])
    result = search.run(steps=2, seed_start=60)
    assert len(result.main) == 40
    assert search.fitness in (0.0, 0.5, 1.0)

