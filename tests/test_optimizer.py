"""Tests for real-duel deck evaluation (Phase 3 step 1)."""
import os

import pytest

from kaiba_zero.deck import Deck
from kaiba_zero.engine.base import DuelResult
from kaiba_zero.optimizer import evaluate_deck

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK_A = [32864] * 40
DECK_B = [89631139] * 40


def _fake_duel(self, deck_a, deck_b, seed=None, record_moves=False):
    return DuelResult(winner=0 if seed % 2 == 0 else 1, turns=1)


def test_evaluate_deck_returns_mean_score(monkeypatch):
    monkeypatch.setattr("kaiba_zero.engine.ygopro.YgoproEngine.duel", _fake_duel)
    score = evaluate_deck(Deck(main=DECK_A), Deck(main=DECK_B),
                          n_games=2, seed=100)
    assert 0.0 <= score <= 1.0


def test_evaluate_deck_is_deterministic(monkeypatch):
    monkeypatch.setattr("kaiba_zero.engine.ygopro.YgoproEngine.duel", _fake_duel)
    s1 = evaluate_deck(Deck(main=DECK_A), Deck(main=DECK_B), n_games=2, seed=7)
    s2 = evaluate_deck(Deck(main=DECK_A), Deck(main=DECK_B), n_games=2, seed=7)
    assert s1 == s2

