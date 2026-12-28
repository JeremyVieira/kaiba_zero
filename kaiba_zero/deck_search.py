"""Hill-climbing deck search over real-duel fitness (Phase 3 step 2).

Mutate the deck (swap one main-deck card for a random legal card), evaluate
by real duels, keep if fitness improves. Card pool comes from cards.cdb.
"""
from __future__ import annotations

import random

from .deck import Deck
from .engine.protocol import CardDB
from .optimizer import evaluate_deck


def _legal_pool(db: CardDB) -> list[int]:
    return [c.id for c in db.load().values()
            if not c.is_extra and c.type & 0x1 or c.type & 0x2 or c.type & 0x4]


class DeckSearch:
    def __init__(self, deck: Deck, opponent: Deck, n_games: int = 2,
                 seed: int = 0, pool: list[int] | None = None,
                 patience: int = 10):
        self.deck = deck
        self.opponent = opponent
        self.n_games = n_games
        self.rng = random.Random(seed)
        self.pool = pool if pool is not None else _legal_pool(CardDB())
        self.fitness = evaluate_deck(deck, opponent, n_games=n_games, seed=seed)
        self.iterations = 0
        self.patience = patience
        self._no_improve_count = 0

    def mutate(self) -> Deck:
        main = list(self.deck.main)
        i = self.rng.randrange(len(main))
        new_card = self.rng.choice(self.pool)
        while main.count(new_card) >= 3:
            new_card = self.rng.choice(self.pool)
        main[i] = new_card
        return Deck(main=main, extra=list(self.deck.extra), side=list(self.deck.side))

    def step(self, seed: int) -> bool:
        """One mutation; returns True if accepted."""
        candidate = self.mutate()
        score = evaluate_deck(candidate, self.opponent,
                              n_games=self.n_games, seed=seed)
        self.iterations += 1
        if score >= self.fitness:
            self.deck = candidate
            self.fitness = score
            self._no_improve_count = 0
            return True
        self._no_improve_count += 1
        return False

    def has_converged(self) -> bool:
        """Return True if no improving mutation has been accepted for patience steps."""
        return self._no_improve_count >= self.patience

    def run(self, steps: int, seed_start: int = 0,
            early_stop: bool = True) -> Deck:
        for i in range(steps):
            if early_stop and self.has_converged():
                break
            self.step(seed_start + 1000 + i)
        return self.deck
