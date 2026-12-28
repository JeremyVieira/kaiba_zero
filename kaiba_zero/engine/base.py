"""Engine interface: a duel is deck A vs deck B, returns a result + a move log."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..deck import Deck


@dataclass
class DuelResult:
    winner: int            # 0 = first deck, 1 = second deck, -1 = draw
    turns: int
    moves: list = field(default_factory=list)  # per-move records for training
    reason: int = -1       # MSG_WIN reason code (-1 if no win message)
    message_cap_hit: bool = False

    @property
    def score(self) -> float:
        """Score from the perspective of the first deck: 1 win, 0.5 draw, 0 loss."""
        return {0: 1.0, -1: 0.5, 1: 0.0}[self.winner]


@dataclass(frozen=True)
class DuelResponse:
    prompt_type: int
    player: int
    raw: bytes
    response: int | bytes


@dataclass(frozen=True)
class DuelContext:
    """Immutable replay context supplied to policies that implement planning."""

    deck_a: Deck
    deck_b: Deck
    seed: int
    policy_a: object
    policy_b: object
    prompt_index: int
    max_messages: int
    history: tuple[DuelResponse, ...] = ()


class DuelEngine(ABC):
    name = "abstract"

    @abstractmethod
    def duel(self, deck_a: Deck, deck_b: Deck, seed: int | None = None,
             record_moves: bool = False) -> DuelResult:
        """Play one duel. deck_a is the agent being evaluated/trained."""
