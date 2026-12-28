"""Deck representation and full-game legality rules.

A deck has three piles:
  - main: 40-60 cards
  - extra: 0-15 cards (Fusion/Synchro/Xyz/Link monsters)
  - side: 0-15 cards (siding between games)
The 3-copy limit is counted across all three piles combined.
"""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from kaiba_zero.format import Format, is_extra_deck_card

if TYPE_CHECKING:
    from kaiba_zero.engine.protocol import CardDB

MIN_MAIN = 40
MAX_MAIN = 60
MAX_EXTRA = 15
MAX_SIDE = 15
MAX_COPIES = 3
FORBIDDEN: set[int] = set()  # fill from the API banlist when fetched


class DeckError(ValueError):
    pass


class Deck:
    def __init__(self, main: list[int] | None = None,
                 extra: list[int] | None = None,
                 side: list[int] | None = None):
        self.main = list(main or [])
        self.extra = list(extra or [])
        self.side = list(side or [])

    def __len__(self) -> int:
        return len(self.main)

    @property
    def card_ids(self) -> list[int]:
        """Main-deck ids (kept for backwards compatibility with the optimizer)."""
        return list(self.main)

    def all_ids(self) -> list[int]:
        return self.main + self.extra + self.side

    def counts(self) -> Counter[int]:
        return Counter(self.all_ids())

    def validate(self, format: Format | None = None,
                card_db: CardDB | None = None) -> None:
        if not (MIN_MAIN <= len(self.main) <= MAX_MAIN):
            raise DeckError(f"main deck size {len(self.main)} outside [{MIN_MAIN}, {MAX_MAIN}]")
        if len(self.extra) > MAX_EXTRA:
            raise DeckError(f"extra deck has {len(self.extra)} cards (max {MAX_EXTRA})")
        if len(self.side) > MAX_SIDE:
            raise DeckError(f"side deck has {len(self.side)} cards (max {MAX_SIDE})")
        for cid, n in self.counts().items():
            if n > MAX_COPIES:
                raise DeckError(f"more than {MAX_COPIES} copies of card {cid} across main/extra/side")
            if cid in FORBIDDEN:
                raise DeckError(f"forbidden card {cid}")
        if format is not None:
            self.validate_format(format, card_db)

    def validate_format(self, format: Format, card_db: CardDB | None = None) -> None:
        if card_db is None:
            from kaiba_zero.engine.protocol import CardDB

            card_db = CardDB()
        db = card_db
        cards = db.load()
        for zone_name, zone in (("main", self.main), ("extra", self.extra)):
            for cid in zone:
                card = cards.get(cid)
                if card is None:
                    raise DeckError(f"unknown card {cid} in {zone_name} deck")
                is_extra = is_extra_deck_card(card.type)
                if zone_name == "main" and is_extra:
                    raise DeckError(f"extra-deck card {cid} in main deck")
                if zone_name == "extra" and not is_extra:
                    raise DeckError(f"main-deck card {cid} in extra deck")
        for cid in self.side:
            if cid not in cards:
                raise DeckError(f"unknown card {cid} in side deck")
        identity_counts: Counter[str] = Counter()
        for cid in self.all_ids():
            identity_counts[cards[cid].name] += 1
        for restriction in format.restrictions:
            count = identity_counts[restriction.local_name]
            if count > restriction.limit:
                raise DeckError(
                    f"card {restriction.name} has {count} copies; "
                    f"format {format.identifier} allows {restriction.limit}"
                )
            if restriction.limit == 0:
                continue

    def to_ydk(self) -> str:
        lines = ["#created by kaiba_zero", "#main"]
        lines += [str(c) for c in self.main]
        lines += ["#extra"]
        lines += [str(c) for c in self.extra]
        lines += ["!side"]
        lines += [str(c) for c in self.side]
        return "\n".join(lines) + "\n"

    @classmethod
    def from_ydk(cls, text: str) -> "Deck":
        main: list[int] = []
        extra: list[int] = []
        side: list[int] = []
        section = "main"
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#created"):
                continue
            if line == "#main":
                section = "main"
            elif line == "#extra":
                section = "extra"
            elif line == "!side":
                section = "side"
            elif line.startswith("#") or line.startswith("!"):
                continue
            elif section == "main":
                main.append(int(line))
            elif section == "extra":
                extra.append(int(line))
            else:
                side.append(int(line))
        return cls(main, extra, side)

