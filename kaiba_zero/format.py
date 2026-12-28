"""Versioned card-pool and limit-regulation formats."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kaiba_zero.card_types import EXTRA_DECK_TYPE_MASK

if TYPE_CHECKING:
    from kaiba_zero.engine.protocol import CardDB

FORMAT_SCHEMA = "yugioh-ai-format-v1"
DEFAULT_FORMAT_PATH = Path(__file__).resolve().parent.parent / "formats" / "tcg-2026-10-19.json"

_EXTRA_DECK_MASK = EXTRA_DECK_TYPE_MASK


class FormatError(ValueError):
    pass


@dataclass(frozen=True)
class Restriction:
    konami_id: int
    name: str
    local_name: str
    limit: int
    passcodes: tuple[int, ...]


@dataclass(frozen=True)
class Format:
    identifier: str
    effective_date: str
    card_pool: str
    source: dict[str, Any]
    restrictions: tuple[Restriction, ...]
    sha256: str

    @classmethod
    def load(cls, path: str | Path = DEFAULT_FORMAT_PATH) -> "Format":
        data_path = Path(path)
        try:
            raw = data_path.read_bytes()
            data = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FormatError(f"cannot load format {data_path}: {exc}") from exc
        if data.get("schema") != FORMAT_SCHEMA:
            raise FormatError(f"unsupported format schema {data.get('schema')!r}")
        try:
            identifier = str(data["identifier"])
            effective_date = str(data["effective_date"])
            card_pool = str(data["card_pool"])
            source = dict(data["source"])
            restrictions = tuple(
                Restriction(
                    konami_id=int(item["konami_id"]),
                    name=str(item["name"]),
                    local_name=str(item["local_name"]),
                    limit=int(item["limit"]),
                    passcodes=tuple(int(code) for code in item["passcodes"]),
                )
                for item in data["restrictions"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FormatError(f"invalid format data in {data_path}: {exc}") from exc
        if not identifier.strip() or not effective_date.strip() or not card_pool.strip():
            raise FormatError(f"invalid format identifiers in {data_path}")
        if not source.get("repository") or not source.get("commit"):
            raise FormatError(f"format {data_path} is missing source provenance")
        seen_konami_ids: set[int] = set()
        seen_passcodes: set[int] = set()
        for restriction in restrictions:
            if restriction.limit not in (0, 1, 2):
                raise FormatError(
                    f"invalid copy limit {restriction.limit} for card {restriction.name}")
            if restriction.konami_id in seen_konami_ids:
                raise FormatError(
                    f"duplicate Konami ID {restriction.konami_id} in {data_path}")
            seen_konami_ids.add(restriction.konami_id)
            if not restriction.passcodes:
                raise FormatError(
                    f"card {restriction.name} has no card-pool passcode")
            for passcode in restriction.passcodes:
                if passcode in seen_passcodes:
                    raise FormatError(
                        f"duplicate card-pool passcode {passcode} in {data_path}")
                seen_passcodes.add(passcode)
        return cls(
            identifier=identifier,
            effective_date=effective_date,
            card_pool=card_pool,
            source=source,
            restrictions=restrictions,
            sha256=hashlib.sha256(raw).hexdigest(),
        )

    def restriction_for(self, passcode: int) -> Restriction | None:
        for restriction in self.restrictions:
            if passcode in restriction.passcodes:
                return restriction
        return None

    def restriction_for_name(self, name: str) -> Restriction | None:
        for restriction in self.restrictions:
            if restriction.local_name == name:
                return restriction
        return None

    def validate_card_pool(self, card_db: CardDB) -> None:
        cards = card_db.load()
        for restriction in self.restrictions:
            for passcode in restriction.passcodes:
                if passcode not in cards:
                    raise FormatError(
                        f"restricted card {restriction.name} ({passcode}) is missing "
                        f"from card pool {self.card_pool}")


def is_extra_deck_card(card_type: int) -> bool:
    """Return whether an OCGCore card type belongs in the Extra Deck."""
    return bool(card_type & _EXTRA_DECK_MASK)

