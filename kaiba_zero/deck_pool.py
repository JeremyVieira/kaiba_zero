"""Versioned, role-separated Yu-Gi-Oh! deck pools."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .deck import Deck
from .format import Format


DECK_POOL_SCHEMA = "yugioh-ai-deck-pool-v1"
DECK_ROLES = ("training", "development", "heldout")


class DeckPoolError(ValueError):
    pass


@dataclass(frozen=True)
class PoolDeck:
    name: str
    archetype: str
    role: str
    path: str
    sha256: str
    deck: Deck


@dataclass(frozen=True)
class DeckPool:
    name: str
    version: str
    format_identifier: str
    format_sha256: str
    manifest_sha256: str
    decks: tuple[PoolDeck, ...]


def _signature(deck: Deck) -> tuple[tuple[int, ...], ...]:
    return tuple(sorted(deck.main)), tuple(sorted(deck.extra))


def load_deck_pool(
    path: str | Path,
    format: Format,
) -> DeckPool:
    manifest_path = Path(path).resolve()
    try:
        raw = manifest_path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DeckPoolError(f"cannot load deck pool {manifest_path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != DECK_POOL_SCHEMA:
        raise DeckPoolError(f"{manifest_path} is not a supported deck pool")
    name = data.get("name")
    version = data.get("version")
    format_identifier = data.get("format_identifier")
    format_sha256 = data.get("format_sha256")
    rows = data.get("decks")
    if (not isinstance(name, str) or not name.strip()
            or not isinstance(version, str) or not version.strip()
            or not isinstance(format_identifier, str) or not format_identifier.strip()
            or not isinstance(format_sha256, str) or len(format_sha256) != 64
            or not isinstance(rows, list)):
        raise DeckPoolError(f"{manifest_path} has invalid pool metadata")
    if format_identifier != format.identifier:
        raise DeckPoolError(
            f"deck pool format {format_identifier!r} does not match "
            f"{format.identifier!r}")
    if format_sha256.lower() != format.sha256:
        raise DeckPoolError("deck pool format SHA-256 does not match")

    root = manifest_path.parent.resolve()
    from .engine.protocol import CardDB

    card_db = CardDB()
    entries: list[PoolDeck] = []
    for row in rows:
        if not isinstance(row, dict):
            raise DeckPoolError(f"{manifest_path} contains an invalid deck entry")
        deck_name = row.get("name")
        archetype = row.get("archetype")
        role = row.get("role")
        relative_path = row.get("path")
        expected_hash = row.get("sha256")
        if (not isinstance(deck_name, str) or not deck_name.strip()
                or not isinstance(archetype, str) or not archetype.strip()
                or role not in DECK_ROLES
                or not isinstance(relative_path, str) or not relative_path
                or os.path.isabs(relative_path)
                or not isinstance(expected_hash, str) or len(expected_hash) != 64):
            raise DeckPoolError(f"{manifest_path} contains invalid deck metadata")
        deck_path = (root / relative_path).resolve()
        try:
            common_path = os.path.commonpath((str(root), str(deck_path)))
        except ValueError as exc:
            raise DeckPoolError(f"{manifest_path} contains an invalid deck path") from exc
        if common_path != str(root):
            raise DeckPoolError(f"{manifest_path} deck path escapes the pool directory")
        try:
            deck_bytes = deck_path.read_bytes()
        except OSError as exc:
            raise DeckPoolError(f"cannot read pooled deck {deck_path}") from exc
        actual_hash = hashlib.sha256(deck_bytes).hexdigest()
        if actual_hash != expected_hash.lower():
            raise DeckPoolError(f"pooled deck {deck_name} does not match its SHA-256")
        try:
            deck = Deck.from_ydk(deck_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise DeckPoolError(f"pooled deck {deck_name} is not a valid YDK file") from exc
        deck.validate(format=format, card_db=card_db)
        entries.append(PoolDeck(
            name=deck_name.strip(),
            archetype=archetype.strip(),
            role=role,
            path=str(deck_path),
            sha256=actual_hash,
            deck=deck,
        ))

    counts = {role: sum(entry.role == role for entry in entries) for role in DECK_ROLES}
    if counts["training"] < 1 or counts["development"] < 1 or counts["heldout"] < 2:
        raise DeckPoolError(
            "deck pool requires training, development, and at least two held-out decks")
    if len({entry.name.casefold() for entry in entries}) != len(entries):
        raise DeckPoolError("pooled deck names must be distinct")
    signatures = [_signature(entry.deck) for entry in entries]
    if len(set(signatures)) != len(signatures):
        raise DeckPoolError("deck pool roles must not share exact card lists")
    return DeckPool(
        name=name.strip(),
        version=version.strip(),
        format_identifier=format_identifier,
        format_sha256=format_sha256.lower(),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        decks=tuple(entries),
    )
