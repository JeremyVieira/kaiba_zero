"""Versioned held-out deck suites for reproducible evaluation."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

from .deck import Deck
from .format import Format


HELDOUT_FORMAT = "yugioh-ai-heldout-v1"


@dataclass(frozen=True)
class HeldoutDeck:
    name: str
    archetype: str
    path: str
    sha256: str
    deck: Deck


@dataclass(frozen=True)
class HeldoutSuite:
    name: str
    version: str
    manifest_sha256: str
    decks: tuple[HeldoutDeck, ...]


def _deck_signature(deck: Deck) -> tuple[tuple[int, ...], ...]:
    return (
        tuple(sorted(deck.main)),
        tuple(sorted(deck.extra)),
    )


def _validate_entries(entries: list[HeldoutDeck]) -> None:
    if len(entries) < 2:
        raise ValueError("held-out suites require at least two decks")
    if len({entry.name.casefold() for entry in entries}) != len(entries):
        raise ValueError("held-out deck names must be distinct")
    if len({_deck_signature(entry.deck) for entry in entries}) != len(entries):
        raise ValueError("held-out decks must have distinct card lists")
    if len({entry.archetype.casefold() for entry in entries}) < 2:
        raise ValueError("held-out suite must cover at least two archetypes")


def load_heldout_suite(
    path: str,
    training_deck: Deck | None = None,
    format: Format | None = None,
) -> HeldoutSuite:
    manifest_path = os.path.abspath(path)
    with open(manifest_path, "rb") as source:
        manifest_bytes = source.read()
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} is not valid UTF-8 JSON") from error
    if not isinstance(manifest, dict) or manifest.get("format") != HELDOUT_FORMAT:
        raise ValueError(f"{path} is not a supported held-out manifest")
    name = manifest.get("name")
    version = manifest.get("version")
    rows = manifest.get("decks")
    if (not isinstance(name, str) or not name.strip()
            or not isinstance(version, str) or not version.strip()
            or not isinstance(rows, list)):
        raise ValueError(f"{path} has invalid suite metadata")

    root = os.path.realpath(os.path.dirname(manifest_path))
    entries = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path} contains an invalid deck entry")
        deck_name = row.get("name")
        archetype = row.get("archetype")
        relative_path = row.get("path")
        expected_hash = row.get("sha256")
        if (not isinstance(deck_name, str) or not deck_name.strip()
                or not isinstance(archetype, str) or not archetype.strip()
                or not isinstance(relative_path, str) or not relative_path
                or os.path.isabs(relative_path)
                or not isinstance(expected_hash, str)
                or len(expected_hash) != 64):
            raise ValueError(f"{path} contains invalid deck metadata")
        deck_path = os.path.realpath(os.path.join(root, relative_path))
        try:
            common_path = os.path.commonpath((root, deck_path))
        except ValueError as error:
            raise ValueError(f"{path} contains an invalid deck path") from error
        if common_path != root:
            raise ValueError(
                f"{path} deck path escapes the manifest directory")
        with open(deck_path, "rb") as source:
            deck_bytes = source.read()
        actual_hash = hashlib.sha256(deck_bytes).hexdigest()
        if actual_hash != expected_hash.lower():
            raise ValueError(
                f"held-out deck {deck_name} does not match its SHA-256")
        try:
            deck = Deck.from_ydk(deck_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError(
                f"held-out deck {deck_name} is not a valid UTF-8 YDK file") from error
        deck.validate(format=format)
        entries.append(HeldoutDeck(
            name=deck_name.strip(),
            archetype=archetype.strip(),
            path=deck_path,
            sha256=actual_hash,
            deck=deck,
        ))

    _validate_entries(entries)
    if (training_deck is not None
            and _deck_signature(training_deck) in {
                _deck_signature(entry.deck) for entry in entries}):
        raise ValueError("training deck cannot also be in the held-out suite")
    return HeldoutSuite(
        name=name.strip(),
        version=version.strip(),
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        decks=tuple(entries),
    )


def create_heldout_manifest(
    path: str,
    name: str,
    version: str,
    decks: list[tuple[str, str, str]],
    format: Format | None = None,
) -> HeldoutSuite:
    manifest_path = os.path.abspath(path)
    root = os.path.realpath(os.path.dirname(manifest_path))
    if not name.strip() or not version.strip():
        raise ValueError("suite name and version must not be empty")

    entries = []
    for deck_name, archetype, deck_path in decks:
        if not deck_name.strip() or not archetype.strip():
            raise ValueError("deck names and archetypes must not be empty")
        full_path = os.path.realpath(os.path.abspath(deck_path))
        try:
            common_path = os.path.commonpath((root, full_path))
        except ValueError as error:
            raise ValueError("invalid held-out deck path") from error
        if common_path != root:
            raise ValueError(
                "held-out deck files must be inside the manifest directory")
        with open(full_path, "rb") as source:
            deck_bytes = source.read()
        try:
            deck = Deck.from_ydk(deck_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError(
                f"held-out deck {deck_name} is not a valid UTF-8 YDK file") from error
        deck.validate(format=format)
        entries.append(HeldoutDeck(
            name=deck_name.strip(),
            archetype=archetype.strip(),
            path=full_path,
            sha256=hashlib.sha256(deck_bytes).hexdigest(),
            deck=deck,
        ))
    _validate_entries(entries)

    manifest = {
        "format": HELDOUT_FORMAT,
        "name": name.strip(),
        "version": version.strip(),
        "decks": [
            {
                "name": entry.name,
                "archetype": entry.archetype,
                "path": os.path.relpath(entry.path, root).replace("\\", "/"),
                "sha256": entry.sha256,
            }
            for entry in entries
        ],
    }
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    os.makedirs(root, exist_ok=True)
    temporary_path = manifest_path + ".tmp"
    try:
        with open(temporary_path, "wb") as target:
            target.write(manifest_bytes)
        os.replace(temporary_path, manifest_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
    return load_heldout_suite(manifest_path, format=format)
