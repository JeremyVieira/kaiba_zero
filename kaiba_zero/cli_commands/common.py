"""Shared helpers for CLI command implementations."""
from __future__ import annotations

import hashlib
import json
import os

from ..deck import Deck
from ..format import Format
from ..heldout import (
    HeldoutDeck, HeldoutSuite, create_heldout_manifest, load_heldout_suite,
)


def _format_for(args) -> Format | None:
    path = getattr(args, "format_file", None)
    return Format.load(path) if path else None

def _load(
    deck_file: str | None,
    ids: list[int] | None,
    format: Format | None = None,
) -> Deck:
    if deck_file:
        with open(deck_file, "r", encoding="utf-8") as f:
            deck = Deck.from_ydk(f.read())
        deck.validate(format=format)
        return deck
    deck = Deck(main=ids or [])
    if format is not None:
        deck.validate(format=format)
    return deck

def _load_deck(args) -> Deck:
    return _load(args.deck_file, args.deck, _format_for(args))

def _deck_signature(
    deck: Deck,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (
        tuple(sorted(deck.main)),
        tuple(sorted(deck.extra)),
    )

def _resolve_heldout_decks(
    args,
    training_deck: Deck,
    minimum: int = 2,
    format_override: Format | None = None,
) -> tuple[list[HeldoutDeck], HeldoutSuite | None]:
    manifest_path = getattr(args, "heldout_manifest", None)
    paths = getattr(args, "heldout_files", None)
    if bool(manifest_path) == bool(paths):
        raise ValueError(
            "provide exactly one of --heldout-manifest or --heldout-files")
    format = format_override or _format_for(args)
    if manifest_path:
        suite = load_heldout_suite(
            manifest_path, training_deck, format=format)
        return list(suite.decks), suite
    if len(paths) < minimum:
        raise ValueError(
            f"at least {minimum} distinct held-out decks are required")

    entries = []
    for path in paths:
        deck = _load(path, None, format)
        with open(path, "rb") as source:
            deck_hash = hashlib.sha256(source.read()).hexdigest()
        entries.append(HeldoutDeck(
            name=os.path.splitext(os.path.basename(path))[0],
            archetype="unspecified",
            path=os.path.abspath(path),
            sha256=deck_hash,
            deck=deck,
        ))
    signatures = [_deck_signature(entry.deck) for entry in entries]
    if len(set(signatures)) != len(signatures):
        raise ValueError("held-out evaluation decks must be distinct")
    if _deck_signature(training_deck) in signatures:
        raise ValueError("held-out deck also appears in the training pool")
    return entries, None

def _heldout_report_data(
    entries: list[HeldoutDeck], suite: HeldoutSuite | None,
) -> dict:
    return {
        "suite": (
            {
                "name": suite.name,
                "version": suite.version,
                "manifest_sha256": suite.manifest_sha256,
            }
            if suite is not None else None
        ),
        "decks": [
            {
                "name": entry.name,
                "archetype": entry.archetype,
                "path": entry.path,
                "sha256": entry.sha256,
            }
            for entry in entries
        ],
    }

def _write_evaluation_report(path: str | None, report: dict) -> None:
    if path is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary_path = path + ".tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8") as destination:
            json.dump(report, destination, indent=2, sort_keys=True)
            destination.write("\n")
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

def _write_json_atomic(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary_path = path + ".tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8") as destination:
            json.dump(data, destination, indent=2, sort_keys=True)
            destination.write("\n")
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _write_json_immutable(path: str, data: dict) -> None:
    if os.path.exists(path):
        raise ValueError(f"immutable JSON output already exists: {path}")
    _write_json_atomic(path, data)
