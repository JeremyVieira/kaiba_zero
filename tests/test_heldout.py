import json

import pytest

from kaiba_zero.deck import Deck, DeckError
from kaiba_zero.format import DEFAULT_FORMAT_PATH, Format
from kaiba_zero.heldout import create_heldout_manifest, load_heldout_suite


def _write_deck(path, start):
    deck = Deck(main=list(range(start, start + 40)))
    path.write_text(deck.to_ydk(), encoding="utf-8")
    return deck


def test_heldout_manifest_is_versioned_hashed_and_portable(tmp_path):
    deck_a = _write_deck(tmp_path / "alpha.ydk", 100)
    deck_b = _write_deck(tmp_path / "beta.ydk", 200)
    manifest_path = tmp_path / "suite.json"

    suite = create_heldout_manifest(
        str(manifest_path),
        "december-tcg",
        "2026-12-v1",
        [
            ("Alpha", "combo", str(tmp_path / "alpha.ydk")),
            ("Beta", "control", str(tmp_path / "beta.ydk")),
        ],
    )

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["format"] == "yugioh-ai-heldout-v1"
    assert data["name"] == suite.name == "december-tcg"
    assert suite.version == "2026-12-v1"
    assert len(suite.manifest_sha256) == 64
    assert [entry.name for entry in suite.decks] == ["Alpha", "Beta"]
    assert [entry.deck.main for entry in suite.decks] == [
        deck_a.main, deck_b.main]
    assert all(len(entry.sha256) == 64 for entry in suite.decks)
    assert data["decks"][0]["path"] == "alpha.ydk"


def test_heldout_manifest_rejects_modified_deck_and_training_overlap(tmp_path):
    deck_a = _write_deck(tmp_path / "alpha.ydk", 100)
    _write_deck(tmp_path / "beta.ydk", 200)
    manifest_path = tmp_path / "suite.json"
    create_heldout_manifest(
        str(manifest_path), "suite", "1",
        [
            ("Alpha", "combo", str(tmp_path / "alpha.ydk")),
            ("Beta", "control", str(tmp_path / "beta.ydk")),
        ],
    )

    with pytest.raises(ValueError, match="training deck cannot"):
        load_heldout_suite(str(manifest_path), training_deck=deck_a)

    _write_deck(tmp_path / "alpha.ydk", 300)
    with pytest.raises(ValueError, match="SHA-256"):
        load_heldout_suite(str(manifest_path))


@pytest.mark.parametrize(
    "entries, error",
    [
        ([("A", "combo", "a.ydk")], "at least two decks"),
        ([
            ("A", "combo", "a.ydk"),
            ("B", "combo", "b.ydk"),
        ], "at least two archetypes"),
    ],
)
def test_manifest_creation_requires_multiple_archetypes(
        tmp_path, entries, error):
    _write_deck(tmp_path / "a.ydk", 100)
    _write_deck(tmp_path / "b.ydk", 200)

    with pytest.raises(ValueError, match=error):
        create_heldout_manifest(
            str(tmp_path / "suite.json"), "suite", "1",
            [
                (name, archetype, str(tmp_path / path))
                for name, archetype, path in entries
            ],
        )


def test_manifest_creation_rejects_duplicate_decks_and_external_files(
        tmp_path):
    manifest_dir = tmp_path / "manifest"
    external_dir = tmp_path / "external"
    manifest_dir.mkdir()
    external_dir.mkdir()
    _write_deck(manifest_dir / "first.ydk", 100)
    _write_deck(manifest_dir / "second.ydk", 100)
    outside = external_dir / "outside.ydk"
    _write_deck(outside, 300)

    with pytest.raises(ValueError, match="distinct card lists"):
        create_heldout_manifest(
            str(manifest_dir / "duplicate.json"), "suite", "1",
            [
                ("A", "combo", str(manifest_dir / "first.ydk")),
                ("B", "control", str(manifest_dir / "second.ydk")),
            ],
        )
    with pytest.raises(ValueError, match="inside the manifest directory"):
        create_heldout_manifest(
            str(manifest_dir / "external.json"), "suite", "1",
            [
                ("A", "combo", str(manifest_dir / "first.ydk")),
                ("B", "control", str(outside)),
            ],
        )


def test_format_validation_rejects_illegal_heldout_deck(tmp_path):
    first = tmp_path / "first.ydk"
    second = tmp_path / "second.ydk"
    _write_deck(first, 100)
    _write_deck(second, 200)
    illegal = Deck(main=[69015963] * 3 + [
        483, 2511, 10000, 27551, 32864, 35699, 39015, 41777, 44818,
        50755, 56889, 59080, 62121, 96540, 98905, 102380, 102381,
        102382, 111280, 114932, 122520, 123709, 126218, 128454, 131182,
        132308, 135598, 164710, 168917, 176392, 191749, 197042, 59438930,
        209710, 212652, 213326, 218704,
    ])
    first.write_text(illegal.to_ydk(), encoding="utf-8")
    manifest = tmp_path / "suite.json"
    fmt = Format.load(DEFAULT_FORMAT_PATH)

    with pytest.raises(DeckError, match="Cyber-Stein"):
        create_heldout_manifest(
            str(manifest), "suite", "1",
            [
                ("Alpha", "combo", str(first)),
                ("Beta", "control", str(second)),
            ],
            format=fmt,
        )


def test_loader_rejects_escaping_relative_paths(tmp_path):
    manifest_dir = tmp_path / "manifest"
    external_dir = tmp_path / "external"
    manifest_dir.mkdir()
    external_dir.mkdir()
    outside = external_dir / "outside.ydk"
    _write_deck(outside, 100)
    manifest = {
        "format": "yugioh-ai-heldout-v1",
        "name": "suite",
        "version": "1",
        "decks": [
            {
                "name": "Alpha",
                "archetype": "combo",
                "path": "../outside.ydk",
                "sha256": "0" * 64,
            },
            {
                "name": "Beta",
                "archetype": "control",
                "path": "missing.ydk",
                "sha256": "0" * 64,
            },
        ],
    }
    manifest_path = manifest_dir / "suite.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="escapes the manifest directory"):
        load_heldout_suite(str(manifest_path))

