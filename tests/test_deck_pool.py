import json
from pathlib import Path

import pytest

from kaiba_zero.deck_pool import DeckPoolError, load_deck_pool
from kaiba_zero.format import DEFAULT_FORMAT_PATH, Format


ROOT = Path(__file__).parents[1]
POOL_PATH = ROOT / "decks" / "pool-2026-12.json"


def test_curated_deck_pool_is_legal_and_role_separated():
    fmt = Format.load(DEFAULT_FORMAT_PATH)
    pool = load_deck_pool(POOL_PATH, fmt)

    assert pool.name == "tcg-2026-12"
    assert pool.version == "2026-12-v1"
    assert pool.format_sha256 == fmt.sha256
    roles = {entry.role for entry in pool.decks}
    assert roles == {"training", "development", "heldout"}
    heldout = [entry for entry in pool.decks if entry.role == "heldout"]
    assert len(heldout) == 2
    assert len({entry.archetype.casefold() for entry in heldout}) == 2
    assert len({(tuple(sorted(entry.deck.main)), tuple(sorted(entry.deck.extra)))
                for entry in pool.decks}) == len(pool.decks)


def test_deck_pool_rejects_format_hash_mismatch(tmp_path):
    fmt = Format.load(DEFAULT_FORMAT_PATH)
    data = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    data["format_sha256"] = "0" * 64
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DeckPoolError, match="format SHA-256"):
        load_deck_pool(path, fmt)


def test_deck_pool_rejects_role_overlap(tmp_path):
    import hashlib
    import shutil

    fmt = Format.load(DEFAULT_FORMAT_PATH)
    pool_dir = tmp_path / "decks"
    shutil.copytree(ROOT / "decks", pool_dir)
    manifest_path = pool_dir / POOL_PATH.name
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    training_path = pool_dir / data["decks"][0]["path"]
    development_path = pool_dir / data["decks"][1]["path"]
    shutil.copyfile(training_path, development_path)
    development_hash = hashlib.sha256(development_path.read_bytes()).hexdigest()
    data["decks"][1]["sha256"] = development_hash
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DeckPoolError, match="must not share exact card lists"):
        load_deck_pool(manifest_path, fmt)

