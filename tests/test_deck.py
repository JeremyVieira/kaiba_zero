from pathlib import Path

import pytest

from kaiba_zero.deck import Deck, DeckError
from kaiba_zero.engine.protocol import CardDB
from kaiba_zero.format import DEFAULT_FORMAT_PATH, Format, Restriction


def test_valid_deck_passes():
    Deck(list(range(40))).validate()


def test_undersized_deck_rejected():
    with pytest.raises(DeckError):
        Deck(list(range(39))).validate()


def test_oversized_deck_rejected():
    with pytest.raises(DeckError):
        Deck(list(range(61))).validate()


def test_more_than_three_copies_rejected():
    with pytest.raises(DeckError):
        Deck([1] * 4 + list(range(2, 38))).validate()


def test_ydk_roundtrip():
    deck = Deck([11, 22, 33] * 13 + [44])
    assert Deck.from_ydk(deck.to_ydk()).card_ids == deck.card_ids


class _FakeCard:
    def __init__(self, name: str, card_type: int):
        self.name = name
        self.type = card_type


class _FakeCardDB:
    def __init__(self, cards):
        self.cards = {code: _FakeCard(name, card_type)
                      for code, (name, card_type) in cards.items()}

    def load(self):
        return self.cards


def _format(restrictions=()):
    return Format(
        identifier="test-format-v1",
        effective_date="2026-01-01",
        card_pool="test-pool-v1",
        source={},
        restrictions=tuple(restrictions),
        sha256="",
    )


def _deck(main=None, extra=None, side=None):
    return Deck(main or [1] * 40, extra or [], side or [])


def test_unknown_card_is_rejected():
    db = _FakeCardDB({1: ("Main Monster", 1)})
    deck = _deck([1] * 39 + [999])
    with pytest.raises(DeckError, match="unknown card 999"):
        deck.validate_format(_format(), db)


def test_forbidden_card_is_rejected():
    db = _FakeCardDB({1: ("Forbidden", 1)})
    restriction = Restriction(1, "Forbidden", "Forbidden", 0, (1,))
    with pytest.raises(DeckError, match="allows 0"):
        _deck().validate_format(_format([restriction]), db)


def test_limited_card_copy_limit_is_enforced():
    db = _FakeCardDB({1: ("Limited", 1), 2: ("Other", 1)})
    restriction = Restriction(1, "Limited", "Limited", 1, (1,))
    with pytest.raises(DeckError, match="allows 1"):
        _deck([1] * 2 + [2] * 38).validate_format(_format([restriction]), db)


def test_semi_limited_card_copy_limit_is_enforced():
    db = _FakeCardDB({1: ("Semi", 1), 2: ("Other", 1)})
    restriction = Restriction(1, "Semi", "Semi", 2, (1,))
    with pytest.raises(DeckError, match="allows 2"):
        _deck([1] * 3 + [2] * 37).validate_format(_format([restriction]), db)


def test_unrestricted_card_allows_three_copies():
    db = _FakeCardDB({1: ("Ordinary", 1), 2: ("Other", 1)})
    _deck([1] * 3 + [2] * 37).validate_format(_format(), db)


def test_extra_deck_monster_is_rejected_from_main_deck():
    db = _FakeCardDB({1: ("Extra", 0x800000), 2: ("Main", 1)})
    with pytest.raises(DeckError, match="extra-deck card 1"):
        _deck([1] + [2] * 39).validate_format(_format(), db)


def test_synchro_monster_is_rejected_from_main_deck():
    db = _FakeCardDB({1: ("Synchro", 0x2000), 2: ("Main", 1)})
    with pytest.raises(DeckError, match="extra-deck card 1"):
        _deck([1] + [2] * 39).validate_format(_format(), db)


def test_link_monster_is_rejected_from_main_deck():
    db = _FakeCardDB({1: ("Link", 0x4000000), 2: ("Main", 1)})
    with pytest.raises(DeckError, match="extra-deck card 1"):
        _deck([1] + [2] * 39).validate_format(_format(), db)


def test_synchro_and_link_monsters_are_accepted_in_extra_deck():
    db = _FakeCardDB({
        1: ("Synchro", 0x2000),
        2: ("Link", 0x4000000),
        3: ("Main", 1),
    })
    _deck([3] * 40, [1, 2]).validate_format(_format(), db)


def test_main_deck_monster_is_rejected_from_extra_deck():
    db = _FakeCardDB({1: ("Main", 1), 2: ("Main Two", 1)})
    with pytest.raises(DeckError, match="main-deck card 2"):
        _deck([1] * 40, [2]).validate_format(_format(), db)


def test_dated_format_file_loads_with_provenance():
    fmt = Format.load(DEFAULT_FORMAT_PATH)
    assert fmt.identifier == "yugioh-ai-tcg-2026-10-19-v1"
    assert fmt.effective_date == "2026-10-19"
    assert fmt.source["sha256"]
    assert fmt.source["card_mapping_sha256"]
    assert len(fmt.sha256) == 64


def test_restricted_card_is_looked_up_by_name_and_passcode():
    fmt = Format.load(DEFAULT_FORMAT_PATH)
    restriction = fmt.restriction_for(94145021)
    assert restriction is not None
    assert restriction.limit in (0, 1, 2)
    assert fmt.restriction_for_name(restriction.local_name) == restriction


def test_default_format_restrictions_exist_in_bundled_card_pool():
    fmt = Format.load(DEFAULT_FORMAT_PATH)
    fmt.validate_card_pool(CardDB())


def test_curated_elfnote_deck_is_legal_in_default_format():
    deck_path = Path(__file__).parents[1] / "decks" / "elfnote.ydk"
    deck = Deck.from_ydk(deck_path.read_text(encoding="utf-8"))
    deck.validate(Format.load(DEFAULT_FORMAT_PATH), CardDB())
    assert len(deck.main) == 40
    assert len(deck.extra) == 15
    assert len(deck.side) == 15

