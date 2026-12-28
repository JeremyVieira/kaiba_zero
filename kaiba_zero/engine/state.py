"""Perspective-aware state encoding driven by the real core.

Card facts come from query_field_count / query_card, and public duel metadata
comes from query_field_info. Hidden card identities are masked before the
policy sees the state; the core remains the single source of rule truth.
"""
from __future__ import annotations

import struct

from .ocgcore import (LOCATION_DECK, LOCATION_EXTRA, LOCATION_GRAVE,
                      LOCATION_HAND, LOCATION_MZONE, LOCATION_REMOVED,
                      LOCATION_SZONE, OCGCore, POS_FACEDOWN)

# Ordered (name, flag) pairs. query_card writes one int32 per flag, per card,
# in the order the flags are requested.
QUERY_FLAGS: list[tuple[str, int]] = [
    ("code", 0x1),
    ("position", 0x2),
    ("type", 0x8),
    ("level", 0x10),
    ("attribute", 0x40),
    ("race", 0x80),
    ("atk", 0x100),
    ("def", 0x200),
]
FLAG_MASK = 0
for _, f in QUERY_FLAGS:
    FLAG_MASK |= f

LOCATIONS = [
    ("deck", LOCATION_DECK),
    ("hand", LOCATION_HAND),
    ("mzone", LOCATION_MZONE),
    ("szone", LOCATION_SZONE),
    ("grave", LOCATION_GRAVE),
    ("removed", LOCATION_REMOVED),
    ("extra", LOCATION_EXTRA),
]

N_FEATURES = len(QUERY_FLAGS)
MZONE_SLOTS = 7
SZONE_SLOTS = 8


def _decode_field_info(raw: bytes) -> dict:
    if len(raw) < 2 or raw[0] != 0xA2:
        raise RuntimeError("query_field_info returned an invalid reload-field packet")
    offset = 2
    players = []
    for _ in (0, 1):
        if offset + 4 > len(raw):
            raise RuntimeError("query_field_info packet ended before player LP")
        lp = struct.unpack_from("<i", raw, offset)[0]
        offset += 4
        for _ in range(MZONE_SLOTS):
            if offset >= len(raw):
                raise RuntimeError("query_field_info packet ended in monster zones")
            occupied = raw[offset]
            offset += 1
            if occupied:
                if offset + 2 > len(raw):
                    raise RuntimeError(
                        "query_field_info packet ended in a monster-zone entry")
                offset += 2  # position and overlay-material count
        for _ in range(SZONE_SLOTS):
            if offset >= len(raw):
                raise RuntimeError("query_field_info packet ended in spell/trap zones")
            occupied = raw[offset]
            offset += 1
            if occupied:
                if offset >= len(raw):
                    raise RuntimeError(
                        "query_field_info packet ended in a spell/trap-zone entry")
                offset += 1  # position
        if offset + 6 > len(raw):
            raise RuntimeError("query_field_info packet ended before zone counts")
        extra_p_count = raw[offset + 5]
        players.append({
            "lp": lp,
            "extra_p_count": extra_p_count,
        })
        offset += 6
    if offset >= len(raw):
        raise RuntimeError("query_field_info packet ended before chain count")
    chain_count = raw[offset]
    return {"players": players, "chain_count": chain_count}


def _encode_field(core: OCGCore, player: int, perspective: int,
                  field_info: dict) -> dict:
    state: dict = {
        "lp": field_info["players"][player]["lp"],
        "extra_p_count": field_info["players"][player]["extra_p_count"],
        "chain_count": field_info["chain_count"],
        "counts": {},
    }
    for name, loc in LOCATIONS:
        count = core.query_field_count(player, loc)
        state["counts"][name] = count
        cards = []
        for seq in range(count):
            raw = core.query_card(player, loc, seq, FLAG_MASK)
            # buffer layout: [total_len, query_flag, then one int32 per flag]
            avail = max(0, (len(raw) - 8) // 4)
            vals = struct.unpack(f"<{avail}i", raw[8:8 + 4 * avail])
            features = list(vals) + [0] * (N_FEATURES - avail)
            # QUERY_POSITION packs controller, location, sequence, and position
            # into successive bytes; only the position is useful in this vector.
            features[1] = (features[1] >> 24) & 0xFF
            facedown = bool(features[1] & POS_FACEDOWN)
            hidden = (
                name == "deck"
                or (name == "hand" and player != perspective)
                or (facedown and name in ("mzone", "szone", "removed", "extra"))
            )
            if hidden:
                position = features[1] if facedown else 0
                features = [0] * N_FEATURES
                features[1] = position
            cards.append(features)
        state[name] = cards
    return state


def encode_field(core: OCGCore, player: int, perspective: int | None = None) -> dict:
    """Encode a player's field while masking cards hidden from perspective."""
    if perspective is None:
        perspective = player
    if player not in (0, 1) or perspective not in (0, 1):
        raise ValueError(f"invalid player/perspective: {player}/{perspective}")
    field_info = _decode_field_info(core.query_field_info())
    return _encode_field(core, player, perspective, field_info)


def encode_duel(core: OCGCore, perspective: int | None = None) -> dict:
    """Encode both players' fields from one player's information perspective."""
    if perspective is None:
        perspective = 0
    if perspective not in (0, 1):
        raise ValueError(f"invalid player perspective: {perspective}")
    field_info = _decode_field_info(core.query_field_info())
    return {
        player: _encode_field(core, player, perspective, field_info)
        for player in (0, 1)
    }
