"""Low-level ctypes wrapper around ygopro-core's ocgcore.dll.

Step 1 of the real-engine bridge: load the DLL, declare prototypes, and
expose create/start/end plus the message pump. The core reads cards.cdb and
script/ relative to the process working directory, so the wrapper chdirs to
the ygopro folder on first load.
"""
from __future__ import annotations

import ctypes
import os
from typing import Protocol

from .protocol import CDB_PATH, CardDB

YGOPRO_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "ygopro")

# Message types (subset, from ocgcore's ocgapi.h)
MSG_RETRY = 1
MSG_HINT = 2
MSG_WAITING = 3
MSG_START = 4
MSG_WIN = 5
MSG_SELECT_BATTLECMD = 10
MSG_SELECT_IDLECMD = 11
MSG_SELECT_EFFECTYN = 12
MSG_SELECT_YESNO = 13
MSG_SELECT_OPTION = 14
MSG_SELECT_CARD = 15
MSG_SELECT_CHAIN = 16
MSG_SELECT_PLACE = 18
MSG_SELECT_POSITION = 19
MSG_SELECT_TRIBUTE = 20
MSG_SELECT_COUNTER = 22
MSG_SELECT_SUM = 23
MSG_SELECT_DISFIELD = 24
MSG_SORT_CARD = 25
MSG_SELECT_UNSELECT_CARD = 26
MSG_ANNOUNCE_RACE = 140
MSG_ANNOUNCE_ATTRIB = 141
MSG_ANNOUNCE_CARD = 142
MSG_ANNOUNCE_NUMBER = 143
MSG_NEW_TURN = 40
MSG_NEW_PHASE = 41

# Locations
LOCATION_DECK = 0x1
LOCATION_HAND = 0x2
LOCATION_MZONE = 0x4
LOCATION_SZONE = 0x8
LOCATION_GRAVE = 0x10
LOCATION_REMOVED = 0x20
LOCATION_EXTRA = 0x40

POS_FACEUP = 0x1
POS_FACEDOWN = 0xA

MSG_BUF_SIZE = 1 << 16
QUERY_BUF_SIZE = 1 << 12
RESPONSE_BUF_SIZE = 256

_lib = None
_cwd_set = False
_card_db = CardDB(CDB_PATH)


class _CardData(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint32),
        ("alias", ctypes.c_uint32),
        ("setcode", ctypes.c_uint16 * 16),
        ("type", ctypes.c_uint32),
        ("level", ctypes.c_uint32),
        ("attribute", ctypes.c_uint32),
        ("race", ctypes.c_uint32),
        ("attack", ctypes.c_int32),
        ("defense", ctypes.c_int32),
        ("lscale", ctypes.c_uint32),
        ("rscale", ctypes.c_uint32),
        ("link_marker", ctypes.c_uint32),
        ("rule_code", ctypes.c_uint32),
    ]


class _CardDataPointer(Protocol):
    contents: _CardData


def _read_card(code: int, data_ptr: _CardDataPointer) -> int:
    card = _card_db.get(code)
    if card is None:
        ctypes.memset(ctypes.addressof(data_ptr.contents), 0,
                      ctypes.sizeof(_CardData))
        return 0
    data = data_ptr.contents
    data.code = card.id
    data.alias = card.alias
    for index in range(16):
        data.setcode[index] = (card.setcode >> (index * 16)) & 0xFFFF
    data.type = card.type
    data.level = card.level & 0xFF
    data.attribute = card.attribute
    data.race = card.race
    data.attack = card.atk
    is_link = bool(card.type & 0x4000000)
    data.defense = 0 if is_link else card.def_
    data.lscale = (card.level >> 24) & 0xFF
    data.rscale = (card.level >> 16) & 0xFF
    data.link_marker = card.def_ if is_link else 0
    data.rule_code = card.rule_code
    return 0


_CARD_READER_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_CardData))
_CARD_READER = _CARD_READER_TYPE(_read_card)


def _load() -> ctypes.CDLL:
    global _lib, _cwd_set
    if _lib is not None:
        return _lib
    path = os.path.abspath(os.path.join(YGOPRO_DIR, "ocgcore.dll"))
    lib = ctypes.CDLL(path)
    if not _cwd_set:
        os.chdir(os.path.dirname(path))  # core resolves cards.cdb / script/ from cwd
        _cwd_set = True

    lib.create_duel.restype = ctypes.c_void_p
    lib.create_duel.argtypes = [ctypes.c_uint32]
    lib.start_duel.restype = None
    lib.start_duel.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.end_duel.restype = None
    lib.end_duel.argtypes = [ctypes.c_void_p]
    lib.new_card.restype = None
    lib.new_card.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint8,
                             ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
    lib.set_player_info.restype = None
    lib.set_player_info.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_int32,
                                    ctypes.c_int32, ctypes.c_int32]
    lib.get_message.restype = ctypes.c_int
    lib.get_message.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.process.restype = ctypes.c_int
    lib.process.argtypes = [ctypes.c_void_p]
    lib.set_responsei.restype = None
    lib.set_responsei.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.set_responseb.restype = None
    lib.set_responseb.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.query_card.restype = ctypes.c_int
    lib.query_card.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8,
                               ctypes.c_uint8, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.query_field_count.restype = ctypes.c_int
    lib.query_field_count.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]
    lib.query_field_info.restype = ctypes.c_int
    lib.query_field_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.preload_script.restype = ctypes.c_int
    lib.preload_script.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    _card_db.load()
    lib.set_card_reader.restype = None
    lib.set_card_reader.argtypes = [_CARD_READER_TYPE]
    lib.set_card_reader(_CARD_READER)
    _lib = lib
    return lib


class OCGCore:
    """Thin handle over one duel pointer."""

    def __init__(self, seed: int = 0):
        lib = _load()
        self.lib = lib
        self.duel = lib.create_duel(seed & 0xFFFFFFFF)
        if not self.duel:
            raise RuntimeError("create_duel returned NULL")
        self._msg_buf = ctypes.create_string_buffer(MSG_BUF_SIZE)
        self._query_buf = ctypes.create_string_buffer(QUERY_BUF_SIZE)

    def set_player_info(self, player: int, lp: int = 8000) -> None:
        self.lib.set_player_info(self.duel, player, lp, 5, 1)

    def new_card(self, code: int, owner: int, location: int, sequence: int,
                 position: int = POS_FACEUP) -> None:
        if _card_db.get(code) is None:
            raise ValueError(f"card id {code} is missing from {CDB_PATH}")
        self.lib.new_card(self.duel, code, owner, owner, location, sequence, position)

    def start(self, options: int = 0) -> None:
        self.lib.start_duel(self.duel, options)

    def end(self) -> None:
        if self.duel:
            self.lib.end_duel(self.duel)
            self.duel = None

    def process(self) -> int:
        return self.lib.process(self.duel)

    def get_message(self) -> bytes:
        n = self.lib.get_message(self.duel, self._msg_buf)
        return self._msg_buf.raw[:n] if n > 0 else b""

    def set_responsei(self, value: int) -> None:
        self.lib.set_responsei(self.duel, value)

    def set_responseb(self, data: bytes) -> None:
        if len(data) > RESPONSE_BUF_SIZE:
            raise ValueError(
                f"binary response exceeds {RESPONSE_BUF_SIZE}-byte core buffer")
        response = (ctypes.c_uint8 * RESPONSE_BUF_SIZE)()
        if data:
            ctypes.memmove(response, data, len(data))
        self.lib.set_responseb(self.duel, response)

    def query_card(self, player: int, location: int, sequence: int,
                   query_flag: int, use_cache: int = 0) -> bytes:
        # NB: the last DLL arg is the buffer length, not use_cache.
        n = self.lib.query_card(self.duel, player, location, sequence,
                                query_flag, self._query_buf,
                                ctypes.sizeof(self._query_buf))
        return self._query_buf.raw[:n] if n > 0 else b""

    def query_field_count(self, player: int, location: int) -> int:
        return self.lib.query_field_count(self.duel, player, location)

    def query_field_info(self) -> bytes:
        n = self.lib.query_field_info(self.duel, self._query_buf)
        if n <= 0:
            raise RuntimeError(f"query_field_info failed with result {n}")
        return self._query_buf.raw[:n]

    def __enter__(self) -> "OCGCore":
        return self

    def __exit__(self, *exc) -> None:
        self.end()
