"""Message interpreter for ocgcore's byte stream + cards.cdb reader.

Step 2 of the real-engine bridge. The core emits a stream of messages; each
starts with a 1-byte type. Interactive prompts (MSG_SELECT_*, MSG_YESNO...)
must be answered via set_responsei/set_responseb. This module classifies the
stream into structured events without interpreting card-effect semantics â€”
the engine remains the single source of rules truth.
"""
from __future__ import annotations

import os
import sqlite3
import struct
from dataclasses import dataclass, field

from kaiba_zero.card_types import EXTRA_DECK_TYPE_MASK

# Message types we care about (ocgcore ocgapi.h)
MSG_START = 4
MSG_WIN = 5
MSG_RETRY = 1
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

PROMPT_TYPES = {
    MSG_SELECT_BATTLECMD, MSG_SELECT_IDLECMD, MSG_SELECT_CHAIN, MSG_SELECT_CARD,
    MSG_SELECT_UNSELECT_CARD, MSG_SELECT_PLACE, MSG_SELECT_TRIBUTE,
    MSG_SELECT_COUNTER, MSG_SELECT_SUM, MSG_SORT_CARD,
    MSG_SELECT_EFFECTYN, MSG_SELECT_YESNO, MSG_SELECT_OPTION, MSG_SELECT_POSITION,
    MSG_ANNOUNCE_CARD, MSG_ANNOUNCE_ATTRIB, MSG_ANNOUNCE_RACE,
    MSG_ANNOUNCE_NUMBER, MSG_SELECT_DISFIELD,
}


@dataclass
class Message:
    type: int
    raw: bytes
    player: int = -1
    is_prompt: bool = False
    fields: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return NAMES.get(self.type, f"MSG_{self.type}")


NAMES = {v: k for k, v in list(globals().items()) if k.startswith("MSG_")}


def parse_message(data: bytes) -> Message:
    """Parse one raw message from get_message()."""
    if not data:
        raise ValueError("empty message")
    t = data[0]
    msg = Message(type=t, raw=data, is_prompt=t in PROMPT_TYPES)
    if len(data) >= 2 and t not in (MSG_WIN, MSG_START, MSG_RETRY,
                                    MSG_NEW_PHASE):
        msg.player = data[1]
    if t == MSG_NEW_TURN and len(data) >= 2:
        msg.fields["turn_player"] = data[1]
    if t == MSG_NEW_PHASE and len(data) >= 3:
        msg.fields["phase"] = struct.unpack_from("<H", data, 1)[0]
    if t == MSG_SELECT_IDLECMD:
        offset = 2
        commands = {}
        for command_type in range(6):
            if offset >= len(data):
                break
            count = data[offset]
            offset += 1
            entries = []
            entry_size = 11 if command_type == 5 else 7
            for _ in range(count):
                if offset + entry_size > len(data):
                    break
                entries.append({
                    "code": struct.unpack_from("<I", data, offset)[0],
                    "controller": data[offset + 4],
                    "location": data[offset + 5],
                    "sequence": data[offset + 6],
                })
                offset += entry_size
            commands[command_type] = entries
        msg.fields["commands"] = commands
        if offset + 3 <= len(data):
            msg.fields["to_battle"] = bool(data[offset])
            msg.fields["to_end_phase"] = bool(data[offset + 1])
            msg.fields["can_shuffle"] = bool(data[offset + 2])
    if t == MSG_SELECT_BATTLECMD:
        offset = 2
        commands = {}
        for command_type, entry_size in ((0, 11), (1, 8)):
            if offset >= len(data):
                break
            count = data[offset]
            offset += 1
            entries = []
            for _ in range(count):
                if offset + entry_size > len(data):
                    break
                entry = data[offset:offset + entry_size]
                candidate = {
                    "code": struct.unpack_from("<I", entry)[0],
                    "controller": entry[4],
                    "location": entry[5],
                    "sequence": entry[6],
                }
                if entry_size == 11:
                    candidate["description"] = struct.unpack_from("<I", entry, 7)[0]
                else:
                    candidate["direct_attack"] = entry[7]
                entries.append(candidate)
                offset += entry_size
            commands[command_type] = entries
        msg.fields["commands"] = commands
        if offset + 2 <= len(data):
            msg.fields["to_main2"] = bool(data[offset])
            msg.fields["to_end_phase"] = bool(data[offset + 1])
    if t == MSG_WIN and len(data) >= 3:
        msg.fields["winner"] = data[1]
        msg.fields["reason"] = data[2]
    if t in (MSG_SELECT_EFFECTYN, MSG_SELECT_YESNO) and len(data) >= 6:
        msg.fields["desc"] = struct.unpack_from("<I", data, 2)[0]
        if t == MSG_SELECT_EFFECTYN and len(data) >= 14:
            msg.fields["code"] = struct.unpack_from("<I", data, 2)[0]
            msg.fields["location"] = struct.unpack_from("<I", data, 6)[0]
            msg.fields["desc"] = struct.unpack_from("<I", data, 10)[0]
    if t == MSG_SELECT_OPTION and len(data) >= 3:
        msg.fields["count"] = data[2]
        msg.fields["options"] = [
            struct.unpack_from("<I", data, 3 + i * 4)[0]
            for i in range(data[2])
            if 3 + i * 4 + 4 <= len(data)
        ]
    if t == MSG_SELECT_CHAIN and len(data) >= 12:
        msg.fields["count"] = data[2]
        msg.fields["special_count"] = data[3]
        msg.fields["hint_timing"] = struct.unpack_from("<I", data, 4)[0]
        msg.fields["opponent_hint_timing"] = struct.unpack_from("<I", data, 8)[0]
        off = 12
        chains = []
        for _ in range(msg.fields["count"]):
            if off + 14 > len(data):
                break
            chains.append({
                "description_type": data[off],
                "forced": bool(data[off + 1]),
                "code": struct.unpack_from("<I", data, off + 2)[0],
                "location": struct.unpack_from("<I", data, off + 6)[0],
                "description": struct.unpack_from("<I", data, off + 10)[0],
            })
            off += 14
        msg.fields["chains"] = chains
        msg.fields["forced"] = any(chain["forced"] for chain in chains)
    if t == MSG_SELECT_CARD and len(data) >= 6:
        msg.fields.update({
            "cancelable": bool(data[2]),
            "min": data[3],
            "max": data[4],
            "count": data[5],
        })
        off = 6
        msg.fields["cards"] = []
        for _ in range(msg.fields["count"]):
            if off + 8 > len(data):
                break
            msg.fields["cards"].append({
                "code": struct.unpack_from("<I", data, off)[0],
                "location": struct.unpack_from("<I", data, off + 4)[0],
            })
            off += 8
    if t == MSG_SELECT_UNSELECT_CARD and len(data) >= 7:
        msg.fields.update({
            "finishable": bool(data[2]),
            "cancelable": bool(data[3]),
            "min": data[4],
            "max": data[5],
            "count": data[6],
        })
        off = 7
        for field_name in ("cards", "unselect_cards"):
            count = msg.fields["count"] if field_name == "cards" else (
                data[off] if off < len(data) else 0)
            if field_name == "unselect_cards" and off < len(data):
                off += 1
            cards = []
            for _ in range(count):
                if off + 8 > len(data):
                    break
                cards.append({
                    "code": struct.unpack_from("<I", data, off)[0],
                    "location": struct.unpack_from("<I", data, off + 4)[0],
                })
                off += 8
            msg.fields[field_name] = cards
        msg.fields["unselect_count"] = len(msg.fields["unselect_cards"])
    if t == MSG_SELECT_TRIBUTE and len(data) >= 6:
        msg.fields.update({
            "cancelable": bool(data[2]),
            "min": data[3],
            "max": data[4],
            "count": data[5],
        })
        off = 6
        msg.fields["cards"] = []
        for _ in range(msg.fields["count"]):
            if off + 8 > len(data):
                break
            msg.fields["cards"].append({
                "code": struct.unpack_from("<I", data, off)[0],
                "controller": data[off + 4],
                "location": data[off + 5],
                "sequence": data[off + 6],
                "release_param": data[off + 7],
            })
            off += 8
    if t == MSG_SELECT_SUM and len(data) >= 12:
        msg.fields["mode"] = data[1]
        msg.fields["player"] = data[2]
        msg.fields["acc"] = struct.unpack_from("<I", data, 3)[0]
        msg.fields["min"] = data[7]
        msg.fields["max"] = data[8]
        msg.fields["must_count"] = data[9]
        off = 10
        for field_name, count in (("must_cards", msg.fields["must_count"]),):
            msg.fields[field_name] = []
            for _ in range(count):
                if off + 11 > len(data):
                    break
                msg.fields[field_name].append({
                    "code": struct.unpack_from("<I", data, off)[0],
                    "controller": data[off + 4],
                    "location": data[off + 5],
                    "sequence": data[off + 6],
                    "sum_param": struct.unpack_from("<I", data, off + 7)[0],
                })
                off += 11
        if off < len(data):
            msg.fields["count"] = data[off]
            off += 1
            msg.fields["cards"] = []
            for _ in range(msg.fields["count"]):
                if off + 11 > len(data):
                    break
                msg.fields["cards"].append({
                    "code": struct.unpack_from("<I", data, off)[0],
                    "controller": data[off + 4],
                    "location": data[off + 5],
                    "sequence": data[off + 6],
                    "sum_param": struct.unpack_from("<I", data, off + 7)[0],
                })
                off += 11
    if t == MSG_SELECT_PLACE or t == MSG_SELECT_DISFIELD:
        if len(data) >= 7:
            msg.fields["count"] = data[2]
            msg.fields["unavailable"] = struct.unpack_from("<I", data, 3)[0]
    if t == MSG_SELECT_POSITION and len(data) >= 7:
        msg.fields["code"] = struct.unpack_from("<I", data, 2)[0]
        msg.fields["positions"] = data[6] & 0xF
    if t == MSG_SELECT_COUNTER and len(data) >= 7:
        msg.fields["counter_type"] = struct.unpack_from("<H", data, 2)[0]
        msg.fields["required"] = struct.unpack_from("<H", data, 4)[0]
        msg.fields["count"] = data[6]
        off = 7
        msg.fields["cards"] = []
        for _ in range(msg.fields["count"]):
            if off + 9 > len(data):
                break
            msg.fields["cards"].append({
                "code": struct.unpack_from("<I", data, off)[0],
                "controller": data[off + 4],
                "location": data[off + 5],
                "sequence": data[off + 6],
                "amount": struct.unpack_from("<H", data, off + 7)[0],
            })
            off += 9
    if t == MSG_SORT_CARD and len(data) >= 3:
        msg.fields["count"] = data[2]
    if t in (MSG_ANNOUNCE_ATTRIB, MSG_ANNOUNCE_RACE) and len(data) >= 7:
        msg.fields["count"] = data[2]
        msg.fields["available"] = struct.unpack_from("<I", data, 3)[0]
    if t in (MSG_ANNOUNCE_CARD, MSG_ANNOUNCE_NUMBER) and len(data) >= 3:
        msg.fields["count"] = data[2]
        msg.fields["options"] = [
            struct.unpack_from("<I", data, 3 + i * 4)[0]
            for i in range(data[2])
            if 3 + i * 4 + 4 <= len(data)
        ]
    return msg


def parse_stream(buf: bytes) -> list[Message]:
    """Split a get_message() buffer into individual messages.

    get_message returns one message per call in this core build, but we
    defensively iterate: each message's length is not self-delimiting, so we
    treat the whole buffer as one message (the common case).
    """
    return [parse_message(buf)] if buf else []


CDB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "ygopro", "cards.cdb"))

_TYPE_NAMES = {
    0x1: "Monster", 0x2: "Spell", 0x4: "Trap",
    0x10: "Normal", 0x20: "Effect", 0x40: "Fusion", 0x80: "Ritual",
    0x100: "TrapMonster", 0x200: "Spirit", 0x400: "Union", 0x800: "Dual",
    0x1000: "Tuner", 0x2000: "Synchro", 0x4000: "Token", 0x800000: "Xyz",
    0x1000000: "Pendulum", 0x2000000: "SpecialSummon", 0x4000000: "Link",
}


@dataclass(frozen=True)
class CardInfo:
    id: int
    name: str
    type: int
    atk: int
    def_: int
    level: int
    attribute: int
    race: int
    alias: int
    setcode: int
    rule_code: int

    @property
    def is_monster(self) -> bool:
        return bool(self.type & 0x1)

    @property
    def is_extra(self) -> bool:
        return bool(self.type & EXTRA_DECK_TYPE_MASK)

    def type_names(self) -> list[str]:
        return [n for bit, n in _TYPE_NAMES.items() if self.type & bit]


class CardDB:
    """Read-only accessor over cards.cdb (SQLite)."""

    def __init__(self, path: str = CDB_PATH):
        self.path = path
        self._cache: dict[int, CardInfo] | None = None

    def load(self) -> dict[int, CardInfo]:
        if self._cache is not None:
            return self._cache
        con = sqlite3.connect(self.path)
        con.text_factory = lambda b: b.decode("utf-8", errors="replace")
        rows = con.execute(
            "SELECT d.id, t.name, d.type, d.atk, d.def, d.level, d.attribute, "
            "d.race, d.alias, d.setcode "
            "FROM datas d JOIN texts t ON t.id = d.id"
        ).fetchall()
        con.close()
        aliases = {}
        rule_codes = {}
        types = {row[0]: row[2] for row in rows}
        for row in rows:
            code, card_type, alias = row[0], row[2], row[8]
            is_alternative_art = (
                alias and alias < code + 20 and code < alias + 20)
            if code == 5405695:
                aliases[code] = 0
                rule_codes[code] = alias
            elif alias and not card_type & 0x4000 and not is_alternative_art:
                aliases[code] = 0
                rule_codes[code] = alias
            else:
                aliases[code] = alias
                rule_codes[code] = 0
        for code, alias in aliases.items():
            if alias and not types[code] & 0x4000 and not rule_codes[code]:
                rule_codes[code] = rule_codes.get(alias, 0)
        self._cache = {
            r[0]: CardInfo(id=r[0], name=r[1], type=r[2], atk=r[3], def_=r[4],
                           level=r[5], attribute=r[6], race=r[7],
                           alias=aliases[r[0]], setcode=r[9],
                           rule_code=rule_codes[r[0]])
            for r in rows
        }
        return self._cache

    def get(self, cid: int) -> CardInfo | None:
        return self.load().get(cid)

    def monsters(self) -> list[CardInfo]:
        return [c for c in self.load().values() if c.is_monster]

