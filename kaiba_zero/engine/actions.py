"""Discrete action space for prompt responses.

Map interactive prompts to discrete action IDs and expose candidate details
for policy scoring. The core still validates every response and rejects
invalid choices with MSG_RETRY.
"""
from __future__ import annotations

import struct
from typing import Callable, TypeAlias

from .ocgcore import (MSG_SELECT_BATTLECMD, MSG_SELECT_CARD, MSG_SELECT_CHAIN,
                      MSG_SELECT_DISFIELD, MSG_SELECT_IDLECMD, MSG_SELECT_PLACE,
                      MSG_SELECT_SUM, MSG_SELECT_UNSELECT_CARD, MSG_SORT_CARD,
                      MSG_SELECT_EFFECTYN, MSG_SELECT_YESNO, MSG_SELECT_OPTION,
                      MSG_SELECT_POSITION, MSG_ANNOUNCE_CARD, MSG_SELECT_TRIBUTE,
                      MSG_SELECT_COUNTER, MSG_ANNOUNCE_ATTRIB, MSG_ANNOUNCE_RACE,
                      MSG_ANNOUNCE_NUMBER)
from .protocol import CardDB, PROMPT_TYPES, CardInfo, Message
from .ocgcore import OCGCore

MAX_PROMPT_CANDIDATES = 64
MAX_SELECT_SUM_SEARCH_STATES = 100_000
MAX_STRUCTURED_ACTIONS = 4096
ACTION_FEATURE_DIM = 16

Action: TypeAlias = int | tuple[int, ...]

# Cache for declarable cards keyed by announcement predicate opcodes tuple.
# Avoids re-scanning all 15,250 cards for every MSG_ANNOUNCE_CARD prompt.
_ANNOUNCE_CACHE: dict[tuple[int, ...], list[CardInfo]] = {}


class ActionSelection(tuple):
    """A structured prefix or completed allocation, kept out of fixed logits.

    Card selections retain their total amount as tuple metadata so completion
    remains a distinct policy choice. Persisted and replayed complete subsets
    are plain tuples and remain accepted by ``response_for_action``.
    """

    def __new__(cls, values, features: list[float], count: int | None = None):
        instance = super().__new__(cls, values)
        instance.features = features
        instance.count = len(instance) if count is None else count
        return instance

    def __reduce__(self):
        return (type(self), (tuple(self), list(self.features), self.count))


def _subset_prefixes(msg: Message, prefix: tuple[int, ...] = ()) -> list[Action]:
    count = len(msg.fields.get("cards", []))
    minimum = msg.fields.get("min", 0)
    maximum = msg.fields.get("max", minimum)
    if minimum < 0 or maximum < minimum or maximum > count:
        raise ValueError(f"invalid card-selection bounds: {minimum}..{maximum}")
    if (len(set(prefix)) != len(prefix)
            or any(not 0 <= index < count for index in prefix)):
        raise ValueError(f"invalid card-selection prefix: {prefix!r}")
    if len(prefix) > maximum:
        raise ValueError(f"card-selection prefix exceeds maximum {maximum}")

    actions: list[Action] = [
        ActionSelection(
            (*prefix, index),
            [float(index == card) for card in range(min(count, 12))],
            count=maximum,
        )
        for index in range(count)
        if index not in prefix and len(prefix) < maximum
    ]
    if minimum <= len(prefix) <= maximum:
        # The count distinguishes completing a prefix from choosing the next
        # card with the same index. Tuple values alone cannot represent both.
        actions.insert(0, ActionSelection(
            prefix, [0.0] * min(count, 12), count=len(prefix)))
    if not prefix and msg.fields.get("cancelable", False):
        actions.append(-1)
    return actions


def _counter_suffix_reachable(
    cards: list[dict], index: int, remaining: int
) -> tuple[bool, ...]:
    reachable = [False] * (remaining + 1)
    reachable[0] = True
    for card in cards[index:]:
        amount = card["amount"]
        if amount < 0:
            raise ValueError("counter amount cannot be negative")
        following = [False] * (remaining + 1)
        for total, possible in enumerate(reachable):
            if not possible:
                continue
            for removed in range(min(amount, remaining - total) + 1):
                following[total + removed] = True
        reachable = following
    return tuple(reachable)


def _counter_prefixes(
    msg: Message, prefix: tuple[int, ...] = ()
) -> list[Action]:
    cards = msg.fields.get("cards", [])
    required = msg.fields.get("required", 0)
    if required < 0:
        raise ValueError("counter requirement cannot be negative")
    if len(prefix) > len(cards):
        raise ValueError(f"invalid counter-allocation prefix: {prefix!r}")
    if any(value < 0 for value in prefix):
        raise ValueError("counter allocation values cannot be negative")
    if any(value > card["amount"] for value, card in zip(prefix, cards)):
        raise ValueError("counter-allocation prefix exceeds a card's available amount")
    allocated = sum(prefix)
    if allocated > required:
        raise ValueError("counter-allocation prefix exceeds the required total")
    if len(prefix) == len(cards):
        return []
    following = _counter_suffix_reachable(
        cards, len(prefix) + 1, required - allocated)
    return [
        ActionSelection((*prefix, value), [], count=len(cards))
        for value in range(
            min(cards[len(prefix)]["amount"], required - allocated) + 1)
        if following[required - allocated - value]
    ]


def _counter_actions(msg: Message) -> list[Action]:
    """Enumerate small allocations for compatible search/distillation APIs."""
    actions: list[Action] = []

    def visit(prefix: tuple[int, ...]) -> None:
        if len(actions) > MAX_STRUCTURED_ACTIONS:
            raise NotImplementedError(
                f"counter search exceeds {MAX_STRUCTURED_ACTIONS} complete "
                "allocations; use compositional_prefixes for policy choices")
        if len(prefix) == len(msg.fields.get("cards", [])):
            actions.append(ActionSelection(prefix, []))
            return
        for action in _counter_prefixes(msg, prefix):
            visit(tuple(action))

    visit(())
    return actions


_ANNOUNCE_CARD_DB = CardDB()
_ANNOUNCE_SECOND_CODES = {
    78734254, 13857930, 1784686, 11082056, 46232525,
}
_ANNOUNCE_OPCODES = {
    "add": 0x40000000,
    "sub": 0x40000001,
    "mul": 0x40000002,
    "div": 0x40000003,
    "and": 0x40000004,
    "or": 0x40000005,
    "neg": 0x40000006,
    "not": 0x40000007,
    "iscode": 0x40000100,
    "issetcard": 0x40000101,
    "istype": 0x40000102,
    "israce": 0x40000103,
    "isattribute": 0x40000104,
}
_ANNOUNCE_BINARY_OPS = {
    _ANNOUNCE_OPCODES[name] for name in ("add", "sub", "mul", "div", "and", "or")
}
_ANNOUNCE_UNARY_OPS = {
    _ANNOUNCE_OPCODES[name] for name in ("neg", "not")
}
_ANNOUNCE_PREDICATE_OPS = {
    _ANNOUNCE_OPCODES[name]
    for name in ("iscode", "issetcard", "istype", "israce", "isattribute")
}


def _int32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value if value < 0x80000000 else value - 0x100000000


def _bounded_feature(value: int, scale: float) -> float:
    return max(-1.0, min(1.0, float(value) / scale))


def _card_has_setcode(card: CardInfo, value: int) -> bool:
    set_type = value & 0x0FFF
    set_subtype = value & 0xF000
    for shift in range(0, 64, 16):
        setcode = (card.setcode >> shift) & 0xFFFF
        if not setcode:
            break
        if ((setcode & 0x0FFF) == set_type
                and (setcode & set_subtype) == set_subtype):
            return True
    return False


def _is_declarable(card: CardInfo, opcodes: list[int]) -> bool:
    if card.alias:
        return False

    stack: list[int] = []
    for opcode in opcodes:
        if opcode in _ANNOUNCE_BINARY_OPS:
            if len(stack) < 2:
                raise ValueError("malformed card-announcement predicate")
            rhs, lhs = stack.pop(), stack.pop()
            if opcode == _ANNOUNCE_OPCODES["add"]:
                result = lhs + rhs
            elif opcode == _ANNOUNCE_OPCODES["sub"]:
                result = lhs - rhs
            elif opcode == _ANNOUNCE_OPCODES["mul"]:
                result = lhs * rhs
            elif opcode == _ANNOUNCE_OPCODES["div"]:
                result = (abs(lhs) // abs(rhs) * (-1 if (lhs < 0) != (rhs < 0) else 1)
                          if rhs else 0)
            elif opcode == _ANNOUNCE_OPCODES["and"]:
                result = int(bool(lhs) and bool(rhs))
            else:
                result = int(bool(lhs) or bool(rhs))
            stack.append(_int32(result))
        elif opcode in _ANNOUNCE_UNARY_OPS:
            if not stack:
                raise ValueError("malformed card-announcement predicate")
            value = stack.pop()
            stack.append(_int32(-value if opcode == _ANNOUNCE_OPCODES["neg"]
                                 else int(not value)))
        elif opcode in _ANNOUNCE_PREDICATE_OPS:
            if not stack:
                raise ValueError("malformed card-announcement predicate")
            value = stack.pop() & 0xFFFFFFFF
            if opcode == _ANNOUNCE_OPCODES["iscode"]:
                result = card.id == value
            elif opcode == _ANNOUNCE_OPCODES["issetcard"]:
                result = _card_has_setcode(card, value)
            elif opcode == _ANNOUNCE_OPCODES["istype"]:
                result = bool(card.type & value)
            elif opcode == _ANNOUNCE_OPCODES["israce"]:
                result = bool(card.race & value)
            else:
                result = bool(card.attribute & value)
            stack.append(int(result))
        else:
            stack.append(_int32(opcode))

    if len(stack) != 1 or not stack[-1]:
        return False
    if (card.id not in _ANNOUNCE_SECOND_CODES
            and (card.rule_code or card.type & 0x4000)):
        return False
    return True


def _card_announcement_candidates(msg: Message) -> list[CardInfo]:
    cached = msg.fields.get("_declarable_cards")
    if cached is not None:
        return cached

    opcodes = msg.fields.get("options", [])
    if msg.fields.get("count", 0) != len(opcodes):
        raise ValueError("card-announcement prompt has incomplete predicate data")

    cache_key = tuple(opcodes)
    cached = _ANNOUNCE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cards = sorted(
        (card for card in _ANNOUNCE_CARD_DB.load().values()
         if _is_declarable(card, opcodes)),
        key=lambda card: card.id,
    )
    if not cards:
        raise ValueError("card-announcement predicate matched no database cards")

    _ANNOUNCE_CACHE[cache_key] = cards
    msg.fields["_declarable_cards"] = cards
    return cards


def _indexed_actions(count: int) -> list[int]:
    if count > MAX_PROMPT_CANDIDATES:
        raise NotImplementedError(
            f"prompt has {count} candidates; maximum is {MAX_PROMPT_CANDIDATES}")
    return list(range(count))


def _sum_values(card: dict) -> tuple[int, ...]:
    packed = card.get("sum_param", 0)
    low = packed & 0xFFFF
    high = (packed >> 16) & 0xFFFF
    if high > 0 and high != low:
        return low, high
    return (low,)


def _sum_bounds(card: dict) -> tuple[int, int]:
    values = _sum_values(card)
    return min(values), max(values)


def _range_select_sum_selection(
    msg: Message, preferred: int | None
) -> list[int] | None:
    """Find a subset satisfying the core's interval-mode sum check."""
    fields = msg.fields
    cards = fields.get("cards", [])
    must_cards = fields.get("must_cards", [])
    target = fields.get("acc", 0) & 0xFFFF
    if fields.get("count", len(cards)) != len(cards):
        raise ValueError("SelectSum prompt has incomplete candidate data")
    if fields.get("must_count", len(must_cards)) != len(must_cards):
        raise ValueError("SelectSum prompt has incomplete mandatory-card data")
    if preferred is not None and not 0 <= preferred < len(cards):
        raise ValueError(f"invalid SelectSum candidate index: {preferred}")

    min_sum = 0
    max_sum = 0
    min_value = None
    for card in must_cards:
        lower, upper = _sum_bounds(card)
        min_sum += lower
        max_sum += upper
        min_value = lower if min_value is None else min(min_value, lower)
    if preferred is None:
        if (max_sum >= target
                and (min_value is None or min_sum - min_value < target)):
            return []
        return None

    order = [index for index in range(len(cards)) if index != preferred]
    lower, upper = _sum_bounds(cards[preferred])
    min_sum += lower
    max_sum += upper
    min_value = lower if min_value is None else min(min_value, lower)

    suffix_max = [0] * (len(order) + 1)
    for index in range(len(order) - 1, -1, -1):
        suffix_max[index] = (
            suffix_max[index + 1] + _sum_bounds(cards[order[index]])[1])

    visited = 0
    cache: dict[tuple[int, int, int, int | None], tuple[int, ...] | None] = {}

    def search(
        index: int, selected_min: int, selected_max: int, smallest: int | None
    ) -> tuple[int, ...] | None:
        nonlocal visited
        key = (index, selected_min, selected_max, smallest)
        if key in cache:
            return cache[key]
        visited += 1
        if visited > MAX_SELECT_SUM_SEARCH_STATES:
            raise NotImplementedError(
                "range-based SelectSum search exceeded its state budget")

        # The core checks sum_min - smallest_min < target <= sum_max.
        if (selected_max >= target
                and (smallest is None or selected_min - smallest < target)):
            cache[key] = ()
            return ()
        if smallest is not None and selected_min - smallest >= target:
            cache[key] = None
            return None
        if selected_max + suffix_max[index] < target or index == len(order):
            cache[key] = None
            return None

        card_index = order[index]
        lower, upper = _sum_bounds(cards[card_index])
        next_smallest = (
            lower if smallest is None else min(smallest, lower))
        included = search(
            index + 1, selected_min + lower, selected_max + upper,
            next_smallest)
        if included is not None:
            result = (card_index,) + included
            cache[key] = result
            return result
        result = search(index + 1, selected_min, selected_max, smallest)
        cache[key] = result
        return result

    additional = search(0, min_sum, max_sum, min_value)
    if additional is None:
        return None
    return ([preferred] if preferred is not None else []) + list(additional)


def _select_sum_selection(msg: Message, preferred: int | None) -> list[int] | None:
    """Find an exact-sum subset that includes the preferred candidate."""
    fields = msg.fields
    cards = fields.get("cards", [])
    must_cards = fields.get("must_cards", [])
    target = fields.get("acc", 0) & 0xFFFF
    minimum = fields.get("min", 0)
    maximum = fields.get("max", 0)

    if maximum == 0:
        return _range_select_sum_selection(msg, preferred)
    if minimum > maximum:
        raise ValueError(f"invalid SelectSum bounds: {minimum}..{maximum}")
    if fields.get("count", len(cards)) != len(cards):
        raise ValueError("SelectSum prompt has incomplete candidate data")
    if fields.get("must_count", len(must_cards)) != len(must_cards):
        raise ValueError("SelectSum prompt has incomplete mandatory-card data")

    candidate_count = len(cards)
    maximum = min(maximum, candidate_count)
    if minimum > maximum:
        return None
    if preferred is None:
        mandatory_sums = 1
        sum_mask = (1 << (target + 1)) - 1
        for card in must_cards:
            shifted = 0
            for value in _sum_values(card):
                if value <= target:
                    shifted |= mandatory_sums << value
            mandatory_sums = shifted & sum_mask
        return [] if minimum == 0 and mandatory_sums & (1 << target) else None
    if not 0 <= preferred < candidate_count:
        raise ValueError(f"invalid SelectSum candidate index: {preferred}")

    order = [preferred] + [
        index for index in range(candidate_count) if index != preferred
    ]
    sum_mask = (1 << (target + 1)) - 1
    mandatory_sums = 1
    for card in must_cards:
        shifted = 0
        for value in _sum_values(card):
            if value <= target:
                shifted |= mandatory_sums << value
        mandatory_sums = shifted & sum_mask

    max_selected = min(maximum, candidate_count)
    suffix: list[list[int]] = [
        [0] * (max_selected + 1) for _ in range(candidate_count + 1)
    ]
    suffix[candidate_count][0] = mandatory_sums
    for index in range(candidate_count - 1, -1, -1):
        values = _sum_values(cards[order[index]])
        for count in range(min(max_selected, candidate_count - index) + 1):
            reachable = suffix[index + 1][count]
            if count:
                following = suffix[index + 1][count - 1]
                for value in values:
                    if value <= target:
                        reachable |= following << value
            suffix[index][count] = reachable & sum_mask

    def has_sum(mask: int, value: int) -> bool:
        return value >= 0 and bool(mask & (1 << value))

    for selected_count in range(minimum, max_selected + 1):
        if not has_sum(suffix[0][selected_count], target):
            continue
        if selected_count == 0:
            continue

        selected = []
        remaining_sum = target
        remaining_count = selected_count
        valid = True
        for index, card_index in enumerate(order):
            values = _sum_values(cards[card_index])
            if remaining_count:
                following = suffix[index + 1][remaining_count - 1]
                choice = next(
                    (value for value in values
                     if has_sum(following, remaining_sum - value)),
                    None,
                )
                if choice is not None:
                    selected.append(card_index)
                    remaining_sum -= choice
                    remaining_count -= 1
                    continue
            if index == 0:
                valid = False
                break
            if not has_sum(suffix[index + 1][remaining_count], remaining_sum):
                valid = False
                break
        if valid and has_sum(mandatory_sums, remaining_sum):
            return selected
    return None


def _sum_card_mask(mask: int, card: dict, target: int) -> int:
    following = 0
    for value in _sum_values(card):
        if value <= target:
            following |= mask << value
    return following & ((1 << (target + 1)) - 1)


def _sum_masks_reach_target(left: int, right: int, target: int) -> bool:
    bits, other = (left, right) if left.bit_count() <= right.bit_count() else (
        right, left)
    while bits:
        bit = bits & -bits
        value = bit.bit_length() - 1
        remainder = target - value
        if remainder >= 0 and other & (1 << remainder):
            return True
        bits ^= bit
    return False


def _select_sum_prefixes(
    msg: Message, prefix: tuple[int, ...] = ()
) -> list[Action]:
    """Return exact-sum prefixes that can still satisfy the core prompt."""
    fields = msg.fields
    cards = fields.get("cards", [])
    must_cards = fields.get("must_cards", [])
    target = fields.get("acc", 0) & 0xFFFF
    minimum = fields.get("min", 0)
    maximum = fields.get("max", 0)
    candidate_count = len(cards)

    if maximum == 0:
        return []
    if minimum < 0 or minimum > maximum:
        raise ValueError(f"invalid SelectSum bounds: {minimum}..{maximum}")
    if fields.get("count", candidate_count) != candidate_count:
        raise ValueError("SelectSum prompt has incomplete candidate data")
    if fields.get("must_count", len(must_cards)) != len(must_cards):
        raise ValueError("SelectSum prompt has incomplete mandatory-card data")
    _indexed_actions(candidate_count)

    maximum = min(maximum, candidate_count)
    if minimum > maximum:
        return []
    if (len(set(prefix)) != len(prefix)
            or tuple(sorted(prefix)) != prefix
            or any(not 0 <= index < candidate_count for index in prefix)):
        raise ValueError(f"invalid SelectSum prefix: {prefix!r}")
    if len(prefix) > maximum:
        raise ValueError(f"SelectSum prefix exceeds maximum {maximum}")

    sum_mask = (1 << (target + 1)) - 1
    mandatory_sums = 1
    for card in must_cards:
        mandatory_sums = _sum_card_mask(mandatory_sums, card, target)
    prefix_sums = mandatory_sums
    for index in prefix:
        prefix_sums = _sum_card_mask(prefix_sums, cards[index], target)

    suffix = [[0] * (maximum + 1) for _ in range(candidate_count + 1)]
    suffix[candidate_count][0] = 1
    for index in range(candidate_count - 1, -1, -1):
        values = _sum_values(cards[index])
        for count in range(maximum + 1):
            reachable = suffix[index + 1][count]
            if count:
                following = suffix[index + 1][count - 1]
                for value in values:
                    if value <= target:
                        reachable |= following << value
            suffix[index][count] = reachable & sum_mask

    def can_complete(sums: int, selected_count: int,
                     following_index: int) -> bool:
        minimum_more = max(0, minimum - selected_count)
        maximum_more = min(
            maximum - selected_count, candidate_count - following_index)
        return any(
            _sum_masks_reach_target(sums, suffix[following_index][count], target)
            for count in range(minimum_more, maximum_more + 1)
        )

    actions: list[Action] = []
    if (len(prefix) >= minimum
            and prefix_sums & (1 << target)):
        if prefix:
            actions.append(ActionSelection(prefix, [], count=len(prefix)))
        elif minimum == 0:
            actions.append(-1)

    start = prefix[-1] + 1 if prefix else 0
    for index in range(start, candidate_count):
        next_sums = _sum_card_mask(prefix_sums, cards[index], target)
        selected_count = len(prefix) + 1
        if not can_complete(next_sums, selected_count, index + 1):
            continue
        next_prefix = (*prefix, index)
        completion_count = (
            len(next_prefix) if len(next_prefix) == maximum else maximum)
        actions.append(ActionSelection(
            next_prefix, [], count=completion_count))
    return actions


def _idlecmd_options(raw: bytes, phase: int | None = None) -> list[int]:
    """IDLECMD choices actually offered by OCGCore."""
    opts = []
    counts = []
    off = 2
    for command_type in range(6):
        count = raw[off] if off < len(raw) else 0
        counts.append(count)
        off += 1 + count * (11 if command_type == 5 else 7)
    for ctype, count in enumerate(counts):
        if count > MAX_PROMPT_CANDIDATES:
            raise NotImplementedError(
                f"idle command has {count} candidates; maximum is "
                f"{MAX_PROMPT_CANDIDATES}")
        opts.extend(8 + ctype * 64 + i for i in range(count))
    flags = raw[off:off + 3] if off + 3 <= len(raw) else b"\x00\x00\x00"
    if len(flags) >= 1 and flags[0] and phase in (None, 4):
        opts.append(6)  # to battle phase
    if len(flags) >= 2 and flags[1]:
        opts.append(7)  # end phase
    # Shuffling is optional and does not advance the phase; offering it to a
    # policy creates a valid but potentially unbounded action loop.
    return opts or [7]


def _battlecmd_options(raw: bytes) -> list[int]:
    """BATTLECMD ctypes actually offered.

    Layout: [0x0a, player, activatable_count, count*11 bytes,
             attackable_count, count*8 bytes,
             to_m2, to_ep].
    """
    opts = []
    off = 2
    c = raw[off] if off < len(raw) else 0
    if c > MAX_PROMPT_CANDIDATES:
        raise NotImplementedError(
            f"battle activation has {c} candidates; maximum is "
            f"{MAX_PROMPT_CANDIDATES}")
    opts.extend(8 + i for i in range(c))
    off += 1 + c * 11
    c = raw[off] if off < len(raw) else 0
    if c > MAX_PROMPT_CANDIDATES:
        raise NotImplementedError(
            f"attack command has {c} candidates; maximum is "
            f"{MAX_PROMPT_CANDIDATES}")
    opts.extend(8 + 64 + i for i in range(c))
    off += 1 + c * 8
    flags = raw[off:off + 2] if off + 2 <= len(raw) else b"\x00\x00"
    if len(flags) >= 1 and flags[0]:
        opts.append(2)  # to M2
    if len(flags) >= 2 and flags[1]:
        opts.append(3)  # to EP
    return opts or [3]


def compositional_prefixes(
    msg: Message, action: Action | None = None
) -> list[Action]:
    """Return the next legally completable components of a structured action.

    ``None`` starts a selection. Every returned tuple extends the supplied
    prefix, except an ``ActionSelection`` whose metadata says it completes the
    selection. No complete-subset enumeration or exponential action cap is
    needed.
    """
    if msg.type in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE):
        if action is None:
            return _subset_prefixes(msg)
        if isinstance(action, ActionSelection):
            if action.count == len(action):
                return []
            return _subset_prefixes(msg, tuple(action))
        if isinstance(action, tuple):
            return _subset_prefixes(msg, action)
        if action == -1 and not msg.fields.get("cancelable", False):
            raise ValueError("card selection was not cancelable")
        return []
    if msg.type == MSG_SELECT_SUM and msg.fields.get("max", 0) != 0:
        if action is None:
            return _select_sum_prefixes(msg)
        if isinstance(action, ActionSelection) and action.count == len(action):
            return []
        if isinstance(action, tuple):
            return _select_sum_prefixes(msg, action)
        return []
    if msg.type == MSG_SELECT_COUNTER:
        if action is None:
            return _counter_prefixes(msg)
        if isinstance(action, tuple):
            return _counter_prefixes(msg, action)
        raise ValueError("counter selections require a tuple prefix")
    return [] if action is not None else legal_actions(None, msg)


def complete_compositional_action(
    msg: Message,
    chooser: Callable[[list[Action]], Action] | None = None,
) -> Action:
    """Construct one complete structured action without enumerating alternatives.

    The returned action is a plain tuple so it can be passed directly to
    ``response_for_action`` and persisted using the existing action format.
    """
    prefix: tuple[int, ...] | None = None
    chooser = chooser or (lambda candidates: candidates[0])
    for _ in range(len(msg.fields.get("cards", [])) + 1):
        legal = compositional_prefixes(msg, prefix)
        if not legal:
            break
        candidate = chooser(legal)
        if not isinstance(candidate, ActionSelection):
            if candidate == -1 and (
                    msg.fields.get("cancelable", False)
                    or msg.type == MSG_SELECT_SUM):
                return -1
            raise ValueError(f"no legal action mapping for engine prompt {msg.name}")
        prefix = tuple(candidate)
        if (msg.type == MSG_SELECT_COUNTER
                and len(prefix) == len(msg.fields.get("cards", []))):
            return prefix
        if (msg.type in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE)
                or (msg.type == MSG_SELECT_SUM
                    and msg.fields.get("max", 0) != 0)):
            if candidate.count == len(candidate):
                return prefix
    raise ValueError(f"no legal action mapping for engine prompt {msg.name}")


def _complete_compositional_prefix(msg: Message, prefix: Action) -> Action:
    """Complete a bounded structured prefix without enumerating alternatives."""
    if not isinstance(prefix, ActionSelection):
        if prefix == -1 and msg.fields.get("cancelable", False):
            return -1
        raise ValueError(f"invalid structured prefix for engine prompt {msg.name}")

    current = prefix
    for _ in range(len(msg.fields.get("cards", [])) + 1):
        if msg.type == MSG_SELECT_COUNTER:
            if len(current) == len(msg.fields.get("cards", [])):
                return tuple(current)
        elif current.count == len(current):
            return tuple(current)
        legal = compositional_prefixes(msg, current)
        if not legal:
            break
        candidate = legal[0]
        if not isinstance(candidate, ActionSelection):
            if candidate == -1 and msg.fields.get("cancelable", False):
                return -1
            break
        current = candidate
    raise ValueError(f"no legal action mapping for engine prompt {msg.name}")


def bounded_complete_actions(msg: Message) -> list[Action]:
    """Return a bounded set of complete actions for compatibility consumers.

    Structured prompts use each legally completable first component and then
    complete it with the first legal continuation. This preserves the plain
    tuple action format without enumerating every complete subset or counter
    allocation. Scalar prompts retain the complete legal-action behavior.
    """
    structured = (
        msg.type == MSG_SELECT_COUNTER
        or msg.type in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE)
        or (msg.type == MSG_SELECT_SUM and msg.fields.get("max", 0) != 0)
    )
    if not structured:
        return legal_actions(None, msg)

    actions: list[Action] = []
    seen: set[Action] = set()
    for prefix in compositional_prefixes(msg):
        action = _complete_compositional_prefix(msg, prefix)
        if action not in seen:
            seen.add(action)
            actions.append(action)
    if not actions:
        raise ValueError(f"no legal action mapping for engine prompt {msg.name}")
    return actions


def compositional_action_path(msg: Message, action: Action) -> list[Action]:
    """Validate an action and return its bounded sequence of policy choices."""
    structured = (
        msg.type == MSG_SELECT_COUNTER
        or (msg.type in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE)
            and isinstance(action, tuple))
    )
    if msg.type == MSG_SELECT_SUM and msg.fields.get("max", 0) != 0:
        structured = isinstance(action, tuple)
        if not structured:
            if action in legal_actions(None, msg):
                return [action]
            raise ValueError(f"action {action!r} was not offered by the core")
    if not structured:
        if action in compositional_prefixes(msg):
            return [action]
        raise ValueError(f"action {action!r} was not offered by the core")
    if not isinstance(action, tuple):
        raise ValueError(f"{msg.name} requires a structured tuple action")

    prefix: ActionSelection | None = None
    path: list[Action] = []
    for _ in range(len(msg.fields.get("cards", [])) + 1):
        legal = compositional_prefixes(msg, prefix)
        matches = []
        for index, candidate in enumerate(legal):
            if not isinstance(candidate, ActionSelection):
                continue
            if msg.type == MSG_SELECT_COUNTER:
                matches_path = tuple(candidate) == action[:len(candidate)]
                if len(candidate) == len(msg.fields.get("cards", [])):
                    matches_path = tuple(candidate) == action
            elif candidate.count == len(candidate):
                matches_path = tuple(candidate) == tuple(action)
            else:
                matches_path = (
                    len(action) >= len(candidate)
                    and tuple(candidate) == tuple(action[:len(candidate)])
                )
            if matches_path:
                matches.append(index)
        if len(matches) != 1:
            raise ValueError(f"action {action!r} was not offered by the core")
        prefix = legal[matches[0]]
        path.append(prefix)
        if prefix.count == len(prefix):
            return path
    raise ValueError(f"action {action!r} was not offered by the core")


def legal_actions(core: OCGCore, msg: Message) -> list[Action]:
    """Legal scalar choices or complete selections for logging and replay.

    Interactive policies use ``compositional_prefixes`` for card, counter,
    and exact-sum prompts instead of enumerating complete action lists.
    """
    if not msg.is_prompt:
        return []
    t = msg.type
    if t in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE):
        actions: list[Action] = []

        def complete(prefix: tuple[int, ...]) -> None:
            if len(actions) >= MAX_STRUCTURED_ACTIONS:
                return
            for action in _subset_prefixes(msg, prefix):
                if isinstance(action, ActionSelection):
                    if action.count == len(action):
                        actions.append(action)
                    elif len(actions) < MAX_STRUCTURED_ACTIONS:
                        complete(tuple(action))
                else:
                    actions.append(action)
                if len(actions) >= MAX_STRUCTURED_ACTIONS:
                    return

        complete(())
        return actions
    if t == MSG_SELECT_COUNTER:
        return _counter_actions(msg)
    if t == MSG_SELECT_IDLECMD:
        # packed response (sel << 16) | ctype; only ctypes actually offered
        return _idlecmd_options(msg.raw, msg.fields.get("phase"))
    if t == MSG_SELECT_BATTLECMD:
        # packed response (sel << 16) | ctype; only ctypes actually offered
        return _battlecmd_options(msg.raw)
    if t == MSG_SELECT_CHAIN:
        count = msg.fields.get("count", 0)
        actions = _indexed_actions(count)
        return actions if msg.fields.get("forced", False) else [-1] + actions
    if t == MSG_SELECT_SUM:
        cards = msg.fields.get("cards", [])
        candidates = _indexed_actions(len(cards))
        actions = [
            index for index in candidates
            if _select_sum_selection(msg, index) is not None
        ]
        if _select_sum_selection(msg, None) is not None:
            actions.append(-1)
        if not actions:
            raise ValueError("SelectSum prompt has no supported legal response")
        return actions
    if t == MSG_SELECT_UNSELECT_CARD:
        if t == MSG_SELECT_UNSELECT_CARD:
            count = (len(msg.fields.get("cards", []))
                     + len(msg.fields.get("unselect_cards", [])))
        else:
            count = msg.fields.get("count", 0)
        actions = _indexed_actions(count)
        if (msg.fields.get("cancelable", False)
                or (t == MSG_SELECT_UNSELECT_CARD
                    and msg.fields.get("finishable", False))):
            actions.append(-1)
        if actions:
            return actions
        return [-1] if msg.fields.get("cancelable", False) else [0]
    if t == MSG_SORT_CARD:
        count = msg.fields.get("count", 0)
        return list(range(min(count, 64))) or [0]
    if t in (MSG_SELECT_PLACE, MSG_SELECT_DISFIELD):
        unavailable = msg.fields.get("unavailable", 0)
        mask = (~unavailable) & 0xFFFFFFFF
        bits = [i for i in range(32) if mask & (1 << i)]
        if not bits:
            raise ValueError("place-selection prompt has no available zones")
        return bits
    if t == MSG_SELECT_POSITION:
        mask = msg.raw[6] & 0xF if len(msg.raw) >= 7 else 0xF
        positions = [b for b in (0x1, 0x2, 0x4, 0x8) if mask & b]
        if not positions:
            raise ValueError("position-selection prompt has no available positions")
        return positions
    if t == MSG_SELECT_OPTION:
        count = msg.raw[2] if len(msg.raw) > 2 else 2
        return list(range(max(1, count)))
    if t in (MSG_ANNOUNCE_ATTRIB, MSG_ANNOUNCE_RACE):
        available = msg.fields.get("available", 0)
        bits = [1 << i for i in range(32) if available & (1 << i)]
        return list(range(min(len(bits), 64))) or [0]
    if t == MSG_ANNOUNCE_NUMBER:
        count = msg.fields.get("count", 0)
        return _indexed_actions(count) or [0]
    if t == MSG_ANNOUNCE_CARD:
        return list(range(len(_card_announcement_candidates(msg))))
    # yesno/effectyn: binary choice
    return [0, 1]


def action_candidate_features(
    msg: Message, legal: list[Action],
) -> dict[Action, list[float]]:
    """Return normalized prompt-option features keyed by legal action."""
    fields = msg.fields
    commands = fields.get("commands", {})
    options = fields.get("options", [])
    feature_map = {}
    for action in legal:
        if isinstance(action, tuple):
            cards = fields.get("cards", [])
            is_counter = msg.type == MSG_SELECT_COUNTER
            if is_counter:
                index = len(action) - 1
                candidate = cards[index] if 0 <= index < len(cards) else {}
                amount = action[-1] if action else 0
                complete = len(action) == len(cards)
            else:
                index = action[-1] if action else -1
                candidate = cards[index] if 0 <= index < len(cards) else {}
                amount = len(action)
                complete = getattr(action, "count", amount) == amount
            concentration = sum(value * value for value in action)
            selected = action if complete else action[:-1]
            selected_features = [
                float(card in selected) for card in range(min(len(cards), 12))
            ] if not is_counter else [0.0] * min(len(cards), 12)
            if complete and not is_counter:
                selected_features = [
                    float(card in action) for card in range(min(len(cards), 12))
                ]
            if is_counter:
                selected_features = [
                    float(value) / 65_535 for value in action[:12]
                ] + [0.0] * max(0, 12 - len(action))
            feature_map[action] = [
                msg.type / 255.0,
                amount / 255.0,
                candidate.get("code", 0) / 100_000_000.0,
                candidate.get("location", 0) / 4_294_967_295.0,
                float(candidate.get("controller", 0)),
                candidate.get("sequence", 0) / 255.0,
                candidate.get("release_param", 0) / 255.0,
                candidate.get("sum_param", 0) / 4_294_967_295.0,
                amount / 65_535.0,
                concentration / (255.0 * 255.0),
                float(complete),
                float(msg.fields.get("max", 0) == amount),
                len(selected_features) / 64.0,
                sum(selected_features) / 64.0,
                sum(value * value for value in selected_features) / 64.0,
                sum(value > 0 for value in selected_features) / 64.0,
            ]
            continue
        candidate = {}
        if msg.type == MSG_ANNOUNCE_CARD:
            cards = _card_announcement_candidates(msg)
            if not 0 <= action < len(cards):
                raise ValueError(f"invalid card-announcement action: {action}")
            card = cards[action]

            feature_map[action] = [
                msg.type / 255.0,
                (action + 1) / max(1, len(cards)),
                _bounded_feature(card.id, 1_000_000_000),
                _bounded_feature(card.type, 0x7FFFFFFF),
                _bounded_feature(card.attribute, 0x7F),
                _bounded_feature(card.race, 0x3FFFFFF),
                _bounded_feature(card.level & 0xFF, 13),
                _bounded_feature(card.atk, 10_000),
                _bounded_feature(card.def_, 10_000),
                _bounded_feature(card.setcode, 0xFFFFFFFFFFFFFFFF),
                _bounded_feature(card.alias, 1_000_000_000),
                _bounded_feature(card.rule_code, 1_000_000_000),
            ] + [0.0] * (ACTION_FEATURE_DIM - 12)
            continue
        if msg.type in (MSG_SELECT_IDLECMD, MSG_SELECT_BATTLECMD):
            if action >= 8:
                command_type, index = divmod(action - 8, 64)
                group = commands.get(command_type, [])
                if index < len(group):
                    candidate = dict(group[index])
                candidate["command_type"] = command_type
            else:
                candidate = {"command_type": action}
        elif msg.type == MSG_SELECT_CHAIN and action >= 0:
            chains = fields.get("chains", [])
            if action < len(chains):
                candidate = chains[action]
        elif msg.type in (
                MSG_SELECT_CARD, MSG_SELECT_TRIBUTE, MSG_SELECT_SUM,
                MSG_SELECT_COUNTER):
            cards = fields.get("cards", [])
            if 0 <= action < len(cards):
                candidate = cards[action]
        elif msg.type == MSG_SELECT_UNSELECT_CARD and action >= 0:
            cards = fields.get("cards", []) + fields.get("unselect_cards", [])
            if action < len(cards):
                candidate = cards[action]
        elif msg.type in (MSG_SELECT_OPTION, MSG_ANNOUNCE_NUMBER):
            if 0 <= action < len(options):
                candidate = {"description": options[action]}
        elif msg.type in (MSG_ANNOUNCE_ATTRIB, MSG_ANNOUNCE_RACE):
            bits = [1 << i for i in range(32)
                    if fields.get("available", 0) & (1 << i)]
            if 0 <= action < len(bits):
                candidate = {"description": bits[action]}
        elif msg.type == MSG_SELECT_POSITION:
            candidate = {"description": action}
        elif msg.type in (MSG_SELECT_PLACE, MSG_SELECT_DISFIELD):
            candidate = {"location": action}
        else:
            candidate = {"description": action}

        feature_map[action] = [
            msg.type / 255.0,
            (action + 1) / 512.0,
            candidate.get("code", 0) / 100_000_000.0,
            candidate.get("location", 0) / 4_294_967_295.0,
            float(candidate.get("controller", 0)),
            candidate.get("sequence", 0) / 255.0,
            candidate.get("release_param", 0) / 255.0,
            candidate.get("sum_param", 0) / 4_294_967_295.0,
            candidate.get("amount", 0) / 65_535.0,
            candidate.get("description", 0) / 4_294_967_295.0,
            candidate.get("command_type", candidate.get("description_type", 0)) / 255.0,
            float(bool(candidate.get("forced", False))),
        ] + [0.0] * (ACTION_FEATURE_DIM - 12)
    return feature_map


def response_for_action(
    core: OCGCore, msg: Message, action: Action,
) -> int | bytes:
    """Convert a legal scalar or structured selection into a core response."""
    t = msg.type
    if isinstance(action, tuple):
        structured_sum = (
            t == MSG_SELECT_SUM and msg.fields.get("max", 0) != 0)
        if (t not in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE, MSG_SELECT_COUNTER)
                and not structured_sum):
            raise ValueError(f"invalid structured action for {msg.name}")
        if any(not isinstance(value, int) or value < 0 for value in action):
            raise ValueError("structured action values must be nonnegative integers")
        compositional_action_path(msg, action)
        if t in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE):
            if len(action) > 255:
                raise ValueError("card selection exceeds the byte-count response limit")
            return bytes([len(action), *action])
        if structured_sum:
            mandatory_count = len(msg.fields.get("must_cards", []))
            response_count = mandatory_count + len(action)
            if response_count > 255:
                raise ValueError("SelectSum selection exceeds the byte-count limit")
            return bytes([
                response_count,
                *([0] * mandatory_count),
                *action,
            ])
        if t == MSG_SELECT_COUNTER:
            if any(not 0 <= value <= 0x7FFF for value in action):
                raise ValueError("counter allocation exceeds the int16 response range")
            return struct.pack("<" + "h" * len(action), *action)
        raise ValueError(f"invalid structured action for {msg.name}")
    if t in (MSG_SELECT_IDLECMD, MSG_SELECT_BATTLECMD):
        if action >= 8:
            ctype, selection = divmod(action - 8, 64)
            return (selection << 16) | ctype
        return (0 << 16) | action  # ctype = action, sel = 0
    if t == MSG_SELECT_CHAIN:
        return action
    if t == MSG_SELECT_TRIBUTE:
        if action == -1 and msg.fields.get("cancelable", False):
            return -1
        raise ValueError(
            "tribute selections require a structured action from legal_actions")
    if t == MSG_SELECT_SUM:
        selection = _select_sum_selection(msg, None if action == -1 else action)
        if selection is None:
            raise ValueError(
                f"SelectSum action {action} has no legal card combination")
        mandatory_count = len(msg.fields.get("must_cards", []))
        response_count = mandatory_count + len(selection)
        return bytes([
            response_count,
            *([0] * mandatory_count),
            *selection,
        ])
    if t == MSG_SELECT_CARD:
        if action == -1 and msg.fields.get("cancelable", False):
            return -1
        raise ValueError(
            "card selections require a structured action from legal_actions")
    if t == MSG_SELECT_UNSELECT_CARD:
        if action == -1 and (msg.fields.get("cancelable", False)
                             or msg.fields.get("finishable", False)):
            return -1
        candidates = msg.fields.get("cards", []) + msg.fields.get("unselect_cards", [])
        if not isinstance(action, int) or not 0 <= action < len(candidates):
            raise ValueError(f"action {action!r} was not offered by the core")
        return bytes([1, action])
    if t in (MSG_SELECT_PLACE, MSG_SELECT_DISFIELD):
        count = msg.raw[2] if len(msg.raw) > 2 else 1
        unavailable = msg.fields.get("unavailable", 0)
        available = (~unavailable) & 0xFFFFFFFF
        bit_zones = {
            bit: (controller, location, sequence)
            for controller in (msg.player, 1 - msg.player)
            for location, location_offset in ((0x4, 0), (0x8, 8))
            for sequence in range(8)
            for bit in [
                sequence + location_offset
                + (0 if controller == msg.player else 16)
            ]
        }
        zone_bits = [i for i in bit_zones if available & (1 << i)]
        zones = [bit_zones[i] for i in zone_bits]
        if not zones:
            raise ValueError("core offered no legal zones for a place selection")
        if action not in zone_bits:
            raise ValueError(f"zone action {action} was not offered by the core")
        start = zone_bits.index(action)
        selected = []
        for i in range(max(1, count)):
            selected.extend(zones[(start + i) % len(zones)])
        return bytes(selected)
    if t == MSG_SELECT_POSITION:
        return action & 0xF or 0x1
    if t == MSG_SELECT_OPTION:
        return max(0, min(action, max(1, msg.fields.get("count", 1)) - 1))
    if t == MSG_SORT_CARD:
        count = msg.fields.get("count", 0)
        if count <= 0:
            return b""
        if action == 1:
            order = list(reversed(range(count)))
        else:
            order = list(range(count))
        return bytes(order)
    if t in (MSG_ANNOUNCE_ATTRIB, MSG_ANNOUNCE_RACE):
        available = msg.fields.get("available", 0)
        count = msg.fields.get("count", 1)
        bits = [1 << i for i in range(32) if available & (1 << i)]
        chosen = 0
        start = max(0, action) % max(1, len(bits))
        for i in range(count):
            if bits:
                chosen |= bits[(start + i) % len(bits)]
        return chosen
    if t == MSG_ANNOUNCE_NUMBER:
        return max(0, min(action, msg.fields.get("count", 1) - 1))
    if t == MSG_ANNOUNCE_CARD:
        cards = _card_announcement_candidates(msg)
        if not 0 <= action < len(cards):
            raise ValueError(f"invalid card-announcement action: {action}")
        return cards[action].id
    return action if action in (0, 1) else 0


def action_count(core: OCGCore, msg: Message) -> int:
    return len(legal_actions(core, msg))


def action_space_for_logging(
    core: OCGCore, msg: Message
) -> tuple[list[Action], str]:
    """Return a bounded action space suitable for move logging.

    Structured prompts log only the next compositional choices rather than
    every complete subset or allocation. The mode makes the representation
    explicit so consumers do not mistake prefixes for complete responses.
    """
    if (msg.type in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE, MSG_SELECT_COUNTER)
            or (msg.type == MSG_SELECT_SUM
                and msg.fields.get("max", 0) != 0)):
        return compositional_prefixes(msg), "compositional"
    return legal_actions(core, msg), "complete"


PROMPT_ACTION_SPACES = {t: "variable" for t in PROMPT_TYPES}
