"""Integration test: play a full duel on the real core via YgoproEngine."""
import os

import pytest
import torch

from kaiba_zero.agent.neural_policy import NeuralPolicy
from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.experiment import load_baseline_experiment
from kaiba_zero.agent.search import BoundedSearchPolicy
from kaiba_zero.deck import Deck
from kaiba_zero.engine.actions import legal_actions, response_for_action
from kaiba_zero.engine.ocgcore import (LOCATION_DECK, LOCATION_EXTRA,
                                      LOCATION_GRAVE, LOCATION_HAND,
                                      LOCATION_MZONE, LOCATION_REMOVED,
                                      LOCATION_SZONE)
from kaiba_zero.engine.protocol import (MSG_SELECT_CARD, MSG_SELECT_CHAIN,
                                       MSG_SELECT_EFFECTYN, MSG_SELECT_IDLECMD,
                                       MSG_SELECT_SUM,
                                       MSG_SELECT_UNSELECT_CARD)
from kaiba_zero.engine.state import encode_field
from kaiba_zero.engine.ygopro import PassPolicy, YgoproEngine

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK_A = [32864] * 40  # any 40 ids; the core does not enforce deck legality
DECK_B = [89631139] * 40


def _core_snapshot(core):
    locations = (
        LOCATION_DECK, LOCATION_HAND, LOCATION_MZONE, LOCATION_SZONE,
        LOCATION_GRAVE, LOCATION_REMOVED, LOCATION_EXTRA,
    )
    return (
        core.query_field_info(),
        tuple(
            (player, location, core.query_field_count(player, location))
            for player in (0, 1)
            for location in locations
        ),
    )


class NormalSummonPolicy(PassPolicy):
    def __init__(self, card_code, player=0):
        self.card_code = card_code
        self.player = player
        self.selected = False
        self.resolved = False

    def respond(self, core, msg):
        if (msg.player == self.player and msg.type == MSG_SELECT_IDLECMD
                and not self.selected):
            candidates = msg.fields["commands"].get(0, [])
            index = next(
                (i for i, card in enumerate(candidates)
                 if card["code"] == self.card_code),
                None,
            )
            if index is not None:
                actions = legal_actions(core, msg)
                action = 8 + index
                assert action in actions
                self.selected = True
                return response_for_action(core, msg, action)
        if self.selected and msg.player == self.player:
            field = encode_field(core, self.player, perspective=self.player)
            self.resolved |= any(
                card[0] == self.card_code for card in field["mzone"])
        return super().respond(core, msg)


class UpstartPolicy(PassPolicy):
    def __init__(self, card_code):
        self.card_code = card_code
        self.selected = False
        self.resolved = False

    def respond(self, core, msg):
        if msg.player == 0 and msg.type == MSG_SELECT_IDLECMD and not self.selected:
            candidates = msg.fields["commands"].get(5, [])
            index = next(
                (i for i, card in enumerate(candidates)
                 if card["code"] == self.card_code),
                None,
            )
            if index is not None:
                self.selected = True
                return response_for_action(core, msg, 8 + 5 * 64 + index)
        if self.selected:
            opponent = encode_field(core, 1, perspective=1)
            self.resolved |= opponent["lp"] == 9000
        return super().respond(core, msg)


class CyberDragonPolicy(PassPolicy):
    def __init__(self, card_code):
        self.card_code = card_code
        self.passed_first_turn = False
        self.selected = False
        self.resolved = False

    def respond(self, core, msg):
        if msg.player == 0 and msg.type == MSG_SELECT_IDLECMD:
            if not self.passed_first_turn:
                self.passed_first_turn = True
                return response_for_action(core, msg, 7)
            candidates = msg.fields["commands"].get(1, [])
            index = next(
                (i for i, card in enumerate(candidates)
                 if card["code"] == self.card_code),
                None,
            )
            if index is not None:
                self.selected = True
                return response_for_action(core, msg, 8 + 64 + index)
        if self.selected and msg.player == 0:
            field = encode_field(core, 0, perspective=0)
            self.resolved |= any(
                card[0] == self.card_code for card in field["mzone"])
        return super().respond(core, msg)


class ManjuPolicy(NormalSummonPolicy):
    def __init__(self, card_code, ritual_code):
        super().__init__(card_code)
        self.ritual_code = ritual_code
        self.search_selected = False
        self.search_resolved = False

    def respond(self, core, msg):
        if (msg.player == 0 and msg.type == MSG_SELECT_EFFECTYN
                and msg.fields.get("code") == self.card_code):
            return response_for_action(core, msg, 1)
        if msg.player == 0 and msg.type == MSG_SELECT_CARD:
            cards = msg.fields.get("cards", [])
            index = next(
                (i for i, card in enumerate(cards)
                 if card["code"] == self.ritual_code),
                None,
            )
            if index is not None:
                self.search_selected = True
                return response_for_action(core, msg, (index,))
        if self.search_selected:
            field = encode_field(core, 0, perspective=0)
            self.search_resolved |= any(
                card[0] == self.ritual_code for card in field["hand"])
        return super().respond(core, msg)


class RitualSummonPolicy(PassPolicy):
    def __init__(self, spell_code, ritual_code, material_code):
        self.spell_code = spell_code
        self.ritual_code = ritual_code
        self.material_code = material_code
        self.activated = False
        self.ritual_selected = False
        self.material_count = 0
        self.summoned = False

    def respond(self, core, msg):
        if msg.player == 0 and msg.type == MSG_SELECT_IDLECMD and not self.activated:
            candidates = msg.fields["commands"].get(5, [])
            index = next(
                (i for i, card in enumerate(candidates)
                 if card["code"] == self.spell_code),
                None,
            )
            if index is not None:
                self.activated = True
                return response_for_action(core, msg, 8 + 5 * 64 + index)
        if msg.player == 0 and msg.type == MSG_SELECT_CARD:
            cards = msg.fields.get("cards", [])
            index = next(
                (i for i, card in enumerate(cards)
                 if card["code"] == self.ritual_code),
                None,
            )
            if index is not None:
                self.ritual_selected = True
                return response_for_action(core, msg, (index,))
        if msg.player == 0 and msg.type == MSG_SELECT_UNSELECT_CARD:
            selected = msg.fields.get("unselect_cards", [])
            if len(selected) >= 2 and msg.fields.get("finishable"):
                return response_for_action(core, msg, -1)
            cards = msg.fields.get("cards", [])
            index = next(
                (i for i, card in enumerate(cards)
                 if card["code"] == self.material_code),
                None,
            )
            if index is not None:
                self.material_count = len(selected) + 1
                return response_for_action(core, msg, index)
        if self.activated and msg.player == 0:
            field = encode_field(core, 0, perspective=0)
            self.summoned |= any(
                card[0] == self.ritual_code for card in field["mzone"])
        return super().respond(core, msg)


class NestedRitualPolicy(RitualSummonPolicy):
    def __init__(self, spell_code, ritual_code, material_code):
        super().__init__(spell_code, ritual_code, material_code)
        self.nested_attempted = False
        self.nested_result = None
        self.snapshot_before = None
        self.snapshot_after = None

    def respond_with_context(self, core, msg, context):
        if (not self.nested_attempted and msg.player == 0
                and msg.type == MSG_SELECT_CARD):
            self.nested_attempted = True
            self.snapshot_before = _core_snapshot(core)
            self.nested_result = YgoproEngine().duel(
                context.deck_a, context.deck_b, seed=context.seed)
            self.snapshot_after = _core_snapshot(core)
        return self.respond(core, msg)


class RepeatedNestedRitualPolicy(RitualSummonPolicy):
    def __init__(self, spell_code, ritual_code, material_code):
        super().__init__(spell_code, ritual_code, material_code)
        self.nested_prompt_types = []
        self.nested_results = []
        self.nested_snapshots = []

    def respond_with_context(self, core, msg, context):
        if (msg.player == 0
                and msg.type in (MSG_SELECT_CARD, MSG_SELECT_UNSELECT_CARD)
                and msg.type not in self.nested_prompt_types):
            before = _core_snapshot(core)
            nested_result = YgoproEngine(max_messages=100).duel(
                context.deck_a, context.deck_b, seed=context.seed)
            after = _core_snapshot(core)
            self.nested_prompt_types.append(msg.type)
            self.nested_results.append(nested_result)
            self.nested_snapshots.append((before, after))
        return self.respond(core, msg)


class NestedAshChainPolicy(PassPolicy):
    def __init__(self, ash_code):
        self.ash_code = ash_code
        self.nested_attempted = False
        self.nested_result = None
        self.snapshot_before = None
        self.snapshot_after = None
        self.ash_selected = False

    def respond_with_context(self, core, msg, context):
        if msg.player == 1 and msg.type == MSG_SELECT_CHAIN:
            index = next(
                (i for i, chain in enumerate(msg.fields.get("chains", []))
                 if chain.get("code") == self.ash_code),
                None,
            )
            if index is not None and not self.nested_attempted:
                self.nested_attempted = True
                self.snapshot_before = _core_snapshot(core)
                self.nested_result = YgoproEngine(max_messages=100).duel(
                    context.deck_a, context.deck_b, seed=context.seed)
                self.snapshot_after = _core_snapshot(core)
                self.ash_selected = True
                return response_for_action(core, msg, index)
        return self.respond(core, msg)


class TrackingSearchPolicy(BoundedSearchPolicy):
    def __init__(self, net, prompt_budget=0):
        super().__init__(
            net, top_k=2, prompt_budget=prompt_budget,
            max_searches_per_duel=2)
        self.search_prompt_indices = []
        self.search_snapshots = []
        self.search_scores = []
        self.search_cutoffs = []

    def respond_with_context(self, core, msg, context):
        prior_search_count = self._search_count
        before = (
            _core_snapshot(core)
            if prior_search_count < self.max_searches_per_duel else None)
        response = super().respond_with_context(core, msg, context)
        if self._search_count > prior_search_count:
            self.search_prompt_indices.append(context.prompt_index)
            self.search_snapshots.append((before, _core_snapshot(core)))
            self.search_scores.append(dict(self.last_search_scores))
            self.search_cutoffs.append(dict(self.last_search_cutoffs))
        return response


class ContextAwarePolicy(PassPolicy):
    def __init__(self):
        self.contexts = []

    def respond_with_context(self, core, msg, context):
        self.contexts.append(context)
        return self.respond(core, msg)


class NestedDuelPolicy(ContextAwarePolicy):
    def __init__(self):
        super().__init__()
        self.nested_result = None
        self.nested_attempted = False
        self.original_snapshot_before = None
        self.original_snapshot_after = None

    def respond_with_context(self, core, msg, context):
        if not self.nested_attempted:
            self.nested_attempted = True
            before = _core_snapshot(core)
            self.nested_result = YgoproEngine().duel(
                context.deck_a, context.deck_b, seed=context.seed)
            after = _core_snapshot(core)
            self.original_snapshot_before = before
            self.original_snapshot_after = after
        return super().respond_with_context(core, msg, context)


class TrackingSumPolicy(NeuralPolicy):
    def __init__(self, net):
        super().__init__(net)
        self.sum_responses = []

    def respond(self, core, msg):
        response = super().respond(core, msg)
        if msg.type == MSG_SELECT_SUM:
            self.sum_responses.append(bytes(response))
        return response


def test_real_engine_accepts_exact_sum_structured_response():
    experiment = load_baseline_experiment(
        os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "decks",
            "baseline-ppo-2026-12.json")))
    torch.manual_seed(20261208)
    policy = TrackingSumPolicy(PolicyNetwork())

    result = YgoproEngine(policy=policy, max_messages=10_000).duel(
        experiment.training_deck.deck,
        experiment.development_deck.deck,
        seed=1,
    )

    assert result.winner in (0, 1, -1)
    assert policy.sum_responses
    assert all(response[0] + 1 == len(response)
               for response in policy.sum_responses)


def test_message_cap_draw_is_distinguished_from_an_ordinary_draw():
    capped = YgoproEngine(max_messages=1).duel(
        Deck(main=DECK_A), Deck(main=DECK_B), seed=7)
    ordinary = YgoproEngine().duel(
        Deck(main=DECK_A), Deck(main=DECK_B), seed=7)

    assert capped.winner == -1
    assert capped.reason == -1
    assert capped.message_cap_hit is True
    assert ordinary.message_cap_hit is False


def test_full_duel_completes_with_move_log():
    engine = YgoproEngine()
    result = engine.duel(Deck(main=DECK_A), Deck(main=DECK_B),
                         seed=7, record_moves=True)
    assert result.winner in (0, 1, -1)
    assert result.moves, "move log empty"
    assert result.moves[-1]["type"] == "win"
    assert 0.0 <= result.score <= 1.0


def test_context_aware_policy_receives_duel_replay_context():
    policy = ContextAwarePolicy()
    deck_a = Deck(main=DECK_A)
    deck_b = Deck(main=DECK_B)

    YgoproEngine(policy=policy).duel(deck_a, deck_b, seed=13)

    assert policy.contexts
    assert all(context.deck_a is deck_a for context in policy.contexts)
    assert all(context.deck_b is deck_b for context in policy.contexts)
    assert all(context.seed == 13 for context in policy.contexts)
    assert all(context.policy_a is policy for context in policy.contexts)
    assert all(context.policy_b is policy for context in policy.contexts)
    assert [context.prompt_index for context in policy.contexts] == list(
        range(len(policy.contexts)))
    assert all(len(context.history) == context.prompt_index
               for context in policy.contexts)


@pytest.mark.parametrize("seed", [7, 13, 99])
def test_nested_duel_does_not_change_paused_duel_state(seed):
    policy = NestedDuelPolicy()
    deck_a = Deck(main=DECK_A)
    deck_b = Deck(main=DECK_B)

    result = YgoproEngine(policy=policy).duel(deck_a, deck_b, seed=seed)

    assert result.winner in (0, 1, -1)
    assert policy.nested_result is not None
    assert policy.nested_result.winner in (0, 1, -1)
    assert policy.original_snapshot_before == policy.original_snapshot_after


def test_nested_duel_preserves_state_during_ritual_effect_selection():
    advanced_ritual_art = 46052429
    black_luster_soldier = 5405694
    gene_warped_warwolf = 69247929
    deck = [advanced_ritual_art, black_luster_soldier]
    deck += [gene_warped_warwolf] * 38
    deck_a = Deck(main=deck)
    deck_b = Deck(main=DECK_B)
    policy = NestedRitualPolicy(
        advanced_ritual_art, black_luster_soldier, gene_warped_warwolf)

    result = YgoproEngine(policy=policy).duel(deck_a, deck_b, seed=13)
    reference = YgoproEngine().duel(deck_a, deck_b, seed=13)

    assert result.winner in (0, 1, -1)
    assert policy.nested_attempted
    assert policy.nested_result == reference
    assert policy.snapshot_before == policy.snapshot_after
    assert policy.activated
    assert policy.ritual_selected
    assert policy.material_count == 2
    assert policy.summoned


def test_repeated_nested_duels_preserve_ritual_target_and_material_prompts():
    advanced_ritual_art = 46052429
    black_luster_soldier = 5405694
    gene_warped_warwolf = 69247929
    deck = [advanced_ritual_art, black_luster_soldier]
    deck += [gene_warped_warwolf] * 38
    deck_a = Deck(main=deck)
    deck_b = Deck(main=DECK_B)
    policy = RepeatedNestedRitualPolicy(
        advanced_ritual_art, black_luster_soldier, gene_warped_warwolf)

    result = YgoproEngine(policy=policy).duel(deck_a, deck_b, seed=13)

    assert result.winner in (0, 1, -1)
    assert policy.nested_prompt_types == [
        MSG_SELECT_CARD, MSG_SELECT_UNSELECT_CARD]
    assert policy.nested_results[0] == policy.nested_results[1]
    assert all(before == after for before, after in policy.nested_snapshots)
    assert policy.activated
    assert policy.ritual_selected
    assert policy.material_count == 2
    assert policy.summoned


def test_nested_duel_preserves_outer_state_at_ash_blossom_chain_prompt():
    upstart_goblin = 70368879
    ash_blossom = 14558127
    gene_warped_warwolf = 69247929
    deck_a = Deck(main=[upstart_goblin] + [gene_warped_warwolf] * 39)
    deck_b = Deck(main=[ash_blossom] * 40)
    opponent = NestedAshChainPolicy(ash_blossom)
    activator = UpstartPolicy(upstart_goblin)
    nested_engine = YgoproEngine(max_messages=100)

    result = YgoproEngine(
        policy=activator,
        opponent_policy=opponent,
    ).duel(deck_a, deck_b, seed=13)
    reference = nested_engine.duel(deck_a, deck_b, seed=13)

    assert result.winner in (0, 1, -1)
    assert activator.selected
    assert not activator.resolved
    assert opponent.nested_attempted
    assert opponent.ash_selected
    assert opponent.nested_result == reference
    assert opponent.snapshot_before == opponent.snapshot_after


@pytest.mark.parametrize("prompt_budget", [0, 1])
def test_bounded_search_replays_deterministically_without_changing_live_duel(
        prompt_budget):
    import torch

    torch.manual_seed(29)
    network = PolicyNetwork()
    traces = []
    results = []
    for _ in range(2):
        policy = TrackingSearchPolicy(network, prompt_budget=prompt_budget)
        result = YgoproEngine(policy=policy).duel(
            Deck(main=DECK_A), Deck(main=DECK_B), seed=13)
        assert len(policy.search_prompt_indices) == 2
        assert policy.search_prompt_indices[0] == 0
        assert policy.search_prompt_indices[1] > 0
        assert all(before == after
                   for before, after in policy.search_snapshots)
        for scores, cutoffs in zip(
                policy.search_scores, policy.search_cutoffs):
            assert scores
            assert cutoffs == {action: True for action in scores}
            assert all(0.0 <= score <= 1.0 for score in scores.values())
        traces.append(policy.search_scores)
        results.append((result.winner, result.turns))

    assert traces[0] == traces[1]
    assert results[0] == results[1]


def test_bounded_search_selects_and_replays_a_structured_ritual_action():
    advanced_ritual_art = 46052429
    black_luster_soldier = 5405694
    gene_warped_warwolf = 69247929
    deck = [advanced_ritual_art, black_luster_soldier]
    deck += [gene_warped_warwolf] * 38

    class RitualSearchPolicy(BoundedSearchPolicy):
        def __init__(self):
            super().__init__(PolicyNetwork(), top_k=1, prompt_budget=0)
            self.ritual_searched = False
            self.searched_action = None
            self.searched_scores = {}

        def respond_with_context(self, core, msg, context):
            if not self.ritual_searched and not (
                    msg.player == 0 and msg.type == MSG_SELECT_CARD
                    and any(card["code"] == black_luster_soldier
                            for card in msg.fields.get("cards", []))):
                return PassPolicy().respond(core, msg)
            response = super().respond_with_context(core, msg, context)
            if msg.type == MSG_SELECT_CARD and self.last_selected_action is not None:
                self.ritual_searched = True
                self.searched_action = self.last_selected_action
                self.searched_scores = dict(self.last_search_scores)
            return response

    policy = RitualSearchPolicy()
    YgoproEngine(policy=policy).duel(
        Deck(main=deck), Deck(main=DECK_B), seed=13)

    assert policy.ritual_searched
    assert isinstance(policy.searched_action, tuple)
    assert len(policy.searched_action) == 1
    assert list(policy.searched_scores) == [policy.searched_action]


def test_bounded_search_warns_and_falls_back_for_custom_replay_policies():
    class CustomPassPolicy(PassPolicy):
        pass

    policy = BoundedSearchPolicy(
        PolicyNetwork(), top_k=2, prompt_budget=0)

    with pytest.warns(RuntimeWarning, match="cannot be safely replayed"):
        result = YgoproEngine(
            policy=policy,
            opponent_policy=CustomPassPolicy(),
        ).duel(Deck(main=DECK_A), Deck(main=DECK_B), seed=13)

    assert result.winner in (0, 1, -1)


def test_normal_summon_candidate_resolves_on_real_core():
    card_code = 69247929  # Gene-Warped Warwolf
    policy = NormalSummonPolicy(card_code)
    engine = YgoproEngine(policy=policy)

    engine.duel(Deck(main=[card_code] * 40), Deck(main=DECK_B), seed=13)

    assert policy.selected
    assert policy.resolved


def test_cyber_dragon_special_summon_resolves_on_real_core():
    cyber_dragon = 70095154
    gene_warped_warwolf = 69247929
    policy = CyberDragonPolicy(cyber_dragon)
    opponent = NormalSummonPolicy(gene_warped_warwolf, player=1)

    YgoproEngine(policy=policy, opponent_policy=opponent).duel(
        Deck(main=[cyber_dragon] * 40),
        Deck(main=[gene_warped_warwolf] * 40),
        seed=13,
    )

    assert opponent.resolved
    assert policy.selected
    assert policy.resolved


def test_upstart_goblin_effect_resolves_on_real_core():
    upstart_goblin = 70368879
    policy = UpstartPolicy(upstart_goblin)

    YgoproEngine(policy=policy).duel(
        Deck(main=[upstart_goblin] + [69247929] * 39),
        Deck(main=DECK_B),
        seed=13,
    )

    assert policy.selected
    assert policy.resolved


def test_manju_searches_ritual_monster_on_real_core():
    manju = 95492061
    black_luster_soldier = 5405694
    gene_warped_warwolf = 69247929
    deck = [manju] + [gene_warped_warwolf] * 10
    deck += [black_luster_soldier] + [gene_warped_warwolf] * 28
    policy = ManjuPolicy(manju, black_luster_soldier)

    YgoproEngine(policy=policy).duel(
        Deck(main=deck), Deck(main=DECK_B), seed=13)

    assert policy.selected
    assert policy.search_selected
    assert policy.search_resolved


def test_advanced_ritual_art_ritual_summons_on_real_core():
    advanced_ritual_art = 46052429
    black_luster_soldier = 5405694
    gene_warped_warwolf = 69247929
    deck = [advanced_ritual_art, black_luster_soldier]
    deck += [gene_warped_warwolf] * 38
    policy = RitualSummonPolicy(
        advanced_ritual_art, black_luster_soldier, gene_warped_warwolf)

    YgoproEngine(policy=policy).duel(
        Deck(main=deck), Deck(main=DECK_B), seed=13)

    assert policy.activated
    assert policy.ritual_selected
    assert policy.material_count == 2
    assert policy.summoned


def test_duel_is_deterministic_for_same_seed():
    engine = YgoproEngine()
    r1 = engine.duel(Deck(main=DECK_A), Deck(main=DECK_B), seed=123)
    r2 = engine.duel(Deck(main=DECK_A), Deck(main=DECK_B), seed=123)
    assert r1.winner == r2.winner
    assert r1.moves == r2.moves


def test_core_rejected_policy_response_is_reported():
    class InvalidPolicy:
        def respond(self, core, msg):
            return 0x7FFFFFFF

    engine = YgoproEngine(policy=InvalidPolicy())
    with pytest.raises(RuntimeError, match="rejected the previous response"):
        engine.duel(Deck(main=DECK_A), Deck(main=DECK_B), seed=7)

