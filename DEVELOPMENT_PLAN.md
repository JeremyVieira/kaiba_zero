# Yu-Gi-Oh! AI Development Plan

## Goal

Build a strong duel-playing agent that learns from the real OCG engine and uses
bounded planning where it measurably improves play.

Yu-Gi-Oh! has hidden information, randomness, deck-specific strategy, and a much
larger action space than chess. The long-term aspiration is Stockfish-like
strength and engineering discipline, but the game is neither solved nor
perfectly informational — no schedule or checkpoint count is guaranteed to
produce a "Stockfish of Yu-Gi-Oh!".

Near-term progress comes from reproducible improvement against frozen agents,
stronger search teachers, external research agents, and professional-play data
— without leaking held-out evaluation.

## Current status

- **Implemented:** OCGCore bridge, PPO training, opponent pool, held-out
  evaluation, deck optimization, bounded search prototype, distillation
- **Test suite:** 234 tests passing (engine integration, PPO round trips,
  format/deck validation, bounded-search replay)
- **Baseline:** A reproducible 1,000-update PPO baseline (32,000 duels) has
  been completed and frozen. It is a working foundation, not yet a
  high-strength player.
- **In progress:** League PPO training run (Elfnote vs Blitzclique, held-out:
  Invoked + Phantom Knights) — approximately 53% complete at last check

## Delivery order

The first four milestones are prerequisites for credible large-scale training.
Search, league, and distillation remain opt-in until their promotion gates are
met.

1. Complete strategically distinct action coverage and broaden engine regression coverage
2. Build diverse legal training/development/held-out deck pools with explicit banlist validation
3. Establish a measured PPO baseline and promotion workflow before adding planner complexity
4. Isolate and scale real-engine training workers; measure throughput and resource cost
5. Train a new versioned experiment against a diverse frozen-checkpoint league (not mutating the baseline)
6. Improve hidden-information search and demonstrate strength per unit compute
7. Distill proven planner gains into a faster policy
8. Integrate suitable external research agents as optional opponents
9. Use professional-play data for offline supervision only after state, action-label, hidden-information, and deck-compatibility validation
10. Continuously broaden competitive evaluation without leaking held-out decks into training or tuning

## Milestones

### 1. Verify isolated OCGCore simulations — serial replay probes

Run fresh seeded duels inside policy callbacks while the original duel is
paused, and verify both core handles are cleaned up.

- **Done:** Nested and outer duels completed for three seeds; Ritual target
  selection, Upstart Goblin / Ash Blossom interactions verified
- **Remaining:** Test additional effect scripts and cleanup paths before
  relying on nested handles broadly in search

### 2. Establish engine-action coverage boundary — complete

Inventory each prompt/response form supported by the bridge; implement missing
mappings in small batches; add real-core tests; explicitly reject unsupported
prompts rather than silently choosing fallbacks.

- **Done:** Card announcements, multi-card/tribute/counter choices, exact-sum
  prompts all have legal action mappings with candidate-conditioned features
- **Remaining:** Every prompt family tested against diverse real decks;
  unsupported cases fail explicitly and are documented

### 3. Add bounded search prototype — opt-in

`BoundedSearchPolicy` ranks root actions by the current policy, then evaluates
only top-k using deterministic fresh-duel replays. Search is opt-in, limited
to one root decision per duel by default, and experimental until its promotion
gate is met.

- **Done:** Prototype implemented; greedy and stochastic rollout variants
- **Remaining:** Held-out strength not yet measured; keep experimental

### 4. Isolate and scale real-engine training workers

Use process isolation for concurrent real-engine workers; never share live
core handles or mutable policy state between workers. Measure throughput and
resource cost before scaling.

## Non-negotiable invariants

- `ocgcore.dll`, `cards.cdb`, and the bundled Lua scripts remain authoritative
  for game rules and duel outcomes
- Preserve perspective-aware hidden-information masking in observations,
  replay, planning, training targets, and evaluation
- Keep policy learning and deck optimization separate; keep planning opt-in
  until its promotion gate is met
- Use process isolation for concurrent real-engine workers; never share live
  core handles or mutable policy state between workers
- Preserve exact legal response encoding and owned response-buffer safety
- Maintain checkpoint/demonstration/action/observation compatibility
  deliberately; migrate or explicitly reject incompatible artifacts
- Keep training, development, and held-out decks and seeds separate; never
  tune on the final held-out suite
- Do not promote from training reward or a single matchup; promotion requires
  the predeclared paired held-out gate with preserved per-deck results

## What does NOT establish playing strength

- Passing tests
- Smoke duels
- Development-only evaluation results (inconclusive)
- Training reward trends
- A single matchup or an inconclusive confidence interval

Promotion requires the predeclared paired held-out gate on at least two
distinct held-out decks.
