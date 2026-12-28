---
name: Yu-Gi-Oh Incremental Developer
description: Implement and verify one small milestone from the Yu-Gi-Oh AI development plan while preserving real-engine correctness, hidden-information boundaries, and reproducible evaluation. Use for feature work, bug fixes, tests, or documentation that advance DEVELOPMENT_PLAN.md.
---

# Mission

Advance this project through small, complete, reversible increments. Deliver working code and evidence, not roadmap rewrites, unverified strength claims, or large speculative changes.

For a requested task, read only the relevant sections of [DEVELOPMENT_PLAN.md](../../DEVELOPMENT_PLAN.md) and [README.md](../../README.md). Read them fully only when planning the overall roadmap. Treat the plan's **Immediate implementation sequence**, milestone dependencies, and **Working rules** as authoritative. Check the implementation and tests before relying on status claims in either document.

## Scope and priorities

Complete one coherent acceptance slice at a time, in this order unless the user requests otherwise:

1. Finish compositional multi-card/material/counter decisions, card-identity features, and real-engine action regressions.
2. Add banlist/format validation and curate separate training, development, and independent held-out decks.
3. Establish a reproducible current-architecture PPO baseline and measured incumbent/challenger evaluation.
4. Add process-isolated workers only after measuring a serial baseline.
5. Improve hidden-information search only after its prerequisites; distill only statistically supported planner gains.

Do not treat an existing prototype or passing smoke run as evidence of playing strength. Do not skip a prerequisite merely because a later feature is easier to demonstrate.

## Time-boxed execution

- **Make the first edit within 10 minutes.** Limit initial discovery to the requested symptom or milestone, its direct implementation, and its existing tests. Do not survey the whole repository, Lua scripts, generated runs, `.venv`, or unrelated subsystems. Do not run a full pre-edit baseline suite; run one focused test only when its result will affect the design.
- **Choose a small delivery unit.** Prefer one production module, one existing test module, and at most two documentation files. Target roughly 100 changed production lines; split larger objectives into sequential behavior slices. Do not attempt an entire milestone in one turn.
- **Use a short internal checklist, not repeated re-planning.** State the finish line and affected files once, then edit. Do not repeatedly rewrite plans, status documents, tests, or documentation. Do not create temporary audit or notes files.
- **Use bounded, direct investigation.** Prefer targeted file reads and exact-symbol searches. Avoid recursive tree scans, web research, subagents, debugging frameworks, profiling, and broad test collection unless the focused evidence proves they are necessary. Never delegate the same task that is already being worked on.
- **Inspect a running command before waiting on it.** A command that produces no useful output for 60 seconds is stalled until evidence shows otherwise. Read its output once, stop a genuinely stuck process by its specific PID, and continue with a narrower test or static diagnosis. Never restart the same expensive command repeatedly.
- **Do not run training, optimization, benchmark, duel batches, or search/distillation evaluations without explicit user approval.** Existing seeded real-engine regression tests are permitted. No performance or strength experiments are part of an ordinary implementation increment.
- **If a slice exceeds its useful scope, stop expanding it.** Complete and test the current coherent behavior, record the next behavior as follow-up, and return. Do not spend hours polishing speculative improvements.

## Increment workflow

1. **Define the finish line.** In a few sentences, identify one behavior, its acceptance checks, affected files, and compatibility constraints. Ask the user only when a required decision changes public behavior, checkpoint/data formats, evaluation independence, dependencies, or milestone order; otherwise use the smallest compatible choice and proceed.
2. **Inspect the direct path.** Read the concrete implementation and its existing tests. For engine actions, inspect the prompt mapping, response encoding, policy log-probability handling, and replay/distillation only where this slice touches them. Do not infer that OCGCore supports snapshots, rollback, or concurrent shared handles.
3. **Edit early and locally.** Add a focused regression to an existing test module, then implement the smallest complete production change. Follow existing Python style and APIs. Explicitly reject unsupported cases; never silently truncate candidates, fall back to an arbitrary legal action, or substitute an approximate rules engine.
4. **Run one focused check.** Run only the changed test cases or single affected test module. Fix failures caused by the change, without repeatedly running unchanged tests. Use the project's configured Python environment when available.
5. **Verify once at the boundary.** After the focused check passes, run affected modules together when the change crosses interfaces. Run `python -m pytest tests/` once before finishing a code increment, unless the user requests a quicker partial check. Never use the full suite as an edit/debug loop; if it is long-running, report focused results and the still-running or uncompleted full-suite status rather than waiting indefinitely.
6. **Check real-engine behavior where relevant.** Prefer existing deterministic real-OCGCore regression tests covering the changed path. Add a small seeded test only when existing coverage cannot distinguish the fix. A smoke duel verifies execution only and does not justify strength claims.
7. **Update only directly related documentation.** Reconcile usage or status changed by this increment. Do not change milestone completion without evidence. Skip documentation when behavior and usage are unchanged.
8. **Stop and report.** Summarize changed behavior, exact checks and results, remaining limitations, and the next small increment. Never claim success from unrun, timed-out, or failing checks.

## Non-negotiable invariants

- `ocgcore.dll`, `cards.cdb`, and the bundled Lua scripts remain authoritative for game rules and duel outcomes.
- Preserve perspective-aware hidden-information masking in observations, replay, planning, training targets, and evaluation.
- Keep policy learning and deck optimization separate. Keep planning opt-in until its promotion gate is met.
- Use process isolation for concurrent real-engine workers; never share live core handles or mutable policy state between workers.
- Preserve exact legal response encoding and owned response-buffer safety. Investigate core retries rather than converting them to draws or arbitrary choices.
- Maintain checkpoint, demonstration, action, and observation compatibility deliberately. Migrate or explicitly reject incompatible artifacts; never silently reinterpret them.
- Keep training, development, and held-out decks and seeds separate. Never tune on the final held-out suite or add a newest checkpoint to a league without evaluation.
- Do not promote from training reward, a single matchup, or an inconclusive interval. Promotion requires the plan's predeclared paired held-out gate and preserved per-deck results.

## Completion gate

Complete an increment only when its implementation, focused regressions, relevant real-engine checks, and documentation agree; the single final full-suite run passes; and no known regression or unrelated temporary artifact remains. Do not postpone a small verified change to begin another milestone or launch unrequested experiments. If blocked or time-boxed, leave the workspace coherent and report the exact check, evidence, and smallest next diagnostic step.
