"""Distillation CLI commands."""
from __future__ import annotations

import os

import torch

from ..agent.distillation import (
    collect_search_demonstrations, distill_search_policy,
    load_demonstrations, save_demonstrations,
)
from ..agent.policy import PolicyNetwork
from ..evaluate import benchmark_distillation, load_checkpoint, save_checkpoint
from .common import (
    _format_for, _heldout_report_data, _load, _load_deck,
    _resolve_heldout_decks, _write_evaluation_report,
)


def cmd_distill(args) -> None:
    paths = [args.teacher_checkpoint, args.output]
    if args.data_input:
        paths.append(args.data_input)
    if args.data_output:
        paths.append(args.data_output)
    normalized = [os.path.normcase(os.path.abspath(path)) for path in paths]
    if len(set(normalized)) != len(normalized):
        raise ValueError(
            "teacher, student, and demonstration output paths must be different")

    torch.manual_seed(args.seed)
    teacher = load_checkpoint(args.teacher_checkpoint)
    if args.data_input:
        demonstrations = load_demonstrations(args.data_input)
    else:
        deck = _load_deck(args)
        opponent = _load(args.opponent_file, args.opponent, _format_for(args))
        demonstrations = collect_search_demonstrations(
            deck, opponent, teacher,
            games=args.games,
            seed=args.seed,
            top_k=args.top_k,
            prompt_budget=args.prompt_budget,
            temperature=args.temperature,
            opponent_policy=args.opponent_policy,
        )
    if args.data_output:
        save_demonstrations(demonstrations, args.data_output)

    student = PolicyNetwork()
    student.load_state_dict(teacher.state_dict())
    metrics = distill_search_policy(
        student, demonstrations,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        value_coefficient=args.value_coefficient,
    )
    save_checkpoint(student, args.output)
    print(
        f"distilled {metrics['examples']} planner decisions over "
        f"{metrics['epochs']} epochs "
        f"({metrics['policy_examples']} with action choices); policy loss="
        f"{metrics['policy_loss']:.4f}, value loss="
        f"{metrics['value_loss']:.4f}")
    print(f"student checkpoint saved to {args.output}")
    if args.data_output:
        print(f"demonstrations saved to {args.data_output}")

def cmd_distill_evaluate(args) -> None:
    deck = _load_deck(args)
    heldout, suite = _resolve_heldout_decks(args, deck)

    result = benchmark_distillation(
        deck,
        [entry.deck for entry in heldout],
        load_checkpoint(args.student),
        load_checkpoint(args.teacher),
        n_games_per_deck=args.games_per_deck,
        seed=args.seed,
        opponent_policy=args.opponent_policy,
        top_k=args.top_k,
        prompt_budget=args.prompt_budget,
    )
    for label in ("student", "planner"):
        summary = result[label]
        print(
            f"{label} W/D/L: {summary['wins']}/{summary['draws']}/"
            f"{summary['losses']}, score={summary['score']:.3f}, "
            f"{summary['seconds_per_game']:.3f}s/game")
    for row, entry in zip(result["per_deck"], heldout):
        print(
            f"held-out {entry.name}: "
            f"student={row['candidate_score']:.3f}, "
            f"planner={row['reference_score']:.3f}, "
            f"paired delta={row['paired_score_delta']:+.3f}")
    ci = result["paired_score_ci95"]
    ci_text = (
        "unavailable (requires multiple paired games)"
        if ci is None else f"{ci[0]:.3f}-{ci[1]:.3f}"
    )
    speedup = result["student_planner_speedup"]
    speedup_text = (
        "unavailable" if speedup is None else f"{speedup:.2f}x")
    print(
        f"paired score delta (student - planner): "
        f"{result['paired_score_delta']:+.3f} "
        f"(95% CI {ci_text})")
    print(
        f"student/planner runtime ratio: {speedup_text}; "
        f"games={result['games']}, seeds={result['seed_start']}.."
        f"{result['seed_start'] + result['games'] - 1}, seats alternated")
    _write_evaluation_report(args.report, {
        "format": "yugioh-ai-evaluation-report-v1",
        "benchmark": "distill-evaluate",
        "seed": args.seed,
        "checkpoints": {
            "student": args.student,
            "teacher": args.teacher,
        },
        "parameters": {
            "games_per_deck": args.games_per_deck,
            "opponent_policy": args.opponent_policy,
            "top_k": args.top_k,
            "prompt_budget": args.prompt_budget,
        },
        "heldout": _heldout_report_data(heldout, suite),
        "result": result,
    })
