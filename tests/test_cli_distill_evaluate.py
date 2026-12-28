import os

from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.cli import main
from kaiba_zero.deck import Deck


def test_distill_evaluate_cli_reports_student_planner_comparison(
        tmp_path, monkeypatch, capsys):
    heldout_files = []
    for index in range(2):
        path = tmp_path / f"heldout-{index}.ydk"
        path.write_text(Deck(main=list(range(100 + index * 40,
                                             140 + index * 40))).to_ydk())
        heldout_files.append(str(path))
    loaded = []
    calls = []

    def fake_load(path):
        loaded.append(path)
        return PolicyNetwork()

    def fake_benchmark(deck, heldout, student, teacher, **kwargs):
        calls.append((deck.main[0], heldout, kwargs))
        return {
            "student": {
                "wins": 2, "draws": 1, "losses": 1, "score": 0.625,
                "seconds_per_game": 0.2,
            },
            "planner": {
                "wins": 3, "draws": 0, "losses": 1, "score": 0.75,
                "seconds_per_game": 1.0,
            },
            "per_deck": [
                {"candidate_score": 0.5, "reference_score": 0.75,
                 "paired_score_delta": -0.25},
                {"candidate_score": 0.75, "reference_score": 0.75,
                 "paired_score_delta": 0.0},
            ],
            "paired_score_delta": -0.125,
            "paired_score_ci95": [-0.5, 0.25],
            "student_planner_speedup": 5.0,
            "games": 8,
            "seed_start": 19,
        }

    monkeypatch.setattr("kaiba_zero.cli.load_checkpoint", fake_load)
    monkeypatch.setattr("kaiba_zero.cli.benchmark_distillation", fake_benchmark)
    main([
        "distill-evaluate",
        "--deck", *[str(code) for code in range(1, 41)],
        "--heldout-files", *heldout_files,
        "--student", "runs/student.pt",
        "--teacher", "runs/teacher.pt",
        "--games-per-deck", "4", "--seed", "19",
        "--opponent-policy", "pass", "--top-k", "2",
        "--prompt-budget", "1",
    ])

    assert loaded == [
        os.path.abspath("runs/student.pt"),
        os.path.abspath("runs/teacher.pt"),
    ]
    assert len(calls) == 1
    assert calls[0][0] == 1
    assert [deck.main[0] for deck in calls[0][1]] == [100, 140]
    assert calls[0][2] == {
        "n_games_per_deck": 4,
        "seed": 19,
        "opponent_policy": "pass",
        "top_k": 2,
        "prompt_budget": 1,
    }
    output = capsys.readouterr().out
    assert "student W/D/L: 2/1/1" in output
    assert "planner W/D/L: 3/0/1" in output
    assert "paired score delta (student - planner): -0.125" in output
    assert "student/planner runtime ratio: 5.00x" in output

