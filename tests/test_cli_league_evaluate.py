import os

import pytest

from kaiba_zero.cli import main
from kaiba_zero.deck import Deck


def test_league_evaluate_cli_reports_paired_promotion_recommendation(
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
        return path

    def fake_benchmark(deck, heldout, challenger, incumbent, **kwargs):
        calls.append((deck.main[0], heldout, challenger, incumbent, kwargs))
        return {
            "challenger": {
                "wins": 3, "draws": 0, "losses": 1, "score": 0.75,
                "seconds_per_game": 0.2,
            },
            "incumbent": {
                "wins": 1, "draws": 0, "losses": 3, "score": 0.25,
                "seconds_per_game": 0.1,
            },
            "per_deck": [
                {"challenger_score": 0.75, "incumbent_score": 0.25,
                 "paired_score_delta": 0.5},
                {"challenger_score": 0.75, "incumbent_score": 0.25,
                 "paired_score_delta": 0.5},
            ],
            "paired_score_delta": 0.5,
            "paired_score_ci95": [0.1, 0.9],
            "promotion_recommended": True,
            "heldout_decks": 2,
            "games": 8,
            "seed_start": 17,
        }

    monkeypatch.setattr("kaiba_zero.cli.load_checkpoint", fake_load)
    monkeypatch.setattr("kaiba_zero.cli.benchmark_promotion", fake_benchmark)
    main([
        "league-evaluate", "--deck", *[str(code) for code in range(1, 41)],
        "--heldout-files", *heldout_files,
        "--challenger", "runs/challenger.pt",
        "--incumbent", "runs/incumbent.pt",
        "--games-per-deck", "4", "--seed", "17",
    ])

    assert loaded == [
        os.path.abspath("runs/challenger.pt"),
        os.path.abspath("runs/incumbent.pt"),
    ]
    assert len(calls) == 1
    deck_code, heldout, challenger, incumbent, kwargs = calls[0]
    assert deck_code == 1
    assert [candidate.main[0] for candidate in heldout] == [100, 140]
    assert challenger == os.path.abspath("runs/challenger.pt")
    assert incumbent == os.path.abspath("runs/incumbent.pt")
    assert kwargs == {
        "n_games_per_deck": 4, "seed": 17, "opponent_policy": "random"}
    output = capsys.readouterr().out
    assert "aggregate paired score delta (challenger - incumbent): +0.500" in output
    assert "95% CI 0.100-0.900" in output
    assert "PROMOTION RECOMMENDED" in output


def test_league_evaluate_rejects_duplicate_heldout_decks(tmp_path, monkeypatch):
    path = tmp_path / "duplicate.ydk"
    path.write_text(Deck(main=list(range(1, 41))).to_ydk())
    monkeypatch.setattr(
        "kaiba_zero.cli.load_checkpoint", lambda path: object())

    with pytest.raises(ValueError, match="held-out evaluation decks must be distinct"):
        main([
            "league-evaluate", "--deck", *[str(code) for code in range(50, 90)],
            "--heldout-files", str(path), str(path),
            "--challenger", "challenger.pt", "--incumbent", "incumbent.pt",
        ])

