import json

import pytest

from kaiba_zero.agent.policy import PolicyNetwork
from kaiba_zero.cli import main
from kaiba_zero.deck import Deck, DeckError
from kaiba_zero.format import DEFAULT_FORMAT_PATH
from kaiba_zero.heldout import create_heldout_manifest, load_heldout_suite


def _write_deck(path, start):
    path.write_text(
        Deck(main=list(range(start, start + 40))).to_ydk(),
        encoding="utf-8")


def test_heldout_create_cli_writes_versioned_suite(tmp_path, capsys):
    first = tmp_path / "first.ydk"
    second = tmp_path / "second.ydk"
    manifest = tmp_path / "suite.json"
    _write_deck(first, 100)
    _write_deck(second, 200)

    main([
        "heldout-create", "--output", str(manifest),
        "--suite", "testing", "--version", "v2",
        "--deck-entry", "Combo One", "combo", str(first),
        "--deck-entry", "Control Two", "control", str(second),
    ])

    suite = load_heldout_suite(str(manifest))
    assert suite.name == "testing"
    assert suite.version == "v2"
    assert "2 decks" in capsys.readouterr().out


def test_heldout_create_cli_rejects_deck_illegal_in_selected_format(tmp_path):
    first = tmp_path / "first.ydk"
    second = tmp_path / "second.ydk"
    manifest = tmp_path / "suite.json"
    illegal = Deck(main=[69015963] * 3 + [
        483, 2511, 10000, 27551, 32864, 35699, 39015, 41777, 44818,
        50755, 56889, 59080, 62121, 96540, 98905, 102380, 102381,
        102382, 111280, 114932, 122520, 123709, 126218, 128454, 131182,
        132308, 135598, 164710, 168917, 176392, 191749, 197042, 59438930,
        209710, 212652, 213326, 218704,
    ])
    first.write_text(illegal.to_ydk(), encoding="utf-8")
    _write_deck(second, 200)

    with pytest.raises(DeckError, match="Cyber-Stein"):
        main([
            "heldout-create", "--output", str(manifest),
            "--format-file", str(DEFAULT_FORMAT_PATH),
            "--suite", "testing", "--version", "v1",
            "--deck-entry", "Combo One", "combo", str(first),
            "--deck-entry", "Control Two", "control", str(second),
        ])


def test_league_evaluate_reads_manifest_and_persists_provenance_report(
        tmp_path, monkeypatch):
    first = tmp_path / "first.ydk"
    second = tmp_path / "second.ydk"
    _write_deck(first, 100)
    _write_deck(second, 200)
    manifest_path = tmp_path / "suite.json"
    suite = create_heldout_manifest(
        str(manifest_path), "holdout-tcg", "2026-12-v1",
        [
            ("Combo", "combo", str(first)),
            ("Control", "control", str(second)),
        ],
    )
    report_path = tmp_path / "reports" / "evaluation.json"
    monkeypatch.setattr(
        "kaiba_zero.cli.load_checkpoint",
        lambda path: PolicyNetwork())
    monkeypatch.setattr(
        "kaiba_zero.cli.benchmark_promotion",
        lambda *args, **kwargs: {
            "challenger": {
                "wins": 2, "draws": 0, "losses": 2, "score": 0.5,
                "seconds_per_game": 0.1,
            },
            "incumbent": {
                "wins": 1, "draws": 1, "losses": 2, "score": 0.5,
                "seconds_per_game": 0.1,
            },
            "per_deck": [
                {"challenger_score": 0.5, "incumbent_score": 0.5,
                 "paired_score_delta": 0.0},
                {"challenger_score": 0.5, "incumbent_score": 0.5,
                 "paired_score_delta": 0.0},
            ],
            "paired_score_delta": 0.0,
            "paired_score_ci95": [-0.5, 0.5],
            "promotion_recommended": False,
            "heldout_decks": 2,
            "games": 4,
            "seed_start": 3,
        },
    )

    main([
        "league-evaluate",
        "--deck", *[str(code) for code in range(1, 41)],
        "--heldout-manifest", str(manifest_path),
        "--challenger", str(tmp_path / "candidate.pt"),
        "--incumbent", str(tmp_path / "incumbent.pt"),
        "--games-per-deck", "2", "--seed", "3",
        "--report", str(report_path),
    ])

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["format"] == "yugioh-ai-evaluation-report-v1"
    assert report["benchmark"] == "league-evaluate"
    assert report["heldout"]["suite"] == {
        "name": suite.name,
        "version": suite.version,
        "manifest_sha256": suite.manifest_sha256,
    }
    assert [entry["sha256"] for entry in report["heldout"]["decks"]] == [
        entry.sha256 for entry in suite.decks]
    assert report["result"]["paired_score_delta"] == 0.0
    assert report["seed"] == 3

