"""CLI tests for the train/deck-optimization loop command."""
from __future__ import annotations

from pathlib import Path

from kaiba_zero.cli import main
from kaiba_zero.deck import Deck

DECK = [str(code) for code in range(1, 41)]
OPP = [str(code) for code in range(41, 81)]


def test_loop_cli_runs_rounds_and_emits_final_deck(
        tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "loop.jsonl"
    calls = {}

    def fake_train(self, *, iterations, seed_start, log, verbose, every):
        calls["train"] = (
            iterations, seed_start, log is not None, verbose, every)

    def fake_decksearch(deck, opponent, *, n_games, seed):
        calls["decksearch"] = (deck.main[0], opponent.main[0], n_games, seed)

        class FakeSearch:
            fitness = 0.42
            iterations = 3

            def run(self, steps=0, seed_start=0, early_stop=True):
                calls["run"] = (steps, seed_start, early_stop)
                return Deck(main=list(range(1, 41)))

        return FakeSearch()
    monkeypatch.setattr("kaiba_zero.cli.DeckSearch", fake_decksearch)
    monkeypatch.setattr("kaiba_zero.cli.MetricsLog", lambda path: object())
    monkeypatch.setattr("kaiba_zero.cli.PolicyNetwork", lambda: "network")

    class FakeTrainer:
        deck = None
        games_played = 0
        train = fake_train

    def fake_ppotrainer(net, deck, *, lr, opponent_decks):
        calls["trainer"] = (net == "network", deck.main[0], lr,
                            [d.main[0] for d in opponent_decks])
        return FakeTrainer()

    monkeypatch.setattr("kaiba_zero.cli.PPOTrainer", fake_ppotrainer)
    monkeypatch.setattr("torch.manual_seed", lambda seed: None)

    main([
        "loop", "--deck", *DECK, "--opponent", *OPP,
        "--rounds", "3", "--train-iters", "4", "--opt-steps", "6",
        "--games", "2", "--lr", "0.001", "--seed", "7",
        "--log", str(log_path),
    ])

    assert calls["trainer"] == (True, 1, 0.001, [41])
    assert calls["train"] == (4, 7, True, True, 1)
    assert calls["decksearch"] == (1, 41, 2, 9)
    assert calls["run"] == (6, 4007, True)
    output = capsys.readouterr().out
    assert "round 0" in output
    assert "round 1" in output
    assert "round 2" in output
    assert "final deck" in output.lower() or "deck" in output.lower()
