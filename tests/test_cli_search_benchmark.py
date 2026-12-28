from kaiba_zero.cli import main
from kaiba_zero.deck import Deck


def test_search_benchmark_cli_reports_paired_results(
        tmp_path, monkeypatch, capsys):
    heldout = []
    for index in range(2):
        path = tmp_path / f"heldout-{index}.ydk"
        path.write_text(Deck(main=list(range(
            100 + index * 40, 140 + index * 40))).to_ydk())
        heldout.append(path)
    checkpoint = tmp_path / "policy.pt"
    calls = []

    monkeypatch.setattr("kaiba_zero.cli.load_checkpoint", lambda path: "network")

    def fake_benchmark(deck, opponent, net, **kwargs):
        calls.append((deck.main[0], opponent.main[0], net, kwargs))
        return {
            "baseline": {
                "wins": 2, "draws": 0, "losses": 2, "score": 0.5,
                "seconds_per_game": 0.1,
            },
            "search": {
                "wins": 3, "draws": 0, "losses": 1, "score": 0.75,
                "seconds_per_game": 0.3,
            },
            "paired_score_delta": 0.25,
            "paired_score_ci95": [0.0, 0.5],
            "added_seconds_per_game": 0.2,
            "games": 4,
            "seed_start": 7,
        }

    monkeypatch.setattr("kaiba_zero.cli.benchmark_search", fake_benchmark)
    main([
        "search-benchmark", "--deck", *[str(code) for code in range(1, 41)],
        "--heldout-files", *[str(path) for path in heldout],
        "--checkpoint", str(checkpoint),
        "--games", "4", "--seed", "7", "--top-k", "2",
        "--prompt-budget", "1", "--opponent-policy", "random",
    ])

    assert calls == [
        (1, 100, "network", {
            "n_games": 4,
            "seed": 7,
            "top_k": 2,
            "prompt_budget": 1,
            "rollout_samples": 1,
            "stochastic_rollouts": False,
            "opponent_policy": "random",
            "max_messages": 200000,
        }),
        (1, 140, "network", {
            "n_games": 4,
            "seed": 7,
            "top_k": 2,
            "prompt_budget": 1,
            "rollout_samples": 1,
            "stochastic_rollouts": False,
            "opponent_policy": "random",
            "max_messages": 200000,
        }),
    ]
    output = capsys.readouterr().out
    assert "baseline W/D/L: 2/0/2" in output
    assert "search W/D/L: 3/0/1" in output
    assert "paired score delta (search - baseline): +0.250" in output
    assert "95% CI 0.000-0.500" in output
    assert "added time: +0.200s/game" in output

