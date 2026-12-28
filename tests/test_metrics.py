"""Tests for training metrics logging and charting (Phase 5)."""
import json
import os

import pytest

from kaiba_zero.cli import main
from kaiba_zero.metrics import MetricsLog, plot_metrics

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "ygopro", "ocgcore.dll"))),
    reason="ocgcore.dll not present",
)

DECK = [str(32864)] * 40


def test_metrics_log_roundtrip(tmp_path):
    log = MetricsLog(str(tmp_path / "m.jsonl"))
    log.record(0, reward=1.0, loss=0.5, decisions=12, winner=0, reason=1,
               wins=1, losses=0, draws=0, message_cap_draws=0)
    log.record(1, reward=0.0, loss=0.4, decisions=0, winner=1, reason=2,
               wins=0, losses=1, draws=0, message_cap_draws=0)
    rows = MetricsLog.load(str(tmp_path / "m.jsonl"))
    assert len(rows) == 2
    assert rows[0]["reward"] == 1.0 and rows[1]["winner"] == 1
    assert rows[0]["decisions"] == 12
    assert rows[0]["wins"] == 1 and rows[1]["losses"] == 1


def test_metrics_log_serializes_aggregate_outcomes(tmp_path):
    log = MetricsLog(str(tmp_path / "m.jsonl"))
    log.record(4, reward=0.5, games=5, wins=2, losses=1, draws=2,
               message_cap_draws=1)
    row = json.loads((tmp_path / "m.jsonl").read_text().splitlines()[0])
    assert row["games"] == 5
    assert row["wins"] == 2
    assert row["losses"] == 1
    assert row["draws"] == 2
    assert row["message_cap_draws"] == 1
    assert row["message_cap_draws"] <= row["draws"]


def test_metrics_log_includes_backward_compatible_matchup_diagnostics(tmp_path):
    log = MetricsLog(str(tmp_path / "m.jsonl"))
    log.record(0, reward=0.5, matchup_metrics={
        "random|deck123|seat=0": {
            "games": 2, "reward_total": 1.0, "decisions": 7,
            "wins": 1, "draws": 0, "losses": 1,
        },
    })
    row = json.loads((tmp_path / "m.jsonl").read_text().splitlines()[0])
    assert row["matchup_metrics"]["random|deck123|seat=0"]["reward_total"] == 1.0
    assert row["matchup_metrics"]["random|deck123|seat=0"]["decisions"] == 7


def test_metrics_log_rejects_double_counted_message_cap_draws(tmp_path):
    log = MetricsLog(str(tmp_path / "m.jsonl"))
    with pytest.raises(ValueError, match="included in draws"):
        log.record(0, reward=0.5, draws=0, message_cap_draws=1)


def test_plot_metrics_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    log = MetricsLog(str(tmp_path / "m.jsonl"))
    for i in range(15):
        log.record(i, reward=i % 2, loss=1.0 / (i + 1), decisions=i)
    out = plot_metrics(str(tmp_path / "m.jsonl"), str(tmp_path / "chart.png"))
    assert os.path.exists(out) and os.path.getsize(out) > 1000


def test_plot_metrics_empty_raises(tmp_path):
    log = MetricsLog(str(tmp_path / "empty.jsonl"))
    open(str(tmp_path / "empty.jsonl"), "w").close()
    with pytest.raises(ValueError):
        plot_metrics(str(tmp_path / "empty.jsonl"), str(tmp_path / "x.png"))


def test_cli_train_live_progress_and_log(tmp_path, capsys, monkeypatch):
    from kaiba_zero.engine.base import DuelResult
    monkeypatch.setattr(
        "kaiba_zero.agent.trainer.PPOTrainer._play_one",
        lambda self, seed, matchup, agent_player: (
            [], DuelResult(winner=0, turns=1)),
    )
    log_path = tmp_path / "train.jsonl"
    chart_path = tmp_path / "chart.png"
    main(["train", "--deck", *DECK, "--iterations", "2", "--seed", "5",
          "--log", str(log_path), "--chart", str(chart_path)])
    out = capsys.readouterr().out
    assert "update 1" in out and "reward=" in out  # live progress lines
    rows = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    assert len(rows) == 2 and all("reward" in r and "loss" in r for r in rows)
    assert chart_path.exists()


def test_cli_chart_command(tmp_path, capsys):
    log_path = tmp_path / "m.jsonl"
    log = MetricsLog(str(log_path))
    for i in range(5):
        log.record(i, reward=0.5)
    out_png = tmp_path / "c.png"
    main(["chart", "--log", str(log_path), "--out", str(out_png)])
    assert "chart saved" in capsys.readouterr().out
    assert out_png.exists()

