"""Training metrics logging and charting (Phase 5).

`MetricsLog` appends one JSON line per training iteration to a file so
training can be tracked live and plotted afterwards. `plot_metrics` renders
a PNG chart with matplotlib (Agg backend, no display needed).
"""
from __future__ import annotations

import json
import os


class MetricsLog:
    """Append-only JSONL log of per-iteration training metrics."""

    FIELDS = (
        "iteration", "reward", "loss", "decisions", "winner", "reason",
        "policy_loss", "value_loss", "entropy", "approx_kl",
        "clip_fraction", "games", "wins", "losses", "draws",
        "message_cap_draws", "matchup_metrics",
    )

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def record(self, iteration: int, reward: float, loss: float = 0.0,
               decisions: int = 0, winner: int | None = None,
               reason: int | None = None, policy_loss: float | None = None,
               value_loss: float | None = None, entropy: float | None = None,
               approx_kl: float | None = None,
               clip_fraction: float | None = None,
               games: int = 1, wins: int = 0, losses: int = 0,
               draws: int = 0, message_cap_draws: int = 0,
               matchup_metrics: dict | None = None) -> None:
        """Append one iteration.

        Outcome counts are for this iteration only. ``draws`` includes every
        draw, including message-cap draws; ``message_cap_draws`` is the subset
        of draws that reached the engine message cap. Consequently
        ``message_cap_draws <= draws`` and message-cap draws are not counted
        twice.
        """
        if min(wins, losses, draws, message_cap_draws) < 0:
            raise ValueError("outcome counts must not be negative")
        if message_cap_draws > draws:
            raise ValueError("message-cap draws must be included in draws")
        row = {"iteration": iteration, "reward": reward, "loss": loss,
               "decisions": decisions, "winner": winner, "reason": reason,
               "policy_loss": policy_loss, "value_loss": value_loss,
               "entropy": entropy, "approx_kl": approx_kl,
               "clip_fraction": clip_fraction, "games": games,
               "wins": wins, "losses": losses, "draws": draws,
               "message_cap_draws": message_cap_draws,
               "matchup_metrics": matchup_metrics or {}}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    @classmethod
    def load(cls, path: str) -> list[dict]:
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


def plot_metrics(log_path: str, out_png: str, window: int = 10) -> str:
    """Render a training-progress chart (reward + rolling mean + loss)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = MetricsLog.load(log_path)
    if not rows:
        raise ValueError(f"no metrics in {log_path}")
    iters = [r["iteration"] for r in rows]
    rewards = [r["reward"] for r in rows]
    losses = [r["loss"] for r in rows]
    decisions = [r["decisions"] for r in rows]

    def rolling(xs, w):
        out, acc = [], 0.0
        for i, v in enumerate(xs):
            acc += v
            if i >= w:
                acc -= xs[i - w]
            out.append(acc / min(i + 1, w))
        return out

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    ax = axes[0]
    ax.plot(iters, rewards, alpha=0.35, label="rollout reward", color="tab:blue")
    ax.plot(iters, rolling(rewards, window), label=f"rolling mean (w={window})",
            color="tab:blue", linewidth=2)
    ax.axhline(0.5, ls="--", color="gray", label="draw value")
    ax.set_ylabel("agent score")
    ax.set_title("PPO training on ocgcore.dll")
    ax.legend(loc="best")

    ax = axes[1]
    ax.plot(iters, losses, color="tab:orange")
    ax.set_ylabel("PPO loss")
    ax.set_title("Actor-critic loss")

    ax = axes[2]
    ax.plot(iters, decisions, color="tab:green")
    ax.set_ylabel("decisions per update")
    ax.set_xlabel("iteration")
    ax.set_title("Decisions made per PPO update (real engine prompts)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png
