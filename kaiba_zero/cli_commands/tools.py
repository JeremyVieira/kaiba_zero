"""Charting, optimization, and training-loop CLI commands."""
from __future__ import annotations

import torch

from ..agent.policy import PolicyNetwork
from ..agent.trainer import PPOTrainer
from ..deck_search import DeckSearch
from ..metrics import MetricsLog, plot_metrics
from .common import _format_for, _load, _load_deck


def cmd_chart(args) -> None:
    out = plot_metrics(args.log, args.out, window=args.window)
    print(f"chart saved to {out}")

def cmd_optimize(args) -> None:
    deck = _load_deck(args)
    opp = _load(
        getattr(args, 'opponent_file', None), args.opponent,
        _format_for(args))
    search = DeckSearch(deck, opp, n_games=args.games, seed=args.seed,
                        patience=args.patience)
    result = search.run(
        steps=args.steps, seed_start=args.seed,
        early_stop=not args.no_early_stop)
    print(f"optimized deck fitness: {search.fitness:.3f} after {search.iterations} mutations")
    print(result.to_ydk())

def cmd_loop(args) -> None:
    deck = _load_deck(args)
    opp = _load(
        getattr(args, 'opponent_file', None), args.opponent,
        _format_for(args))
    torch.manual_seed(args.seed)
    net = PolicyNetwork()
    trainer = PPOTrainer(net, deck, lr=args.lr, opponent_decks=[opp])
    log = MetricsLog(args.log) if args.log else None
    for rnd in range(args.rounds):
        trainer.deck = deck
        trainer.train(
            iterations=args.train_iters,
            seed_start=args.seed + trainer.games_played,
            log=log, verbose=True,
            every=max(1, args.train_iters // 20))
        search = DeckSearch(deck, opp, n_games=args.games, seed=args.seed + rnd)
        deck = search.run(steps=args.opt_steps, seed_start=args.seed + rnd * 2000)
        print(f"round {rnd}: policy updates done, deck fitness {search.fitness:.3f}")
    print(deck.to_ydk())
