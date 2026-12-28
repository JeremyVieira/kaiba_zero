# Contributing

Thanks for your interest in kaiba_zero.

## Ground rules

- **Real engine only.** Every duel runs through `ocgcore.dll`. No simulated ruleset.
- **Hidden information is masked.** The agent never sees the opponent's hand, facedown cards, or deck order.
- **Policy and deck builder are separate.** They train in alternating rounds, never jointly.
- **Held-out decks are sacred.** Invoked and Phantom Knights are evaluation-only. Never tune on them.
- **Promotion requires evidence.** A challenger is promoted only when its paired 95% CI vs the incumbent is wholly above zero on at least two held-out decks.

## How to contribute

1. Open an issue to discuss the change.
2. Fork the repo, create a branch, and make your change.
3. Run the test suite: `python -m pytest tests/`
4. Submit a pull request with a clear description.

## Testing

```powershell
python -m pytest tests/
```

## Code style

Keep changes small and focused. Prefer clarity over cleverness. Every file in `kaiba_zero/` should import cleanly and pass `python -m kaiba_zero --help`.

## Questions

Open an issue — we'd rather discuss before you write a lot of code.
