# Polymarket paper simulation

The forecast estimates a broker midpoint outcome. The simulator evaluates a separate question. Could a hypothetical account have bought a matching gold Up/Down contract at an observed ask, within the policy's price and depth limits?

The [worker](../backend/paper_sim/paper.py) accepts an asynchronous snapshot provider. New entries require a fresh live XAUUSD snapshot with verified clock alignment, a passing replay check and a qualifying forecast. The synthetic demo stays in replay mode and cannot trigger paper positions.

1. The worker identifies the 15-minute market from the candle's UTC start time and reads public event and order-book data.
2. The [ledger](../backend/paper_sim/paper_core.py) checks the contract window, reference source, outcome mapping, fees, freshness and executable depth.
3. Separate LightGBM and Brownian accounts evaluate minutes 3, 5 and 10. These are six alternative policies with independent cash balances. Combining the accounts would change the exposure.
4. The [minute-3 experiments](../backend/paper_sim/paper_experiments.py) freeze the LightGBM majority side. They compare an immediate hypothetical fill with waiting for an ask at or below 50¢ or 40¢. Later forecasts do not reverse that choice.
5. The simulator records decisions and fills locally in SQLite. Only confirmed venue outcomes settle simulated positions. Midpoint labels remain in the research journal.

The tests use generated books and mocked HTTP responses. They cover rejected contracts, stale books, fee-inclusive depth, delayed entries, duplicate prevention, restart behavior and settlement. Run them without network access from the repository root.

```sh
python -m pytest -q tests/test_paper_core.py tests/test_paper_service.py tests/test_paper_experiments.py
```

The full private terminal supplied the live snapshot bridge and account screens. This public edition includes the simulation library and its tests. The standalone dashboard displays forecast replay. No venue connection is required to run either example.

A snapshot fill assumes the displayed liquidity remains available to the simulated taker. It cannot establish queue priority, market impact, a live fill or economic returns. Contract formats, fees and venue data can change independently of this research snapshot.

[Vendored order-book helpers and attribution](../backend/paper_sim/paper_vendor/PROVENANCE.md)
