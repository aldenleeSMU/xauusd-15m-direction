Vendored from https://github.com/agent-next/polymarket-paper-trader
Commit: 55bb35b7956815c71f5fb58292b2d1e859abff05 (version 0.4.13).

Only the pure `models.py` and `orderbook.py` modules are included, with the
orderbook import changed to the package-relative `.models`. No upstream engine,
API client, CLI, MCP server, remote inference, or leaderboard client is included.
The upstream MIT license is preserved in LICENSE.

The containing ledger validates raw market/book evidence, bounds prices, and
performs accounting in Decimal. The upstream float depth walker provides an
independent FOK depth check against the exact same validated snapshot. This
simulation does not model queue priority, venue impact, or real-order latency.
