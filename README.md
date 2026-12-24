<div align="center">

<img alt="quantbox" src="docs/images/brand/mark.svg" height="64">

# quantbox

**Binance USDT-M futures Volatility Ratio Squeeze and MA Cluster breakout trading system.**

Numba backtesting and live execution share the exact same `TradingStrategy` code path. Educational and research purposes only.

[![CI](https://github.com/younghwan91/quantbox/actions/workflows/ci.yml/badge.svg)](https://github.com/younghwan91/quantbox/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Quick start](#quick-start) · [Docs](docs/guide.md) · [Strategies](docs/STRATEGIES.md) · [Manual](MANUAL.md) · [한국어](README.ko.md)

</div>

<p align="center">
  <img alt="Six-year weekly signal timeline for VR Squeeze and MA Cluster from 2020 to 2026" src="docs/backtest_results/202603/20260308_signal_timeline_6yr.png" width="760">
</p>
<p align="center"><sub>Six-year signal cadence for VR Squeeze and MA Cluster (2020-03 to 2026-03). Research archive, not a live track record.</sub></p>

## Quick start

Verify backtest-live parity without API keys or downloaded market data:

```bash
git clone https://github.com/younghwan91/quantbox.git && cd quantbox
uv sync --dev
uv run pytest tests/test_sim_core_live_parity.py tests/test_scan_gates.py tests/test_fine_exit_mechanics.py tests/test_backtest_plausibility.py -m "not slow" --no-cov -q
```

Expected: `44 passed, 1 deselected` in about 10 seconds. These run on in-memory data and check that the simulator replays the live MA Cluster signal function, that the live scan applies the BTC gate, that simulated entries, exits and costs match hand-calculated trades, and that lookahead-looking backtests are rejected.

To run one paper-trading cycle with Binance API keys:

```bash
cp .env.example .env   # fill in BINANCE_API_KEY and BINANCE_API_SECRET
uv run python -m quantbox.scalper --strategy vol_straddle --paper --once
```

This evaluates completed candles and logs signals without placing real orders. Run the full fast test suite anytime without credentials via `uv run pytest tests/ -v`.

## What it does

- **Multi-strategy breakout signals** — `VR Directional` (`D_mom8` on 15m/30m/1h/4h) and `MA Cluster Squeeze` (4h SMA 20/50/100/200 breakout) share a 10-slot pool; `Donchian` (`DC_vol50`) is implemented and disabled by default.
- **Unified live and backtest path** — Identical `TradingStrategy` Protocol signal logic runs across the Numba-accelerated backtest engines (`vectorized_backtest.py`, `trade_sim.py`) and the live scalper.
- **Multi-layer execution guards** — Server-side STOP and trailing brackets, Limit Chaser, Market Fallback verification, Max Drawdown Breaker, Daily Loss Limit, `ExposureGuard`, and SQLite `ReconJournal` protect live sessions.
- **Operational visibility** — Includes a real-time Streamlit dashboard, a trade journal CLI, and two-way Discord bot and webhook alerts.

## Strategies

| Strategy | Timeframe | Status | Mechanism | Reference |
|---|---|---|---|---|
| **VR Directional (`D_mom8`)** | 15m · 30m · 1h · 4h | Active | VR compression (`ATR(8)/ATR(56) < 0.50`) + 8-bar momentum | [docs/STRATEGIES.md](docs/STRATEGIES.md) |
| **MA Cluster Squeeze** | 4h | Active | Breakout after SMA(20/50/100/200) convergence | [docs/STRATEGIES.md](docs/STRATEGIES.md) |
| **Donchian (`DC_vol50`)** | 4h | Disabled by default | 50-bar channel breakout + 2.5× volume spike | [docs/STRATEGIES.md](docs/STRATEGIES.md) |
| **VR Straddle (`S_d8`) / RubberBand** | — | Disabled / legacy | Historical straddle and mean-reversion paths | `quantbox/strategy/` |

## Configuration

API keys, Discord tokens, webhook URLs, and channel IDs are read exclusively from `.env` (gitignored). If required values are missing or left as `.env.example` placeholders (`your_...`), config validation refuses to start, including in `--paper` mode.

Strategy parameters live in `quantbox/strategy/vol_straddle/config.py` (`VolStraddleConfig`). Do not put them in `.env`: a `VS_*` variable there overrides the default without notice.

## Monitoring & CLI

```bash
bash scripts/start_dashboard.sh start   # Streamlit dashboard at http://localhost:8501
bash scripts/start_dashboard.sh status  # Check dashboard status
bash scripts/start_dashboard.sh stop    # Stop dashboard
# The dashboard has no login, so it listens on localhost only. From another machine:
#   ssh -L 8501:localhost:8501 <server>

python3 scripts/journal.py              # Today's trades and overall summary
python3 scripts/journal.py symbols      # PnL ranking by symbol
python3 scripts/journal.py last 10      # Last 10 trades
python3 scripts/journal.py strategy     # Performance by strategy
# journal.py reads live trades only. For paper trades:
#   python3 scripts/query_journal.py --db data/journal_paper.sqlite
```

## Caveats

- **Educational and research only** — Execution results are not presented as evidence of profitability; cryptocurrency futures carry substantial risk of loss.
- **Hedge Mode required for live orders** — Running without `--paper` places real orders; enable Binance Hedge Mode and configure `.env` first.
- **Completed bars only** — Signal and cross-timeframe logic read closed candles only to prevent lookahead bias.

## Docs

| Document | Contents |
|---|---|
| [Architecture & Reference Guide](docs/guide.md) | Architecture diagram, safety guards, dual-engine backtest, project structure |
| [Strategy Reference](docs/STRATEGIES.md) | Active and disabled strategies, entry/exit rules, and risk gates |
| [Operations Manual](MANUAL.md) | Detailed setup, live trading checklist, and operational commands |
| [Backtest Archive](docs/backtest_results/README.md) | Commit-linked research records (not a live track record) |

Out-of-sample validation findings, including strategies that failed out of sample, are published in [crypto-quant-insights](https://github.com/younghwan91/crypto-quant-insights).

## More from the same author

- [crypto-quant-insights](https://github.com/younghwan91/crypto-quant-insights) — fourteen chart-backed lessons from validating this system.
- [crypto-pair-trading](https://github.com/younghwan91/crypto-pair-trading) — event-driven statistical-arbitrage framework with shared backtest and live execution.
- [kiwoom-client](https://github.com/younghwan91/kiwoom-client) — Kiwoom REST API client for Korean equities.
- [fin-checkup](https://github.com/younghwan91/fin-checkup) — financial health check-up for Korean listed companies from DART filings.

## Contributing

Run the test suite before opening a pull request:

```bash
uv run pytest tests/ -v
```

Issues and pull requests are welcome.

## License

[MIT](LICENSE) © 2026 Younghwan Chae
