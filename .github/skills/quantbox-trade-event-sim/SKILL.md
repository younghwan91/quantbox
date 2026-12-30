---
name: quantbox-trade-event-sim
description: |
  Decision tree for canonical backtest engine selection (TradeEventSim vs VectorizedBacktest).
  Use when running backtests or considering simulation reimplementation.
  Triggers: trade sim, collect_trades, canonical, straddle backtest, reimplement
license: MIT
---

# Trade Event Sim — Canonical Engine Selection

## Purpose

There are 2 backtest engines in QuantBox. Choose correctly and never reimplement — subtle details make divergence easy.

## Decision Tree: Which Engine?

```
What strategy are you backtesting?

├─ VolStraddle (VR Directional, MA Cluster, Donchian)?
│  └─ MUST USE: TradeEventSim (quantbox/backtest/trade_sim.py)
│     • Intra-bar SL/TP resolution (high/low)
│     • Slot contention (portfolio_sim)
│     • Production metrics (PF, Calmar, EV)
│     • Cost model: `cfg.round_trip_cost`
│     • ✓ Canonical baseline for VR Squeeze
│
├─ RubberBand (directional fade, single-leg)?
│  └─ MAY USE: VectorizedBacktest (legacy, deprecating)
│     • Signal arrays, close-to-close PnL
│     • Fast iteration (pre-baked signals)
│     • NOT recommended for new work
│
└─ Uncertain?
   └─ DEFAULT: TradeEventSim
      • Always safe for straddle work
```

## Import Rule (Absolute)

### ✓ CORRECT: Import from Trade Sim
```python
# MA Cluster: live entry function, exits checked on 15m bars
from quantbox.backtest.sim_core import run_ma_cluster_live_fine_exits
from quantbox.backtest.trade_sim import compute_metrics, portfolio_sim
from quantbox.research.harness import MarketData
from quantbox.strategy.vol_straddle.config import VolStraddleConfig

cfg = VolStraddleConfig()
data = MarketData.load(cfg.symbol_whitelist).data  # reads data/cache_extended
trades, directions = run_ma_cluster_live_fine_exits(data, return_directions=True)
pnl = portfolio_sim(trades, cfg.max_concurrent, directions=directions, dir_diversity=True)
years = max(len(d["close"]) for d in data.values()) / (4 * 24 * 365)
print(compute_metrics(pnl, years, portfolio_size=cfg.max_concurrent))
```

For VR Directional use `collect_trades(cfg_dict, data_15m, data_1h, data_4h, "D_mom8", tf_group=G_4TF)`; its docstring lists the config keys and the precomputed arrays it needs.

### ✗ WRONG: Reimplement
```python
# DO NOT DO THIS — you will diverge from production
def my_collect_trades(symbol, klines, signals):
    # Custom trade logic here
    # Likely to miss edge cases in:
    # - momentum=0 handling
    # - squeeze counter reset
    # - SL/TP dedup order
    ...
```

## Why Never Reimplement

The `trade_sim.py` file contains incident-driven refinement:
- **Momentum=0 handling** (r53): Trades expire on direction change
- **Squeeze counter reset** (r50): Resets when volatility crosses threshold
- **Dedup order** (trade_sim.py:180-195): Filters duplicate SL triggers
- **Intra-bar SL/TP** (trade_sim.py:142-165): High/low prices, not close only
- **Slot contention** (trade_sim.py:510-540): Portfolio-level slot limits
- **Cost model**: read from `cfg.round_trip_cost`

**If you reimplement any of these, you WILL diverge from backtest results.**

Reference: `quantbox/backtest/trade_sim.py` docstring (lines 1-26)

## Cost Model Verification

The only source is the config: `VolStraddleConfig().round_trip_cost` = 2 × (`fee_rate` + `slippage_rate`). The simulators read it when `cost` is not given. Do not pass a literal.

## Pipeline Order (Checklist)

When running a backtest:
1. ❏ Load real klines with `MarketData.load()` (no synthetic data; it warns about gaps)
2. ❏ Collect trades with a function above; do not generate signals yourself
3. ❏ `portfolio_sim(trades, cfg.max_concurrent, ...)` (slot contention)
4. ❏ `compute_metrics(pnl, data_years, portfolio_size=...)`

## Testing Verification

Run the canonical baseline test:
```bash
uv run pytest tests/test_trade_sim.py -v
uv run pytest tests/test_backtest_live_parity.py -v
```

If either fails, the cost model or trade logic has diverged.

## References
- **Canonical engine**: `quantbox/backtest/trade_sim.py` (lines 1-26 docstring)
- **Engine comparison**: ``quantbox/backtest/trade_sim.py` (engine docstrings)
- **Tests**: `tests/test_trade_sim.py`, `tests/test_fine_exit_mechanics.py`

## When to Use This Skill

- Before starting a backtest (choose engine correctly)
- When considering a custom backtest implementation (check this first — probably not needed)
- When backtest/live numbers diverge unexpectedly (verify cost model and import path)
- When debugging trade-level issues (use collect_trades directly, examine output)
