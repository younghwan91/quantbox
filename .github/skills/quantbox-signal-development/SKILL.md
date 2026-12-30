---
name: quantbox-signal-development
description: |
  Workflow for developing and validating new trading signals: data download → engine selection → baseline validation.
  Use when creating new signal functions or testing signal hypotheses.
  Triggers: signal development, numba, signal generation, data download, backtest baseline, jit
license: MIT
---

# Signal Development Workflow

## Purpose

Signals are the core logic driving trade entry. This workflow ensures signal correctness before backtest/live deployment.

## Complete Workflow (4 Phases)

### Phase 1: Data Preparation
```python
# Download first with scripts/download_6yr_data.py; MarketData reads data/cache_extended.
from quantbox.research.harness import MarketData
from quantbox.strategy.vol_straddle.config import VolStraddleConfig

cfg = VolStraddleConfig()
data = MarketData.load(cfg.symbol_whitelist).data  # aligns to one 15m grid, warns about gaps
for symbol, d in data.items():
    assert len(d["close"]) >= cfg.warmup_15m, f"{symbol} has insufficient warmup bars"
```

**Checklist**:
- ❏ Data sourced from Binance API (no synthetic/mock data)
- ❏ Symbols sourced from `VolStraddleConfig().symbol_whitelist` (never hardcoded)
- ❏ Download includes sufficient warmup period (`cfg.warmup_15m` = 200 bars by default)
- ❏ Most recent bar timestamp < now (no forward-looking data)

### Phase 2: Signal Function Implementation

#### Option A: Single-Timeframe Signal (15m)
```python
import numba

@numba.jit(nopython=True)
def my_signal_15m(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
    """
    Generate binary entry signal (1 = long bias, -1 = short bias, 0 = neutral).

    Args:
        closes, highs, lows: OHLC bar data (completed bars only, no lookahead)

    Returns:
        signal: binary array of same length as inputs
    """
    n = len(closes)
    signal = np.zeros(n, dtype=np.int64)

    for i in range(20, n):  # Start after warmup
        # Example: simple SMA crossover
        sma_short = np.mean(closes[i-5:i])
        sma_long = np.mean(closes[i-20:i])

        if sma_short > sma_long:
            signal[i] = 1
        elif sma_short < sma_long:
            signal[i] = -1

    return signal

# Verify Numba compiles
d = data['SUIUSDT']
signal_15m = my_signal_15m(d['close'], d['high'], d['low'])
assert len(signal_15m) == len(d['close'])
print("✓ Numba JIT compiled successfully")
```

#### Option B: Multi-Timeframe Signal (15m + 1h + 4h)
```python
@numba.jit(nopython=True)
def my_signal_mtf(closes_15m, closes_1h, closes_4h, ratio_1h=4, ratio_4h=16) -> np.ndarray:
    """Multi-TF signal with completed bar rule."""
    n = len(closes_15m)
    signal = np.zeros(n, dtype=np.int64)

    for i in range(50, n):  # Warmup
        # 15m baseline
        sma_15m = np.mean(closes_15m[i-5:i])

        # 1h confirmation: MUST use completed bar
        j_1h = (i // ratio_1h) - 1  # ← Critical: -1 for completed bar
        if j_1h >= 20:  # Ensure enough data
            sma_1h = np.mean(closes_1h[j_1h-20:j_1h])
        else:
            continue

        # 4h trend: MUST use completed bar
        j_4h = (i // ratio_4h) - 1  # ← Critical: -1 for completed bar
        if j_4h >= 5:
            trend_4h = closes_4h[j_4h] > np.mean(closes_4h[j_4h-5:j_4h])
        else:
            continue

        # Multi-TF logic
        if sma_15m > sma_1h and trend_4h:
            signal[i] = 1
        elif sma_15m < sma_1h and not trend_4h:
            signal[i] = -1

    return signal
```

**Critical Rule**: For multi-TF, always use `j = (i // ratio) - 1` (subtract 1 for completed bar). See CLAUDE.md Rule #2.

**Checklist**:
- ❏ Function decorated with `@numba.jit(nopython=True)`
- ❏ Only numpy operations (no loops that can't be JIT'd)
- ❏ Multi-TF uses `j = (i // ratio) - 1` (not `j = i // ratio`)
- ❏ No lookahead: no access to `closes[i+1]` or future bars
- ❏ Warmup period handled: signals only from `i >= warmup`

### Phase 3: Baseline Validation

Compare against existing working signal for regression.

```python
# Load existing baseline signal
from quantbox.strategy.vol_straddle.signals import (
    compute_momentum, compute_vr, gen_vr_signal, make_direction_momentum,
)

c, h, lo = d['close'], d['high'], d['low']
vr = compute_vr(c, h, lo, 8, 56)
baseline_signal = make_direction_momentum(
    gen_vr_signal(vr, cfg.d_vr_threshold, cfg.warmup_15m), compute_momentum(c, cfg.momentum_period)
)
my_signal = my_signal_15m(c, h, lo)

# Compare agreement
agreement = np.mean(baseline_signal == my_signal) * 100
print(f"Agreement with baseline: {agreement:.1f}%")

# Low agreement is normal for a new idea (the baseline is mostly 0). For a refactor of an
# existing signal it must be 100%.
```

### Phase 4: Backtest with Canonical Engine

Drive the shared simulator with your signal; do not write a trade loop.

```python
import numpy as np

from quantbox.backtest.sim_core import KIND_ACTIVE, sim_drive
from quantbox.backtest.trade_sim import compute_metrics, portfolio_sim

trades = []
for symbol, d in data.items():
    c, h, lo = d["close"], d["high"], d["low"]
    sig = my_signal_15m(c, h, lo)
    pnl, entry, exit_, _, _ = sim_drive(
        c, h, lo,
        np.full(len(c), KIND_ACTIVE, dtype=np.int8), sig != 0, sig.astype(np.int8),
        1, 0,  # no cluster-duration gate
        cfg.d_sl, cfg.d_tp, cfg.d_trail_activate, cfg.d_trail_distance,
        cfg.max_hold_15m, cfg.round_trip_cost, cfg.warmup_15m,
    )
    offset = int(d.get("_offset", 0))
    trades += [(symbol, int(e) + offset, int(x) + offset, float(p)) for p, e, x in zip(pnl, entry, exit_)]

accepted = portfolio_sim(trades, cfg.max_concurrent)
years = max(len(d["close"]) for d in data.values()) / (4 * 24 * 365)
m = compute_metrics(accepted, years, portfolio_size=cfg.max_concurrent)
print(m)

# Minimum viable signal
assert m["PF"] >= 1.5, "Profit factor too low (< 1.5)"
assert m["EV_bp"] > 5, "Expected value too low (< 0.05%)"
assert m["calmar"] > 1.0, "Calmar ratio too low (< 1.0)"
```

## Decision Tree

```
Developing a new signal?

├─ Single-timeframe (15m only)?
│  ├─ YES: Use Phase 1-4 (simpler path)
│  └─ NO: Continue
│
├─ Multi-timeframe (15m + 1h or 4h)?
│  ├─ YES: Use Phase 2B with j = (i // ratio) - 1 rule
│  └─ Critical: Any off-by-one error causes lookahead
│
├─ Before backtest, ask:
│  ├─ Is data real (from Binance) or synthetic?
│  ├─ Are symbols from config or hardcoded?
│  ├─ Is warmup period sufficient?
│  └─ If refactoring a signal, is baseline agreement 100%?
│
└─ If all yes: Proceed to production
```

## Test Command

```bash
# Unit test (Numba compilation + correctness)
uv run pytest tests/test_signals_unit.py -v

# Integration test (backtest parity)
uv run pytest tests/test_backtest_live_parity.py -v

# Multi-TF lookahead detection
uv run pytest tests/test_mtf_lookahead.py -v
```

## References
- **Signal functions**: `quantbox/strategy/vol_straddle/signals.py` (9 Numba JIT functions)
- **Signal reference**: ``quantbox/strategy/vol_straddle/strategy.py` (signal generation)
- **4-phase research structure**: `CLAUDE.md` (Backtest-Live Parity section)
- **Multi-TF rule**: CLAUDE.md Rule #2 (line 99)
- **Tests**: `tests/test_signals_unit.py`, `tests/test_mtf_lookahead.py`
- **Config**: `quantbox/strategy/vol_straddle/config.py` (VolStraddleConfig class)

## When to Use This Skill

- Creating a new signal function for VolStraddle strategy
- Debugging signal output (use baseline comparison)
- Migrating a signal from RubberBand to VolStraddle
- Validating multi-TF signal logic (high lookahead risk)
- Before deploying signal changes to live trading
