"""Domain type definitions — Single Source of Truth.

All primitive NewTypes, Literal aliases, and TypedDicts used across the
execution layer are defined here.  Importing from this module instead of
using raw ``str`` / ``dict`` lets mypy catch cross-boundary mistakes (e.g.
passing a compound PositionKey where an ApiSymbol is expected) at
pre-commit time rather than at live-trading runtime.

Usage example::

    from quantbox.core.types import ApiSymbol, PositionKey, PositionDict

    def _place_order(self, symbol: ApiSymbol, ...) -> ...: ...
    def _close_position(self, pos_key: PositionKey, ...) -> ...: ...
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Literal, NewType

from typing import TypedDict

# round_to_tick / to_api_symbol / ALGO_ORDER_DEAD_STATUSES used to be defined
# here and duplicated (with drift) in the public quantbox-engine repo. Both
# now delegate to binance-quant-engine, the OSS successor — this module keeps
# re-exporting the same three names so every existing `from quantbox.core.types
# import ...` call site is unaffected.
from binance_quant_engine.execution.utils import (
    ALGO_ORDER_DEAD_STATUSES as ALGO_ORDER_DEAD_STATUSES,
    round_to_tick as round_to_tick,
    to_api_symbol as to_api_symbol,
)

# ── Primitive domain types ────────────────────────────────────────────────────

ApiSymbol = NewType("ApiSymbol", str)
"""Pure Binance API symbol, e.g. ``"SUIUSDT"``.

Must never contain a colon (``':'``).  Compound keys like ``"SUIUSDT:LONG"``
are ``PositionKey`` values and must be split before any API call.

Incident #4 (2026-03-08): compound key was passed directly to
``futures_create_order`` → ``APIError(-1022)`` + bracket repair failure.
"""

PositionKey = NewType("PositionKey", str)
"""Internal position dict key.

One-way mode: ``"SUIUSDT"`` (same as ApiSymbol).
Hedge mode:   ``"SUIUSDT:LONG"`` / ``"SUIUSDT:SHORT"``.

Use ``to_api_symbol(pos_key)`` to obtain the ``ApiSymbol`` for API calls.
"""

Side = Literal["BUY", "SELL"]
"""Order side accepted by Binance futures API."""

PositionSide = Literal["LONG", "SHORT", "BOTH"]
"""Hedge-mode position side (``BOTH`` = one-way mode)."""

SignalValue = Literal[-1, 0, 1]
"""Strategy signal value.

-1 = short entry
 0 = no signal
+1 = long entry
"""


# ── Order status constants / symbol & price helpers ──────────────────────────
#
# ALGO_ORDER_DEAD_STATUSES, to_api_symbol, round_to_tick: see the module
# docstring above — re-exported from binance_quant_engine.execution.utils.
# Incident #4 (2026-03-08, compound key → API -1022) and Rule #7 (Binance's
# US/UK cancel-spelling split) are the reasons these exist; both are now
# covered by that package's own tests (test_execution_utils.py).


def floor_to_step(quantity: float, step_size: float, precision: int) -> float:
    """수량을 step_size 배수로 내림한다.

    단순 ``floor(q / step)`` 은 0.3 / 0.1 = 2.9999999999999996 처럼 이미 유효한 수량을
    한 스텝 깎는다. SL 수량이 깎이면 체결 뒤 남은 수량이 보호 없이 방치된다.

    Args:
        quantity: 원래 수량.
        step_size: LOT_SIZE 필터의 stepSize (> 0).
        precision: 결과의 소수점 자릿수.
    """
    steps = quantity / step_size
    nearest = round(steps)
    n = nearest if math.isclose(steps, nearest, rel_tol=1e-9, abs_tol=1e-9) else math.floor(steps)
    return round(n * step_size, precision)


def calc_upnl_pct(entry: float, current: float, signal: int) -> float:
    """Return unrealized PnL as a fraction (e.g., 0.025 = +2.5%).

    Works for both LONG (signal=1) and SHORT (signal=-1).
    """
    if entry <= 0:
        return 0.0
    return (current / entry - 1.0) * signal


def build_trade_record(
    pos: dict,
    fill_price: float,
    notional: float,
    reason: str,
    round_trip_cost: float,
    balance_before: float,
    balance_after: float,
    *,
    symbol: str = "",
    pair_id: str | None = None,
) -> tuple[dict, float]:
    """Build a normalized trade record dict.

    Returns (trade_dict, net_pnl_usd). Uses calc_upnl_pct for PnL.
    Caller provides symbol (api_symbol or compound key) and notional
    (full for normal close, partial for partial close).
    """
    pnl_frac = calc_upnl_pct(pos["entry_price"], fill_price, pos["signal"])
    pnl_pct_val = pnl_frac * 100
    pnl_usd = pnl_frac * notional
    cost = notional * round_trip_cost
    net_pnl = pnl_usd - cost

    from quantbox.core.strategy_names import VR_DIRECTIONAL  # avoid circular

    # MFE/MAE invariant: the fill price is proof the position reached that excursion,
    # so MFE ≥ pnl_pct and MAE ≤ pnl_pct always. Close-bar best_pnl/worst_pnl trackers
    # miss intrabar peaks when server-side trail/SL fires mid-bar (position closes
    # before the bar's evaluate_exit runs), causing impossible mfe<pnl records otherwise.
    mfe_pct = max(pos.get("best_pnl", 0.0) * 100, pnl_pct_val)
    mae_pct = min(pos.get("worst_pnl", 0.0) * 100, pnl_pct_val)

    trade = {
        "symbol": symbol,
        "signal": pos["signal"],
        "entry_price": pos["entry_price"],
        "exit_price": fill_price,
        "pnl_pct": pnl_pct_val,
        "pnl_usd": net_pnl,
        "notional": notional,
        "bars_held": pos["bars_held"],
        "reason": reason,
        "time": datetime.now(timezone.utc).isoformat(),
        "strategy_type": pos.get("strategy_type", VR_DIRECTIONAL),
        "mfe_pct": mfe_pct,
        "mae_pct": mae_pct,
        "entry_time": pos.get("opened_at"),
        "balance_before": balance_before,
        "balance_after": balance_after,
        "straddle_pair_id": pair_id or pos.get("straddle_pair_id"),
    }
    return trade, net_pnl


# ── TypedDict: symbol metadata (from exchange_info + leverage brackets) ───────


class SymInfoDict(TypedDict, total=False):
    """Symbol metadata returned by ``DataMixin.get_symbol_info()``.

    ``total=False`` because the cache is built incrementally: exchange_info
    is fetched first (step_size, tick_size, min_qty, min_notional,
    quantity_precision, price_precision) and max_notional is added later via
    bulk leverage-bracket preload or per-symbol lazy fetch.
    """

    step_size: float
    """LOT_SIZE filter step size — minimum order quantity increment."""

    tick_size: float
    """PRICE_FILTER tick size — minimum price increment."""

    min_qty: float
    """LOT_SIZE minimum quantity."""

    min_notional: float
    """MIN_NOTIONAL filter minimum order value in USDT."""

    max_notional: float | None
    """Maximum position notional at current leverage from leverage brackets.

    ``None`` = API fetch attempted but failed or symbol not found.
    Checked before order placement to avoid ``-2027`` position-limit errors.
    """

    quantity_precision: int
    """Number of decimal places for quantity rounding."""

    price_precision: int
    """Number of decimal places for price rounding."""


# ── TypedDict: live position state ────────────────────────────────────────────


class PositionDict(TypedDict, total=False):
    """Position state stored in ``strategy._positions[pos_key]``.

    ``total=False`` because some fields are strategy-specific (vol_straddle
    vs rubberband) and not always present.  Access optional fields with
    ``.get()`` and provide defaults.
    """

    # ── Core ──────────────────────────────────────────────────────────────
    symbol: str
    """Pure Binance API symbol (ApiSymbol).  Never contains ``':'``."""

    signal: int
    """Entry signal: +1 (long) / -1 (short)."""

    entry_price: float
    """Fill price at position open."""

    notional: float
    """Position notional value in USDT at open (qty × entry_price)."""

    leverage: float
    """Applied leverage multiplier."""

    move_size: float
    """Normalised move size used for SL calculation (1.0 for vol_straddle)."""

    # ── Time tracking ─────────────────────────────────────────────────────
    bars_held: int
    """Number of completed 15m bars this position has been open."""

    max_hold: int
    """Maximum bars before forced exit (default 192 = 48 h)."""

    opened_at: str
    """ISO-8601 UTC timestamp of position open."""

    # ── SL / TP ───────────────────────────────────────────────────────────
    sl: float
    """Stop-loss distance as a fraction (e.g. 0.01 = 1 %)."""

    tp: float
    """Take-profit distance as a fraction (e.g. 0.12 = 12 %)."""

    entry_stop_mult: float
    """SL fraction used at entry — same as ``sl`` for vol_straddle."""

    server_sl_order_id: str | None
    """Binance algo order ID for the server-side stop-loss.  None = not placed."""

    server_tp_order_id: str | None
    """Binance algo order ID for the server-side take-profit.  None = not placed."""

    # ── Trailing stop (R43+) ──────────────────────────────────────────────
    trail_active: bool
    """True once the trailing stop has been activated (peak_gain ≥ threshold)."""

    peak_gain: float
    """Maximum intrabar PnL fraction observed since open."""

    trail_floor: float | None
    """Current trailing stop floor as fraction from entry.  None = not set."""

    # ── Bracket repair ────────────────────────────────────────────────────
    _repair_fail_count: int
    """Consecutive SL bracket-repair failures.  ≥ 3 triggers auto-close."""

    # ── Strategy metadata ─────────────────────────────────────────────────
    strategy_type: str
    """``'vr_directional'``, ``'ma_cluster'``, or ``'donchian'``."""

    tf: str
    """Signal timeframe label: ``'15m'``, ``'1h'``, ``'4h'``."""

    position_side: str | None
    """Hedge mode position side (``'LONG'`` / ``'SHORT'``).  None = one-way."""

    # ── PBT / partial close (rubberband) ─────────────────────────────────
    partial_closed: bool
    """True if a partial close has been executed (PBT flow)."""

    best_pnl: float
    """Best PnL fraction observed (for MFE tracking)."""

    worst_pnl: float
    """Worst PnL fraction observed (for MAE tracking)."""

    highest_since_tp1: float
    """Highest price since partial close for rubberband trail."""

    confidence: int
    """Signal confidence score (0–4, used for CW-Tier sizing)."""

    # ── Balance tracking (Incident #4 / balance_before fix) ──────────────
    balance_before: float | None
    """Account balance at the time this position was opened.

    Captured immediately before ``_place_order()`` and stored in the
    position dict so that the closed ``TradeRecord`` can correctly report
    ``balance_before`` (open-time) vs ``balance_after`` (close-time).

    ``None`` for positions restored from a state file written before
    this field was introduced (fallback: close-time balance used).
    """


# ── TypedDict: closed trade record ───────────────────────────────────────────


class TradeRecord(TypedDict, total=False):
    """Entry in ``scalper._trade_history`` list."""

    symbol: str
    side: str
    strategy_type: str
    entry_price: float
    exit_price: float
    pnl_pct: float
    pnl_usd: float
    bars_held: int
    exit_reason: str
    entry_time: str
    exit_time: str
    tf: str

    # ── Balance P&L attribution ────────────────────────────────────────────
    balance_before: float
    """Account balance at position open time (captured by positions.py)."""

    balance_after: float
    """Account balance at position close time."""
