"""ScalperProtocol — structural type for the Mixin-composed Scalper class.

The live trading bot is assembled from multiple Mixin classes (PositionMixin,
ReconciliationMixin, BracketMixin, DataMixin, LoopMixin, CommandsMixin) that
call each other's methods via ``self``.  mypy cannot infer these cross-mixin
references and raises hundreds of ``attr-defined`` errors.

The standard solution is to annotate cross-mixin method arguments as
``self: ScalperProtocol`` using Python's ``Protocol`` pattern.  The Protocol
declares the complete interface of the composed Scalper class so that each
Mixin can type-check against it without importing the concrete class (which
would create circular imports).

Usage in Mixin files::

    from __future__ import annotations
    from typing import TYPE_CHECKING
    if TYPE_CHECKING:
        from quantbox.core.protocol import ScalperProtocol

    class ReconciliationMixin:
        def _sync_server_orders(self: ScalperProtocol) -> None:  # cross-mixin
            self.strategy.get_positions()  # mypy now resolves .strategy
            ...

Only annotate methods that reference cross-mixin attributes.  Methods that
only use ``self``'s own attributes do not need the annotation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from datetime import datetime as _datetime

    from binance.client import Client as BinanceClient

    from quantbox.core.rate_limiter import RateLimiter
    from quantbox.core.trade_journal import TradeJournal
    from quantbox.core.limit_chaser import LimitOrderChaser
    from quantbox.execution.algo_api import AlgoApiClient
    from quantbox.execution.recon_journal import ReconJournal
    from quantbox.execution.risk_guard import RiskGuard
    from quantbox.notifications.bot import DiscordBotRunner
    from quantbox.notifications.discord import DiscordNotifier
    from quantbox.strategy.protocol import TradingStrategy
    from quantbox.strategy.vol_straddle.config import VolStraddleConfig


class ScalperProtocol(Protocol):
    """Structural type for the fully-composed RubberBandScalper class.

    Every attribute and method here corresponds to something defined in one
    of the Mixin classes or in ``scalper.py`` itself.

    Phase 2.1 (refactor/mega-v2): eliminated ``Any`` types — all attributes
    now have concrete type annotations via TYPE_CHECKING imports.
    """

    # ── Core state ────────────────────────────────────────────────────────
    client: BinanceClient
    """binance.client.Client instance."""

    _algo_api: AlgoApiClient
    _chaser: LimitOrderChaser
    """Algo Order API client (wraps _request_futures_api)."""

    config: VolStraddleConfig
    """Active strategy config (VolStraddleConfig). RubberBand deprecated."""

    vs_config: VolStraddleConfig
    """VolStraddleConfig — always set in __init__ (even for rubberband, as fallback config)."""

    strategy: TradingStrategy
    """Strategy instance (RubberBandStrategy or VolStraddleStrategy)."""

    strategy_name: str
    """``'rubberband'`` or ``'vol_straddle'``."""

    paper_mode: bool
    """True = paper trading (no real orders placed)."""

    discord: DiscordNotifier
    """DiscordNotifier instance."""

    # ── Balance / capital tracking ────────────────────────────────────────
    _paper_balance: float
    _initial_balance: float
    _high_water_mark: float

    # ── Position / trade state ────────────────────────────────────────────
    _trade_history: list[dict[str, Any]]  # TradeRecord dicts

    # ── Session control ───────────────────────────────────────────────────
    _paused: bool
    _pending_cancels: dict[str, list[str]]
    _unresolved_orders: list[dict[str, str]]
    _rate_limiter: RateLimiter | None
    _drawdown_halt: bool
    _stop_requested: bool
    _cycle_count: int

    # ── Bot runner (Discord command listener) ─────────────────────────────
    _bot_runner: DiscordBotRunner | None

    # ── Internal config cache ─────────────────────────────────────────────
    _cfg: VolStraddleConfig
    """Cached config shorthand used in loop_mixin."""

    # ── Risk gate helper ──────────────────────────────────────────────────
    _risk_guard: RiskGuard
    """Stateless pre-entry risk gate (G6, direction diversity, G7)."""

    # ── Symbol info cache (DataMixin) ─────────────────────────────────────
    _symbol_info_cache: dict[str, dict[str, Any]]
    _exchange_info_fetched: bool

    # ── Trade journal ────────────────────────────────────────────────────
    _journal: TradeJournal

    # ── Recon journal (None when disabled) ────────────────────────────────
    _recon_journal: ReconJournal | None

    def _record_recon_event(
        self,
        event_type: str,
        symbol: str,
        action: str = "",
        result: str = "",
        details: dict | None = None,
    ) -> None: ...

    # ── Exchange notional cache (set by _reconcile_positions each cycle) ──
    _cached_exchange_notionals: dict[str, float]

    # ── Methods: balance & symbol info ───────────────────────────────────
    _cycle_balance: float | None

    def get_balance(self) -> float:
        """Return current USDT futures wallet balance."""
        ...

    def _get_cycle_balance(self) -> float:
        """사이클당 1회 balance API 호출 캐시 — 중복 API 호출 방지."""
        ...

    def get_symbol_info(self, symbol: str) -> dict[str, Any]:
        """Return cached symbol metadata (step_size, tick_size, max_notional …)."""
        ...

    def _cache_symbol_filters(self, info: dict[str, Any]) -> None:
        """Store precision and filters from exchangeInfo in the symbol cache."""
        ...

    def _preload_max_notional(self) -> None:
        """Bulk-preload max_notional for all symbols at session start."""
        ...

    def _round_qty(self, qty: float, symbol: str) -> float:
        """Round quantity to exchange step_size for the given symbol."""
        ...

    def download_klines(
        self,
        symbol: str,
        n_bars: int = 200,
        interval: str = "15m",
        full: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, ...] | None:
        """Download completed OHLCV klines from Binance."""
        ...

    # ── Methods: order placement ──────────────────────────────────────────
    def _place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        leverage: int = 1,
        reduce_only: bool = False,
        position_side: str | None = None,
        paper_fill_price: float | None = None,
    ) -> dict[str, Any] | None:
        """Place order via LimitOrderChaser; return fill dict or None."""
        ...

    def _place_algo_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        trigger_price: float,
        limit_price: float | None = None,
        label: str = "order",
        position_side: str | None = None,
    ) -> str | None:
        """Place server-side algo (STOP_MARKET / TAKE_PROFIT_MARKET) order."""
        ...

    def _cancel_server_order(self, symbol: str, order_id: str, label: str = "order") -> bool:
        """Cancel a server-side algo order by ID. Returns True on success or benign error."""
        ...

    def _lookup_actual_fill(self, symbol: str, order: dict[str, Any]) -> dict[str, Any] | None:
        """Look up actual fill price/qty from recent account trades."""
        ...

    def _place_server_stop_loss(
        self,
        symbol: str,
        signal: int,
        quantity: float,
        entry_price: float,
        move_size: float,
        stop_mult: float,
        position_side: str | None = None,
    ) -> str | None:
        """Place server-side SL algo order; return algo order ID or None."""
        ...

    def _place_server_take_profit(
        self,
        symbol: str,
        signal: int,
        quantity: float,
        entry_price: float,
        move_size: float,
        target_retrace: float,
        position_side: str | None = None,
    ) -> str | None:
        """Place server-side TP algo order; return algo order ID or None."""
        ...

    def _note_api_error(self, error: Exception) -> None: ...

    def _retry_pending_cancels(self, open_ids: set[str] | None) -> None: ...

    def _settle_unresolved_orders(self) -> None: ...

    def _close_unfilled_exit(self, sym: str, pos: dict, id_key: str, filled: dict) -> float | None: ...

    def _defer_unconfirmed_exit(self, sym: str, pos: dict, id_key: str, error: Exception) -> None: ...

    def _exit_is_unconfirmed(self, pos: dict) -> bool: ...

    def _cancel_server_stop_loss(self, symbol: str, order_id: str) -> bool:
        """Cancel a server-side SL algo order. Returns True on success or benign error."""
        ...

    def _cancel_server_take_profit(self, symbol: str, order_id: str) -> bool:
        """Cancel a server-side TP algo order. Returns True on success or benign error."""
        ...

    def _get_trail_params(
        self,
        strategy_type: str,
        signal: int,
        entry_price: float,
    ) -> tuple[float, float, str]:
        """Calculate TRAILING_STOP_MARKET params. Returns (callbackRate, activationPrice, closeSide)."""
        ...

    def _place_trailing_stop_market(
        self,
        symbol: str,
        side: str,
        quantity: float,
        callback_rate: float,
        activation_price: float,
        position_side: str | None = None,
    ) -> str | None:
        """Place TRAILING_STOP_MARKET via Algo Order API. Returns algoId or None."""
        ...

    def _cancel_trailing_stop_market(self, symbol: str, order_id: str) -> bool:
        """Cancel a TRAILING_STOP_MARKET order (algo API). Returns True on success or benign error."""
        ...

    def _check_trail_order_status(self, symbol: str, order_id: str) -> dict[str, Any] | None:
        """Check if TRAILING_STOP_MARKET order has been filled (algo API). Returns status dict or None."""
        ...

    def _place_trail_regular(
        self,
        symbol: str,
        side: str,
        quantity: float,
        callback_rate: float,
        activation_price: float | None = None,
        position_side: str | None = None,
    ) -> str | None:
        """Place TRAILING_STOP_MARKET. Delegates to Algo API. Returns algoId or None."""
        ...

    def _cancel_trail_regular(self, symbol: str, order_id: str) -> bool:
        """Cancel a trail order. Delegates to Algo API. Returns True on success."""
        ...

    def _ratchet_trail_sl(self, symbol: str, pos: dict) -> None: ...

    def _resize_brackets(self, symbol: str, pos: dict, quantity: float) -> None:
        """Re-place the SL for a corrected quantity and clear TP/trail for bracket repair."""
        ...

    def _check_trail_regular(self, symbol: str, order_id: str) -> dict[str, Any] | None:
        """Check trail order status. Delegates to Algo API. Returns status dict or None."""
        ...

    def _check_order_filled(self, symbol: str, order_id: str) -> dict[str, Any] | None:
        """Check if a server-side algo order has been filled; return fill dict or None."""
        ...

    # ── Methods: position lifecycle ───────────────────────────────────────
    def _get_pair_counterpart(self, pos_key: str) -> str | None:
        """Find counterpart position key (legacy, always returns None)."""
        ...

    def _calculate_sizing(self, symbol: str, signal: int, close_prices: np.ndarray, balance: float) -> dict | None: ...
    def _execute_entry_order(self, symbol: str, signal: int, sizing: dict, balance: float) -> dict | None: ...
    def _setup_brackets(self, symbol: str, signal: int, fill: dict, sizing: dict) -> dict: ...
    def _register_position(
        self,
        symbol: str,
        signal: int,
        fill: dict,
        sizing: dict,
        brackets: dict,
        balance: float,
    ) -> bool: ...

    def _close_position(self, symbol: str, reason: str, current_price: float) -> bool:
        """Close position by key (may be compound 'SYMBOL:SIDE'); return success flag."""
        ...

    def _force_close_residual(
        self,
        api_symbol: str,
        close_side: str,
        pos_side: str | None,
        context: str,
        reduce_only: bool = False,
    ) -> None:
        """Force-close residual position dust left on exchange after close/trail fill."""
        ...

    # ── Methods: reconciliation (cross-mixin) ─────────────────────────────
    def _record_server_fill(
        self,
        symbol: str,
        fill_price: float,
        fill_qty: float,
        reason: str,
    ) -> None:
        """Record a trade closed by a server-side order (TP or SL)."""
        ...

    def _handle_server_partial_tp_fill(
        self,
        symbol: str,
        pos: dict[str, Any],
        fill_price: float,
        fill_qty: float,
    ) -> None:
        """Handle server TP fill for 50% qty (PBT mode Phase 1 → Phase 2)."""
        ...

    # ── Methods: state persistence ────────────────────────────────────────
    def _save_state(self) -> None:
        """Atomically persist positions + trade history to JSON state file."""
        ...

    # ── Methods: reconciliation (cross-mixin from ReconciliationMixin) ────
    def _sync_server_orders(self) -> None:
        """Check server bracket orders for fills; repair missing brackets."""
        ...

    def _reconcile_positions(self) -> None:
        """Cross-reference internal state with exchange; remove ghost positions."""
        ...

    # ── Methods: bot commands (cross-mixin from CommandsMixin) ────────────
    def _process_bot_commands(self) -> None:
        """Process pending Discord bot commands (pause/stop/close-all etc.)."""
        ...

    def _handle_command(self, cmd: Any) -> str:
        """Dispatch a BotCommand to the appropriate handler."""
        ...

    def _cmd_adopt(self, position_key: str) -> str:
        """Adopt an orphan exchange position into internal state."""
        ...

    def _cmd_close_orphan(self, position_key: str) -> str:
        """Market close an orphan exchange position."""
        ...

    def _cmd_status(self) -> str: ...
    def _cmd_close_all(self) -> str: ...
    def _cmd_close_slot(self, slot_id: int) -> str: ...
    def _cmd_pause(self) -> str: ...
    def _cmd_resume(self) -> str: ...
    def _cmd_stop(self) -> str: ...
    def _cmd_pnl(self) -> str: ...
    def _cmd_blacklist(self, args: dict[str, Any] | None = None) -> str: ...

    # ── Methods: loop / timing (cross-mixin from LoopMixin) ───────────────
    def _log_vr_distribution(self) -> None:
        """Log VR signal distribution for the current session."""
        ...

    def _next_bar_time(self) -> "_datetime":
        """Return the datetime of the next 15m bar close."""
        ...
