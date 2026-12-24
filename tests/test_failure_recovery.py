"""실패한 뒤의 상태가 올바르고 사람 눈에 보이는지 검증한다."""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from quantbox.core.divergence_monitor import DivergenceMonitor
from quantbox.core.rate_limiter import RateLimiter
from quantbox.core.trade_journal import TradeJournal
from quantbox.notifications.discord import DiscordNotifier
from tests.test_positions_coverage import _make_vs_scalper


def _scalper():
    s = _make_vs_scalper()
    del s._save_state, s.get_balance
    s.discord = MagicMock()
    s.client.futures_account_balance.return_value = [{"asset": "USDT", "balance": "1000"}]
    return s


def _open(s, **ids) -> str:
    s.strategy.open_position("TESTUSDT", 1, 100.0, 100.0, 5, 1.0, position_side="LONG", balance_before=1000.0)
    s.strategy._positions["TESTUSDT:LONG"].update(ids)
    return "TESTUSDT:LONG"


def _sent(s) -> str:
    return " ".join(str(c) for c in s.discord.send.call_args_list)


# ── 심볼 목록 ────────────────────────────────────────────────────────────────
def test_failed_universe_refresh_keeps_the_list_and_alerts_once() -> None:
    s = _scalper()
    s.get_trading_symbols = MagicMock(side_effect=[[], [], ["BTCUSDT"]])
    assert s._refresh_universe() is None
    assert s._refresh_universe() is None
    assert s.discord.send.call_count == 1
    assert s._refresh_universe() == ["BTCUSDT"]


def test_run_loop_retries_the_universe_every_cycle_until_it_has_one() -> None:
    s = _scalper()
    s.get_trading_symbols = MagicMock(side_effect=[[], [], ["BTCUSDT"]])
    s._wait_for_bar = MagicMock()
    seen: list[list[str]] = []

    def cycle(symbols):
        seen.append(symbols)
        s._stop_requested = len(seen) == 3

    s._cycle = cycle
    s._load_state = MagicMock()
    s._post_restart_reconcile = MagicMock()
    s.run_continuous()
    assert seen == [[], ["BTCUSDT"], ["BTCUSDT"]]


# ── 괴리 모니터 ──────────────────────────────────────────────────────────────
def test_divergence_monitor_reads_real_journal_stats(tmp_path) -> None:
    journal = TradeJournal(db_path=str(tmp_path / "j.sqlite"), session="live")
    for i in range(40):
        journal.record({"symbol": "BTCUSDT", "signal": 1, "pnl_usd": -1.0, "pnl_pct": -1.0, "time": f"t{i}"})
    monitor = DivergenceMonitor(min_trades=30, cooldown_path=tmp_path / "c.json")
    alert = monitor.check(journal.get_stats(session="live"))
    assert alert is not None and alert.n_trades == 40


# ── !stop ────────────────────────────────────────────────────────────────────
def test_stop_keeps_running_while_a_position_is_open() -> None:
    s = _scalper()
    key = _open(s)
    s.download_klines = MagicMock(return_value=None)
    s._close_position = MagicMock(return_value=False)
    reply = s._cmd_stop()
    assert s._stop_requested is False and s._paused is True
    assert key in reply and key in _sent(s)


def test_stop_exits_once_everything_is_closed() -> None:
    s = _scalper()
    key = _open(s)
    s.download_klines = MagicMock(return_value=None)
    s._close_position = MagicMock(side_effect=lambda k, *_: bool(s.strategy.close_position(k)))
    s._cmd_stop()
    assert s._stop_requested is True and key not in s.strategy.active_positions


# ── 취소 실패 ────────────────────────────────────────────────────────────────
def test_failed_cancel_is_retried_and_survives_a_restart() -> None:
    s = _scalper()
    s._algo_api = MagicMock()
    s._algo_api.cancel_order.side_effect = TimeoutError
    assert s._cancel_server_stop_loss("TESTUSDT", "123") is False
    s._save_state()

    restarted = _scalper()
    restarted._load_state()
    restarted._algo_api = MagicMock()
    restarted._algo_api.list_open_orders.return_value = [{"algoId": 123}]
    restarted._sync_server_orders()
    restarted._algo_api.cancel_order.assert_called_once_with(123)
    assert restarted._pending_cancels == {}


def test_an_order_in_use_again_is_not_cancelled() -> None:
    s = _scalper()
    _open(s, server_sl_order_id="123")
    s._pending_cancels = {"123": ["TESTUSDT", "stop-loss"]}
    s._algo_api = MagicMock()
    s._retry_pending_cancels({"123"})
    s._algo_api.cancel_order.assert_not_called()


def test_the_only_remaining_stop_is_never_cancelled() -> None:
    s = _scalper()
    _open(s, server_sl_order_id=None)
    s._pending_cancels = {"123": ["TESTUSDT", "stop-loss"]}
    s._algo_api = MagicMock()
    s._retry_pending_cancels({"123"})
    s._algo_api.cancel_order.assert_not_called()
    assert "123" in s._pending_cancels  # 새 SL 이 놓인 뒤 다시 시도한다


def test_orders_gone_from_the_exchange_are_forgotten() -> None:
    s = _scalper()
    s._pending_cancels = {"123": ["TESTUSDT", "stop-loss"]}
    s._algo_api = MagicMock()
    s._retry_pending_cancels(None)  # 목록을 못 읽었으면 판단하지 않고 취소를 시도한다
    s._algo_api.cancel_order.assert_called_once_with(123)
    s._pending_cancels = {"123": ["TESTUSDT", "stop-loss"]}
    s._algo_api.reset_mock()
    s._retry_pending_cancels(set())
    s._algo_api.cancel_order.assert_not_called()
    assert s._pending_cancels == {}


# ── 요청 한도 ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "text", ["APIError(code=-1003): Too many requests; current limit is 2400", "APIError(code=429): Too Many Requests"]
)
def test_real_rate_limit_messages_are_recognised(text) -> None:
    assert RateLimiter.parse_rate_limit_error(text) == (True, None)


def test_ban_end_time_is_used() -> None:
    until_ms = int((time.time() + 600) * 1000)
    limited, wait_s = RateLimiter.parse_rate_limit_error(
        f"APIError(code=-1003): Way too many requests; IP(1.2.3.4) banned until {until_ms}. Please use the websocket"
    )
    assert limited and 598 <= wait_s <= 601


def test_status_code_alone_is_enough_and_other_errors_are_not() -> None:
    limiter = RateLimiter()
    assert limiter.note_error(ValueError("price 100.1003")) is False
    teapot = RuntimeError("Invalid JSON")
    teapot.status_code = 418
    assert limiter.note_error(teapot) is True
    assert limiter.note_error(teapot) is False  # 이미 알고 있다


def test_a_long_ban_never_freezes_the_main_loop() -> None:
    limiter = RateLimiter(circuit_break_after=1)
    limiter.record_failure(retry_after_s=7200)
    with patch("quantbox.core.rate_limiter.time.sleep") as sleep:
        limiter.wait_if_needed()
    assert sleep.call_args.args[0] <= limiter.max_backoff_s


def _rate_limited() -> Exception:
    error = RuntimeError("APIError(code=-1003): Too many requests")
    error.code = -1003
    return error


def test_a_rate_limit_pauses_entries_but_not_open_positions() -> None:
    s = _scalper()
    s._balance_fetch_ok = True
    s._scan_entries = MagicMock()
    s._note_api_error(_rate_limited())
    s._note_api_error(_rate_limited())
    assert _sent(s).count("요청 한도 초과") == 1
    s._scan_entry_opportunities(["TESTUSDT"], None, 1000.0, None)
    s._scan_entries.assert_not_called()

    s.client.futures_klines.return_value = [[0, 1, 1, 1, 1, 1, 0, 0, 0, 1]] * 3
    assert s.download_klines("TESTUSDT", 2) is not None


def test_a_rate_limit_during_a_drawdown_halt_keeps_winners() -> None:
    s = _scalper()
    _open(s, entry_price=100.0)
    s._drawdown_halt = True
    s._check_risk_limits = MagicMock(return_value=True)
    s._reconcile_positions = MagicMock()
    s._close_position = MagicMock()
    s._high_water_mark = 2000.0
    s.client.futures_klines.return_value = [[0, 110, 110, 110, 110, 1, 0, 0, 0, 1]] * 3
    s._note_api_error(_rate_limited())
    s._check_risk_and_halt(1000.0)
    s._close_position.assert_not_called()


def test_digits_in_a_network_error_are_not_a_rate_limit() -> None:
    s = _scalper()
    s._note_api_error(ConnectionError("GET /fapi/v2/balance?timestamp=1700429000000&signature=ab429cd"))
    assert not s._rate_limiter.is_limited


def test_unknown_balance_does_not_trip_the_daily_loss_limit() -> None:
    from datetime import datetime, timezone

    s = _scalper()
    s._balance_fetch_ok = False
    s._trade_history = [{"time": datetime.now(timezone.utc).isoformat(), "pnl_usd": -0.5}]
    s._scan_entry_opportunities(["TESTUSDT"], None, 0.0, None)
    assert not s._daily_loss_blocked


# ── 알림 ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("payload", [{"content": "SAFE MODE"}, {"embed": {"title": "SAFE MODE"}}])
@pytest.mark.parametrize("failure", [{"return_value": MagicMock(status_code=500)}, {"side_effect": OSError}])
def test_undelivered_alerts_are_kept(payload, failure, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(DiscordNotifier, "_fallback_path", tmp_path / "missed.jsonl")
    with patch("quantbox.notifications.discord.requests.post", **failure):
        assert DiscordNotifier(webhook_url="https://example.invalid/x").send(**payload) is False
    assert [a["title"] for a in DiscordNotifier.get_missed_alerts()] == ["SAFE MODE"]


def test_failed_close_alerts_once_per_position() -> None:
    s = _scalper()
    key = _open(s)
    s._place_order = MagicMock(return_value=None)
    s._place_server_stop_loss = MagicMock(return_value="77")
    s._place_server_take_profit = MagicMock(return_value="78")
    s._place_trail_regular = MagicMock(return_value="79")
    for _ in range(3):
        assert s._close_position(key, "max_hold", 100.0) is False
    assert _sent(s).count("청산 실패") == 1


# ── safe mode ────────────────────────────────────────────────────────────────
def test_safe_mode_needs_a_readable_balance_and_runs_the_skipped_reconcile() -> None:
    s = _scalper()
    s._post_restart_reconcile = MagicMock()
    s._safe_mode = s._restart_reconcile_pending = True
    s._balance_fetch_ok = False
    s._leave_safe_mode_if_healthy()
    assert s._safe_mode is True
    s._balance_fetch_ok = True
    s._leave_safe_mode_if_healthy()
    assert s._safe_mode is False
    s._post_restart_reconcile.assert_called_once()
