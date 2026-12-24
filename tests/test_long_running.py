"""몇 주씩 도는 동안 드러나는 문제: 스레드 공유, 낡은 필터, 긴 대기, 오경보, 쌓이는 파일."""

from __future__ import annotations

import os
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests

from quantbox.core.binance_client import ThreadSafeClient
from quantbox.core.bot_utils import cleanup_old_logs
from quantbox.notifications.bot import TradingBot
from quantbox.notifications.discord import DiscordNotifier
from tests.test_positions_coverage import _make_vs_scalper


def test_threads_never_read_each_others_response() -> None:
    """두 스레드의 응답 저장이 겹쳐도 각자 자기 응답을 돌려받아야 한다."""
    client = ThreadSafeClient("k", "s", ping=False)
    both_received = threading.Barrier(2)

    def fake_get(uri, **_):
        r = requests.Response()
        r.status_code = 200
        r._content = b'"%s"' % uri.encode()
        return r

    client.session.get = fake_get

    def slow_store(self, value):
        self._thread_state.response = value
        both_received.wait(timeout=5)  # 두 응답이 모두 저장된 뒤에야 읽는다

    got: dict[str, str] = {}
    with patch.object(ThreadSafeClient, "response", property(ThreadSafeClient.response.fget, slow_store)):
        threads = [
            threading.Thread(target=lambda u=u: got.__setitem__(u, client._request("get", u, False)))
            for u in ("AAA", "BBB")
        ]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert got == {"AAA": "AAA", "BBB": "BBB"}


def test_scalper_uses_the_thread_safe_client() -> None:
    import quantbox.scalper as scalper

    assert scalper.Client is ThreadSafeClient


def _exchange_info(tick: str) -> dict:
    return {
        "symbols": [
            {
                "symbol": "TESTUSDT",
                "status": "TRADING",
                "quantityPrecision": 0,
                "pricePrecision": 2,
                "filters": [{"filterType": "PRICE_FILTER", "tickSize": tick}],
            }
        ]
    }


def test_universe_refresh_updates_exchange_filters() -> None:
    s = _make_vs_scalper()
    s._symbol_info_cache.clear()
    s._exchange_info_fetched = False
    s.client.futures_ticker.return_value = [{"symbol": "TESTUSDT", "quoteVolume": "1"}]
    s.client.futures_leverage_bracket.side_effect = [
        RuntimeError("일시 오류"),
        RuntimeError("일시 오류"),
        [{"symbol": "TESTUSDT", "brackets": [{"notionalCap": 5000}]}],
    ]
    s.client.futures_exchange_info.return_value = _exchange_info("0.01")
    s.get_symbol_info("TESTUSDT")
    assert s.get_symbol_info("TESTUSDT")["max_notional"] is None

    s.client.futures_exchange_info.return_value = _exchange_info("0.1")
    s.get_trading_symbols()
    assert s.get_symbol_info("TESTUSDT")["tick_size"] == 0.1
    assert s.get_symbol_info("TESTUSDT")["max_notional"] == 5000.0  # 한 번의 실패가 영구히 남지 않는다

    s.client.futures_leverage_bracket.side_effect = RuntimeError("일시 오류")
    s.get_trading_symbols()
    assert s.get_symbol_info("TESTUSDT")["max_notional"] == 5000.0  # 갱신에 실패하면 알던 값을 쓴다


@pytest.mark.parametrize(("retry_after", "posts"), [(0.5, 2), (600, 1)])
def test_discord_rate_limit_does_not_block_trading(tmp_path, retry_after: float, posts: int) -> None:
    notifier = DiscordNotifier("https://example.invalid/hook")
    notifier._fallback_enabled = True
    notifier._fallback_path = tmp_path / "missed.jsonl"
    limited = MagicMock(status_code=429)
    limited.json.return_value = {"retry_after": retry_after}
    with (
        patch("quantbox.notifications.discord.requests.post", return_value=limited) as post,
        patch("quantbox.notifications.discord.time.sleep") as sleep,
    ):
        assert notifier.send(content="SAFE MODE") is False
    assert post.call_count == posts
    assert sum(c.args[0] for c in sleep.call_args_list) <= notifier.MAX_RETRY_WAIT_S
    assert "SAFE MODE" in notifier._fallback_path.read_text(encoding="utf-8")


def test_drawdown_halt_cycle_counts_as_alive() -> None:
    s = _make_vs_scalper()
    s._heartbeat = MagicMock()
    s._preflight = MagicMock(return_value=(1000.0, False))
    s._log_cycle_header = MagicMock()
    s._check_risk_and_halt = MagicMock(return_value=(True, True))
    s._cycle(["TESTUSDT"])
    s._heartbeat.beat.assert_called_once()


def test_connecting_resets_the_reconnect_budget() -> None:
    import asyncio

    connected = MagicMock()
    bot = TradingBot(command_queue=MagicMock(), channel_id=1, on_connected=connected)
    channel = MagicMock(send=AsyncMock())
    with patch.object(bot, "get_channel", return_value=channel):
        asyncio.run(bot.on_ready())
    connected.assert_called_once()


def test_rotated_logs_are_cleaned_up(tmp_path) -> None:
    old = time.time() - 40 * 86400
    for name in ("scalper_live_1.log", "scalper_live_1.log.3", "notes.log.txt"):
        (tmp_path / name).write_text("x")
        os.utime(tmp_path / name, (old, old))
    cleanup_old_logs(tmp_path, max_age_days=30)
    assert [p.name for p in tmp_path.iterdir()] == ["notes.log.txt"]
