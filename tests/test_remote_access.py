"""누가 봇에 명령할 수 있는지, 비밀값과 잔고가 밖으로 새지 않는지 검증한다."""

from __future__ import annotations

import asyncio
import queue
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import requests
from pydantic import ValidationError

from quantbox.core.settings import QuantBoxSettings
from quantbox.notifications.bot import TradingBot
from quantbox.notifications.discord import DiscordNotifier

OWNER, STRANGER, CHANNEL = 111, 222, 9


def _queued(allowed: frozenset[int], *, user: int, bot: bool = False, webhook_id: int | None = None) -> bool:
    """`!stop` 을 보내고 명령 큐에 들어갔는지 돌려준다."""
    commands: queue.Queue = queue.Queue()

    async def scenario() -> None:
        client = TradingBot(commands, CHANNEL, allowed)
        message = SimpleNamespace(
            author=SimpleNamespace(id=user, bot=bot),
            webhook_id=webhook_id,
            channel=SimpleNamespace(id=CHANNEL, send=AsyncMock()),
            content="!stop",
        )
        task = asyncio.create_task(client.on_message(message))
        await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(scenario())
    return not commands.empty()


def test_only_allowed_users_can_command() -> None:
    assert _queued(frozenset({OWNER}), user=OWNER)
    assert not _queued(frozenset({OWNER}), user=STRANGER)


def test_empty_allowlist_keeps_the_channel_open() -> None:
    """원격 비상 정지가 업데이트만으로 끊기지 않도록 기존 동작을 유지한다 (시작 시 경고)."""
    assert _queued(frozenset(), user=STRANGER)


@pytest.mark.parametrize("sender", [{"bot": True}, {"webhook_id": 5}])
def test_bots_and_webhooks_can_never_command(sender) -> None:
    assert not _queued(frozenset(), user=OWNER, **sender)
    assert not _queued(frozenset({OWNER}), user=OWNER, **sender)


def _settings(ids: str) -> QuantBoxSettings:
    return QuantBoxSettings(_env_file=None, binance_api_key="k", binance_api_secret="s", discord_allowed_user_ids=ids)


def test_allowlist_parsing() -> None:
    assert _settings("111, 222").discord_allowed_users == {111, 222}
    assert _settings("").discord_allowed_users == frozenset()
    with pytest.raises(ValidationError):
        _settings("111,someone")


def test_webhook_token_is_not_logged(caplog) -> None:
    url = "https://discord.com/api/webhooks/1/SECRET-TOKEN"
    error = requests.ConnectionError(f"Max retries exceeded with url: {url}")
    with patch("quantbox.notifications.discord.requests.post", side_effect=error), caplog.at_level("DEBUG"):
        assert DiscordNotifier(webhook_url=url).send(content="hi") is False
    assert "ConnectionError" in caplog.text
    assert "SECRET-TOKEN" not in caplog.text


def test_dashboard_listens_on_localhost_by_default() -> None:
    script = (Path(__file__).resolve().parents[1] / "scripts" / "start_dashboard.sh").read_text()
    assert 'HOST="${DASHBOARD_HOST:-127.0.0.1}"' in script
    assert '--server.address "$HOST"' in script
