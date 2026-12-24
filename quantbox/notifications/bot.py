"""
Discord Bot for QuantBox — 양방향 원격 명령 시스템.

Discord 채팅창에서 실시간으로 트레이더를 제어한다.
기존 DiscordNotifier(Webhook, 단방향)와 병행하여 동작한다.

지원 명령:
    !status        슬롯 상태 + 잔고 + 미실현 손익
    !close all     전체 포지션 청산
    !close <N>     슬롯 N번 청산
    !pause         신규 진입 중지 (기존 포지션 모니터링만)
    !resume        신규 진입 재개
    !stop          전체 청산 후 트레이더 종료
    !pnl           세션 손익 요약
    !help          명령어 목록

환경변수:
    DISCORD_BOT_TOKEN: Discord Bot 토큰 (필수)
    DISCORD_CHANNEL_ID: 명령을 수신할 채널 ID (필수)
    DISCORD_ALLOWED_USER_IDS: 명령을 내릴 수 있는 사용자 ID, 쉼표로 구분 (권장)

아키텍처:
    - discord.py Client가 별도 스레드에서 asyncio 이벤트 루프를 돌림
    - queue.Queue로 메인 트레이딩 루프에 명령 전달
    - 메인 루프가 매 사이클 시작 시 큐를 확인하고 명령 실행
    - 결과를 asyncio 스레드에서 Discord 채널로 응답
"""

import asyncio
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import discord

logger = logging.getLogger("DiscordBot")


class CommandType(Enum):
    """봇 명령 타입."""

    STATUS = auto()
    CLOSE_ALL = auto()
    CLOSE_SLOT = auto()
    PAUSE = auto()
    RESUME = auto()
    STOP = auto()
    PNL = auto()
    BLACKLIST = auto()
    HELP = auto()
    ADOPT = auto()
    CLOSE_ORPHAN = auto()


@dataclass
class BotCommand:
    """큐에 넣을 명령 객체."""

    command: CommandType
    args: dict[str, Any] | None = None
    response_future: asyncio.Future | None = None
    loop: asyncio.AbstractEventLoop | None = None

    def set_response(self, text: str):
        """비동기 스레드에서 응답을 설정."""
        if self.response_future and self.loop:
            self.loop.call_soon_threadsafe(self.response_future.set_result, text)


HELP_TEXT = """```
📋 QuantBox 명령어
─────────────────────────
!status       슬롯 상태 + 잔고
!close all    전체 포지션 청산
!close <N>    슬롯 N번 청산
!pause        신규 진입 중지
!resume       신규 진입 재개
!stop         전체 청산 + 종료
!pnl          세션 손익 요약
!blacklist    블랙리스트 조회
!blacklist clear  블랙리스트 초기화
!adopt <KEY>        고아 포지션 채택 (예: SUIUSDT:LONG)
!close-orphan <KEY> 고아 포지션 청산
!help         이 메시지
─────────────────────────
```"""


class TradingBot(discord.Client):
    """Discord Bot 클라이언트.

    메시지를 파싱하여 BotCommand로 변환하고 command_queue에 넣는다.
    메인 트레이딩 루프가 명령을 실행한 뒤 응답을 돌려보낸다.

    Args:
        command_queue: 메인 스레드로 명령을 전달하는 큐.
        channel_id: 명령을 수신할 Discord 채널 ID.
        allowed_user_ids: 명령을 내릴 수 있는 사용자 ID. 비어 있으면 채널의 모든 사람.
        on_connected: 접속에 성공할 때마다 부른다.
    """

    def __init__(
        self,
        command_queue: queue.Queue,
        channel_id: int,
        allowed_user_ids: frozenset[int] = frozenset(),
        on_connected: Callable[[], None] | None = None,
    ):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.command_queue = command_queue
        self.channel_id = channel_id
        self.allowed_user_ids = allowed_user_ids
        self._on_connected = on_connected

    async def on_ready(self):
        logger.info(f"Discord Bot connected as {self.user}")
        if self._on_connected is not None:
            self._on_connected()
        channel = self.get_channel(self.channel_id)
        if channel:
            await channel.send("🟢 **QuantBox Bot 연결됨** — `!help`로 명령어 확인")

    async def on_message(self, message: discord.Message):
        # 봇 자신의 메시지 무시
        if message.author == self.user:
            return

        # 지정된 채널에서만 수신
        if message.channel.id != self.channel_id:
            return

        # 웹훅과 다른 봇은 사람이 아니다. 알림 웹훅 URL 이 새도 명령은 내릴 수 없어야 한다.
        if message.webhook_id is not None or message.author.bot:
            return

        content = message.content.strip()
        if not content.startswith("!"):
            return

        if self.allowed_user_ids and message.author.id not in self.allowed_user_ids:
            logger.warning(f"Discord command refused: user {message.author.id} is not in DISCORD_ALLOWED_USER_IDS")
            await message.channel.send("⛔ 명령 권한이 없는 사용자입니다.")
            return

        parts = content.split()
        cmd = parts[0].lower()

        try:
            bot_cmd = self._parse_command(cmd, parts)
        except ValueError as e:
            await message.channel.send(f"❌ {e}")
            return

        if bot_cmd is None:
            return

        # !help는 즉시 응답 (큐 불필요)
        if bot_cmd.command == CommandType.HELP:
            await message.channel.send(HELP_TEXT)
            return

        # 응답용 Future 설정
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        bot_cmd.response_future = future
        bot_cmd.loop = loop

        # 명령을 큐에 넣고 응답 대기
        self.command_queue.put(bot_cmd)
        await message.channel.send(f"⏳ `{content}` 처리 중...")

        try:
            response = await asyncio.wait_for(future, timeout=30.0)
            await message.channel.send(response)
        except asyncio.TimeoutError:
            await message.channel.send("⚠️ 명령 타임아웃 (30초)")

    def _parse_command(self, cmd: str, parts: list[str]) -> BotCommand | None:
        """메시지를 BotCommand로 파싱.

        Args:
            cmd: 명령어 (e.g. '!status').
            parts: 전체 메시지 split 결과.

        Returns:
            BotCommand 또는 None (알 수 없는 명령).

        Raises:
            ValueError: 인자가 잘못된 경우.
        """
        if cmd == "!status":
            return BotCommand(command=CommandType.STATUS)
        elif cmd == "!close":
            if len(parts) < 2:
                raise ValueError("`!close all` 또는 `!close <슬롯번호>` 형식으로 입력")
            arg = parts[1].lower()
            if arg == "all":
                return BotCommand(command=CommandType.CLOSE_ALL)
            else:
                try:
                    slot_id = int(arg)
                except ValueError:
                    raise ValueError(f"슬롯 번호는 숫자여야 합니다: `{arg}`")
                return BotCommand(
                    command=CommandType.CLOSE_SLOT,
                    args={"slot_id": slot_id},
                )
        elif cmd == "!pause":
            return BotCommand(command=CommandType.PAUSE)
        elif cmd == "!resume":
            return BotCommand(command=CommandType.RESUME)
        elif cmd == "!stop":
            return BotCommand(command=CommandType.STOP)
        elif cmd == "!pnl":
            return BotCommand(command=CommandType.PNL)
        elif cmd == "!blacklist":
            if len(parts) >= 2 and parts[1].lower() == "clear":
                return BotCommand(
                    command=CommandType.BLACKLIST,
                    args={"action": "clear"},
                )
            return BotCommand(command=CommandType.BLACKLIST)
        elif cmd == "!help":
            return BotCommand(command=CommandType.HELP)
        elif cmd == "!adopt":
            if len(parts) < 2:
                raise ValueError("`!adopt <포지션키>` 형식으로 입력 (예: `!adopt SUIUSDT:LONG`)")
            return BotCommand(command=CommandType.ADOPT, args={"position_key": parts[1]})
        elif cmd == "!close-orphan":
            if len(parts) < 2:
                raise ValueError("`!close-orphan <포지션키>` 형식으로 입력 (예: `!close-orphan SUIUSDT:LONG`)")
            return BotCommand(command=CommandType.CLOSE_ORPHAN, args={"position_key": parts[1]})
        else:
            return None


class DiscordBotRunner:
    """Discord Bot을 별도 스레드에서 실행하는 러너.

    메인 트레이딩 루프에서 사용:
        runner = DiscordBotRunner(token, channel_id)
        runner.start()          # 봇 스레드 시작
        ...
        cmd = runner.get_command()  # 매 사이클마다 큐 확인
        if cmd:
            result = process(cmd)
            cmd.set_response(result)
        ...
        runner.stop()           # 종료 시

    Args:
        token: Discord Bot 토큰.
        channel_id: 명령 수신 채널 ID.
        allowed_user_ids: 명령을 내릴 수 있는 사용자 ID. 비어 있으면 채널의 모든 사람.
    """

    def __init__(self, token: str, channel_id: int, allowed_user_ids: frozenset[int] = frozenset()):
        self.token = token
        self.channel_id = channel_id
        self.allowed_user_ids = allowed_user_ids
        if not allowed_user_ids:
            logger.warning(
                "DISCORD_ALLOWED_USER_IDS 가 비어 있습니다 — 명령 채널에 글을 쓸 수 있는 사람은 "
                "누구나 포지션을 청산하고 봇을 멈출 수 있습니다."
            )
        self.command_queue: queue.Queue[BotCommand] = queue.Queue()
        self._bot: TradingBot | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._max_reconnect_attempts: int = 5
        self._reconnect_backoff_base: float = 2.0
        self._reconnect_count: int = 0
        self._stop_requested: bool = False

    def start(self):
        """봇 스레드를 시작한다."""
        self._stop_requested = False
        self._thread = threading.Thread(
            target=self._run_with_reconnect,
            daemon=True,
            name="discord-bot",
        )
        self._thread.start()
        logger.info("Discord Bot thread started")

    def _run_event_loop(self):
        """별도 스레드에서 asyncio 이벤트 루프를 실행."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        self._bot = TradingBot(
            command_queue=self.command_queue,
            channel_id=self.channel_id,
            allowed_user_ids=self.allowed_user_ids,
            on_connected=self.reset_reconnect_count,  # 몇 주에 걸친 끊김이 쌓여 포기하지 않게 한다
        )

        try:
            self._loop.run_until_complete(self._bot.start(self.token))
        finally:
            # 잔여 태스크 정리 — "Task was destroyed but it is pending" 방지
            pending = asyncio.all_tasks(self._loop)
            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            self._loop.close()

    def _run_with_reconnect(self):
        """Run bot with automatic reconnection on failure."""
        while self._reconnect_count < self._max_reconnect_attempts:
            if self._stop_requested:
                break
            try:
                self._run_event_loop()
                break  # Clean shutdown
            except Exception as e:
                self._reconnect_count += 1
                if self._reconnect_count >= self._max_reconnect_attempts:
                    logger.critical(f"Discord bot failed {self._reconnect_count} times — giving up. Last error: {e}")
                    break
                backoff = min(
                    self._reconnect_backoff_base * (2 ** (self._reconnect_count - 1)),
                    60.0,
                )
                logger.warning(
                    f"Discord bot crashed (attempt {self._reconnect_count}/"
                    f"{self._max_reconnect_attempts}): {e}. "
                    f"Reconnecting in {backoff:.0f}s..."
                )
                time.sleep(backoff)

        logger.info(f"Discord bot thread exiting (reconnect_count={self._reconnect_count})")

    def get_command(self) -> BotCommand | None:
        """큐에서 명령을 가져온다 (non-blocking).

        Returns:
            BotCommand 또는 None (큐가 비어있을 때).
        """
        try:
            return self.command_queue.get_nowait()
        except queue.Empty:
            return None

    def get_all_commands(self) -> list[BotCommand]:
        """큐에 쌓인 모든 명령을 가져온다.

        Returns:
            BotCommand 리스트.
        """
        commands = []
        while True:
            cmd = self.get_command()
            if cmd is None:
                break
            commands.append(cmd)
        return commands

    def stop(self, timeout: float = 5.0):
        """봇을 안전하게 종료한다.

        discord.py Client.close()를 호출하고 스레드가 정리될 때까지 대기한다.
        대기하지 않으면 asyncio 커넥터/태스크 리소스 누수가 발생한다.

        Args:
            timeout: 종료 대기 최대 시간(초). 초과 시 강제 진행.
        """
        self._stop_requested = True

        if self._bot and self._loop and not self._loop.is_closed():
            try:
                future = asyncio.run_coroutine_threadsafe(self._bot.close(), self._loop)
                future.result(timeout=timeout)
            except Exception as e:
                logger.warning(f"Discord Bot close error (non-fatal): {e}")

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(f"Discord Bot thread did not terminate within {timeout}s — proceeding anyway")

        logger.info("Discord Bot stopped")

    @property
    def reconnect_count(self) -> int:
        """현재 재연결 시도 횟수."""
        return self._reconnect_count

    def reset_reconnect_count(self) -> None:
        """재연결 카운터를 초기화한다."""
        self._reconnect_count = 0

    @property
    def is_running(self) -> bool:
        """봇 스레드가 살아있는지 확인."""
        return self._thread is not None and self._thread.is_alive()
