"""운영 스크립트(모니터·워치독·저널 도구) 회귀 테스트."""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from quantbox.core.trade_journal import TradeJournal
from scripts import health_monitor, migrate_balance_fields
from scripts.backfill_journal import backfill

ROOT = Path(__file__).resolve().parents[1]


# ── health_monitor ───────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("check", "state"),
    [
        (health_monitor.check_bracket_coverage, {"positions": {"BTCUSDT:LONG": {"server_sl_order_id": None}}}),
        (health_monitor.check_restart_frequency, {"restart_count": 4}),
    ],
)
def test_alerting_checks_are_counted(check, state) -> None:
    with patch.object(health_monitor, "alert") as alert:
        assert check(state) is True
    alert.assert_called_once()


def test_live_ghost_check_without_exchange_data_alerts() -> None:
    state = {"paper_mode": False, "positions": {}}
    with (
        patch.object(health_monitor, "get_exchange_positions", return_value=None),
        patch.object(health_monitor, "alert") as alert,
    ):
        assert health_monitor.check_ghost_positions(state) is True
    alert.assert_called_once()


def test_paper_ghost_check_does_not_query_the_exchange() -> None:
    with patch.object(health_monitor, "get_exchange_positions") as query:
        assert health_monitor.check_ghost_positions({"paper_mode": True, "positions": {}}) is False
    query.assert_not_called()


# ── backfill_journal ─────────────────────────────────────────────────────────
_LOG = (
    "2026-03-09 13:00:00,124 [INFO] VolStraddle - [CRVUSDT] Position opened: LONG TF=15m SL=1.0% (vr_squeeze)\n"
    "2026-03-09 22:45:22,124 [INFO] Scalper - [CRVUSDT:LONG] CLOSED (trailing_stop): "
    "LONG PnL=+3.39% ($+36.21) MFE=+4.66% MAE=+0.00% held=39 bars\n"
)


@pytest.fixture
def seoul_logs(tmp_path, monkeypatch):
    """로그를 KST 머신에서 남긴 상황."""
    monkeypatch.setenv("TZ", "Asia/Seoul")
    time.tzset()
    (tmp_path / "scalper_live_1.log").write_text(_LOG)
    yield tmp_path
    monkeypatch.undo()
    time.tzset()


def _rows(db: Path) -> list[tuple]:
    with sqlite3.connect(db) as conn:
        return conn.execute("SELECT strategy_type, entry_time, exit_time FROM trades").fetchall()


def test_backfill_converts_local_time_to_utc_and_is_repeatable(seoul_logs) -> None:
    db = seoul_logs / "j.sqlite"
    assert backfill(str(seoul_logs), str(db)) == 1
    assert backfill(str(seoul_logs), str(db)) == 0
    assert _rows(db) == [("vr_directional", "2026-03-09T04:00:00+00:00", "2026-03-09T13:45:22+00:00")]


@pytest.mark.parametrize(
    "recorded",
    [
        "2026-03-09T13:45:21.900123+00:00",  # 라이브 기록
        "2026-03-09T22:45:22+00:00",  # 예전 backfill: 로컬 시각에 +00:00
    ],
)
def test_backfill_skips_trades_already_in_the_journal(seoul_logs, recorded) -> None:
    db = seoul_logs / "j.sqlite"
    TradeJournal(db_path=str(db), session="live").record(
        {"symbol": "CRVUSDT", "signal": 1, "pnl_usd": 36.2134, "time": recorded}
    )
    assert backfill(str(seoul_logs), str(db)) == 0
    assert len(_rows(db)) == 1


# ── 저널 필터·잔고 추정 ──────────────────────────────────────────────────────
@pytest.mark.parametrize("name", ["journal.py", "dashboard.py"])
def test_trade_filter_keeps_take_profit_winners(name) -> None:
    from quantbox.strategy.vol_straddle.config import VolStraddleConfig

    source = (ROOT / "scripts" / name).read_text()
    limit = float(re.search(r'"ABS\(pnl_pct\) < (\d+)', source).group(1))
    fields = VolStraddleConfig.model_fields
    assert limit > max(fields[k].default for k in ("d_tp", "ma_cluster_tp", "donchian_tp")) * 100


def test_consecutive_null_balances_are_chained() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE trades (id INTEGER, exit_time TEXT, balance_before REAL, balance_after REAL,"
        " pnl_usd REAL, balance_source TEXT)"
    )
    conn.executemany(
        "INSERT INTO trades VALUES (?, ?, ?, ?, ?, NULL)",
        [(1, "1", 100.0, 110.0, 10.0), (2, "2", None, None, 5.0), (3, "3", None, None, -3.0)],
    )
    migrate_balance_fields._interpolate_balance_before_from_prev(conn, dry_run=False)
    assert conn.execute("SELECT balance_before FROM trades ORDER BY id").fetchall() == [(100.0,), (110.0,), (115.0,)]


# ── paper_watchdog.sh ────────────────────────────────────────────────────────
def _fake_repo(tmp_path: Path, pgrep: str) -> tuple[Path, dict[str, str], Path]:
    """가짜 pgrep/tmux/sleep 만 보이는 환경. 실제 프로세스와 tmux 는 건드리지 않는다."""
    repo, bin_dir, calls = tmp_path / "repo", tmp_path / "bin", tmp_path / "calls"
    (repo / "scripts").mkdir(parents=True)
    bin_dir.mkdir()
    script = repo / "scripts" / "paper_watchdog.sh"
    script.write_text((ROOT / "scripts" / "paper_watchdog.sh").read_text())
    for name, body in {"pgrep": pgrep, "tmux": f'echo "$@" >> "{calls}"', "sleep": "exit 0"}.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    return repo, {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}, calls


def test_watchdog_starts_a_dead_bot_with_uv(tmp_path) -> None:
    repo, env, calls = _fake_repo(tmp_path, "exit 1")
    subprocess.run(["bash", str(repo / "scripts/paper_watchdog.sh")], env=env, check=True, timeout=30)
    assert "uv run python -m quantbox.scalper" in calls.read_text()


def test_watchdog_stops_every_process_of_a_stale_bot(tmp_path) -> None:
    repo, env, calls = _fake_repo(tmp_path, f'cat "{tmp_path}/pids"')
    log_dir = repo / "logs/bot/vol_straddle"
    log_dir.mkdir(parents=True)
    log = log_dir / "scalper_paper_1.log"
    log.write_text("x\n")
    os.utime(log, (1, 1))
    real_sleep = "/bin/sleep"
    mine = [subprocess.Popen([real_sleep, "60"], cwd=repo) for _ in range(2)]
    other = subprocess.Popen([real_sleep, "60"], cwd=tmp_path)  # 다른 체크아웃의 봇
    try:
        (tmp_path / "pids").write_text("\n".join(str(p.pid) for p in [*mine, other]))
        subprocess.run(["bash", str(repo / "scripts/paper_watchdog.sh")], env=env, check=True, timeout=30)
        assert [p.wait(timeout=5) for p in mine] == [-15, -15]
        assert other.poll() is None
        assert "uv run python" in calls.read_text()
    finally:
        for p in [*mine, other]:
            p.kill()
            p.wait()
