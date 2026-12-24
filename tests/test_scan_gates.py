"""실제 `_scan_entries` 를 돌려 4h BTC 게이트와 시세 요청 길이를 검증한다.

예전 테스트는 게이트 코드를 테스트 파일에 복사해 검사해서, 라이브 게이트를 지워도 통과했다.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from quantbox.core.strategy_names import DONCHIAN, MA_CLUSTER, VR_DIRECTIONAL
from quantbox.strategy.vol_straddle.config import VolStraddleConfig
from tests.test_positions_coverage import _make_vs_scalper

_RISING = np.linspace(80_000.0, 100_000.0, 100)
_FALLING = _RISING[::-1]
_FLAT = np.full(100, 90_000.0)


def _scan(source: str, signal: int, btc_4h: np.ndarray | None, **config) -> tuple[bool, dict[str, int]]:
    """한 심볼에 신호를 주고 (진입 시도 여부, 시간봉별 요청 봉 수)를 돌려준다."""
    cfg = VolStraddleConfig(ma_cluster_enabled=True, donchian_enabled=True, **config)
    s = _make_vs_scalper(vs_config=cfg)
    requested: dict[str, int] = {}

    def klines(symbol, n_bars=200, interval="15m", full=False):
        requested[interval] = n_bars
        flat = np.full(n_bars, 100.0)
        return (flat, flat, flat, flat, flat) if full else flat

    def on_bar(symbol, close, btc_close=None):
        s.strategy._last_signal_source[symbol] = source
        return signal

    s.download_klines = klines
    s.strategy.on_bar = on_bar
    s._open_position = MagicMock(return_value=True)
    s._scan_entries(["TESTUSDT"], None, 1000.0, 5, btc_close_4h=btc_4h)
    return s._open_position.called, requested


@pytest.mark.parametrize("source", [MA_CLUSTER, DONCHIAN])
def test_btc_4h_gate_blocks_only_longs_below_the_average(source: str) -> None:
    assert _scan(source, 1, _FALLING)[0] is False
    assert _scan(source, 1, _RISING)[0] is True
    assert _scan(source, 1, _FLAT)[0] is True  # 평균과 같으면 통과
    assert _scan(source, -1, _FALLING)[0] is True


def test_gate_does_not_touch_vr_signals() -> None:
    assert _scan(VR_DIRECTIONAL, 1, _FALLING)[0] is True


def test_gate_can_be_switched_off() -> None:
    assert _scan(MA_CLUSTER, 1, _FALLING, ma_cluster_btc_gate_enabled=False)[0] is True
    assert _scan(DONCHIAN, 1, _FALLING, donchian_btc_gate_enabled=False)[0] is True


@pytest.mark.parametrize("btc", [None, _FALLING[:30]])
def test_gate_passes_without_enough_btc_bars(btc) -> None:
    """현재 동작을 고정한다. 조회 실패도 여기 해당한다."""
    assert _scan(MA_CLUSTER, 1, btc)[0] is True


def test_enough_bars_are_requested_for_every_strategy() -> None:
    cfg = VolStraddleConfig()
    _, requested = _scan(MA_CLUSTER, 0, None)
    assert requested["15m"] >= max(cfg.warmup_15m, cfg.warmup_30m * 2)
    assert requested["4h"] > max(cfg.ma_cluster_sma_periods)
