"""라이브 루프가 설정 플래그와 safe mode 선언을 실제로 지키는지 검증한다."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from quantbox.backtest.sim_core import (
    EXIT_MAXHOLD,
    EXIT_SL,
    EXIT_TP,
    EXIT_TRAIL,
    KIND_ACTIVE,
    TRAIL_OFF,
    sim_drive,
)
from quantbox.core.strategy_names import MA_CLUSTER, VR_DIRECTIONAL
from quantbox.strategy.vol_straddle import VolStraddleConfig, VolStraddleStrategy
from tests.test_positions_coverage import _make_vs_scalper

_LIVE_REASON = {EXIT_TRAIL: "trailing_stop", EXIT_SL: "stop_loss", EXIT_TP: "target", EXIT_MAXHOLD: "max_hold"}
_HOLD = 24

# (진입 이후 봉들의 high, low, close) — 진입가 100. 청산 경로를 하나씩 밟는다.
_PATHS = {
    "peak_then_pullback": [(101.2, 100.5, 100.8)] + [(101.0, 99.5, 100.2)] * 40,
    "peak_then_stop": [(101.5, 100.0, 101.0), (101.0, 97.5, 98.0)] + [(98.0, 97.0, 97.5)] * 40,
    "runs_to_target": [(103.0, 100.0, 102.5), (108.5, 102.0, 108.0)] + [(108.0, 107.0, 107.5)] * 40,
}


def _live_exit(strategy_type: str, cfg: VolStraddleConfig, bars: list, sl: float, tp: float) -> tuple[str, int]:
    strategy = VolStraddleStrategy(cfg)
    strategy.open_position(
        "TESTUSDT", 1, 100.0, 1000.0, 10, 1.0, strategy_type=strategy_type, sl=sl, tp=tp, max_hold=_HOLD
    )
    for i, (high, low, close) in enumerate(bars, start=1):
        reason = strategy.update_position("TESTUSDT", close, current_high=high, current_low=low)
        if reason:
            return reason, i
    raise AssertionError("청산되지 않았다")


def _backtest_exit(bars: list, sl: float, tp: float, activate: float, distance: float) -> tuple[str, int]:
    flat = [(100.0, 100.0, 100.0)] * 3
    high, low, close = (np.array(col, dtype=np.float64) for col in zip(*(flat + bars)))
    n = len(close)
    entry_ok = np.zeros(n, dtype=np.bool_)
    entry_ok[2] = True
    _, ent, ext, _, reasons = sim_drive(
        close,
        high,
        low,
        np.full(n, KIND_ACTIVE, dtype=np.int8),
        entry_ok,
        np.ones(n, dtype=np.int8),
        1,
        n,
        sl,
        tp,
        activate,
        distance,
        _HOLD,
        0.0,
        0,
    )
    return _LIVE_REASON[int(reasons[0])], int(ext[0] - ent[0])


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("trail_enabled", [False, True])
def test_ma_cluster_exit_matches_backtest(path: str, trail_enabled: bool) -> None:
    cfg = VolStraddleConfig(ma_cluster_trail_enabled=trail_enabled)
    sl, tp = cfg.ma_cluster_sl, cfg.ma_cluster_tp
    activate = cfg.ma_cluster_trail_activate if trail_enabled else TRAIL_OFF
    live = _live_exit(MA_CLUSTER, cfg, _PATHS[path], sl, tp)
    assert live == _backtest_exit(_PATHS[path], sl, tp, activate, cfg.ma_cluster_trail_distance)
    if not trail_enabled:
        assert live[0] != "trailing_stop"


def test_disabled_trail_ignores_flag_saved_by_older_version() -> None:
    """이전 버전이 저장한 trail_active=True 로 복원돼도 SL 은 살아 있어야 한다."""
    cfg = VolStraddleConfig(ma_cluster_trail_enabled=False)
    strategy = VolStraddleStrategy(cfg)
    strategy.open_position("TESTUSDT", 1, 100.0, 1000.0, 10, 1.0, strategy_type=MA_CLUSTER, sl=0.02, tp=0.08)
    strategy._positions["TESTUSDT"].update(trail_active=True, peak_gain=0.015)
    assert strategy.update_position("TESTUSDT", 100.5, current_high=100.6, current_low=100.4) is None
    assert strategy.update_position("TESTUSDT", 97.9, current_high=98.0, current_low=97.8) == "stop_loss"


def test_vr_directional_still_trails() -> None:
    cfg = VolStraddleConfig()
    peak = 100.0 * (1 + cfg.d_trail_activate + 0.005)
    bars = [(peak, 100.2, peak), (peak, 100.2, 100.3)]
    assert _live_exit(VR_DIRECTIONAL, cfg, bars, cfg.d_sl, cfg.d_tp)[0] == "trailing_stop"


@pytest.mark.parametrize("safe_mode", [True, False])
def test_safe_mode_blocks_new_entries(safe_mode: bool) -> None:
    scalper = _make_vs_scalper()
    scalper._safe_mode = safe_mode
    scalper._scan_entries = MagicMock()
    scalper._scan_entry_opportunities(["TESTUSDT"], None, 1000.0, None)
    assert scalper._scan_entries.called is not safe_mode
