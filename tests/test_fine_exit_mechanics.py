"""MA Cluster 시뮬레이터의 진입 봉·비용·보유 한도를 손으로 만든 가격 경로로 고정한다.

`test_g6_15m_exits.py` 는 실데이터 캐시가 없으면 전부 건너뛰므로 CI 에서는 이 파일이 유일한 방어선이다.
성과를 재는 테스트가 아니다 — 답을 손으로 계산할 수 있는 경로만 쓴다.
"""

from __future__ import annotations

import numpy as np
import pytest

from quantbox.backtest import sim_core

_RATIO = 16
_ENTRY_4H = 250
_ENTRY_15M = (_ENTRY_4H + 1) * _RATIO - 1  # 진입 4h 봉의 종가가 찍히는 15m 봉
_ARGS = {"sl": 0.02, "tp": 0.08, "max_hold": 5, "cost": 0.001, "cw_sizing": False, "funding": False}


@pytest.fixture(autouse=True)
def _one_long_entry(monkeypatch):
    def signals(close, *_):
        ok = np.zeros(len(close), dtype=np.bool_)
        ok[_ENTRY_4H] = True
        return ok, ok.astype(np.int8)

    monkeypatch.setattr(sim_core, "live_ma_cluster_signals", signals)


def _data(after: list[float]) -> dict:
    """진입 직전까지 90, 진입 종가 100, 이후 `after` (마지막 값 유지)."""
    close = np.full(300 * _RATIO, after[-1])
    close[:_ENTRY_15M] = 90.0
    close[_ENTRY_15M] = 100.0
    close[_ENTRY_15M + 1 : _ENTRY_15M + 1 + len(after)] = after
    return {"AAAUSDT": {"close": close, "high": close.copy(), "low": close.copy(), "volume": np.ones(len(close))}}


@pytest.mark.parametrize(
    ("after", "bars", "gross"),
    [
        ([100.0, 103.0, 109.0], 3, 0.08),  # TP
        ([100.0, 97.0], 2, -0.02),  # SL
        ([101.0], 5 * _RATIO, 0.01),  # 보유 한도: 4h 봉 5개 = 15m 봉 80개
    ],
)
def test_fine_exits_enter_at_the_4h_close_and_pay_costs(after, bars, gross) -> None:
    trades = sim_core.run_ma_cluster_live_fine_exits(_data(after), **_ARGS)
    assert [(e, x) for _, e, x, _ in trades] == [(_ENTRY_15M, _ENTRY_15M + bars)]
    assert trades[0][3] == pytest.approx(gross - _ARGS["cost"])


def test_4h_exits_respect_max_hold_and_costs() -> None:
    trades = sim_core.run_ma_cluster_live(_data([101.0]), **_ARGS)
    assert len(trades) == 1
    assert trades[0][2] == _ENTRY_15M + 5 * _RATIO
    assert trades[0][3] == pytest.approx(0.01 - _ARGS["cost"])


def test_exit_grid_must_divide_the_entry_bar() -> None:
    with pytest.raises(ValueError, match="exit_ratio"):
        sim_core.run_ma_cluster_live_fine_exits(_data([100.0]), exit_ratio=3, **_ARGS)
