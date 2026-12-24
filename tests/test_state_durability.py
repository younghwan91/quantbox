"""죽었다 살아나도 기록이 사실로 남는지 검증한다 (진입·청산 직후 저장, 재시작 복원, 잔고 불명)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import quantbox.core.scalper_state as state_mod
from tests.test_positions_coverage import _make_vs_scalper

_FILL = {"avgPrice": "100.0", "executedQty": "1.0", "status": "FILLED"}


def _scalper():
    """공용 픽스처가 가짜로 바꾼 저장·잔고 조회를 실제 메서드로 되돌린다."""
    s = _make_vs_scalper()
    del s._save_state, s.get_balance
    return s


def _open(scalper, symbol: str = "TESTUSDT", **kw) -> None:
    scalper.strategy.open_position(symbol, 1, 100.0, 100.0, 5, 1.0, position_side="LONG", **kw)


def _on_disk() -> dict:
    return state_mod.load_scalper_state(filepath=state_mod.STATE_FILE)["positions"]


def test_entry_is_on_disk_as_soon_as_it_is_registered() -> None:
    s = _scalper()
    sizing = {
        "sl_pct": 0.01,
        "tp_pct": 0.05,
        "tf_label": "15m",
        "max_hold": 10,
        "strategy_type": "vr_directional",
        "conviction_score": 0,
        "move_size": 1.0,
    }
    fill = {"fill_price": 100.0, "fill_qty": 1.0, "lev_int": 5, "pos_side": "LONG", "balance_before": 1000.0}
    brackets = {"sl_order_id": "1", "tp_order_id": "2", "trail_order_id": None}
    s.get_balance = MagicMock(return_value=1000.0)
    s.discord.send = MagicMock(side_effect=RuntimeError("저장 이후에 죽는다"))
    with pytest.raises(RuntimeError):
        s._register_position("TESTUSDT", 1, fill, sizing, brackets, 1000.0)
    assert _on_disk()["TESTUSDT:LONG"]["server_sl_order_id"] == "1"


def test_close_leaves_disk_state_before_anything_else_can_fail() -> None:
    s = _scalper()
    _open(s, balance_before=1000.0)
    s._save_state()
    s.get_balance = MagicMock(return_value=1000.0)
    s._place_order = MagicMock(return_value=_FILL)
    s.discord.send = MagicMock(side_effect=RuntimeError("저장 이후에 죽는다"))
    with pytest.raises(RuntimeError):
        s._close_position("TESTUSDT:LONG", "max_hold", 100.0)
    assert "TESTUSDT:LONG" not in _on_disk()


def test_restart_keeps_entry_time_mae_and_opening_balance() -> None:
    s = _scalper()
    _open(s)
    before = {"opened_at": "2026-12-20T00:00:00+00:00", "worst_pnl": -0.02, "balance_before": 1234.0}
    s.strategy._positions["TESTUSDT:LONG"].update(before)
    s._save_state()

    restarted = _scalper()
    restarted._load_state()
    pos = restarted.strategy._positions["TESTUSDT:LONG"]
    assert {k: pos[k] for k in before} == before


def test_unknown_balance_is_not_a_drawdown() -> None:
    s = _scalper()
    s._high_water_mark = 1000.0
    s._last_known_balance = 0.0
    s.client.futures_account_balance.side_effect = TimeoutError
    assert s._check_risk_limits(s.get_balance()) is False
    assert s._drawdown_halt is False


def test_real_losses_and_a_really_empty_account_still_halt() -> None:
    for balance in ("800.0", "0.0"):
        s = _scalper()
        s._high_water_mark = 1000.0
        s.client.futures_account_balance.return_value = [{"asset": "USDT", "balance": balance}]
        assert s._check_risk_limits(s.get_balance()) is True


def test_existing_halt_survives_an_unknown_balance() -> None:
    s = _scalper()
    s._high_water_mark, s._drawdown_halt, s._last_known_balance = 1000.0, True, 0.0
    s.client.futures_account_balance.side_effect = TimeoutError
    assert s._check_risk_limits(s.get_balance()) is True


def test_a_successful_fetch_is_remembered_for_later_failures() -> None:
    s = _scalper()
    s.client.futures_account_balance.return_value = [{"asset": "USDT", "balance": "950.0"}]
    s.get_balance()
    s.client.futures_account_balance.side_effect = TimeoutError
    assert s.get_balance() == 950.0


def _trade(order_id: int, price: str, qty: str, **kw) -> dict:
    base = {"orderId": order_id, "price": price, "qty": qty, "realizedPnl": "-1", "side": "SELL"}
    return {**base, "positionSide": "LONG", "time": 2000, **kw}


_ALGO = {"side": "SELL", "positionSide": "LONG", "quantity": "2.0", "createTime": 1000}


@pytest.mark.parametrize(
    ("order", "trades", "expected"),
    [
        # 나눠 체결되면 가중평균
        ({**_ALGO, "actualOrderId": 7}, [_trade(7, "99", "1.5"), _trade(7, "97", "0.5")], (98.5, 2.0)),
        # 아직 체결이 안 보이면 예전 거래를 쓰지 않는다
        ({**_ALGO, "actualOrderId": 7}, [_trade(3, "80", "2.0")], None),
        # 주문 ID 가 없을 때
        (_ALGO, [_trade(3, "99", "2.0")], (99.0, 2.0)),
        (_ALGO, [_trade(3, "80", "2.0", time=500)], None),
        (_ALGO, [_trade(3, "80", "2.0", side="BUY", positionSide="SHORT")], None),
        (_ALGO, [_trade(3, "80", "9.0")], None),
    ],
)
def test_fill_lookup_uses_only_the_orders_own_trades(order, trades, expected) -> None:
    s = _scalper()
    s.client.futures_account_trades.return_value = trades
    fill = s._lookup_actual_fill("TESTUSDT", order)
    assert (fill and (fill["price"], fill["qty"])) == expected


def test_split_fills_without_an_order_id_are_added_up() -> None:
    s = _scalper()
    s.paper_mode = False
    common = {"side": "SELL", "positionSide": "LONG", "realizedPnl": "1", "time": 2}
    s.client.futures_account_trades.return_value = [
        {**common, "orderId": 1, "qty": "1.0", "price": "90", "time": 0},  # 알고 주문보다 먼저 난 체결
        {**common, "orderId": 2, "qty": "0.6", "price": "105"},
        {**common, "orderId": 2, "qty": "0.4", "price": "110"},
    ]
    fill = s._lookup_actual_fill(
        "TESTUSDT", {"side": "SELL", "positionSide": "LONG", "quantity": "1.0", "createTime": 1}
    )
    assert fill == {"price": 107.0, "qty": 1.0}
