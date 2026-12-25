"""주문 경로에서 거래소 수량과 내부 상태가 어긋나지 않는지 검증한다.

공통 불변식: 거래소에 생긴 수량은 전부 상태에 기록되고 SL 로 덮인다.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from quantbox.core.limit_chaser import ChaseConfig, ChaseFillStatus, ChaseResult, LimitOrderChaser, _client_id
from quantbox.core.strategy_names import VR_DIRECTIONAL
from quantbox.core.types import floor_to_step
from tests.test_positions_coverage import _make_vs_scalper


class FakeExchange:
    """주문별 최종 체결량을 정해 두는 최소 거래소. 실제로 체결된 총량을 센다."""

    def __init__(self, limit_fills: list[float], price: float = 100.0):
        self.limit_fills = list(limit_fills)
        self.price = price
        self.orders: dict[str, dict] = {}
        self.market_qty = 0.0
        self.create_errors: list[Exception | None] = []
        self.query_error: Exception | None = None
        self.cancel_error: Exception | None = None
        self.fill_after_query = 0.0
        self.market_error: Exception | None = None

    @property
    def total(self) -> float:
        return sum(o["executedQty"] for o in self.orders.values()) + self.market_qty

    def futures_orderbook_ticker(self, symbol):
        return {"bidPrice": str(self.price), "askPrice": str(self.price)}

    def futures_create_order(self, **p):
        if p["type"] == "MARKET":
            if self.market_error:
                raise self.market_error
            self.market_qty += p["quantity"]
            return {"orderId": 999, "executedQty": str(p["quantity"]), "avgPrice": str(self.price), "status": "FILLED"}
        filled = min(self.limit_fills.pop(0), p["quantity"])
        oid = str(len(self.orders) + 1)
        self.orders[oid] = {
            "orderId": int(oid),
            "clientOrderId": p.get("newClientOrderId"),
            "executedQty": filled,
            "origQty": p["quantity"],
            "status": "FILLED" if filled == p["quantity"] else "NEW",
        }
        err = self.create_errors.pop(0) if self.create_errors else None
        if err:
            raise err
        return {"orderId": int(oid)}

    def _find(self, orderId=None, origClientOrderId=None):
        for o in self.orders.values():
            if o["orderId"] == orderId or (origClientOrderId and o["clientOrderId"] == origClientOrderId):
                return o
        raise RuntimeError("APIError(code=-2013): Order does not exist.")

    def _view(self, o):
        return {
            "status": o["status"],
            "executedQty": str(o["executedQty"]),
            "avgPrice": str(self.price),
            "cumQuote": str(o["executedQty"] * self.price),
        }

    def futures_get_order(self, symbol, **ref):
        if self.query_error:
            raise self.query_error
        o = self._find(**ref)
        view = self._view(o)
        o["executedQty"] = min(o["origQty"], o["executedQty"] + self.fill_after_query)
        return view

    def futures_cancel_order(self, symbol, **ref):
        if self.cancel_error:
            raise self.cancel_error
        o = self._find(**ref)
        if o["status"] == "FILLED":
            raise RuntimeError("APIError(code=-2011): Unknown order sent.")
        o["status"] = "CANCELED"
        return self._view(o)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("quantbox.core.limit_chaser.time.sleep", lambda _s: None)


def _chase(ex: FakeExchange, qty: float = 5.0, ticks: int = 1) -> ChaseResult:
    cfg = ChaseConfig(max_chase_ticks=ticks, chase_interval_seconds=0, timeout_seconds=0, initial_offset_ticks=0)
    return LimitOrderChaser(ex, cfg).chase_limit_order(
        "SOLUSDT", "BUY", qty, step_size=0.01, quantity_precision=2, client_order_id_prefix="QB"
    )


class TestChaserNeverDoubleFills:
    def test_status_query_failure_does_not_resend_filled_order(self):
        """체결됐는데 조회·취소가 모두 실패 → MARKET 을 또 내면 10개가 된다."""
        ex = FakeExchange([5.0])
        ex.query_error = requests.exceptions.ReadTimeout("timeout")
        result = _chase(ex)
        assert ex.total == 5.0
        assert result.status == ChaseFillStatus.FAILED

    def test_create_timeout_is_resolved_by_client_order_id(self):
        """생성 응답만 유실되고 실제로는 체결된 주문."""
        ex = FakeExchange([5.0])
        ex.create_errors = [requests.exceptions.ReadTimeout("timeout")]
        result = _chase(ex)
        assert ex.total == 5.0
        assert result.status == ChaseFillStatus.FILLED
        assert result.filled_quantity == 5.0

    def test_create_error_for_order_that_never_arrived_falls_back(self):
        """거래소에 주문이 없다고 확인되면 정상적으로 MARKET 으로 넘어간다."""
        ex = FakeExchange([0.0])

        def create(**p):
            if p["type"] == "LIMIT":
                raise requests.exceptions.ConnectionError("reset")
            return FakeExchange.futures_create_order(ex, **p)

        ex.futures_create_order = create
        result = _chase(ex)
        assert result.status == ChaseFillStatus.FALLBACK_MARKET
        assert ex.total == 5.0

    def test_fill_between_query_and_cancel_is_counted(self):
        """조회 뒤 취소 전에 체결된 수량을 다시 주문하지 않는다."""
        ex = FakeExchange([1.0, 0.0])
        ex.fill_after_query = 1.0
        result = _chase(ex)
        assert ex.total == pytest.approx(5.0)
        assert result.filled_quantity == pytest.approx(5.0)

    def test_cancel_race_keeps_earlier_partial_fills(self):
        """두 번째 주문이 취소 직전에 체결돼도 첫 주문의 부분 체결이 사라지지 않는다."""
        ex = FakeExchange([2.0, 0.0])
        real_query = ex.futures_get_order

        def query(symbol, **ref):
            view = real_query(symbol, **ref)
            if ref.get("orderId") == 2 and view["status"] == "NEW":
                ex.orders["2"].update(executedQty=3.0, status="FILLED")
            return view

        ex.futures_get_order = query
        result = _chase(ex)
        assert result.status == ChaseFillStatus.FILLED
        assert result.filled_quantity == pytest.approx(5.0)
        assert ex.total == pytest.approx(5.0)

    def test_failed_fallback_reports_partial_fill(self):
        ex = FakeExchange([4.97, 0.0])
        ex.market_error = RuntimeError("APIError(code=-4164): Order's notional must be no smaller than 5")
        result = _chase(ex)
        assert result.status == ChaseFillStatus.FAILED
        assert result.filled_quantity == pytest.approx(4.97)
        assert result.avg_price == pytest.approx(100.0)


def test_client_order_id_fits_binance_limit():
    """긴 심볼에서 36자를 넘으면 LIMIT 과 MARKET 이 모두 거절된다."""
    ids = {_client_id("QB_1000000MOGUSDT_SELL_1766500000000", s) for s in ("0", "1", "m")}
    assert len(ids) == 3
    assert all(len(i) <= 36 for i in ids)


class TestPlaceOrderPartialEntry:
    def _scalper(self, result: ChaseResult):
        scalper = _make_vs_scalper()
        scalper.client.futures_change_leverage.return_value = {"leverage": 10}
        scalper._chaser = MagicMock()
        scalper._chaser.chase_limit_order.return_value = result
        return scalper

    _PARTIAL = ChaseResult(ChaseFillStatus.FAILED, 4.97, 100.0, "1", 1, 0.0, False)

    def test_partial_entry_is_returned_as_fill(self):
        scalper = self._scalper(self._PARTIAL)
        order = scalper._place_order("TESTUSDT", "BUY", 5.0, leverage=10, position_side="LONG")
        assert order is not None
        assert float(order["executedQty"]) == 4.97

    def test_partial_close_still_counts_as_failure(self):
        """청산은 실패로 남아야 포지션이 상태에 유지되고 SL 이 다시 걸린다."""
        scalper = self._scalper(self._PARTIAL)
        assert scalper._place_order("TESTUSDT", "SELL", 5.0, position_side="LONG") is None


class TestFloorToStep:
    @pytest.mark.parametrize("step, precision", [(0.1, 1), (0.01, 2), (0.001, 3), (1.0, 0), (5.0, 0)])
    def test_valid_multiples_are_unchanged(self, step, precision):
        for n in range(1, 2000):
            qty = round(n * step, precision)
            assert floor_to_step(qty, step, precision) == qty

    def test_still_floors(self):
        assert floor_to_step(0.39, 0.1, 1) == 0.3
        assert floor_to_step(0.0999, 0.1, 1) == 0.0


def _track(scalper, **over) -> dict:
    """LONG 5 @ 100 포지션을 상태에 넣는다."""
    cfg = scalper.vs_config
    params = {
        "signal": 1,
        "entry_price": 100.0,
        "notional": 500.0,
        "leverage": 10,
        "move_size": 1.0,
        "server_sl_order_id": "11",
        "server_tp_order_id": "12",
        "server_trail_order_id": "13",
        "position_side": "LONG",
        "strategy_type": VR_DIRECTIONAL,
        "sl": cfg.d_sl,
        "tp": cfg.d_tp,
    } | over
    scalper.strategy.open_position("TESTUSDT", **params)
    return scalper.strategy._positions["TESTUSDT:LONG"]


def _exchange_position(scalper, qty: float) -> None:
    rows = [{"symbol": "TESTUSDT", "positionSide": "LONG", "positionAmt": str(qty), "entryPrice": "100"}] if qty else []
    scalper.client.futures_position_information.return_value = rows


class TestServerFillResidual:
    @staticmethod
    def _sync_with_gap(close_result, filled_id="11", quantities=(5.0, 5.0, 0.0)):
        """SL(11)/TP(12) 가 발동했지만 LIMIT 이 가격을 놓쳐 포지션이 남은 상태에서 동기화한다."""
        scalper = _make_vs_scalper()
        pos = _track(scalper)
        scalper.client.futures_position_information.side_effect = [
            [{"symbol": "TESTUSDT", "positionSide": "LONG", "positionAmt": str(q)}] for q in quantities
        ]
        scalper._algo_api = MagicMock()
        scalper._algo_api.list_open_orders.return_value = []
        fill = {"status": "FILLED", "avgPrice": "99", "executedQty": "5", "actualOrderId": 77}
        scalper._check_order_filled = MagicMock(side_effect=lambda _s, oid: fill if oid == filled_id else None)
        scalper._chaser = MagicMock()
        scalper._chaser.close_at_market.side_effect = close_result
        scalper._record_server_fill = MagicMock(side_effect=lambda sym, *_: scalper.strategy.close_position(sym))
        scalper._sync_server_orders()
        return scalper, pos

    @pytest.mark.parametrize("filled_id", ["11", "12"])
    def test_unfilled_exit_is_closed_and_booked_at_the_real_price(self, filled_id):
        """STOP/TP LIMIT 이 가격을 놓치면 남은 포지션을 닫고 실제 가격으로 기록한다 (규칙 #9)."""
        scalper, _ = self._sync_with_gap([(5.0, 90.0, "1")], filled_id)
        scalper.client.futures_cancel_order.assert_called_once_with(symbol="TESTUSDT", orderId=77)
        assert scalper._chaser.close_at_market.call_args.args[:3] == ("TESTUSDT", "SELL", 5.0)
        assert scalper._record_server_fill.call_args.args[1] == pytest.approx(90.0)

    def test_position_stays_tracked_when_the_close_fails(self):
        scalper, pos = self._sync_with_gap([None])
        scalper._record_server_fill.assert_not_called()
        assert "TESTUSDT:LONG" in scalper.strategy._positions
        assert pos["server_sl_order_id"] is None  # 다음 동기화가 SL 을 다시 건다
        assert "청산도 실패" in str(scalper.discord.send.call_args_list)

    def test_rejected_oversized_close_is_not_taken_for_no_position(self):
        """취소 전에 LIMIT 이 더 체결돼 수량이 줄었다면, 거절 뒤 남은 수량으로 다시 닫는다."""
        scalper, _ = self._sync_with_gap(["NO_POSITION", (2.0, 90.0, "1")], quantities=(5.0, 5.0, 2.0))
        assert [c.args[2] for c in scalper._chaser.close_at_market.call_args_list] == [5.0, 2.0]
        assert scalper._record_server_fill.call_args.args[1] == pytest.approx((99.0 * 3 + 90.0 * 2) / 5)

    def test_fully_filled_exit_sends_no_order(self):
        scalper, _ = self._sync_with_gap([], quantities=(0.0,))
        scalper._chaser.close_at_market.assert_not_called()
        assert scalper._record_server_fill.call_args.args[1] == 99.0

    def test_no_position_response_is_verified(self):
        scalper = _make_vs_scalper()
        _track(scalper)
        _exchange_position(scalper, 3.0)
        scalper._algo_api = MagicMock()
        scalper.client.futures_account_trades.return_value = []
        scalper._place_order = MagicMock(side_effect=[{"status": "NO_POSITION"}, None])
        scalper._close_position("TESTUSDT:LONG", "max_hold", 100.0)
        assert scalper._place_order.call_args_list[1].args[:3] == ("TESTUSDT", "SELL", 3.0)


class TestUnconfirmedExit:
    """발동한 SL/TP 의 잔량을 조회하지 못하면 청산으로 기록하지 않고, 다음 동기화가 마무리한다."""

    KEY = "TESTUSDT:LONG"

    @staticmethod
    def _rows(qty: float) -> list[dict]:
        return [{"symbol": "TESTUSDT", "positionSide": "LONG", "positionAmt": str(qty), "entryPrice": "100"}]

    def _scalper(self, filled_id: str, answers: list):
        """잔량 조회가 answers 순서로 답하는 스캘퍼. 숫자는 수량, 예외는 조회 실패다."""
        scalper = _make_vs_scalper()
        pos = _track(scalper)
        self._answer(scalper, answers)
        scalper.client.futures_account_trades.return_value = []
        scalper._algo_api = MagicMock()
        scalper._algo_api.list_open_orders.return_value = []
        fill = {"status": "FILLED", "avgPrice": "99", "executedQty": "5", "actualOrderId": 77}
        scalper._check_order_filled = MagicMock(side_effect=lambda _s, oid: fill if oid == filled_id else None)
        scalper._place_server_stop_loss = MagicMock(return_value="21")
        scalper._chaser = MagicMock()
        scalper._chaser.close_at_market.side_effect = lambda _s, _side, qty, *_: (qty, 90.0, "1")
        scalper._record_server_fill = MagicMock(side_effect=lambda sym, *_: scalper.strategy.close_position(sym))
        return scalper, pos

    def _answer(self, scalper, answers: list) -> None:
        scalper.client.futures_position_information.side_effect = [
            a if isinstance(a, Exception) else self._rows(a) for a in answers
        ]

    @staticmethod
    def _alerts(scalper) -> int:
        return str(scalper.discord.send.call_args_list).count("잔량 확인 실패")

    @pytest.mark.parametrize(("filled_id", "id_key"), [("11", "server_sl_order_id"), ("12", "server_tp_order_id")])
    @pytest.mark.parametrize("before_failure", [[], [5.0]], ids=["first_query", "second_query"])
    def test_position_stays_tracked_and_owner_is_alerted_once(self, filled_id, id_key, before_failure):
        error = requests.exceptions.ReadTimeout("timeout")
        scalper, pos = self._scalper(filled_id, [*before_failure, error, error])
        scalper._sync_server_orders()
        scalper._record_server_fill.assert_not_called()
        scalper._chaser.close_at_market.assert_not_called()
        assert scalper.strategy._positions[self.KEY] is pos
        assert pos[id_key] == filled_id  # 다음 동기화가 같은 주문을 다시 확인한다
        assert self._alerts(scalper) == 1

        scalper._sync_server_orders()  # 60초마다 같은 알림을 보내지 않는다
        assert self.KEY in scalper.strategy._positions
        assert self._alerts(scalper) == 1

    @pytest.mark.parametrize("before_failure", [[], [5.0]], ids=["first_query", "second_query"])
    def test_next_sync_closes_the_residual_and_books_once(self, before_failure):
        scalper, _ = self._scalper("11", [*before_failure, TimeoutError()])
        scalper._sync_server_orders()
        self._answer(scalper, [2.0, 2.0])
        scalper._sync_server_orders()
        assert [c.args[2] for c in scalper._chaser.close_at_market.call_args_list] == [2.0]
        scalper._record_server_fill.assert_called_once()
        assert scalper._record_server_fill.call_args.args[1] == pytest.approx((99.0 * 3 + 90.0 * 2) / 5)
        assert self.KEY not in scalper.strategy._positions
        scalper._sync_server_orders()
        scalper._record_server_fill.assert_called_once()

    def test_next_sync_books_the_reported_fill_when_nothing_is_left(self):
        scalper, _ = self._scalper("11", [TimeoutError()])
        scalper._sync_server_orders()
        self._answer(scalper, [0.0])
        scalper._sync_server_orders()
        scalper._chaser.close_at_market.assert_not_called()
        scalper._record_server_fill.assert_called_once()
        assert scalper._record_server_fill.call_args.args[1] == 99.0

    @pytest.mark.parametrize("reconcile", ["_reconcile_positions", "_post_restart_reconcile"])
    def test_reconcile_leaves_the_partial_exit_to_the_next_sync(self, reconcile):
        """여기서 수량을 줄이고 SL 을 새로 걸면 이미 체결된 3개가 기록되지 않고 청산도 멈춘다."""
        scalper, pos = self._scalper("11", [TimeoutError()])
        scalper._sync_server_orders()
        self._answer(scalper, [2.0])
        getattr(scalper, reconcile)()
        assert pos["notional"] == 500.0
        assert pos["server_sl_order_id"] == "11"
        scalper._place_server_stop_loss.assert_not_called()

        self._answer(scalper, [2.0, 2.0])
        scalper._sync_server_orders()
        scalper._record_server_fill.assert_called_once()
        assert scalper._record_server_fill.call_args.args[1] == pytest.approx((99.0 * 3 + 90.0 * 2) / 5)

    def test_reconcile_books_the_close_when_the_exchange_confirms_zero(self):
        scalper, _ = self._scalper("11", [TimeoutError()])
        scalper._sync_server_orders()
        self._answer(scalper, [0.0])
        scalper._reconcile_positions()
        scalper._sync_server_orders()
        scalper._record_server_fill.assert_called_once()
        assert self.KEY not in scalper.strategy._positions

    def test_failed_recheck_after_a_rejected_close_is_also_unconfirmed(self):
        scalper, pos = self._scalper("11", [5.0, 5.0, TimeoutError()])
        scalper._chaser.close_at_market.side_effect = ["NO_POSITION"]
        scalper._sync_server_orders()
        scalper._record_server_fill.assert_not_called()
        assert pos["server_sl_order_id"] == "11"
        assert self._alerts(scalper) == 1
        self._answer(scalper, [0.0])
        scalper._sync_server_orders()
        scalper._record_server_fill.assert_called_once()


class TestBracketConsistency:
    def test_would_trigger_is_never_stored_as_order_id(self):
        scalper = _make_vs_scalper()
        pos = _track(scalper, server_tp_order_id=None, server_trail_order_id=None)
        scalper._algo_api = MagicMock()
        scalper._algo_api.list_open_orders.return_value = [{"algoId": 11}]
        scalper._check_order_filled = MagicMock(return_value=None)
        scalper._place_server_take_profit = MagicMock(return_value="WOULD_TRIGGER")
        scalper._place_trail_regular = MagicMock(return_value="WOULD_TRIGGER")
        scalper._sync_server_orders()
        scalper._place_trail_regular.assert_called_once()
        assert pos["server_tp_order_id"] is None
        assert pos["server_trail_order_id"] is None

    def test_qty_correction_replaces_sl_before_cancelling_old(self):
        scalper = _make_vs_scalper()
        pos = _track(scalper)
        _exchange_position(scalper, 10.0)
        calls = MagicMock()
        calls.place.return_value = "21"
        scalper._place_server_stop_loss = calls.place
        scalper._cancel_server_stop_loss = calls.cancel
        scalper._cancel_server_take_profit = MagicMock(return_value=True)
        scalper._cancel_trail_regular = MagicMock(return_value=True)
        scalper._reconcile_positions()

        assert [c[0] for c in calls.mock_calls] == ["place", "cancel"]
        assert calls.place.call_args.kwargs["quantity"] == 10.0
        assert pos["notional"] == pytest.approx(1000.0)
        assert pos["server_sl_order_id"] == "21"
        assert pos["server_tp_order_id"] is None
        # 트레일을 다시 걸면 고점을 잃고, 비어 있는 동안 클라이언트 트레일이 즉시 청산한다
        assert pos["server_trail_order_id"] == "13"
        scalper._cancel_trail_regular.assert_not_called()

    def test_qty_correction_keeps_a_ratcheted_stop(self):
        scalper = _make_vs_scalper()
        pos = _track(scalper)
        pos.update(trail_active=True, peak_gain=0.06, _trail_sl_ratcheted=0.055)
        scalper._place_server_stop_loss = MagicMock(return_value="21")
        scalper._place_algo_order = MagicMock(return_value="22")
        scalper._cancel_server_stop_loss = MagicMock(return_value=True)
        scalper._cancel_server_take_profit = MagicMock(return_value=True)
        scalper._resize_brackets("TESTUSDT:LONG", pos, 10.0)
        assert pos["server_sl_order_id"] == "22"
        assert scalper._place_algo_order.call_args.kwargs["trigger_price"] == pytest.approx(105.5)

    def test_old_sl_survives_when_resize_fails(self):
        scalper = _make_vs_scalper()
        pos = _track(scalper)
        scalper._place_server_stop_loss = MagicMock(return_value=None)
        scalper._cancel_server_stop_loss = MagicMock()
        scalper._resize_brackets("TESTUSDT:LONG", pos, 10.0)
        scalper._cancel_server_stop_loss.assert_not_called()
        assert pos["server_sl_order_id"] == "11"

    def test_ghost_cleanup_cancels_trail(self):
        scalper = _make_vs_scalper()
        _track(scalper)
        _exchange_position(scalper, 0)
        scalper.client.futures_account_trades.return_value = []
        scalper._algo_api = MagicMock()
        scalper._cancel_trail_regular = MagicMock(return_value=True)
        scalper._reconcile_positions()
        assert "TESTUSDT:LONG" not in scalper.strategy._positions
        scalper._cancel_trail_regular.assert_called_once_with("TESTUSDT", "13")


def test_adopted_position_gets_config_sl_and_survives_sync():
    scalper = _make_vs_scalper()
    cfg = scalper.vs_config
    _exchange_position(scalper, 5.0)
    scalper._cmd_adopt("TESTUSDT:LONG")
    pos = scalper.strategy._positions["TESTUSDT:LONG"]
    assert pos["move_size"] * pos["entry_stop_mult"] == pytest.approx(cfg.d_sl)
    assert pos["move_size"] * pos["tp"] == pytest.approx(cfg.d_tp)

    scalper._algo_api = MagicMock()
    scalper._algo_api.list_open_orders.return_value = []
    scalper._algo_api.place_order.return_value = {"algoId": 77}
    scalper._sync_server_orders()  # 예전에는 strategy_type="adopted" 로 ValueError
    assert pos["server_sl_order_id"] == "77"
    assert pos["server_trail_order_id"] == "77"


# ── 상태를 확정하지 못한 주문 ─────────────────────────────────────────────────
def test_unresolved_order_is_tracked_until_settled():
    scalper = _make_vs_scalper()
    scalper.paper_mode = False
    exchange = FakeExchange([0.0])
    exchange.query_error = exchange.cancel_error = requests.exceptions.ReadTimeout()
    scalper._chaser = LimitOrderChaser(exchange, ChaseConfig(chase_interval_seconds=0))
    assert scalper._place_order("TESTUSDT", "BUY", 5.0, leverage=5, position_side="LONG") is None
    assert [o["symbol"] for o in scalper._unresolved_orders] == ["TESTUSDT"]
    assert "주문 상태 확인 불가" in str(scalper.discord.send.call_args_list)

    scalper._calculate_sizing = MagicMock()
    assert scalper._open_position("TESTUSDT", 1, [100.0], 1000.0) is False
    scalper._calculate_sizing.assert_not_called()

    scalper._settle_unresolved_orders()
    assert scalper._unresolved_orders  # 아직 응답이 없다
    exchange.query_error = exchange.cancel_error = None
    scalper._settle_unresolved_orders()
    assert scalper._unresolved_orders == []
    assert exchange.orders["1"]["status"] == "CANCELED"


@pytest.mark.parametrize(
    ("status", "body", "ambiguous"),
    [
        (503, '{"msg": "Service unavailable"}', True),
        (502, "<html>", True),
        (503, '{"code": -1008, "msg": "Request throttled"}', False),
        (400, '{"code": -2019, "msg": "Margin is insufficient"}', False),
    ],
)
def test_server_errors_do_not_count_as_rejections(status, body, ambiguous):
    from binance.exceptions import BinanceAPIException

    from quantbox.core.limit_chaser import _is_ambiguous_error

    assert _is_ambiguous_error(BinanceAPIException(MagicMock(), status, body)) is ambiguous


def test_settling_has_a_time_limit(monkeypatch):
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr("quantbox.core.limit_chaser.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("quantbox.core.limit_chaser.time.sleep", lambda _s: None)
    exchange = MagicMock()
    exchange.futures_cancel_order.side_effect = exchange.futures_get_order.side_effect = TimeoutError
    chaser = LimitOrderChaser(exchange)
    assert chaser._settle_order("TESTUSDT", 100.0, order_id="1", max_retries=50) is None
    assert exchange.futures_get_order.call_count <= 2
    assert chaser.unresolved_ref == {"order_id": "1"}
