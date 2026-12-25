"""
Limit Order Chaser - Maker-only 체결을 통한 슬리피지/수수료 최소화.

시장가(MARKET) 대신 지정가(LIMIT)를 사용하여 maker 수수료(0.02%)를 적용받고
슬리피지를 최소화한다. 미체결 시 가격을 추격하여 체결을 보장한다.

비용 절감 효과 (트레이드당):
  - 수수료: 0.05% → 0.02% (레그당 0.03% 절약 × 4 legs = 0.12%)
  - 슬리피지: 0.10% → ~0.03% (레그당 0.07% 절약 × 4 legs = 0.28%)
  - 합계: 트레이드당 ~0.40% 절약

Safety:
  - max_chase_ticks: 최대 추격 횟수 (무한 추격 방지)
  - timeout_seconds: 전체 주문 타임아웃 (시간 제한)
  - fallback_to_market: 추격 실패 시 시장가 전환 (체결 보장)
"""

import logging
import time
from dataclasses import dataclass
from enum import Enum

import requests  # type: ignore[import-untyped]
from binance.exceptions import BinanceAPIException, BinanceRequestException

from quantbox.core.types import ALGO_ORDER_DEAD_STATUSES, floor_to_step, round_to_tick

logger = logging.getLogger("LimitChaser")


class ChaseFillStatus(Enum):
    """추격 주문 체결 결과."""

    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    FALLBACK_MARKET = "fallback_market"
    FAILED = "failed"
    TIMEOUT = "timeout"
    NO_POSITION = "no_position"  # -4118/-2022: position already closed


@dataclass
class ChaseConfig:
    """Limit order chaser 설정.

    Args:
        max_chase_ticks: 가격 추격 최대 횟수. 초과하면 fallback.
        chase_interval_seconds: 미체결 확인 주기 (초).
        timeout_seconds: 전체 주문 타임아웃. 0이면 무제한.
        fallback_to_market: True면 추격 실패 시 시장가로 전환.
            False면 ChaseFillStatus.FAILED 반환.
        initial_offset_ticks: 초기 지정가를 best bid/ask에서
            이 값만큼 유리한 방향으로 offset. 0이면 best에 걸기.
    """

    max_chase_ticks: int = 10
    chase_interval_seconds: float = 1.0
    timeout_seconds: float = 30.0
    fallback_to_market: bool = True
    # VolStraddleConfig.initial_offset_ticks 와 같은 값이어야 한다 — 어긋나면
    # 배선이 빠졌을 때 config가 의도한 동작과 다르게 돈다 (실제로 그랬다).
    initial_offset_ticks: int = 1


@dataclass
class ChaseResult:
    """추격 주문 결과.

    Args:
        status: 체결 상태.
        filled_quantity: 체결된 수량.
        avg_price: 평균 체결 가격.
        order_id: 거래소 주문 ID (또는 paper 주문 ID).
        chase_count: 실제 추격한 횟수.
        elapsed_seconds: 소요 시간.
        maker_fill: maker로 체결되었는지 여부 (True면 maker, False면 taker fallback).
    """

    status: ChaseFillStatus
    filled_quantity: float
    avg_price: float
    order_id: str
    chase_count: int
    elapsed_seconds: float
    maker_fill: bool


#: 더 이상 체결이 일어나지 않는 일반 주문 상태.
_TERMINAL_STATUSES = frozenset({"FILLED", "EXPIRED_IN_MATCH"}) | frozenset(ALGO_ORDER_DEAD_STATUSES)

#: 주문이 실제로 접수됐는지 알 수 없는 서버 오류 (-1000 UNKNOWN, -1001 DISCONNECTED,
#: -1006 UNEXPECTED_RESP, -1007 TIMEOUT). 그 밖의 API 오류 코드는 확정된 거절이다.
_AMBIGUOUS_API_CODES = frozenset({-1000, -1001, -1006, -1007})


def _is_ambiguous_error(e: Exception) -> bool:
    """요청이 거래소에 접수됐을 수도 있는 오류인지 (타임아웃·연결 끊김·5xx)."""
    if isinstance(e, BinanceAPIException):
        if e.code == -1008:  # 과부하로 처리하지 않았다는 확정 응답
            return False
        # code 0/None 은 본문에 오류 코드가 없는 응답 (게이트웨이 5xx)
        return e.code in _AMBIGUOUS_API_CODES or not e.code or (e.status_code or 0) >= 500
    return isinstance(e, (requests.exceptions.RequestException, BinanceRequestException, TimeoutError, ConnectionError))


def _client_id(prefix: str, suffix: str) -> str:
    """newClientOrderId 를 만든다. 36자를 넘으면 거절되므로 고유한 뒷부분(시각)을 남긴다."""
    return f"{prefix}_{suffix}"[-36:]


def _executed(order: dict, limit_price: float) -> tuple[float, float]:
    """주문 응답에서 (체결수량, 평균가)를 꺼낸다."""
    qty = float(order.get("executedQty", 0) or 0)
    if qty <= 0:
        return 0.0, 0.0
    price = float(order.get("avgPrice", 0) or 0)
    if price <= 0:
        price = float(order.get("cumQuote", 0) or 0) / qty
    return qty, price if price > 0 else limit_price


class LimitOrderChaser:
    """Limit 주문을 best bid/ask에 걸고, 미체결 시 가격을 추격하는 실행기.

    Binance futures client를 받아서 실제 주문을 실행한다.
    Paper mode에서는 즉시 체결을 시뮬레이션한다.

    사용법:
        chaser = LimitOrderChaser(client, chase_config)
        result = chaser.chase_limit_order("BTCUSDT", "BUY", 0.001, tick_size=0.1, price_precision=1)
    """

    def __init__(
        self,
        client,
        config: ChaseConfig | None = None,
        paper_mode: bool = False,
    ):
        """
        Args:
            client: binance.client.Client 인스턴스.
            config: ChaseConfig. None이면 기본값 사용.
            paper_mode: True면 실제 주문 없이 시뮬레이션.
        """
        self.client = client
        self.config = config or ChaseConfig()
        self.paper_mode = paper_mode
        #: 마지막 추격에서 끝내 상태를 확정하지 못한 주문. 호출자가 추적해야 한다.
        self.unresolved_ref: dict[str, str] | None = None

    def get_best_price(self, symbol: str, side: str) -> float:
        """현재 best bid(매수 시) 또는 best ask(매도 시) 조회.

        Args:
            symbol: 심볼 (e.g., "BTCUSDT").
            side: "BUY" 또는 "SELL".

        Returns:
            Best price. BUY면 best bid (maker로 걸기 위해),
            SELL이면 best ask.

        Raises:
            RuntimeError: 호가 조회 실패.
        """
        book = self.client.futures_orderbook_ticker(symbol=symbol)
        if side == "BUY":
            return float(book["bidPrice"])
        else:
            return float(book["askPrice"])

    def round_price(self, price: float, tick_size: float, price_precision: int) -> float:
        """가격을 거래소 tick_size에 맞게 반올림.

        Args:
            price: 원래 가격.
            tick_size: 최소 가격 단위 (e.g., 0.1).
            price_precision: 가격 소수점 자릿수.

        Returns:
            tick_size 배수로 반올림된 가격.
        """
        return round_to_tick(price, tick_size, price_precision)

    def round_quantity(self, quantity: float, step_size: float, quantity_precision: int) -> float:
        """수량을 거래소 step_size에 맞게 내림 반올림.

        바이낸스 LOT_SIZE 필터: (quantity - minQty) % stepSize == 0 이어야 함.
        pricePrecision/quantityPrecision은 stepSize/tickSize 대용 불가 (공식 문서 명시).

        Args:
            quantity: 원래 수량.
            step_size: LOT_SIZE 필터의 stepSize.
            quantity_precision: 소수점 자릿수 (부동소수점 오차 보정용).

        Returns:
            step_size 배수로 내림된 수량.
        """
        if step_size <= 0:
            return quantity
        return floor_to_step(quantity, step_size, quantity_precision)

    def chase_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        tick_size: float = 0.01,
        price_precision: int = 2,
        step_size: float = 0.0,
        quantity_precision: int = 8,
        reduce_only: bool = False,
        position_side: str | None = None,
        client_order_id_prefix: str | None = None,
    ) -> ChaseResult:
        """Limit 지정가 추격 주문 실행.

        1. best bid/ask에 limit 주문 배치
        2. chase_interval마다 체결 여부 확인
        3. 미체결이면 기존 주문 취소 → 새 best에 재배치
        4. max_chase_ticks 초과 또는 timeout이면 fallback

        Args:
            symbol: 거래소 심볼.
            side: "BUY" 또는 "SELL".
            quantity: 주문 수량.
            tick_size: 최소 가격 변동 단위.
            price_precision: 가격 소수점 자릿수.
            step_size: LOT_SIZE 필터의 stepSize (수량 정밀도).
                0이면 수량 반올림을 건너뛴다 (하위 호환성).
            quantity_precision: 수량 소수점 자릿수.
            reduce_only: True면 reduceOnly=True로 주문.
                포지션 종료 시 반드시 True로 설정해야 한다.
                False면 신규 포지션 오픈 주문.
                Hedge Mode에서는 무시됨 (positionSide와 상호배타).
            position_side: Hedge Mode용. 'LONG' 또는 'SHORT'.
                설정 시 reduceOnly 대신 positionSide를 사용한다.
                None이면 One-Way Mode (기존 동작).
            client_order_id_prefix: T1-1 주문 추적용. 각 chase 틱마다
                '{prefix}_{tick_n}' 형식의 newClientOrderId를 설정한다.
                None이면 clientOrderId 없이 주문 (기존 동작).

        Returns:
            ChaseResult with 체결 정보.
        """
        if self.paper_mode:
            return self._paper_fill(symbol, side, quantity)

        # step_size가 주어진 경우, 최초 수량도 반올림 보정
        if step_size > 0:
            quantity = self.round_quantity(quantity, step_size, quantity_precision)
            if quantity <= 0:
                logger.error(f"[{symbol}] Quantity rounded to 0 by step_size={step_size}")
                return ChaseResult(
                    status=ChaseFillStatus.FAILED,
                    filled_quantity=0.0,
                    avg_price=0.0,
                    order_id="",
                    chase_count=0,
                    elapsed_seconds=0.0,
                    maker_fill=False,
                )

        start_time = time.monotonic()
        chase_count = 0
        remaining_qty = quantity
        total_filled = 0.0
        weighted_price_sum = 0.0
        last_order_id = ""

        def book(executed: float, price: float) -> None:
            """확정된 체결량을 누적하고 남은 수량을 다시 계산한다."""
            nonlocal remaining_qty, total_filled, weighted_price_sum
            weighted_price_sum += executed * price
            total_filled += executed
            remaining_qty = quantity - total_filled
            if remaining_qty < 1e-12:  # 부동소수점 찌꺼기 (step_size=0 경로)
                remaining_qty = 0.0
            if step_size > 0:
                remaining_qty = self.round_quantity(remaining_qty, step_size, quantity_precision)

        def result(status: ChaseFillStatus) -> ChaseResult:
            """지금까지의 limit 체결로 결과를 만든다."""
            return ChaseResult(
                status=status,
                filled_quantity=total_filled,
                avg_price=weighted_price_sum / total_filled if total_filled > 0 else 0.0,
                order_id=last_order_id,
                chase_count=chase_count,
                elapsed_seconds=time.monotonic() - start_time,
                maker_fill=status == ChaseFillStatus.FILLED,
            )

        while chase_count <= self.config.max_chase_ticks:
            elapsed = time.monotonic() - start_time
            if self.config.timeout_seconds > 0 and elapsed >= self.config.timeout_seconds:
                logger.warning(f"[{symbol}] Chase timeout after {elapsed:.1f}s, filled {total_filled}/{quantity}")
                break

            # 1. Get best price
            try:
                best_price = self.get_best_price(symbol, side)
            except Exception as e:
                logger.error(f"[{symbol}] Failed to get best price: {e}")
                break

            # 2. Apply initial offset (첫 주문만)
            if chase_count == 0 and self.config.initial_offset_ticks > 0:
                offset = self.config.initial_offset_ticks * tick_size
                if side == "BUY":
                    best_price -= offset  # 더 싸게 사려고 시도
                else:
                    best_price += offset  # 더 비싸게 팔려고 시도

            limit_price = self.round_price(best_price, tick_size, price_precision)

            # 3. Place limit order
            try:
                order_params: dict = dict(
                    symbol=symbol,
                    side=side,
                    type="LIMIT",
                    timeInForce="GTC",
                    quantity=remaining_qty,
                    price=str(limit_price),
                )
                # Hedge Mode: positionSide is mutually exclusive with reduceOnly
                if position_side is not None:
                    order_params["positionSide"] = position_side
                elif reduce_only:
                    order_params["reduceOnly"] = "true"
                # T1-1: Attach clientOrderId for audit trail and duplicate detection.
                # Format: '{prefix}_{tick_n}' — unique per chase attempt.
                if client_order_id_prefix:
                    order_params["newClientOrderId"] = _client_id(client_order_id_prefix, str(chase_count))
                order = self.client.futures_create_order(**order_params)
                last_order_id = str(order["orderId"])
                logger.debug(
                    f"[{symbol}] Limit {side} {remaining_qty} @ {limit_price} "
                    f"(chase #{chase_count}, reduceOnly={reduce_only})"
                )
            except Exception as e:
                err_str = str(e)
                logger.error(f"[{symbol}] Limit order failed: {e}")
                # -4118: ReduceOnly order failed (no position exists)
                # -2022: ReduceOnly order rejected
                if "-4118" in err_str or "-2022" in err_str:
                    # 이전 틱에서 일부 체결됐으면 그 수량을 보고한다 (fallback 경로와 동일)
                    if total_filled > 0:
                        return result(ChaseFillStatus.FILLED)
                    return ChaseResult(
                        status=ChaseFillStatus.NO_POSITION,
                        filled_quantity=0.0,
                        avg_price=0.0,
                        order_id="",
                        chase_count=chase_count,
                        elapsed_seconds=time.monotonic() - start_time,
                        maker_fill=False,
                    )
                # -2027: Exceeded the maximum allowable position at current leverage.
                # MARKET fallback will fail for the same reason — skip it immediately.
                if "-2027" in err_str:
                    logger.error(
                        f"[{symbol}] Position size exceeds Binance notional limit at "
                        f"current leverage (-2027). Skipping MARKET fallback."
                    )
                    return result(ChaseFillStatus.FAILED)
                if _is_ambiguous_error(e):
                    # 요청이 거래소에 도달했을 수 있다. 주문이 없다고 확인되기 전에는
                    # 다음 주문을 내면 이중 체결이 된다.
                    client_id = order_params.get("newClientOrderId")
                    settled = self._settle_order(symbol, limit_price, client_id=client_id) if client_id else None
                    if settled is None:
                        logger.critical(
                            f"[{symbol}] Order state UNKNOWN after create error (clientId={client_id}) — "
                            f"NOT sending another order. Check exchange."
                        )
                        return result(ChaseFillStatus.FAILED)
                    book(*settled)
                    if remaining_qty <= 0:
                        return result(ChaseFillStatus.FILLED)
                break

            # 4. Wait and check fill
            time.sleep(self.config.chase_interval_seconds)

            # 이 주문의 최종 체결량이 확정된 뒤에만 book() 한다. 조회 시점의 부분 체결을
            # 먼저 더하면 취소 직전에 추가로 체결된 수량이 누락돼 같은 수량을 또 주문한다.
            settled = None
            query_failed = False
            try:
                order_status = self.client.futures_get_order(symbol=symbol, orderId=int(last_order_id))
                if order_status["status"] in _TERMINAL_STATUSES:
                    settled = _executed(order_status, limit_price)
            except Exception as e:
                logger.error(f"[{symbol}] Order status check failed: {e}")
                query_failed = True

            # 5. Cancel unfilled order, then read its final executed quantity
            if settled is None:
                settled = self._settle_order(symbol, limit_price, order_id=last_order_id)
            if settled is None:
                logger.critical(
                    f"[{symbol}] Order state UNKNOWN (orderId={last_order_id}) — NOT sending another order. Check exchange."
                )
                return result(ChaseFillStatus.FAILED)

            book(*settled)
            if remaining_qty <= 0:
                logger.info(
                    f"[{symbol}] Limit FILLED: {side} {total_filled} "
                    f"@ {weighted_price_sum / total_filled:.4f} (chase #{chase_count})"
                )
                return result(ChaseFillStatus.FILLED)

            if query_failed:
                break  # API 가 불안정하면 추격을 멈추고 남은 수량만 fallback 으로 넘긴다
            chase_count += 1

        # Fallback
        elapsed = time.monotonic() - start_time

        if total_filled > 0 and remaining_qty <= 0:
            return ChaseResult(
                status=ChaseFillStatus.FILLED,
                filled_quantity=total_filled,
                avg_price=weighted_price_sum / total_filled,
                order_id=last_order_id,
                chase_count=chase_count,
                elapsed_seconds=elapsed,
                maker_fill=True,
            )

        if self.config.fallback_to_market and remaining_qty > 0:
            # Market fallback 전 수량 재확인
            if step_size > 0:
                remaining_qty = self.round_quantity(remaining_qty, step_size, quantity_precision)
            if remaining_qty <= 0:
                # 반올림으로 남은 수량이 0이 된 경우 — 성공 처리
                if total_filled > 0:
                    return ChaseResult(
                        status=ChaseFillStatus.FILLED,
                        filled_quantity=total_filled,
                        avg_price=weighted_price_sum / total_filled,
                        order_id=last_order_id,
                        chase_count=chase_count,
                        elapsed_seconds=elapsed,
                        maker_fill=True,
                    )
            logger.warning(
                f"[{symbol}] Falling back to MARKET for remaining "
                f"{remaining_qty:.6f} (filled {total_filled:.6f} via limit)"
            )
            market_result = self._market_fallback(
                symbol,
                side,
                remaining_qty,
                step_size,
                quantity_precision,
                reduce_only=reduce_only,
                position_side=position_side,
                client_order_id=_client_id(client_order_id_prefix, "m") if client_order_id_prefix else None,
            )
            if market_result == "NO_POSITION":
                # v12.3.1: If we already had partial limit fills before
                # NO_POSITION, report them — otherwise the caller thinks
                # nothing filled but there's phantom quantity on exchange.
                if total_filled > 0:
                    logger.warning(
                        f"[{symbol}] NO_POSITION but had {total_filled:.6f} prior limit fills — reporting as FILLED"
                    )
                    return ChaseResult(
                        status=ChaseFillStatus.FILLED,
                        filled_quantity=total_filled,
                        avg_price=weighted_price_sum / total_filled,
                        order_id=last_order_id,
                        chase_count=chase_count,
                        elapsed_seconds=time.monotonic() - start_time,
                        maker_fill=True,
                    )
                return ChaseResult(
                    status=ChaseFillStatus.NO_POSITION,
                    filled_quantity=0.0,
                    avg_price=0.0,
                    order_id="",
                    chase_count=chase_count,
                    elapsed_seconds=time.monotonic() - start_time,
                    maker_fill=False,
                )
            if market_result is not None and not isinstance(market_result, str):
                mkt_qty, mkt_price, mkt_oid = market_result
                weighted_price_sum += mkt_qty * mkt_price
                total_filled += mkt_qty

                return ChaseResult(
                    status=ChaseFillStatus.FALLBACK_MARKET,
                    filled_quantity=total_filled,
                    avg_price=(weighted_price_sum / total_filled if total_filled > 0 else 0),
                    order_id=mkt_oid,
                    chase_count=chase_count,
                    elapsed_seconds=time.monotonic() - start_time,
                    maker_fill=False,
                )

        # Total failure
        return ChaseResult(
            status=ChaseFillStatus.FAILED,
            filled_quantity=total_filled,
            avg_price=(weighted_price_sum / total_filled if total_filled > 0 else 0),
            order_id=last_order_id,
            chase_count=chase_count,
            elapsed_seconds=elapsed,
            maker_fill=False,
        )

    def close_at_market(
        self,
        symbol: str,
        side: str,
        quantity: float,
        step_size: float,
        quantity_precision: int,
        position_side: str | None,
    ) -> tuple[float, float, str] | str | None:
        """추격 없이 바로 시장가로 닫는다. 반환값은 ``_market_fallback`` 과 같다."""
        return self._market_fallback(
            symbol,
            side,
            quantity,
            step_size,
            quantity_precision,
            reduce_only=position_side is None,
            position_side=position_side,
            client_order_id=_client_id(f"QB_{symbol}_{side}", str(int(time.time() * 1000))),
        )

    def _market_fallback(
        self,
        symbol: str,
        side: str,
        quantity: float,
        step_size: float = 0.0,
        quantity_precision: int = 8,
        reduce_only: bool = False,
        position_side: str | None = None,
        client_order_id: str | None = None,
    ) -> tuple[float, float, str] | str | None:
        """시장가 fallback 주문.

        바이낸스 MARKET 응답에서 executedQty/avgPrice가 "0"으로 올 수 있으므로
        fills 배열에서 실제 체결 데이터를 파싱한다.
        MARKET_LOT_SIZE 필터도 stepSize를 요구하므로 수량을 반올림한다.

        Args:
            symbol: 심볼.
            side: "BUY" 또는 "SELL".
            quantity: 주문 수량.
            step_size: LOT_SIZE 필터의 stepSize.
            quantity_precision: 수량 소수점 자릿수.
            reduce_only: True면 reduceOnly=True로 주문.
            position_side: Hedge Mode용 ('LONG'/'SHORT'). None이면 One-Way.
            client_order_id: 응답을 못 받았을 때 체결 여부를 조회할 newClientOrderId.

        Returns:
            (filled_qty, avg_price, order_id) 또는 None.
        """
        # Market 주문도 MARKET_LOT_SIZE 필터 적용 — stepSize 반올림 필수
        if step_size > 0:
            quantity = self.round_quantity(quantity, step_size, quantity_precision)
            if quantity <= 0:
                logger.error(f"[{symbol}] Market fallback quantity rounded to 0 (step_size={step_size})")
                return None
        try:
            order_params = dict(
                symbol=symbol,
                side=side,
                type="MARKET",
                quantity=quantity,
                newOrderRespType="RESULT",
            )
            # Hedge Mode: positionSide is mutually exclusive with reduceOnly
            if position_side is not None:
                order_params["positionSide"] = position_side
            elif reduce_only:
                order_params["reduceOnly"] = "true"
            if client_order_id:
                order_params["newClientOrderId"] = client_order_id
            order = self.client.futures_create_order(**order_params)
            order_id = str(order["orderId"])

            # 1차: fills 배열에서 정확한 체결 데이터 추출
            fills = order.get("fills", [])
            if fills:
                total_qty = 0.0
                total_cost = 0.0
                for fill in fills:
                    qty = float(fill.get("qty", 0))
                    price = float(fill.get("price", 0))
                    total_qty += qty
                    total_cost += qty * price
                if total_qty > 0:
                    filled_qty = total_qty
                    avg_price = total_cost / total_qty
                    logger.info(
                        f"[{symbol}] Market fallback FILLED: {side} {filled_qty} @ {avg_price:.4f} ({len(fills)} fills)"
                    )
                    return filled_qty, avg_price, order_id

            # 2차: executedQty / avgPrice 필드 (0이 아닌 경우만)
            filled_qty = float(order.get("executedQty", 0))
            avg_price = float(order.get("avgPrice", 0))
            if filled_qty > 0 and avg_price > 0:
                logger.info(f"[{symbol}] Market fallback FILLED: {side} {filled_qty} @ {avg_price:.4f}")
                return filled_qty, avg_price, order_id

            # 3차: cumQuote에서 역산 (최후 수단)
            cum_quote = float(order.get("cumQuote", 0))
            if filled_qty > 0 and cum_quote > 0:
                avg_price = cum_quote / filled_qty
                logger.info(f"[{symbol}] Market fallback FILLED (cumQuote): {side} {filled_qty} @ {avg_price:.4f}")
                return filled_qty, avg_price, order_id

            # 4차: 응답 파싱 실패 → 거래소에 직접 주문 상태 조회
            logger.warning(
                f"[{symbol}] Market response has no fill data, querying order status (orderId={order_id})..."
            )
            return self._verify_market_order(symbol, side, quantity, order_id)
        except Exception as e:
            err_str = str(e)
            logger.error(f"[{symbol}] Market fallback FAILED: {e}")
            # -4118/-2022: position already gone — not a real error
            if "-4118" in err_str or "-2022" in err_str:
                return "NO_POSITION"
            if client_order_id and _is_ambiguous_error(e):
                settled = self._settle_order(symbol, 0.0, client_id=client_order_id)
                if settled is None:
                    logger.critical(f"[{symbol}] MARKET state UNKNOWN (clientId={client_order_id}). Check exchange.")
                elif settled[0] > 0 and settled[1] > 0:
                    return settled[0], settled[1], client_order_id
            return None

    def _settle_order(
        self,
        symbol: str,
        limit_price: float,
        order_id: str | None = None,
        client_id: str | None = None,
        max_retries: int = 3,
        retry_interval: float = 0.5,
        max_seconds: float = 15.0,
    ) -> tuple[float, float] | None:
        """주문을 취소하고 최종 (체결수량, 평균가)를 확정한다.

        Args:
            symbol: 심볼.
            limit_price: 응답에 가격이 없을 때 쓸 가격.
            order_id: 거래소 주문 ID.
            client_id: order_id 를 모를 때 쓰는 newClientOrderId.
            max_retries: 상태 조회 최대 횟수.
            retry_interval: 조회 간격 (초).
            max_seconds: 이 시간이 지나면 새 시도를 하지 않는다. 그동안 다른 포지션 관리가 멈춘다.

        Returns:
            확정된 (executed_qty, avg_price). 주문이 존재하지 않으면 (0.0, 0.0).
            끝까지 확정하지 못하면 None — 이때 호출자는 추가 주문을 내면 안 된다.
        """
        ref: dict = {"orderId": int(order_id)} if order_id else {"origClientOrderId": client_id}
        cancelled = False
        not_found = 0
        started = time.monotonic()
        for attempt in range(max_retries):
            if time.monotonic() - started > max_seconds:
                break
            if not cancelled:
                try:
                    resp = self.client.futures_cancel_order(symbol=symbol, **ref)
                    cancelled = True
                    if isinstance(resp, dict) and "executedQty" in resp:
                        return _executed(resp, limit_price)
                except Exception as e:
                    logger.warning(f"[{symbol}] Cancel failed (may already be filled): {e}")
            try:
                status = self.client.futures_get_order(symbol=symbol, **ref)
                if cancelled or status["status"] in _TERMINAL_STATUSES:
                    return _executed(status, limit_price)
            except Exception as e:
                logger.warning(f"[{symbol}] Order query failed (attempt {attempt + 1}): {e}")
                if "-2013" in str(e):  # Order does not exist
                    not_found += 1
            time.sleep(retry_interval)
        # 생성 응답을 못 받은 주문만 "없음"으로 볼 수 있다. orderId 를 받은 주문의 -2013 은 조회 지연이다.
        if order_id is None and not_found == max_retries:
            return 0.0, 0.0
        self.unresolved_ref = {"order_id": order_id} if order_id else {"client_id": client_id or ""}
        return None

    def _verify_market_order(
        self,
        symbol: str,
        side: str,
        requested_qty: float,
        order_id: str,
        max_retries: int = 5,
        retry_interval: float = 0.5,
    ) -> tuple[float, float, str] | None:
        """거래소에 주문 상태를 직접 조회하여 체결을 확인.

        MARKET 주문이 ACK 응답만 돌려준 경우의 safety net.
        체결 확인될 때까지 최대 max_retries회 재시도한다.
        끝까지 미체결이면 None을 반환하여 주문 실패로 처리.

        Args:
            symbol: 심볼.
            side: "BUY" 또는 "SELL".
            requested_qty: 요청한 수량.
            order_id: 검증할 주문 ID.
            max_retries: 최대 재시도 횟수.
            retry_interval: 재시도 간격 (초).

        Returns:
            (filled_qty, avg_price, order_id) 또는 None.
        """
        for attempt in range(max_retries):
            try:
                status = self.client.futures_get_order(symbol=symbol, orderId=int(order_id))
                exec_qty = float(status.get("executedQty", 0))
                avg_price = float(status.get("avgPrice", 0))
                order_status = status.get("status", "UNKNOWN")

                if order_status == "FILLED" and exec_qty > 0 and avg_price > 0:
                    logger.info(
                        f"[{symbol}] Market order verified via query: {side} "
                        f"{exec_qty} @ {avg_price:.4f} (attempt {attempt + 1})"
                    )
                    return exec_qty, avg_price, order_id

                # cumQuote 역산 시도
                cum_quote = float(status.get("cumQuote", 0))
                if order_status == "FILLED" and exec_qty > 0 and cum_quote > 0:
                    avg_price = cum_quote / exec_qty
                    logger.info(
                        f"[{symbol}] Market order verified (cumQuote): {side} "
                        f"{exec_qty} @ {avg_price:.4f} (attempt {attempt + 1})"
                    )
                    return exec_qty, avg_price, order_id

                if order_status in ("FILLED", "PARTIALLY_FILLED") and exec_qty > 0:
                    # 체결은 됐지만 가격 정보 없음 — 안전하지 않으므로 실패 처리
                    logger.error(
                        f"[{symbol}] Market order filled (qty={exec_qty}) "
                        f"but avg_price=0 — treating as FAILED for safety"
                    )
                    return None

                if order_status in ALGO_ORDER_DEAD_STATUSES:
                    logger.error(f"[{symbol}] Market order {order_status}: orderId={order_id}")
                    return None

                # 아직 NEW — 재시도
                logger.debug(f"[{symbol}] Order still {order_status}, retrying ({attempt + 1}/{max_retries})...")
                time.sleep(retry_interval)

            except Exception as e:
                logger.error(f"[{symbol}] Order query failed (attempt {attempt + 1}): {e}")
                time.sleep(retry_interval)

        # 최대 재시도 초과 — 체결 미확인
        # MARKET 주문이 여전히 NEW면 취소 시도 (유령 주문 방지)
        try:
            cancel_status = self.client.futures_get_order(symbol=symbol, orderId=int(order_id))
            cancel_order_status = cancel_status.get("status", "UNKNOWN")
            cancel_exec_qty = float(cancel_status.get("executedQty", 0))

            if cancel_order_status == "NEW" and cancel_exec_qty == 0:
                logger.warning(
                    f"[{symbol}] Market order still NEW after {max_retries} retries, "
                    f"cancelling to prevent orphaned order..."
                )
                try:
                    self.client.futures_cancel_order(symbol=symbol, orderId=int(order_id))
                    logger.info(f"[{symbol}] Orphaned market order cancelled: {order_id}")
                except Exception as cancel_err:
                    logger.error(f"[{symbol}] Failed to cancel orphaned market order: {cancel_err}")
            elif cancel_order_status == "FILLED":
                # 최종 확인에서 체결이 확인됨
                avg_p = float(cancel_status.get("avgPrice", 0))
                cum_q = float(cancel_status.get("cumQuote", 0))
                if avg_p > 0:
                    logger.info(f"[{symbol}] Market order confirmed on final check: {cancel_exec_qty} @ {avg_p:.4f}")
                    return cancel_exec_qty, avg_p, order_id
                elif cum_q > 0 and cancel_exec_qty > 0:
                    avg_p = cum_q / cancel_exec_qty
                    return cancel_exec_qty, avg_p, order_id
        except Exception:
            pass

        logger.error(
            f"[{symbol}] Market order verification FAILED after "
            f"{max_retries} retries (orderId={order_id}). "
            f"MANUAL CHECK REQUIRED."
        )
        return None

    def _paper_fill(self, symbol: str, side: str, quantity: float) -> ChaseResult:
        """Paper mode: 즉시 체결 시뮬레이션 (best bid/ask 기준).

        Args:
            symbol: 심볼.
            side: "BUY" 또는 "SELL".
            quantity: 수량.

        Returns:
            ChaseResult with FILLED status.
        """
        try:
            price = self.get_best_price(symbol, side)
        except Exception:
            # Paper mode에서 호가 조회 실패 시 0으로 채움
            price = 0.0
            logger.warning(f"[PAPER] Could not get price for {symbol}, using 0")

        logger.info(f"[PAPER] Limit chase FILLED: {side} {quantity:.6f} {symbol} @ {price}")
        return ChaseResult(
            status=ChaseFillStatus.FILLED,
            filled_quantity=quantity,
            avg_price=price,
            order_id=f"paper_{int(time.time() * 1000)}",
            chase_count=0,
            elapsed_seconds=0.0,
            maker_fill=True,
        )
