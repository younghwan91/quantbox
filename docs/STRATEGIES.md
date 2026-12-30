# QuantBox 전략 레퍼런스

> **목적:** 활성 전략(`D_mom8`, `MA Cluster`), 기본 비활성 전략(`Donchian`), 비활성·레거시 경로(`S_d8`) 및 리스크 관리 게이트를 한눈에 파악하기 위한 레퍼런스.  
> **Source of Truth:** `quantbox/strategy/vol_straddle/config.py`, `quantbox/core/strategy_names.py`

---

## 전략 구조 한 눈에 보기

```
신호 감지 ──→ 게이트 통과? ──→ 포지션 진입 ──→ 청산
   │                │
   ├─ D_mom8 (활성):      15m·30m·1h·4h VR squeeze + momentum → LONG or SHORT (5x)
   ├─ MA Cluster (활성):  4h SMA(20/50/100/200) 집중 + breakout → LONG or SHORT (2.5x)
   ├─ Donchian (기본 OFF): 4h 50-bar 채널 돌파 + 거래량 2.5× → LONG or SHORT (3.33x)
   └─ S_d8 Straddle:      비활성 (legacy alias → vr_directional)
```

**Universe:** 59 symbols (Binance USDT-M perpetuals, `symbol_whitelist` in `VolStraddleConfig`)  
**운영 모드:** Hedge Mode (LONG/SHORT 독립 포지션) · 최대 10 동시 슬롯 (`max_concurrent=10`)

---

## 전략 1: D_mom8 (`vr_directional`, 활성)

**개념:** ATR 비율(VR)이 낮으면 변동성이 압축(squeeze)된 상태. 여기서 8-bar 모멘텀 방향으로 진입.

### 진입 조건

| 단계 | 조건 |
|------|------|
| ① VR 계산 | `VR = ATR(8) / ATR(56)` — 단기/장기 변동성 비율 |
| ② Squeeze 감지 | `VR < 0.50` (`d_vr_threshold=0.50`) |
| ③ 방향 결정 | 8-bar 모멘텀 > 0 → **LONG** / < 0 → **SHORT** (`momentum_period=8`) |
| ④ 멀티 TF | **15m · 30m · 1h · 4h** 각각 독립 평가 (우선순위: `4h > 1h > 30m > 15m`) |

### 청산 조건 (우선순위 순)

| 조건 | 기준 |
|------|------|
| 🔴 Hard SL | 진입가 ±**1.0%** (`d_sl=0.01`) |
| 🟡 Trail Stop | 고점 대비 **0.5%** 하락 (`d_trail_distance=0.005`, 활성화: +**1.5%** `d_trail_activate=0.015`) |
| 🟢 Hard TP | 진입가 ±**20%** (`d_tp=0.20`, safety cap — trail이 먼저 청산) |
| ⏱ Max Hold | **192 bars** (15m) / **96 bars** (30m) / **48 bars** (1h) / **12 bars** (4h) — 모두 **48h** |

### 연구 스냅샷 (과거 flat SL/TP 기준 백테스트, 60 syms · 6yr)

| N | WR | PF | EV |
|---|----|----|-----|
| 2,868 | 62.6% | 1.971 | +39 bp |

**레버리지 5x** (SL 1.0% 기준, [사이징 공식](#사이징-공식) 참조) → 잔고 $1,000 기준 슬롯당 notional $500 × 확신도 배수

---

## 전략 2: MA Cluster (`ma_cluster`, 활성)

**개념:** 4개 SMA(20/50/100/200)가 서로 3% 이내로 6~24봉 동안 집중 → 균형점. 여기서 벗어날 때(breakout + momentum) 진입.

### 진입 조건

| 단계 | 조건 |
|------|------|
| ① SMA 집중 | SMA 20/50/100/200 가격 편차 < **3%** (`ma_cluster_pct=0.03`), 지속 **6~24 bars** |
| ② Breakout | 현재가가 SMA 다발 위/아래로 이탈 |
| ③ 방향 | 4h 모멘텀 ≥ 1% → **LONG** / ≤ -1% → **SHORT** (`ma_cluster_min_momentum=0.01`) |
| ④ 4h TF 전용 | 15m/30m/1h 시그널은 없음. 4h 바 기준으로만 발생 |

### 청산 조건

| 조건 | 기준 |
|------|------|
| 🔴 Hard SL | 진입가 ±**2.0%** (`ma_cluster_sl=0.02`) |
| ⚪ Trail Stop | **사용 안 함** (`ma_cluster_trail_enabled=False`). 켜면 고점 대비 0.5% 하락, +1.0%부터 활성화 |
| 🟢 Hard TP | ±**8.0%** (`ma_cluster_tp=0.08`, safety cap) |
| ⏱ Max Hold | **24 bars** (4h 기준 **96h**, `ma_cluster_max_hold_4h=24`) |

**레버리지 2.5x** (SL 2.0% 기준) · BTC 4h MA50 게이트 적용 (`ma_cluster_btc_gate_enabled=True`)

---

## 전략 3: Donchian (`donchian` / `DC_vol50`, 기본 비활성)

**개념:** 4h 50-bar Donchian 채널 돌파에 거래량 급증(2.5× SMA(20)) 확인을 결합한 보완 전략. 코드에 구현되어 있으나 기본값은 비활성(`donchian_enabled=False`)입니다.

### 진입 및 청산 조건 (`VolStraddleConfig`)

| 항목 | 설정 |
|------|------|
| 상태 | `donchian_enabled = False` (기본 비활성 — 실거래 검증 전까지 보류) |
| 진입 조건 | 4h 전용 · 50-bar 채널 ±**2.0%** 돌파 (`donchian_breakout_pct=0.02`) + 거래량 > **2.5×** SMA(20) (`donchian_cooldown_bars=3`) |
| 청산 조건 | Hard SL ±**1.5%** · Trail +**2.0%** / **0.8%** · Hard TP ±**20%** · Max Hold **24 bars** (4h 기준 **96h**) |
| 레버리지 / 게이트 | **3.33x** (SL 1.5% 기준) · BTC 4h MA50 게이트 적용 (`donchian_btc_gate_enabled=True`) |

---

## 비활성 / 레거시: S_d8 (VR Straddle — Disabled)

- **현재 상태:** 프로덕션에서 **비활성(disabled)** 입니다 (`CLAUDE.md` 및 `quantbox/strategy/vol_straddle/config.py` 기준).
- **이름 매핑:** `quantbox/core/strategy_names.py`의 `STRATEGY_TYPES`에는 `vr_directional`, `ma_cluster`, `donchian`만 포함되며, 과거 로그·DB 호환용 별칭(`straddle`, `vr_straddle`)은 `normalize_strategy_type()`에서 `vr_directional`로 매핑됩니다.
- **참고:** 과거 아카이브 문서(`docs/backtest_results/202603/`)와 `docs/charts/straddle_sanity/`에는 2026-03 연구 기록이 보존되어 있습니다.

---

## 리스크 관리 게이트 6개

### 진입 게이트 (신호를 막는 필터)

| # | 이름 | 조건 | 막는 것 |
|---|------|------|---------|
| **G4** | Dir Diversity | 동일 방향 포지션 ≥ **5**개 (`max_same_direction=5`)면 차단 | 방향 쏠림 방지 |
| **G5** | TBR z-score | Taker Buy 비율 z-score < 0.5 (`f5_tbr_enabled=False`, 현재 **OFF**) | 수동 호가 압박 없는 진입 |
| **G6** | BTC Trend Gate | 모든 전략: BTC < 15m MA50 (12.5h) 시 **LONG** 차단. `MA Cluster`·`Donchian`은 BTC < 4h MA50 (200h)일 때도 차단 | 약세장 롱 필터 |

### 포지션 사이징 조절

| # | 이름 | 조건 | 효과 |
|---|------|------|------|
| **G3** | SoftTight DD Scale | HWM 대비 DD가 **5% / 10% / 15%** 도달 시 (`soft_eq_dd1/2/3`) | 슬롯당 자본 **80% / 60% / 40%**로 축소 |

### 세션 중단 트리거

| # | 이름 | 조건 | 효과 |
|---|------|------|------|
| **G1** | 일일 손실 한도 | 하루 손실 > 잔고 **12%** (`daily_loss_limit_pct=0.12`) | 당일 신규 진입 차단 |
| **G2** | 세션 DD Halt | HWM 대비 낙폭 > **25%** (`max_drawdown_pct=0.25`) | 손실 포지션 청산·신규 진입 차단. 수익 포지션은 유지하고, 낙폭이 한도 아래로 돌아오면 자동 재개 |

---

## 사이징 공식

```
슬롯당 자본 = 잔고 / max_concurrent(10)
레버리지    = risk_per_trade(0.005) × max_concurrent(10) / SL    ← SL 1회 손실 = 잔고의 0.5%
Notional    = 슬롯당 자본 × 레버리지 × 확신도 배수

VR Directional (SL 1.0%): 5x    → 확신도 배수 전 Notional = 잔고 × 0.5
MA Cluster     (SL 2.0%): 2.5x  → 잔고 × 0.25
Donchian       (SL 1.5%): 3.33x → 잔고 × 0.33 (비활성, 확신도 배수 없음)

예) 잔고 $1,000: VR 슬롯 1개 $500, MA Cluster 슬롯 1개 $250 (확신도 배수 전)
```

구현은 `quantbox/execution/sizing.py`의 `risk_based_leverage()`입니다. `base_leverage`, `ma_cluster_leverage`, `donchian_leverage`는 주문 크기를 정하지 않습니다.

> SoftTight 발동 시: `슬롯당 자본 × scale (0.8 / 0.6 / 0.4)`

---

## 주요 설정 변경 이력

| 날짜 | 변경 | 내용 |
|------|------|------|
| **2026-03-13** | **d_trail_activate 0.5%→1.0%** (r69, commit `a061e07`) | OOS 2023/24/25 PF +38%/+23%/+40% |
| 2026-03-13 | TBR gate 재검증 (r71) | trail=1.0% 환경에서도 OFF 유지 (2024/25 악화 확인) |
| **2026-03-22** | **naming unification & r106+** | `vr_squeeze`/`straddle` → `vr_directional` 통합, `D_mom8` trail `1.5% / 0.5%`, `MA Cluster` trail `1.0% / 0.5%` |
| **현행 코드** | **`VolStraddleConfig` 기준 동기화** | `30m` TF 활성, `S_d8` 비활성, `Donchian (DC_vol50)` 추가(기본 OFF), `max_same_direction=5` |

---

*Source of truth: `quantbox/strategy/vol_straddle/config.py` · 이 문서는 config 변경 시 동기화*  
*라이브 현황은 `!status` 또는 대시보드(`scripts/dashboard.py`)에서 실시간 확인*

---

## TradingStrategy Protocol

**개념:** 모든 거래 전략이 준수하는 타입 안전 인터페이스. `@runtime_checkable` Protocol.  
**위치:** `quantbox/strategy/protocol.py`  
**테스트:** `tests/test_strategy_protocol.py`

### 14개 멤버

| 멤버 | 종류 | 목적 |
|------|------|------|
| `n_active` | property | 활성 포지션 수 |
| `active_positions` | property | 보유 포지션 (`{포지션 키: 상태}`) |
| `update_market_data()` | method | 15m 거래량·고가·저가 갱신 |
| `update_htf_data()` | method | 4h 데이터 갱신 |
| `on_bar()` | method | 완성된 봉마다 신호 계산 |
| `diagnose_bar()` | method | 신호가 난/안 난 이유 진단 (읽기 전용) |
| `has_position()` | method | 포지션 보유 여부 |
| `open_position()` | method | 포지션 기록 |
| `close_position()` | method | 포지션 기록 제거 |
| `update_position()` | method | 보유 포지션 갱신, 청산 사유 반환 |
| `get_effective_stop_mult()` | method | 유효 손절 배수 |
| `get_last_confidence()` | method | 마지막 신호의 확신도 |
| `was_mtf_confirmed()` | method | 상위 시간봉 확인 여부 |
| `get_last_atr_pct()` | method | 마지막 ATR 비율 |

### 사용 예시

```python
from quantbox.strategy.protocol import TradingStrategy

def process_strategy(strategy: TradingStrategy) -> None:
    print(f"Active positions: {strategy.n_active}")
    # isinstance() 지원 (runtime_checkable)
    assert isinstance(strategy, TradingStrategy)
```

### 현재 구현체

| 전략 | 클래스 | 상태 |
|------|--------|------|
| VR Directional (`D_mom8`) | `VolStraddleStrategy` | 활성 (`enable_15m/30m/1h/4h=True`) |
| MA Cluster (`ma_cluster`) | `VolStraddleStrategy` | 활성 (`ma_cluster_enabled=True`) |
| Donchian (`DC_vol50`) | `VolStraddleStrategy` | 기본 비활성 (`donchian_enabled=False`) |
| RubberBand (레거시) | `RubberBandStrategy` | 비프로덕션 레거시 |
