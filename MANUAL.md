# QuantBox 운영 매뉴얼

**v14.35.0 — Dual-Axis Squeeze (VR + MA Cluster)**

> 전략 설계·파라미터: `CLAUDE.md` 참조  
> 파라미터 source of truth: `quantbox/strategy/vol_straddle/config.py`

---

## 1. 설치

```bash
git clone https://github.com/younghwan91/quantbox.git
cd quantbox

# uv (권장)
uv sync

# 또는 pip
pip install -e .
```

---

## 2. 환경변수 설정 (.env)

`.env.example`을 복사해서 시작:

```bash
cp .env.example .env
```

**.env 항목:**

```dotenv
# 🔑 API Keys — 미설정 시 실행 불가
BINANCE_API_KEY=your_api_key_here
BINANCE_API_SECRET=your_api_secret_here
BINANCE_TESTNET=false           # 테스트넷 사용 시 true

# Discord (선택)
# DISCORD_WEBHOOK_URL=          # 단방향 알림
# DISCORD_BOT_TOKEN=            # 양방향 원격 제어 (Bot)
# DISCORD_CHANNEL_ID=           # Bot 명령 수신 채널 ID (숫자)
# DISCORD_ALLOWED_USER_IDS=     # 명령을 내릴 수 있는 사용자 ID (쉼표 구분)
```

> ⚠️ 전략 파라미터(SL, TP, leverage 등)는 `.env`가 아닌  
> `quantbox/strategy/vol_straddle/config.py`에서 관리.  
> `.env`는 인프라 설정(API 키, Discord)만 담당. `VS_` 로 시작하는 환경변수는 코드 기본값을 덮어쓰므로 주의.

---

## 3. 실행

### 3.1 VolStraddle (현재 프로덕션 — v14.35.0)

```bash
# Paper trading (시뮬레이션, 실제 주문 없음)
uv run python -m quantbox.scalper --strategy vol_straddle --paper

# 한 사이클 후 종료
uv run python -m quantbox.scalper --strategy vol_straddle --paper --once

# LIVE (실거래 — 주의!)
uv run python -m quantbox.scalper --strategy vol_straddle
```

### 3.2 데이터 캐시

```bash
uv run python scripts/download_15m_data.py   # 상위 30개 심볼, 15m 90일 (Binance API 키 필요)
```

### 3.3 백테스트

```bash
# 기준 백테스트 (scaling_r38 baseline)
uv run python research/active/r31_r40/scaling_r38.py
```

---

## 4. 테스트

```bash
uv run pytest tests/ -v
```

---

## 5. Discord Bot 원격 제어

Bot을 활성화하려면 `.env`에 `DISCORD_BOT_TOKEN`과 `DISCORD_CHANNEL_ID`를 모두 설정.

**Bot 생성 방법:**

1. <https://discord.com/developers/applications> → New Application
2. Bot → Reset Token → **토큰 복사**
3. "Privileged Gateway Intents" → **Message Content Intent** 활성화
4. OAuth2 → URL Generator → Scopes: `bot`, Permissions: `Send Messages` + `Read Message History`
5. 생성된 URL로 서버에 초대
6. 사용할 채널 우클릭 → ID 복사 (Discord 개발자 모드 필요)
7. 본인 프로필 우클릭 → ID 복사 → `DISCORD_ALLOWED_USER_IDS`에 입력

`DISCORD_ALLOWED_USER_IDS`를 비워 두면 그 채널에 글을 쓸 수 있는 사람은 누구나 포지션을 청산하고 봇을 멈출 수 있습니다. 비공개 채널을 쓰고 이 값을 꼭 설정하세요. 웹훅과 다른 봇이 보낸 명령은 항상 무시합니다.

**사용 가능한 명령어:**

| 명령어 | 설명 |
|--------|------|
| `!status` | 전체 시스템 상태 + 슬롯별 PnL |
| `!pnl` | 손익 요약 |
| `!pause` | 신규 진입 일시 정지 (기존 포지션 유지) |
| `!resume` | 일시 정지 해제 |
| `!close all` | 전체 포지션 즉시 청산 |
| `!close N` | N번 포지션 청산. **0부터** 셉니다 (`!close 0` = `!status`의 첫 번째 포지션) |
| `!stop` | 전체 청산 후 시스템 종료 |
| `!help` | 명령어 목록 |

> ⚠️ `!close`, `!stop`은 실제 바이낸스 주문을 발생시킵니다.

---

## 6. 바이낸스 API 설정

선물 거래에 필요한 권한:

- **Futures Trading (선물 거래)** ✓
- **Read (읽기)** ✓
- IP 화이트리스트 권장

> ⚠️ 실거래는 **Hedge Mode** (dualSidePosition)가 필요합니다. 봇이 시작할 때 자동으로 켜지만,  
> 열린 포지션이나 주문이 있으면 바이낸스가 전환을 거부하므로 미리 켜 두세요.
