"""Quick Binance account status check via API."""
from binance.client import Client
from quantbox.core.settings import QuantBoxSettings
from quantbox.execution.algo_api import AlgoApiClient

s = QuantBoxSettings()
c = Client(s.binance_api_key, s.binance_api_secret)

# Balance
bals = c.futures_account_balance()
for b in bals:
    if b['asset'] == 'USDT':
        print(f"USDT Balance: {b['balance']}, Available: {b['availableBalance']}")

# Open positions
positions = c.futures_position_information()
for p in positions:
    amt = float(p['positionAmt'])
    if amt != 0:
        entry = float(p['entryPrice'])
        mark = float(p['markPrice'])
        upnl = float(p['unRealizedProfit'])
        side = 'LONG' if amt > 0 else 'SHORT'
        pct = ((mark - entry) / entry * 100) if amt > 0 else ((entry - mark) / entry * 100)
        lev = p.get('leverage', '?')
        print(f"{p['symbol']} | {side} | Amt={amt} | Entry=${entry} | Mark=${mark:.4f} | uPnL=${upnl:.2f} ({pct:+.2f}%) | {lev}x")

# SL/TP/트레일은 Algo API 주문이라 일반 미체결 목록에는 나오지 않는다.
algo = AlgoApiClient(c).list_open_orders()
algo = algo.get("orders", []) if isinstance(algo, dict) else algo
print(f"\nOpen algo orders (SL/TP/trail): {len(algo)}")
for o in algo:
    print(
        f"  {o.get('symbol')} {o.get('side')} {o.get('positionSide', '')} {o.get('orderType')} "
        f"qty={o.get('quantity')} trigger={o.get('triggerPrice', 'N/A')} status={o.get('algoStatus')}"
    )

orders = c.futures_get_open_orders()
print(f"\nOpen regular orders: {len(orders)}")
for o in orders:
    print(f"  {o['symbol']} {o['side']} {o['type']} qty={o['origQty']} price={o.get('price', 'N/A')} status={o['status']}")
