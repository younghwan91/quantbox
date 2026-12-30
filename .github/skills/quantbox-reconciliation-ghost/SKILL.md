---
name: quantbox-reconciliation-ghost
description: |
  Ghost position detection flowchart and diagnostic workflow for reconciliation failures.
  Use when positions exist in state but not on exchange, or vice versa.
  Triggers: ghost detection, reconciliation, orphan, counterpart SL, reverse ghost, exchange sync, phantom position
license: MIT
---

# Ghost Position Detection & Recovery

## Purpose

Ghost positions = local state diverges from exchange reality. Causes failed closes, duplicate entries, margin calls. This skill provides diagnostic and recovery workflows.

## Which kind is it?

The bot reconciles on every cycle and at startup, so first check whether it has already handled the case (Discord alert, `grep -i "ghost\|orphan" logs/bot/vol_straddle/*.log`). Names follow `quantbox/execution/reconciliation.py`.

| State file | Binance | Name | What the bot does | What you do |
|---|---|---|---|---|
| position | none | **Ghost** | Looks up the SL/TP fill, records the trade, removes the position | Nothing on the exchange. **Never send a close order**: there is nothing to close, and in Hedge Mode it can only fail or hit a newer position |
| none | position | **Reverse ghost (orphan)** | Alerts; does not trade it | User decides: `!adopt SYMBOL:SIDE` to manage it, or `!close-orphan SYMBOL:SIDE` |
| position | position, no SL | **Missing bracket** | Places the SL again every cycle; closes the position if that keeps failing | If it is still missing after a cycle, alert the user |
| none | SL/TP order only | **Orphan order** | Cancels orders it knows about | User confirms, then cancel by `algoId` |

## Diagnostic steps

### Step 1: Compare state and exchange

```python
from quantbox.core.scalper_state import load_scalper_state

state = load_scalper_state()  # verifies the checksum
on_exchange = {
    f"{p['symbol']}:{p['positionSide']}"
    for p in client.futures_position_information()
    if float(p["positionAmt"]) != 0
}
in_state = set(state["positions"])

for key in in_state - on_exchange:
    pos = state["positions"][key]
    print(f"GHOST {key}: opened_at={pos.get('opened_at')} notional={pos.get('notional')} entry={pos['entry_price']}")
for key in on_exchange - in_state:
    print(f"REVERSE GHOST {key}")
```

### Step 2: Find out how a ghost was closed

SL, TP and trailing orders are **Algo orders**. `futures_get_all_orders` does not list them, so an empty result there does not mean the SL was never placed. Query the IDs saved with the position:

```python
from quantbox.execution.algo_api import AlgoApiClient

algo = AlgoApiClient(client)
for field in ("server_sl_order_id", "server_tp_order_id", "server_trail_order_id"):
    if pos.get(field):
        print(field, algo.get_order(int(pos[field])))  # algoStatus TRIGGERED/FINISHED = it closed the position
```

### Step 3: Check the records

- Bot logs: `logs/bot/vol_straddle/`
- Trades: `data/journal.sqlite` (`uv run python scripts/journal.py last 10`)

## Removing a ghost by hand

Only if the bot did not remove it and Step 1 confirms there is no position on Binance. Ask the user first.

1. **Stop the bot.** A running bot overwrites the file.
2. Edit through the state module. The file has a checksum: after a plain `json.dump` it is rejected at startup and an older backup, still containing the ghost, is loaded.

```python
import shutil

from quantbox.core.scalper_state import STATE_FILE, load_scalper_state, save_scalper_state

shutil.copy(STATE_FILE, STATE_FILE.with_suffix(".json.pre_fix_backup"))
state = load_scalper_state()
print(state["positions"].pop("SUIUSDT:LONG"))
save_scalper_state(state)
```

3. Restart in the original mode. `--paper` uses a different state file.

## Verification Tests

```bash
# Reconciliation hardening tests
uv run pytest tests/test_reconciliation.py -v
uv run pytest tests/test_reconciliation_hardening.py -v
uv run pytest tests/test_reconciliation_reverse_ghost.py -v

# If any fail, ghost detection logic has regressed
```

## References
- **Reconciliation logic**: `quantbox/execution/reconciliation.py`
- **Ghost detection guide**: `CLAUDE.md` (Incident-Driven Rules section)
- **Related incidents**: Incident #4 (compound key), Incident #7 (CANCELED spelling)
- **Tests**: `tests/test_reconciliation.py`, `tests/test_reconciliation_reverse_ghost.py`

## When to Use This Skill

- Position in state but not on Binance (ghost)
- Position on Binance but not in state (reverse ghost)
- Reconciliation loop is spinning (multiple sync attempts failing)
- Position safety is uncertain (emergency close needed)
- Debugging a failed close or duplicate entry

## Warning

⚠️ **Ghost positions are account-level emergencies.** If unresolved, they can:
- Lock up margin (inflated risk)
- Cause duplicate entries (margin call risk)
- Prevent graceful shutdown

If a position on Binance has no SL and you cannot find out why within 5 minutes, tell the user so that they can close it. Do not send orders yourself.
