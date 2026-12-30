#!/bin/bash
# Paper trading watchdog — runs every hour via cron
# Checks health, restarts if dead, logs status
#
# Install: crontab -e → 0 * * * * /path/to/quantbox/scripts/paper_watchdog.sh
# Logs: <repo>/logs/watchdog.log

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
LOG="$PROJECT_DIR/logs/watchdog.log"
TMUX_SESSION="quantbox"
LOG_DIR="$PROJECT_DIR/logs/bot/vol_straddle"
STOP_WAIT_SECONDS=30

mkdir -p "$(dirname "$LOG")"

log() {
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') | $1" >> "$LOG"
}

# PIDs of paper bots started from this checkout, space-separated.
# `uv run python` leaves two processes (uv and python), so this is often more than one.
paper_pids() {
    local pid
    for pid in $(pgrep -f "quantbox\.scalper.*--paper" || true); do
        if [ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" = "$PROJECT_DIR" ]; then
            echo -n "$pid "
        fi
    done
}

start_bot() {
    if ! tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
        log "Creating tmux session $TMUX_SESSION"
        tmux new-session -d -s "$TMUX_SESSION"
    fi
    tmux send-keys -t "$TMUX_SESSION" "cd '$PROJECT_DIR' && uv run python -m quantbox.scalper --strategy vol_straddle --paper" Enter
    sleep 5
}

# SIGTERM first so the bot can save state; SIGKILL if it is really hung.
stop_bot() {
    local signal pids
    for signal in TERM KILL; do
        pids=$(paper_pids)
        [ -z "$pids" ] && return 0
        # shellcheck disable=SC2086  # word splitting is wanted: one argument per PID
        kill -s "$signal" $pids 2>/dev/null || true
        for _ in $(seq 1 "$STOP_WAIT_SECONDS"); do
            [ -z "$(paper_pids)" ] && return 0
            sleep 1
        done
    done
    return 1
}

# ── Check if paper process is alive ──
PAPER_PID=$(paper_pids)

if [ -z "$PAPER_PID" ]; then
    log "DEAD — no paper process found. Restarting..."

    start_bot
    NEW_PID=$(paper_pids)
    if [ -n "$NEW_PID" ]; then
        log "RESTARTED — PID=$NEW_PID"
    else
        log "RESTART FAILED — check manually"
    fi
    exit 0
fi

# ── Check log freshness ──
PAPER_LOG=$(ls -t "$LOG_DIR"/scalper_paper_*.log 2>/dev/null | head -1 || true)
if [ -z "$PAPER_LOG" ]; then
    log "WARNING — no paper log found (PID=$PAPER_PID running)"
    exit 0
fi

LOG_AGE=$(( $(date +%s) - $(stat -c %Y "$PAPER_LOG") ))

if [ "$LOG_AGE" -gt 1800 ]; then
    # Log stale > 30 min — process might be hung
    log "STALE — log age=${LOG_AGE}s (>30min). Killing PID=$PAPER_PID and restarting..."
    if ! stop_bot; then
        log "RESTART FAILED — could not stop PID=$(paper_pids)"
        exit 1
    fi
    start_bot
    NEW_PID=$(paper_pids)
    if [ -n "$NEW_PID" ]; then
        log "RESTARTED — PID=$NEW_PID (was stale)"
    else
        log "RESTART FAILED after stale kill"
    fi
    exit 0
fi

# ── Check for errors in last hour ──
ERROR_COUNT=$(grep -c "ERROR\|CRITICAL" "$PAPER_LOG" 2>/dev/null || true)
ERROR_COUNT=${ERROR_COUNT:-0}
LAST_CYCLE=$(grep "Cycle #" "$PAPER_LOG" 2>/dev/null | tail -1 | grep -oP 'Cycle #\K[0-9]+' || echo 0)
BALANCE=$(grep -oP 'Balance=\$\K[0-9.]+' "$PAPER_LOG" 2>/dev/null | tail -1 || echo "?")
DD=$(grep -oP 'DD=\K[0-9.]+' "$PAPER_LOG" 2>/dev/null | tail -1 || echo "?")
POSITIONS=$(grep -oP 'Positions=\K[0-9]+/[0-9]+' "$PAPER_LOG" 2>/dev/null | tail -1 || echo "?")
# Post-entry summary uses "Active=N" — prefer it if available
ACTIVE=$(grep -oP 'Active=\K[0-9]+' "$PAPER_LOG" 2>/dev/null | tail -1 || true)
if [ -n "$ACTIVE" ] && [ "$POSITIONS" != "?" ]; then
    MAX_SLOTS="${POSITIONS#*/}"
    POSITIONS="${ACTIVE}/${MAX_SLOTS}"
fi

log "HEALTHY — PID=$PAPER_PID cycle=#$LAST_CYCLE bal=\$$BALANCE DD=${DD}% pos=$POSITIONS errors=$ERROR_COUNT age=${LOG_AGE}s"
