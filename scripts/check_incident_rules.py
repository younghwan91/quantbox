#!/usr/bin/env python3
"""Incident rules pre-commit guard.

Pre-commit hook that detects patterns known to cause trading losses.
Covers the incident rules in CLAUDE.md that a line-level regex can check:

  1. Rule #7 — 'CANCELLED' (UK) without 'CANCELED' (US)
  2. Rule #6 — hardcoded leverage / SL / TP / trail literals
  3. Compound keys — pos['symbol'] assigned from a key that may contain a colon

The other rules (#1-#5, #8, #9) are covered by tests, not by this script.

Exit code 0 = clean, 1 = violations found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent

# ──────────────────────────────────────────────────────────────────────────────
#  Files allowed to have certain patterns (legacy/intentional)
# ──────────────────────────────────────────────────────────────────────────────

# Files allowed to have numeric literals (config definitions)
_NUMERIC_ALLOWED: set[str] = {
    "quantbox/strategy/vol_straddle/config.py",
    "quantbox/core/settings.py",
    "quantbox/core/config.py",  # legacy config definitions
    "quantbox/strategy/rubberband/",  # legacy strategy config, non-production
    "quantbox/backtest/vectorized_backtest.py",  # legacy RubberBand engine config
    "quantbox/backtest/trade_sim.py",  # simulation constants
    "tests/",  # test files can have literals
}

# ──────────────────────────────────────────────────────────────────────────────
#  Check 1: CANCELED/CANCELLED both present
# ──────────────────────────────────────────────────────────────────────────────

_CANCELLED_UK = re.compile(r'["\']CANCELLED["\']')
_CANCELED_US = re.compile(r'["\']CANCELED["\']')


def check_cancel_spelling(filepath: Path, content: str) -> list[str]:
    """Check that both CANCELED and CANCELLED are checked together.
    
    Binance Algo API returns 'CANCELED' (US), but UK spelling is common.
    If code checks one, it should check both.
    """
    violations = []
    rel_path = str(filepath.relative_to(REPO_ROOT))
    
    has_uk = bool(_CANCELLED_UK.search(content))
    has_us = bool(_CANCELED_US.search(content))
    
    # ALGO_ORDER_DEAD_STATUSES 는 두 철자를 모두 담고 있다
    if has_uk and not has_us and "ALGO_ORDER_DEAD_STATUSES" not in content:
        violations.append(
            f"{rel_path}: Found 'CANCELLED' (UK) but not 'CANCELED' (US). "
            f"Binance Algo API returns 'CANCELED'. Check both spellings."
        )
    elif has_us and not has_uk:
        # US-only is less risky but still worth noting
        pass  # Don't warn - US is the correct Binance spelling
    
    return violations


# ──────────────────────────────────────────────────────────────────────────────
#  Check 2: Hardcoded numeric literals
# ──────────────────────────────────────────────────────────────────────────────

# "= 값" 또는 ": 타입 = 값"
_ASSIGN = r"\s*(?::[^=\n]+)?=\s*"

# Suspicious numeric patterns (trading params that should come from config)
_SUSPICIOUS_NUMBERS = [
    # SL/TP percentages — 접두사(ma_cluster_sl), 접미사(sl_pct), 타입 주석까지 잡는다
    (re.compile(rf"\b(?:\w+_)?(?:sl|stop_loss)(?:_pct)?{_ASSIGN}0\.0*[1-9]\d*\b", re.IGNORECASE), "SL percentage"),
    (re.compile(rf"\b(?:\w+_)?(?:tp|take_profit)(?:_pct)?{_ASSIGN}0\.0*[1-9]\d*\b", re.IGNORECASE), "TP percentage"),
    # Trail parameters
    (re.compile(rf"\b(?:\w+_)?trail_(?:activate|distance){_ASSIGN}0\.0*[1-9]\d*\b", re.IGNORECASE), "trail parameter"),
    # Leverage — 1 은 "레버리지 변경 안 함"을 뜻하는 기본값이라 제외 (규칙 #1)
    (re.compile(rf"\b(?:\w+_)?leverage{_ASSIGN}(?:[2-9]|[1-9]\d+)(?:\.\d+)?\b"), "leverage (should be from config)"),
    # L/N ratio hardcoded
    (re.compile(r'\b(VR_LN|MA_LN)\s*=\s*[0-9.]+\s*$', re.MULTILINE), "L/N ratio hardcoded"),
]


def check_numeric_hardcodes(filepath: Path, content: str) -> list[str]:
    """Check for hardcoded trading parameters."""
    violations = []
    rel_path = str(filepath.relative_to(REPO_ROOT))
    
    # Skip allowed files
    if any(rel_path.startswith(allowed.rstrip('/')) for allowed in _NUMERIC_ALLOWED):
        return []
    
    for pattern, desc in _SUSPICIOUS_NUMBERS:
        matches = pattern.finditer(content)
        for match in matches:
            line_num = content[:match.start()].count('\n') + 1
            violations.append(
                f"{rel_path}:{line_num}: Hardcoded {desc}: {match.group(0)!r}. "
                f"Use VolStraddleConfig() instead."
            )
    
    return violations


# ──────────────────────────────────────────────────────────────────────────────
#  Check 3: pos['symbol'] assignment patterns
# ──────────────────────────────────────────────────────────────────────────────

# Pattern: pos['symbol'] = something_with_colon
# or pos["symbol"] = pos_key (where pos_key may have colon)
_POS_SYMBOL_ASSIGN = re.compile(
    r'''pos\s*\[\s*['"]symbol['"]\s*\]\s*=\s*([^#\n]+)''',
    re.IGNORECASE
)


def check_pos_symbol_assignment(filepath: Path, content: str) -> list[str]:
    """Check for potentially unsafe pos['symbol'] assignments."""
    violations = []
    rel_path = str(filepath.relative_to(REPO_ROOT))
    
    for match in _POS_SYMBOL_ASSIGN.finditer(content):
        rhs = match.group(1).strip()
        line_num = content[:match.start()].count('\n') + 1
        
        # Skip if this is inside a string (log message, f-string)
        # Check if there's an odd number of quotes before the match on this line
        line_start = content.rfind('\n', 0, match.start()) + 1
        line_content = content[line_start:match.start()]
        if line_content.count('"') % 2 == 1 or line_content.count("'") % 2 == 1:
            continue  # Inside a string literal
        if 'f"' in line_content or "f'" in line_content:
            continue  # Inside an f-string
        
        # Warn if RHS contains 'pos_key' or 'key' (may have colon)
        if 'pos_key' in rhs or ('key' in rhs and 'symbol' not in rhs.lower()):
            violations.append(
                f"{rel_path}:{line_num}: pos['symbol'] assigned from {rhs!r}. "
                f"Ensure no colon in API symbol (split pos_key first)."
            )
        
        # Warn if RHS contains ':' (but not in a comparison like 'if ":" in')
        if ':' in rhs and 'split' not in rhs and 'in ' not in rhs:
            violations.append(
                f"{rel_path}:{line_num}: pos['symbol'] may contain colon: {rhs!r}. "
                f"API symbol must not have colon."
            )
    
    return violations


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────


def main() -> int:
    """Run all checks on modified files."""
    # Get files from command line (passed by pre-commit)
    files = sys.argv[1:] if len(sys.argv) > 1 else []
    
    # If no files provided, check all quantbox/*.py
    if not files:
        files = [str(f) for f in REPO_ROOT.glob("quantbox/**/*.py")]
    
    all_violations: list[str] = []
    
    for filepath_str in files:
        filepath = Path(filepath_str)
        if not filepath.exists():
            continue
        if not filepath.suffix == '.py':
            continue
        if not str(filepath).startswith(str(REPO_ROOT)):
            filepath = REPO_ROOT / filepath
        
        try:
            content = filepath.read_text(encoding='utf-8')
        except Exception:
            continue
        
        # Run all checks
        all_violations.extend(check_cancel_spelling(filepath, content))
        all_violations.extend(check_numeric_hardcodes(filepath, content))
        all_violations.extend(check_pos_symbol_assignment(filepath, content))
    
    if all_violations:
        print("❌ Incident rule violations found:\n")
        for v in all_violations:
            print(f"  {v}")
        print(f"\n{len(all_violations)} violation(s) found.")
        print("\nReference: CLAUDE.md Incident Rules")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
