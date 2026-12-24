"""저장소 가드 스크립트가 주장하는 것을 실제로 잡는지 검증한다."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_env_parity, check_incident_rules
from quantbox.strategy.vol_straddle.config import VolStraddleConfig

ROOT = Path(__file__).resolve().parents[1]
_PROBE = check_incident_rules.REPO_ROOT / "quantbox" / "probe.py"


@pytest.mark.parametrize(
    "line",
    [
        "leverage = 15",
        "base_leverage = 30",
        "ma_cluster_leverage = 21.0",
        "leverage: float = 30",
        "sl_pct = 0.01",
        "d_sl: float = 0.01",
        "ma_cluster_tp = 0.08",
        "d_trail_activate = 0.015",
        "VR_LN = 3.0",
    ],
)
def test_incident_guard_catches_hardcoded_params(line: str) -> None:
    assert check_incident_rules.check_numeric_hardcodes(_PROBE, line + "\n")


@pytest.mark.parametrize(
    "line",
    ["leverage: int = 1", "leverage = cfg.base_leverage", "sl = 0.0", "sl_pct = pos.get('sl', 0.01)", "stop = 0.5"],
)
def test_incident_guard_allows_config_reads(line: str) -> None:
    assert not check_incident_rules.check_numeric_hardcodes(_PROBE, line + "\n")


def test_uk_only_spelling_is_caught_in_execution_files() -> None:
    path = ROOT / "quantbox" / "execution" / "brackets.py"
    assert check_incident_rules.check_cancel_spelling(path, 'if status == "CANCELLED": pass')
    assert not check_incident_rules.check_cancel_spelling(path, 'if status in ("CANCELLED", "CANCELED"): pass')


def test_incident_guard_is_clean_on_the_repo(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["check_incident_rules.py"])
    assert check_incident_rules.main() == 0


def test_env_parity_reports_overrides_and_hides_secrets(tmp_path, capsys) -> None:
    default = VolStraddleConfig.model_fields["d_sl"].default
    env = tmp_path / ".env"
    env.write_text(f"BINANCE_API_SECRET=do-not-print\nVS_D_SL={default}\nVS_D_TP=0.55\nVS_NO_SUCH_KEY=1\n")
    assert check_env_parity.main(env) == 1
    out = capsys.readouterr().out
    assert "VS_D_TP: .env=0.55" in out
    assert "VS_NO_SUCH_KEY" in out
    assert "do-not-print" not in out and "BINANCE" not in out


def test_env_parity_is_quiet_when_values_match(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text(f"VS_D_SL={VolStraddleConfig.model_fields['d_sl'].default}\nVS_MA_CLUSTER_ENABLED=TRUE\n")
    assert check_env_parity.main(env) == 0
