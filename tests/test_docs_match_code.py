"""문서의 설정값·예제 코드·`.env.example` 이 코드와 어긋나면 실패한다."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from dotenv import dotenv_values

from quantbox.core.settings import QuantBoxSettings
from quantbox.execution.sizing import risk_based_leverage
from quantbox.strategy.protocol import TradingStrategy
from quantbox.strategy.vol_straddle.config import VolStraddleConfig

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = (ROOT / "docs" / "STRATEGIES.md").read_text(encoding="utf-8")
FIELDS = VolStraddleConfig.model_fields


def test_strategy_doc_quotes_the_config_defaults() -> None:
    quoted = [
        (k, v) for k, v in re.findall(r"`(\w+) ?= ?([\w.]+)`", STRATEGIES) if k in FIELDS and v[0] in "0123456789TF"
    ]
    assert len(quoted) >= 20
    wrong = [f"{k}={v} (코드: {FIELDS[k].default})" for k, v in quoted if ast.literal_eval(v) != FIELDS[k].default]
    assert not wrong


def test_strategy_doc_states_the_real_leverage() -> None:
    defaults = VolStraddleConfig.model_construct()
    for sl, label in ((defaults.d_sl, "5x"), (defaults.ma_cluster_sl, "2.5x"), (defaults.donchian_sl, "3.33x")):
        assert f"{risk_based_leverage(sl, defaults):.3g}x" == label
        assert f"SL {sl * 100:.1f}%): {label}" in STRATEGIES


def test_strategy_doc_lists_the_protocol_members() -> None:
    table = STRATEGIES.split("### 14개 멤버")[1].split("### 사용 예시")[0]
    documented = set(re.findall(r"^\| `(\w+)", table, flags=re.M))
    assert documented == {n for n in vars(TradingStrategy) if not n.startswith("_")}


def test_env_example_works_after_filling_in_the_two_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {k.lower(): v for k, v in dotenv_values(ROOT / ".env.example").items()}
    for key in QuantBoxSettings.model_fields:
        monkeypatch.delenv(key.upper(), raising=False)
    values |= {"binance_api_key": "k" * 64, "binance_api_secret": "s" * 64}
    known = {k: v for k, v in values.items() if k in QuantBoxSettings.model_fields}
    settings = QuantBoxSettings(_env_file=None, **known)
    assert settings.discord_channel_id is None
    assert not settings.discord_webhook_url


@pytest.mark.parametrize("path", sorted((ROOT / ".github" / "skills").glob("*/SKILL.md")), ids=lambda p: p.parent.name)
def test_skill_examples_import_names_that_exist(path: Path) -> None:
    import importlib

    missing = []
    for block in re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), flags=re.S):
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue  # 일부만 보여 주는 조각
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("quantbox"):
                module = importlib.import_module(node.module)
                missing += [f"{node.module}.{a.name}" for a in node.names if not hasattr(module, a.name)]
    assert not missing
