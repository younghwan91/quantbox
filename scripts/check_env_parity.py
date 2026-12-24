#!/usr/bin/env python3
"""Environment parity check.

VS_* 값은 .env 가 config.py 기본값을 조용히 덮는다. 이 스크립트는 .env 의 VS_* 키를
VolStraddleConfig 기본값과 비교해 덮어쓰는 값, 중복된 값, 설정에 없는 키를 보여 준다.
VS_ 로 시작하지 않는 키(비밀값)는 읽어도 출력하지 않는다.

Usage:
    uv run python scripts/check_env_parity.py

Exit code 0 = .env 와 기본값이 같음, 1 = 차이가 있음.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from quantbox.strategy.vol_straddle.config import VolStraddleConfig  # noqa: E402

ENV_FILE = REPO_ROOT / ".env"
PREFIX = "VS_"


def compare(env_file: Path) -> tuple[list[str], list[str], list[str]]:
    """Compare VS_* keys of an env file with the config defaults.

    Returns:
        (overrides, redundant, unknown) — 출력용 문자열 목록.
    """
    env = {k.upper(): v for k, v in dotenv_values(env_file).items() if k.upper().startswith(PREFIX) and v is not None}
    fields = {f"{PREFIX}{name}".upper(): (name, field) for name, field in VolStraddleConfig.model_fields.items()}

    overrides, redundant, unknown = [], [], []
    for key, raw in sorted(env.items()):
        if key not in fields:
            unknown.append(key)
            continue
        name, field = fields[key]
        default = field.get_default(call_default_factory=True)
        # 문자열이 아니라 실제로 적용되는 값끼리 비교한다 ("1.0" == 1, "true" == True)
        try:
            value = getattr(VolStraddleConfig(_env_file=None, **{name: raw}), name)
        except ValueError:
            value = raw
        if value == default:
            redundant.append(key)
        else:
            overrides.append(f"{key}: .env={raw}, config.py={default}")
    return overrides, redundant, unknown


def main(env_file: Path = ENV_FILE) -> int:
    """Print the comparison. Returns 1 when .env changes the effective config."""
    if not env_file.exists():
        print(f"{env_file.name} 없음 — config.py 기본값이 그대로 쓰인다.")
        return 0
    overrides, redundant, unknown = compare(env_file)
    for title, items in (
        ("덮어쓰는 값", overrides),
        ("기본값과 같아 지워도 되는 키", redundant),
        ("설정에 없는 키 (무시됨)", unknown),
    ):
        if items:
            print(f"{title} ({len(items)}):")
            for item in items:
                print(f"  {item}")
    if not (overrides or unknown):
        print("✅ .env 의 VS_* 값이 config.py 기본값과 같다.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
