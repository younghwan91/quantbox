"""여러 스레드에서 함께 쓸 수 있는 python-binance 클라이언트."""

from __future__ import annotations

import threading
from typing import Any

from binance.client import Client


class ThreadSafeClient(Client):
    """마지막 응답을 스레드별로 보관하는 Client.

    python-binance 는 응답을 ``self.response`` 에 저장했다가 다시 읽어 해석한다. 진입 스캔처럼
    여러 스레드가 한 클라이언트를 쓰면 그 사이에 다른 스레드의 응답으로 바뀌어, 한 심볼이
    다른 심볼의 봉을 받을 수 있다.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._thread_state = threading.local()
        super().__init__(*args, **kwargs)

    @property
    def response(self) -> Any:
        """이 스레드가 마지막으로 받은 응답."""
        return getattr(self._thread_state, "response", None)

    @response.setter
    def response(self, value: Any) -> None:
        self._thread_state.response = value
