"""추천 실행 중 발생한 이벤트를 구독자에게 전달한다."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True, slots=True)
class RunEvent:
    session_id: str
    run_id: str
    event: str
    payload: dict
    ts: str = field(default_factory=utc_now)


class EventBus:
    """발행 순서대로 동기 전달하며 한 구독자의 장애를 격리한다."""

    def __init__(self):
        self._subscribers: list[Callable[[RunEvent], None]] = []
        self._lock = RLock()

    def subscribe(self, subscriber: Callable[[RunEvent], None]) -> None:
        with self._lock:
            self._subscribers.append(subscriber)

    def unsubscribe(self, subscriber: Callable[[RunEvent], None]) -> None:
        with self._lock:
            self._subscribers.remove(subscriber)

    def publish(self, event: RunEvent) -> None:
        with self._lock:
            for subscriber in tuple(self._subscribers):
                try:
                    subscriber(event)
                except Exception:
                    # 예외 문자열에는 외부 API 요청 내용이나 인증 정보가 들어올 수 있다.
                    logging.getLogger(__name__).warning("실행 이벤트 구독자가 기록을 처리하지 못했습니다.")
