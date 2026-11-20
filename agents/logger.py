"""메인 그래프와 독립적으로 실행 이벤트를 정리해 기록하는 구독자."""

import math
import re
from dataclasses import replace
from itertools import islice

from ..event import RunEvent
from ..storage import Storage


_REDACTED = "[redacted]"
_TRUNCATED = "[truncated]"
_RAW_KEYS = {
    "prompt", "prompts", "systemprompt", "messages", "message", "originalquestion", "userinput",
    "usermessage", "userprompt", "rawinput", "rawoutput", "requestbody", "responsebody",
    "clarificationanswer",
}
_SECRET_KEYS = {
    "auth", "authorization", "proxyauthorization", "headers", "requestheaders", "responseheaders",
    "cookie", "setcookie", "token", "bearer", "credentials", "connectionstring", "accesskeyid",
}
_BEARER = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9_+/=.~-]+")
_ASSIGNMENT = re.compile(
    r"""(?ix)(\b(?:[\w-]*api[_-]?key|[\w-]*secret|[\w-]*password|authorization|"""
    r"""[\w-]*token|x-amz-(?:signature|credential|security-token))"""
    r"""\b["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s&,;}\]]+)"""
)
_PROVIDER_TOKEN = re.compile(
    r"(?i)\b(?:sk-[a-z0-9_-]{16,}|hf_[a-z0-9]{16,}|gh[pousr]_[a-z0-9]{16,}|"
    r"github_pat_[a-z0-9_]{16,}|akia[a-z0-9]{16}|xox[baprs]-[a-z0-9-]{16,}|"
    r"eyJ[a-z0-9_-]+\.[a-z0-9_-]+\.[a-z0-9_-]+)\b"
)
_URL_CREDENTIALS = re.compile(r"(https?://)[^/\s@]+:[^/\s@]+@", re.IGNORECASE)
_EVENT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{0,95}")


def redact_text(text: str) -> str:
    text = _BEARER.sub(lambda match: f"{match[1]} {_REDACTED}", text)
    text = _ASSIGNMENT.sub(lambda match: f"{match[1]}{_REDACTED}", text)
    text = _URL_CREDENTIALS.sub(lambda match: f"{match[1]}{_REDACTED}@", text)
    return _PROVIDER_TOKEN.sub(_REDACTED, text)


def _private_key(key: str) -> bool:
    name = re.sub(r"[^a-z0-9]", "", key.lower())
    return (
        name in _RAW_KEYS or name in _SECRET_KEYS or "secret" in name or "password" in name
        or name.endswith(("apikey", "token", "privatekey", "accesskeyid", "credential", "credentials", "authorization"))
    )


def _safe_payload(payload: dict) -> dict:
    # 트리의 깊이, 원소 수, 문자열 바이트 수를 함께 제한한다.
    remaining_nodes = 192
    remaining_bytes = 12_000

    def text_fragment(value: str, limit: int) -> str:
        nonlocal remaining_bytes
        cleaned = redact_text(value[:4096]).encode("utf-8", errors="replace")
        fragment = cleaned[: min(remaining_bytes, limit)]
        remaining_bytes -= len(fragment)
        truncated = len(cleaned) > len(fragment) or len(value) > 4096
        return fragment.decode("utf-8", errors="ignore") + ("…" if truncated else "")

    def clean(value, depth=0):
        nonlocal remaining_nodes
        remaining_nodes -= 1
        if remaining_nodes < 0 or remaining_bytes <= 0 or depth > 7:
            return _TRUNCATED
        if isinstance(value, dict):
            result = {}
            for key, item in islice(value.items(), 32):
                if remaining_nodes <= 0 or remaining_bytes <= 0:
                    break
                if isinstance(key, str):
                    name = text_fragment(key, 120)
                    result[name] = _REDACTED if _private_key(key[:256]) else clean(item, depth + 1)
            if len(result) < len(value):
                result["_truncated"] = True
            return result
        if isinstance(value, (list, tuple)):
            items = []
            for item in islice(value, 32):
                if remaining_nodes <= 0 or remaining_bytes <= 0:
                    break
                items.append(clean(item, depth + 1))
            if len(items) < len(value):
                items.append(_TRUNCATED)
            return items
        if isinstance(value, str):
            return text_fragment(value, 1024)
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int) and value.bit_length() < 256:
            return value
        if isinstance(value, float) and math.isfinite(value):
            return value
        return _TRUNCATED

    return clean(payload)


class LoggingAgent:
    def __init__(self, storage: Storage):
        self._storage = storage

    def __call__(self, event: RunEvent) -> None:
        name = redact_text(event.event[:96])
        if not _EVENT_NAME.fullmatch(name):
            name = "event.redacted"
        self._storage.append_event(replace(event, event=name, payload=_safe_payload(event.payload)))
