import json
import re
import time
from urllib.parse import quote, urlsplit

import httpx
from langchain_core.tools import ToolException, tool

from ..config import get_settings
from ..schemas import ModelCandidate


def _model_id(value: object) -> str:
    """Hugging Face 모델 ID 형식을 검증한다."""
    pattern = (
        r"(?:[A-Za-z0-9][A-Za-z0-9._-]*/)?"
        r"[A-Za-z0-9][A-Za-z0-9._-]*"
    )

    if (
        not isinstance(value, str)
        or len(value) > 193
        or not re.fullmatch(pattern, value)
        or ".." in value
        or "--" in value
        or value.endswith((".", "-", ".git"))
    ):
        raise ToolException(
            "model_id는 '작성자/모델이름' 형식의 "
            "Hugging Face 저장소 ID여야 합니다."
        )

    return value


def _limit(value: int) -> None:
    """검색 결과 개수의 범위를 검증한다."""
    if isinstance(value, bool) or not 1 <= value <= 20:
        raise ToolException(
            "limit은 1~20 사이여야 합니다."
        )


def _endpoint() -> str:
    """설정된 Hugging Face 기본 주소를 가져온다."""
    value = get_settings().hf_endpoint.rstrip("/")
    parsed = urlsplit(value)

    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ToolException(
            "HF_ENDPOINT에는 인증정보 없는 "
            "HTTP(S) 기본 주소를 설정하세요."
        )

    return value


def _get_json(
    path: str,
    params: dict | None = None,
):
    """Hugging Face API에 요청하고 JSON 응답을 반환한다."""
    settings = get_settings()

    headers = {
        "Accept": "application/json",
        "User-Agent": "model-finder-tools/0.1",
    }

    if settings.hf_token:
        headers["Authorization"] = (
            f"Bearer {settings.hf_token}"
        )

    try:
        with httpx.Client(
            timeout=settings.http_timeout,
            follow_redirects=True,
        ) as client:
            deadline = time.monotonic() + settings.http_timeout
            with client.stream("GET", _endpoint() + path, params=params, headers=headers) as response:
                response.raise_for_status()
                data = bytearray()
                limit = min(settings.max_source_bytes, 2 * 1024 * 1024)
                for part in response.iter_bytes(chunk_size=65536):
                    if time.monotonic() > deadline:
                        raise ToolException("Hugging Face 메타데이터 조회가 HTTP_TIMEOUT을 초과했습니다.")
                    if len(data) + len(part) > limit:
                        raise ToolException("Hugging Face 메타데이터가 허용한 크기를 초과했습니다.")
                    data.extend(part)
                return json.loads(data)

    except httpx.HTTPStatusError as exc:
        raise ToolException(
            "Hugging Face 조회 실패: "
            f"HTTP {exc.response.status_code}"
        ) from exc

    except httpx.HTTPError as exc:
        raise ToolException(
            "Hugging Face 네트워크 요청 실패 "
            f"({type(exc).__name__})"
        ) from exc

    except (ValueError, ImportError) as exc:
        raise ToolException(
            "Hugging Face 응답 또는 "
            "HTTP 클라이언트 설정을 확인하세요."
        ) from exc


def _candidate(data: dict) -> ModelCandidate:
    """API 응답을 ModelCandidate로 변환한다."""
    model_id = _model_id(
        data.get("id") or data.get("modelId")
    )

    task = data.get("pipeline_tag")
    sha = data.get("sha")

    return ModelCandidate(
        model_id=model_id,
        source_url=f"{_endpoint()}/{model_id}",
        task_type=(
            task
            if isinstance(task, str)
            else None
        ),
        revision=(
            sha
            if isinstance(sha, str) and sha
            else None
        ),
    )


@tool
def search_models(
    query: str = "",
    task_type: str | None = None,
    limit: int = 5,
    language: str | None = None,
) -> list[dict]:
    """Hugging Face에서 모델 후보를 검색한다.

    Args:
        query: 모델 ID에 포함될 검색어.
        task_type: Hugging Face pipeline_tag.
        limit: 반환할 후보 수. 1~20.
        language: 선택할 Hugging Face 언어 태그(예: ko).

    Returns:
        ModelCandidate에 대응하는 dict 목록.
    """
    _limit(limit)

    params = {
        "limit": limit,
        "expand": ["sha", "pipeline_tag"],
        "sort": "downloads",
        "direction": -1,
    }

    if query.strip():
        params["search"] = query.strip()

    if task_type and task_type.strip():
        params["pipeline_tag"] = task_type.strip()

    if language and language.strip():
        params["filter"] = language.strip().lower()

    data = _get_json(
        "/api/models",
        params,
    )

    if not isinstance(data, list):
        raise ToolException(
            "Hugging Face 검색 응답이 모델 목록 형식이 아닙니다."
        )

    results = []
    seen = set()

    for item in data:
        if not isinstance(item, dict):
            raise ToolException(
                "Hugging Face 검색 응답에 잘못된 모델 항목이 있습니다."
            )

        candidate = _candidate(item)
        normalized_id = candidate.model_id.casefold()

        if normalized_id not in seen:
            seen.add(normalized_id)

            results.append(
                candidate.model_dump(mode="json")
            )

        if len(results) == limit:
            break

    return results


@tool
def get_model_details(
    model_id: str,
    revision: str | None = None,
) -> dict:
    """모델 메타데이터와 모델 카드 원문 주소를 조회한다.

    Args:
        model_id: Hugging Face 모델 저장소 ID.
        revision: 선택할 브랜치, 태그 또는 커밋.

    Returns:
        candidate, parameter_count, license, tags,
        model_card_url 등을 포함하는 dict.
    """
    model_id = _model_id(model_id)

    if revision is not None and not revision.strip():
        raise ToolException(
            "revision은 비어 있지 않은 "
            "브랜치·태그·커밋이어야 합니다."
        )

    path = f"/api/models/{model_id}"

    if revision is not None:
        path += "/revision/" + quote(
            revision,
            safe="",
        )

    data = _get_json(path, {"expand": ["sha", "pipeline_tag", "cardData", "safetensors", "gated", "tags"]})

    if not isinstance(data, dict) or "error" in data:
        raise ToolException(
            "Hugging Face 상세 응답이 "
            "모델 메타데이터 형식이 아닙니다."
        )

    candidate = _candidate(data)

    card = data.get("cardData") or {}
    if not isinstance(card, dict):
        card = {}

    tensors = data.get("safetensors") or {}

    count = (
        tensors.get("total")
        if isinstance(tensors, dict)
        else None
    )

    if (
        not isinstance(count, int)
        or isinstance(count, bool)
        or count <= 0
    ):
        count = None

    sha = candidate.revision

    # 서버가 알려준 커밋 식별자에 모델 카드 주소를 고정한다.
    pinned = (
        sha
        if sha and re.fullmatch(
            r"[a-fA-F0-9]{40,64}",
            sha,
        )
        else None
    )

    base = f"{_endpoint()}/{candidate.model_id}"

    tags = data.get("tags") or []
    tags = (
        [tag for tag in tags if isinstance(tag, str)]
        if isinstance(tags, list)
        else []
    )

    metadata_url = (
        f"{_endpoint()}/api/models/{candidate.model_id}"
    )

    if pinned:
        metadata_url += f"/revision/{pinned}"

    return {
        "candidate": candidate.model_dump(mode="json"),
        "parameter_count": count,
        "parameter_count_source": (
            "safetensors.total"
            if count is not None
            else None
        ),
        "license": card.get("license"),
        "languages": card.get("language"),
        "tags": tags,
        "card_data": card,
        "gated": data.get("gated"),
        "model_card_url": (
            f"{base}/resolve/{pinned}/README.md"
            if pinned
            else None
        ),
        "model_card_page_url": (
            f"{base}/blob/{pinned}/README.md"
            if pinned
            else None
        ),
        "metadata_url": metadata_url,
        "warnings": (
            []
            if pinned
            else [
                "커밋 SHA를 확인하지 못해 "
                "고정된 README 주소를 만들지 않았습니다."
            ]
        ),
    }
