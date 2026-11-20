import re
from threading import Lock
import time
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import httpx
from langchain_core.tools import ToolException, tool

from ..config import get_settings


_REQUEST_LOCK = Lock()
_LAST_REQUEST: float | None = None

_ATOM = "{http://www.w3.org/2005/Atom}"

_PAPER_ID = re.compile(
    r"(?:\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})"
    r"(?:v[1-9]\d*)?",
    re.I,
)


def _parse(
    content: bytes,
    limit: int,
) -> list[dict]:
    """arXiv Atom XML을 논문 정보 목록으로 변환한다."""
    try:
        xml = content.decode("utf-8-sig")

        if (
            "\x00" in xml
            or re.search(
                r"<!\s*(?:DOCTYPE|ENTITY)\b",
                xml,
                re.I,
            )
        ):
            raise ToolException(
                "arXiv 응답의 DTD·엔터티 선언은 허용하지 않습니다."
            )

        root = ET.fromstring(xml)

    except (UnicodeError, ET.ParseError) as exc:
        raise ToolException(
            "arXiv 응답이 올바른 UTF-8 Atom XML이 아닙니다."
        ) from exc

    if root.tag != _ATOM + "feed":
        raise ToolException(
            "arXiv가 Atom 피드 대신 "
            "HTML 등 다른 형식의 응답을 반환했습니다."
        )

    results = []
    seen = set()

    for entry in root.findall(_ATOM + "entry"):

        def field(name):
            value = entry.findtext(_ATOM + name) or ""
            return " ".join(value.split())

        entry_id = field("id")
        title = field("title")
        abstract = field("summary")

        if (
            title.casefold() == "error"
            or "/api/errors" in entry_id
        ):
            raise ToolException(
                "arXiv 검색 오류: "
                + (
                    abstract
                    or "요청을 처리하지 못했습니다."
                )
            )

        try:
            parsed = urlsplit(entry_id)

        except ValueError as exc:
            raise ToolException(
                "arXiv 논문 식별자 URL이 올바르지 않습니다."
            ) from exc

        paper_id = unquote(
            parsed.path
        ).removeprefix("/abs/")

        if (
            parsed.scheme not in {"http", "https"}
            or parsed.hostname not in {
                "arxiv.org",
                "www.arxiv.org",
                "export.arxiv.org",
            }
            or not parsed.path.startswith("/abs/")
            or not _PAPER_ID.fullmatch(paper_id)
            or not title
            or not abstract
        ):
            raise ToolException(
                "arXiv 응답에 필수 논문 정보가 없거나 "
                "식별자가 올바르지 않습니다."
            )

        if paper_id in seen or len(results) >= limit:
            continue

        seen.add(paper_id)

        authors = [
            " ".join(
                (
                    author.findtext(_ATOM + "name")
                    or ""
                ).split()
            )
            for author in entry.findall(_ATOM + "author")
        ]

        results.append({
            "paper_id": paper_id,
            "title": title,
            "authors": [
                author
                for author in authors
                if author
            ],
            "abstract": abstract,
            "url": f"https://arxiv.org/abs/{paper_id}",
            "pdf_url": f"https://arxiv.org/pdf/{paper_id}",
            "published": field("published") or None,
            "updated": field("updated") or None,
            "kind": "paper_abstract",
        })

    return results


@tool
def search_papers(
    query: str,
    limit: int = 5,
) -> list[dict]:
    """arXiv에서 논문 메타데이터와 초록을 검색한다.

    Args:
        query: 검색어 또는 arXiv 검색식.
        limit: 반환할 논문 수. 1~20.

    Returns:
        논문 ID, 제목, 저자, 초록, PDF 주소 등의 목록.
    """
    global _LAST_REQUEST

    if not query.strip():
        raise ToolException(
            "논문 검색어 query는 비어 있을 수 없습니다."
        )

    if isinstance(limit, bool) or not 1 <= limit <= 20:
        raise ToolException(
            "limit은 1~20 사이여야 합니다."
        )

    settings = get_settings()

    try:
        endpoint = urlsplit(settings.arxiv_api_url)

        if (
            endpoint.scheme not in {"http", "https"}
            or not endpoint.hostname
            or endpoint.username
            or endpoint.password
        ):
            raise ToolException(
                "ARXIV_API_URL에는 인증정보 없는 "
                "HTTP(S) 검색 주소를 설정하세요."
            )

        # 같은 프로세스 안에서 동시 요청을 막고 요청 간격을 유지한다.
        with _REQUEST_LOCK:
            with httpx.Client(
                timeout=settings.http_timeout,
                follow_redirects=False,
                limits=httpx.Limits(
                    max_connections=1,
                    max_keepalive_connections=1,
                ),
            ) as client:
                now = time.monotonic()

                if _LAST_REQUEST is not None:
                    interval = max(
                        3.0,
                        settings.arxiv_min_interval,
                    )

                    delay = interval - (
                        now - _LAST_REQUEST
                    )

                    if delay > 0:
                        time.sleep(delay)

                _LAST_REQUEST = time.monotonic()
                deadline = _LAST_REQUEST + settings.http_timeout

                with client.stream(
                    "GET",
                    settings.arxiv_api_url,
                    params={
                        "search_query": query.strip(),
                        "start": 0,
                        "max_results": limit,
                        "sortBy": "relevance",
                        "sortOrder": "descending",
                    },
                    headers={
                        "Accept": "application/atom+xml",
                        "User-Agent": "model-finder-tools/0.1",
                    },
                ) as response:
                    response.raise_for_status()
                    response_limit = min(settings.max_source_bytes, 2 * 1024 * 1024)
                    content = bytearray()
                    for part in response.iter_bytes(chunk_size=65536):
                        if time.monotonic() > deadline:
                            raise ToolException("arXiv 논문 조회가 HTTP_TIMEOUT을 초과했습니다.")
                        if len(content) + len(part) > response_limit:
                            raise ToolException("arXiv 응답이 허용한 메타데이터 크기를 초과했습니다.")
                        content.extend(part)
                    return _parse(bytes(content), limit)

    except httpx.HTTPStatusError as exc:
        raise ToolException(
            f"arXiv 검색 실패: HTTP {exc.response.status_code}"
        ) from exc

    except httpx.HTTPError as exc:
        raise ToolException(
            f"arXiv 네트워크 요청 실패 ({type(exc).__name__})"
        ) from exc

    except (ValueError, ImportError) as exc:
        raise ToolException(
            "arXiv 주소 또는 HTTP 클라이언트 설정을 확인하세요."
        ) from exc
