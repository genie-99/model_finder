from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
import ipaddress
import json
import queue
import re
import socket
import threading
import time
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from langchain_core.tools import ToolException, tool

from ..config import (
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    Settings,
    get_settings,
)
from ..schemas import EvidenceReference


def _digest(value) -> str:
    """같은 입력에는 같은 해시를 만든다."""
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
    )

    return sha256(
        serialized.encode()
    ).hexdigest()


def _public_target(
    url: str,
    timeout: float,
) -> tuple[str, str, str]:
    """공개 URL을 검사하고 연결할 IP, Host, SNI를 결정한다."""
    try:
        parsed = urlsplit(url)

        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
        ):
            raise ValueError(
                "public HTTP(S) URL required"
            )

        if (
            parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError(
                "URL credentials are not allowed"
            )

        host = (
            parsed.hostname
            .encode("idna")
            .decode("ascii")
        )

        port = parsed.port or (
            443
            if parsed.scheme == "https"
            else 80
        )

        if (
            port not in {80, 443}
            or any(character in url for character in "\r\n\x00")
        ):
            raise ValueError(
                "unsupported URL/port"
            )

        try:
            addresses = [
                str(ipaddress.ip_address(host))
            ]

        except ValueError:
            result = queue.Queue(maxsize=1)

            def resolve():
                try:
                    result.put(
                        socket.getaddrinfo(
                            host,
                            port,
                            type=socket.SOCK_STREAM,
                        )
                    )
                except Exception as exc:
                    result.put(exc)

            threading.Thread(
                target=resolve,
                daemon=True,
            ).start()

            resolved = result.get(
                timeout=max(0.01, timeout)
            )

            if isinstance(resolved, Exception):
                raise resolved

            addresses = [
                item[4][0]
                for item in resolved
            ]

        if (
            not addresses
            or any(
                not ipaddress.ip_address(address).is_global
                for address in addresses
            )
        ):
            raise ValueError(
                "private, loopback or reserved address"
            )

        ip = addresses[0]

        authority = (
            f"[{ip}]"
            if ":" in ip
            else ip
        )
        authority += f":{port}"

        host_header = (
            f"[{host}]"
            if ":" in host
            else host
        )

        if parsed.port:
            host_header += f":{port}"

        pinned_url = urlunsplit((
            parsed.scheme,
            authority,
            parsed.path or "/",
            parsed.query,
            "",
        ))

        return pinned_url, host_header, host

    except Exception as exc:
        raise ToolException(
            "공개 HTTP(S) 주소만 수집할 수 있습니다. "
            "URL/DNS/포트를 확인하세요."
        ) from exc


def _download(
    url: str,
    settings: Settings,
) -> tuple[bytes, str, str]:
    """자료를 다운로드하고 본문, Content-Type, 최종 URL을 반환한다."""
    deadline = (
        time.monotonic()
        + settings.http_timeout
    )

    current_url = url

    with httpx.Client(
        follow_redirects=False,
        trust_env=False,
    ) as client:
        for _ in range(6):
            remaining = (
                deadline
                - time.monotonic()
            )

            if remaining <= 0:
                raise ToolException(
                    "자료 다운로드 제한 시간을 초과했습니다."
                )

            pinned_url, host, sni = _public_target(
                current_url,
                remaining,
            )

            with client.stream(
                "GET",
                pinned_url,
                headers={
                    "Host": host,
                    "User-Agent": "ModelFinderEvidence/1.0",
                    "Accept-Encoding": "identity",
                },
                timeout=max(
                    0.01,
                    deadline - time.monotonic(),
                ),
                extensions={
                    "sni_hostname": sni,
                },
            ) as response:
                if response.status_code in {
                    301,
                    302,
                    303,
                    307,
                    308,
                }:
                    location = response.headers.get(
                        "location"
                    )

                    if not location:
                        raise ToolException(
                            "리다이렉트 주소가 없습니다."
                        )

                    current_url = urljoin(
                        current_url,
                        location,
                    )
                    continue

                response.raise_for_status()

                content_encoding = response.headers.get(
                    "content-encoding",
                    "identity",
                ).lower()

                if content_encoding not in {"", "identity"}:
                    raise ToolException(
                        "크기 제한을 위해 압축된 HTTP 응답은 지원하지 않습니다."
                    )

                content_length = response.headers.get(
                    "content-length"
                )

                if (
                    content_length
                    and int(content_length)
                    > settings.max_source_bytes
                ):
                    raise ToolException(
                        "자료가 MAX_SOURCE_BYTES 제한을 초과합니다."
                    )

                content = bytearray()

                for piece in response.iter_bytes():
                    if time.monotonic() > deadline:
                        raise ToolException(
                            "자료 다운로드 제한 시간을 초과했습니다."
                        )

                    content.extend(piece)

                    if len(content) > settings.max_source_bytes:
                        raise ToolException(
                            "자료가 MAX_SOURCE_BYTES 제한을 초과합니다."
                        )

                return (
                    bytes(content),
                    response.headers.get(
                        "content-type",
                        "",
                    ),
                    current_url,
                )

    raise ToolException(
        "자료 URL의 리다이렉트가 너무 많습니다."
    )


class _HTMLText(HTMLParser):
    """HTML에서 본문 텍스트를 추출한다."""

    def __init__(self):
        super().__init__(
            convert_charrefs=True
        )

        self.parts = []
        self.ignored = 0

    def handle_starttag(self, tag, attrs):
        if tag in {
            "script",
            "style",
            "noscript",
            "template",
        }:
            self.ignored += 1

        if not self.ignored and tag in {
            "p",
            "div",
            "br",
            "li",
            "h1",
            "h2",
            "h3",
            "tr",
        }:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {
            "script",
            "style",
            "noscript",
            "template",
        } and self.ignored:
            self.ignored -= 1

        if not self.ignored and tag in {
            "p",
            "div",
            "li",
            "h1",
            "h2",
            "h3",
            "tr",
        }:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)


def _extract_text(
    data: bytes,
    content_type: str,
    max_chars: int,
) -> str:
    """텍스트, HTML 또는 PDF에서 텍스트를 추출한다."""
    mime = (
        content_type
        .split(";")[0]
        .strip()
        .lower()
    )

    is_pdf = (
        mime == "application/pdf"
        or data.startswith(b"%PDF-")
    )

    if is_pdf:
        from pypdf import PdfReader

        reader = PdfReader(
            BytesIO(data)
        )

        if reader.is_encrypted:
            raise ToolException(
                "암호화된 PDF는 지원하지 않습니다."
            )

        parts = []
        total = 0

        for number, page in enumerate(
            reader.pages,
            1,
        ):
            if number > 1000:
                raise ToolException(
                    "PDF 페이지 수가 1000페이지 제한을 초과합니다."
                )

            page_text = (
                page.extract_text()
                or ""
            )

            total += len(page_text)

            if total > max_chars:
                raise ToolException(
                    "추출한 텍스트가 MAX_CHUNKS 제한을 초과합니다."
                )

            parts.append(page_text)

        text = "\n\f\n".join(parts)

        if not text.strip("\n\f \t\r"):
            raise ToolException(
                "PDF에서 텍스트를 추출하지 못했습니다. "
                "스캔본은 별도 OCR이 필요합니다."
            )

    else:
        charset = re.search(
            r"charset\s*=\s*[\"']?([^\s;\"']+)",
            content_type,
            re.I,
        )

        encoding = (
            charset.group(1)
            if charset
            else "utf-8"
        )

        try:
            text = data.decode(encoding)

        except (UnicodeError, LookupError) as exc:
            raise ToolException(
                "자료의 문자 인코딩을 해석할 수 없습니다."
            ) from exc

        is_html = (
            mime in {
                "text/html",
                "application/xhtml+xml",
            }
            or text.lstrip().lower().startswith((
                "<!doctype html",
                "<html",
            ))
        )

        if is_html:
            parser = _HTMLText()
            parser.feed(text)
            text = "".join(parser.parts)

        elif mime and not (
            mime.startswith("text/")
            or mime in {
                "application/json",
                "application/xml",
                "application/octet-stream",
            }
        ):
            raise ToolException(
                "텍스트·HTML·PDF 자료만 지원합니다."
            )

        if "\x00" in text:
            raise ToolException(
                "텍스트 자료가 아닌 바이너리 응답입니다."
            )

    if not text.strip():
        raise ToolException(
            "자료에 저장할 텍스트가 없습니다."
        )

    if len(text) > max_chars:
        raise ToolException(
            "추출한 텍스트가 MAX_CHUNKS 제한을 초과합니다."
        )

    return text


def _embedding_identity(
    settings: Settings,
) -> dict:
    """임베딩 설정을 식별할 정보를 만든다."""
    if settings.embedding_mode == "local":
        model = (
            settings.embedding_model
            or DEFAULT_LOCAL_EMBEDDING_MODEL
        )
        endpoint = "local"

    else:
        model = settings.embedding_model or ""
        endpoint = (
            settings.embedding_base_url
            or ""
        ).rstrip("/")

    return {
        "mode": settings.embedding_mode,
        "model": model,
        "endpoint": endpoint,
    }


def _collection_name(
    settings: Settings,
) -> str:
    """서로 다른 임베딩 설정이 같은 컬렉션에 섞이지 않게 한다."""
    base = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        settings.chroma_collection,
    )[:460]

    fingerprint = _digest(
        _embedding_identity(settings)
    )[:16]

    return (
        "evidence_"
        + base
        + "_"
        + fingerprint
    )


@lru_cache(maxsize=4)
def _embedding_function(
    settings: Settings,
):
    """설정에 맞는 임베딩 함수를 준비한다."""
    identity = _embedding_identity(settings)

    if settings.embedding_mode == "local":
        try:
            from chromadb.utils.embedding_functions import (
                SentenceTransformerEmbeddingFunction,
            )

            return SentenceTransformerEmbeddingFunction(
                model_name=identity["model"],
                normalize_embeddings=True,
            )

        except ImportError as exc:
            raise ToolException(
                '로컬 임베딩 의존성이 필요합니다: '
                'pip install ".[local-embeddings]"'
            ) from exc

        except ValueError as exc:
            if "sentence_transformers" in str(exc):
                raise ToolException(
                    '로컬 임베딩 의존성이 필요합니다: '
                    'pip install ".[local-embeddings]"'
                ) from exc
            raise

    if (
        not settings.embedding_base_url
        or not settings.embedding_model
        or not settings.embedding_api_key
    ):
        raise ToolException(
            "API 임베딩에는 EMBEDDING_BASE_URL, "
            "EMBEDDING_MODEL, EMBEDDING_API_KEY를 "
            "모두 명시해야 합니다."
        )

    try:
        endpoint = urlsplit(
            identity["endpoint"]
        )

        if (
            endpoint.scheme not in {"http", "https"}
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.password is not None
            or any(
                character.isspace()
                for character in identity["endpoint"]
            )
        ):
            raise ValueError(
                "invalid embedding endpoint"
            )

        # 잘못된 포트 표기나 범위를 검증한다.
        endpoint.port

    except ValueError as exc:
        raise ToolException(
            "EMBEDDING_BASE_URL은 인증정보를 포함하지 않는 "
            "유효한 HTTP(S) URL이어야 합니다."
        ) from exc

    from openai import OpenAI

    client = OpenAI(
        api_key=settings.embedding_api_key,
        base_url=identity["endpoint"],
        timeout=settings.http_timeout,
        max_retries=0,
    )

    def embed(texts):
        response = client.embeddings.create(
            model=settings.embedding_model,
            input=texts,
        )

        return [
            row.embedding
            for row in sorted(
                response.data,
                key=lambda row: row.index,
            )
        ]

    return embed


def _collection(
    settings: Settings,
):
    """현재 임베딩 설정에 대응하는 Chroma 컬렉션을 가져온다."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    client = chromadb.PersistentClient(
        path=str(settings.chroma_path),
        settings=ChromaSettings(
            anonymized_telemetry=False
        ),
    )

    fingerprint = _digest(
        _embedding_identity(settings)
    )

    collection = client.get_or_create_collection(
        name=_collection_name(settings),
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine",
            },
        },
        metadata={
            "embedding_fingerprint": fingerprint,
        },
    )

    stored_fingerprint = (
        collection.metadata
        or {}
    ).get("embedding_fingerprint")

    if stored_fingerprint != fingerprint:
        raise ToolException(
            "컬렉션의 임베딩 설정이 일치하지 않습니다."
        )

    return collection


def _required(**values):
    """필수 문자열 입력이 비어 있지 않은지 확인한다."""
    if any(
        not isinstance(value, str)
        or not value.strip()
        for value in values.values()
    ):
        raise ToolException(
            "필수 문자열 입력은 비어 있을 수 없습니다."
        )


@tool
def ingest_source(
    model_id: str,
    source_url: str,
    title: str,
    model_revision: str | None = None,
) -> dict:
    """공개 자료를 수집하고 청크·임베딩·출처를 저장한다.

    Args:
        model_id: 자료를 연결할 모델 ID.
        source_url: 수집할 공개 텍스트, HTML 또는 PDF URL.
        title: 자료 제목.
        model_revision: 자료와 연결할 모델 버전.

    Returns:
        source_id, chunk_ids, count, source, collection.
    """
    try:
        _required(
            model_id=model_id,
            source_url=source_url,
            title=title,
        )

        settings = get_settings()

        data, content_type, final_url = _download(
            source_url,
            settings,
        )

        stride = (
            settings.chunk_size
            - settings.chunk_overlap
        )

        max_chars = (
            settings.chunk_size
            + stride * (settings.max_chunks - 1)
        )

        text = _extract_text(
            data,
            content_type,
            max_chars,
        )

        source_id = "source_" + _digest([
            model_id,
            source_url,
        ])

        content_hash = sha256(
            data
        ).hexdigest()

        extracted_hash = sha256(
            text.encode()
        ).hexdigest()

        snapshot_dir = (
            settings.chroma_path
            / "source_snapshots"
        )

        snapshot_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        snapshot = snapshot_dir / (
            f"{source_id}_{content_hash}.txt"
        )

        snapshot.write_text(
            text,
            encoding="utf-8",
        )

        snapshot.with_suffix(
            ".source"
        ).write_bytes(data)

        source = {
            "source_id": source_id,
            "model_id": model_id,
            "source_url": source_url,
            "final_url": final_url,
            "title": title,
            "content_type": content_type,
            "content_hash": content_hash,
            "extracted_text_hash": extracted_hash,
            "retrieved_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "model_revision": model_revision,
            "snapshot_path": str(snapshot),
            "source_bytes": len(data),
            "source_characters": len(text),
            "model_link_verified": False,
        }

        ids = []
        documents = []
        metadata = []

        for start in range(
            0,
            len(text),
            stride,
        ):
            end = min(
                start + settings.chunk_size,
                len(text),
            )

            chunk_id = "chunk_" + _digest([
                model_id,
                source_url,
                content_hash,
                extracted_hash,
                model_revision,
                settings.chunk_size,
                settings.chunk_overlap,
                start,
                end,
            ])

            ids.append(chunk_id)
            documents.append(text[start:end])

            item = {
                key: value
                for key, value in source.items()
                if value is not None
            }

            item.update(
                char_start=start,
                char_end=end,
                locator=f"chars {start}:{end}",
                active=True,
            )

            metadata.append(item)

            if end == len(text):
                break

        collection = _collection(settings)

        old_ids = collection.get(
            where={
                "$and": [
                    {"model_id": model_id},
                    {"source_id": source_id},
                ],
            },
            include=[],
        )["ids"]

        embed = _embedding_function(settings)
        embeddings = []

        # 임베딩 생성에 실패하면 기존 검색 자료는 그대로 유지한다.
        for start in range(
            0,
            len(documents),
            64,
        ):
            embeddings.extend(
                embed(
                    documents[start:start + 64]
                )
            )

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadata,
            embeddings=embeddings,
        )

        # 이전 청크는 삭제하지 않고 검색 대상에서만 제외한다.
        superseded = sorted(
            set(old_ids) - set(ids)
        )

        for start in range(
            0,
            len(superseded),
            1000,
        ):
            batch = superseded[
                start:start + 1000
            ]

            collection.update(
                ids=batch,
                metadatas=[
                    {"active": False}
                    for _ in batch
                ],
            )

        return {
            "source_id": source_id,
            "chunk_ids": ids,
            "count": len(ids),
            "source": source,
            "collection": collection.name,
        }

    except ToolException:
        raise

    except Exception as exc:
        raise ToolException(
            f"자료 수집/저장 실패 ({type(exc).__name__}). "
            "URL·형식·임베딩 설정을 확인하세요."
        ) from exc


@tool
def retrieve_evidence(
    model_id: str,
    criterion_id: str,
    query: str,
    limit: int = 5,
) -> dict:
    """평가 질문과 관련된 해당 모델의 청크를 검색한다.

    Args:
        model_id: 검색 대상 모델 ID.
        criterion_id: 평가 기준 ID.
        query: 근거 검색 질문.
        limit: 반환할 청크 수.

    Returns:
        EvidenceReference에 대응하는 evidence와 검색 결과 matches.
    """
    try:
        _required(
            model_id=model_id,
            criterion_id=criterion_id,
            query=query,
        )

        if not 1 <= limit <= 100:
            raise ToolException(
                "limit는 1~100이어야 합니다."
            )

        settings = get_settings()
        collection = _collection(settings)

        where = {
            "model_id": model_id,
        }

        candidates = collection.get(
            where=where,
            include=["metadatas"],
        )

        # 기존 자료에 active 필드가 없으면 활성 자료로 취급한다.
        active_ids = [
            chunk_id
            for chunk_id, metadata in zip(
                candidates["ids"],
                candidates["metadatas"],
                strict=True,
            )
            if (
                metadata or {}
            ).get("active", True) is not False
        ]

        distance_note = (
            "거리는 벡터 간 거리이며 확신 점수가 아닙니다."
        )

        if not active_ids:
            return {
                "evidence": None,
                "matches": [],
                "distance_note": distance_note,
            }

        embed = _embedding_function(settings)

        result = collection.query(
            query_embeddings=embed([query]),
            ids=active_ids,
            where=where,
            n_results=min(
                limit,
                len(active_ids),
            ),
            include=[
                "metadatas",
                "documents",
                "distances",
            ],
        )

        ids = result["ids"][0]

        matches = [
            {
                "chunk_id": chunk_id,
                "text": document,
                "distance": distance,
                **metadata,
            }
            for (
                chunk_id,
                document,
                distance,
                metadata,
            ) in zip(
                ids,
                result["documents"][0],
                result["distances"][0],
                result["metadatas"][0],
                strict=True,
            )
        ]

        reference = (
            EvidenceReference(
                model_id=model_id,
                criterion_id=criterion_id,
                chunk_ids=ids,
            ).model_dump()
            if ids
            else None
        )

        return {
            "evidence": reference,
            "matches": matches,
            "distance_note": distance_note,
        }

    except ToolException:
        raise

    except Exception as exc:
        raise ToolException(
            f"근거 검색 실패 ({type(exc).__name__}). "
            "저장소·임베딩 설정을 확인하세요."
        ) from exc


@tool
def read_evidence_chunks(
    model_id: str,
    chunk_ids: list[str],
) -> list[dict]:
    """지정된 청크의 본문과 출처를 요청 순서대로 읽는다.

    Args:
        model_id: 청크가 속해야 하는 모델 ID.
        chunk_ids: 읽을 청크 ID 목록.

    Returns:
        청크 본문과 출처 메타데이터 목록.
    """
    try:
        _required(
            model_id=model_id
        )

        if not chunk_ids:
            return []

        if len(chunk_ids) > 1000:
            raise ToolException(
                "한 번에 읽을 수 있는 청크는 1000개입니다."
            )

        collection = _collection(
            get_settings()
        )

        # 조회 단계에서는 중복을 제거한다.
        unique_ids = list(
            dict.fromkeys(chunk_ids)
        )

        result = collection.get(
            ids=unique_ids,
            where={
                "model_id": model_id,
            },
            include=[
                "documents",
                "metadatas",
            ],
        )

        by_id = {
            chunk_id: {
                "chunk_id": chunk_id,
                "text": text,
                **metadata,
            }
            for chunk_id, text, metadata in zip(
                result["ids"],
                result["documents"],
                result["metadatas"],
                strict=True,
            )
        }

        missing = sorted(
            set(chunk_ids) - by_id.keys()
        )

        if missing:
            raise ToolException(
                "존재하지 않거나 다른 모델의 청크 ID: "
                + ", ".join(missing)
            )

        # 반환 단계에서는 원래 요청의 순서와 중복을 복원한다.
        return [
            by_id[chunk_id]
            for chunk_id in chunk_ids
        ]

    except ToolException:
        raise

    except Exception as exc:
        raise ToolException(
            f"청크 읽기 실패 ({type(exc).__name__}). "
            "ID와 저장소를 확인하세요."
        ) from exc