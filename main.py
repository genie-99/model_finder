"""Model Finder의 로컬 웹 화면과 HTTP API 진입점."""

import os
import re
import sqlite3
from collections.abc import Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from uuid import UUID, uuid4
from weakref import WeakValueDictionary
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue, StringConstraints, TypeAdapter, model_validator

from .agents.logger import LoggingAgent, redact_text
from .event import EventBus, RunEvent, utc_now
from .schemas import Evaluation, PendingQuestion, PlanStep, Response
from .storage import InvalidSlot, PlanNotFound, SessionChanged, Storage


_ROOT = Path(__file__).resolve().parent
try:
    _SEOUL = ZoneInfo("Asia/Seoul")
except ZoneInfoNotFoundError:  # 일부 Windows 설치에는 IANA 시간대 데이터가 없다.
    _SEOUL = timezone(timedelta(hours=9), "KST")

Emit = Callable[[str, dict], None]
Workflow = Callable[[str, dict, Emit], tuple[dict, dict]]
_MEMORY = TypeAdapter(dict[str, JsonValue], config=ConfigDict(allow_inf_nan=False))
_DATE_AND_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


def _seoul_time(value: str) -> str:
    if not _DATE_AND_TIME.match(value):
        raise ValueError("날짜와 시각을 ISO 형식으로 입력해 주세요.")
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=_SEOUL)
        return moment.astimezone(_SEOUL).isoformat()
    except (ValueError, OverflowError):
        raise ValueError("유효한 날짜와 시각을 입력해 주세요.") from None


SlotTime = Annotated[str, StringConstraints(strip_whitespace=True, max_length=48), AfterValidator(_seoul_time)]
ModelId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
Device = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class ChatInput(BaseModel):
    """이전 대화를 이어가거나 브라우저에서 진행 이벤트를 조회하려면 같은 세션 UUID를 보낸다."""

    model_config = ConfigDict(extra="forbid")
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12_000)]
    session_id: UUID | None = None


class TurnResult(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)
    status: Literal["needs_input", "completed", "partial", "no_match", "failed"]
    answer: str
    question: dict[str, JsonValue] | None = None
    response: dict[str, JsonValue] | None = None


class NewPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID = Field(description="이 일정을 만든 대화")
    owner_id: UUID | None = Field(default=None, description="브라우저 일정 소유자 UUID. 생략하면 대화 UUID를 사용한다.")
    model_id: ModelId
    device: Device
    starts_at: SlotTime
    ends_at: SlotTime


class PlanChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID | None = None
    owner_id: UUID | None = Field(default=None, description="지정한 소유자의 일정만 수정한다.")
    model_id: ModelId | None = None
    device: Device | None = None
    starts_at: SlotTime | None = None
    ends_at: SlotTime | None = None

    @model_validator(mode="after")
    def check_provided_fields(self):
        if any(getattr(self, name) is None for name in self.model_fields_set):
            raise ValueError("바꿀 일정 항목에 값을 입력해 주세요.")
        return self


class ChatReply(TurnResult):
    session_id: UUID
    run_id: UUID
    question: PendingQuestion | None = None
    response: Response | None = None
    plan: list[PlanStep] = Field(default_factory=list)
    evaluations: list[Evaluation] = Field(default_factory=list)
    stop_reason: str | None = None


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    run_id: UUID
    ts: datetime
    status: str | None = None
    question: PendingQuestion | None = None
    response: Response | None = None
    plan: list[PlanStep] = Field(default_factory=list)
    evaluations: list[Evaluation] = Field(default_factory=list)
    stop_reason: str | None = None


class History(BaseModel):
    session_id: UUID
    messages: list[HistoryMessage]


class LogSession(BaseModel):
    session_id: UUID
    event_count: int
    updated_at: datetime


class LogSessions(BaseModel):
    sessions: list[LogSession]


class LogEvent(BaseModel):
    id: int
    session_id: UUID
    run_id: UUID
    ts: datetime
    event: str
    payload: dict[str, JsonValue]


class SessionEvents(BaseModel):
    session_id: UUID
    events: list[LogEvent]


class SavedPlan(NewPlan):
    id: UUID
    owner_id: UUID
    created_at: datetime


class Plans(BaseModel):
    plans: list[SavedPlan]


class PlanDetail(BaseModel):
    plan: SavedPlan


class PlanSaved(PlanDetail):
    conflicts: list[SavedPlan] = Field(description="같은 소유자가 저장한 일정 중 시간이 겹치는 기존 일정")


class ToolDescriptor(BaseModel):
    name: str
    when: str
    source: str
    category: Literal["external", "local", "interaction"]
    input_schema: dict[str, JsonValue]
    output_schema: dict[str, JsonValue]


class ToolCatalog(BaseModel):
    tools: list[ToolDescriptor]


class ErrorResponse(BaseModel):
    detail: str


def _default_workflow(message: str, memory: dict, emit: Emit) -> tuple[dict, dict]:
    from .agents.workflow import run_turn

    return run_turn(message, memory, emit)


def create_app(db_path: str | Path | None = None, workflow: Workflow | None = None) -> FastAPI:
    storage = Storage(db_path or os.getenv("MODEL_FINDER_DB") or (_ROOT / ".data" / "model_finder.sqlite3"))
    events = EventBus()
    events.subscribe(LoggingAgent(storage))
    run_turn = workflow or _default_workflow
    session_locks: WeakValueDictionary = WeakValueDictionary()
    locks_guard = Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        storage.initialize()
        yield

    app = FastAPI(
        title="AI 다나와 · Model Finder",
        description="모델 추천 대화와 에이전트 실행 기록, 테스트 일정을 관리하는 로컬 API입니다.",
        lifespan=lifespan,
    )
    web = _ROOT / "web"
    app.mount("/static", StaticFiles(directory=web, check_dir=False), name="static")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError):
        # FastAPI의 기본 오류는 input 필드에 사용자의 원문을 되돌려준다.
        detail = [{k: error[k] for k in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(sqlite3.Error)
    async def database_error(_request: Request, _exc: sqlite3.Error):
        return JSONResponse(status_code=503, content={"detail": "로컬 저장소를 사용할 수 없습니다. 잠시 뒤 다시 시도해 주세요."})

    @app.exception_handler(PlanNotFound)
    async def missing_plan(_request: Request, _exc: PlanNotFound):
        return JSONResponse(status_code=404, content={"detail": "해당 일정을 찾을 수 없습니다."})

    @app.exception_handler(InvalidSlot)
    async def invalid_slot(_request: Request, exc: InvalidSlot):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(web / "index.html")

    @app.get("/api/health", tags=["서비스"], summary="서비스 상태 확인")
    def health() -> dict[str, Literal["ok"]]:
        return {"status": "ok"}

    @app.get("/api/tools", response_model=ToolCatalog, tags=["서비스"], summary="에이전트 도구 목록과 입출력 명세")
    def tools():
        from .agents.planner import registry

        return {"tools": registry()}

    @app.post("/api/chat", tags=["대화"], summary="추천 요청과 후속 질문", responses={
        200: {"model": ChatReply, "description": "이번 턴의 응답과 세션·실행 UUID"},
        409: {"model": ErrorResponse, "description": "다른 프로세스에서 같은 대화를 먼저 갱신"},
        503: {"model": ErrorResponse, "description": "로컬 저장소를 사용할 수 없음"},
    })
    def chat(body: ChatInput):
        session_id = str(body.session_id or uuid4())
        run_id = str(uuid4())
        message = redact_text(body.message)

        def emit(name: str, payload: dict):
            events.publish(RunEvent(session_id=session_id, run_id=run_id, event=name, payload=payload))

        # 짧은 잠금으로 같은 세션의 턴만 직렬화한다. 도구 실행 중 DB 쓰기 잠금을 잡지 않는다.
        with locks_guard:
            lock = session_locks.get(session_id)
            if lock is None:
                lock = Lock()
                session_locks[session_id] = lock
        with lock:
            memory, version = storage.memory(session_id)
            started_at = utc_now()
            emit("run.started", {})
            try:
                raw_result, updated = run_turn(message, deepcopy(memory), emit)
                result = TurnResult.model_validate(raw_result).model_dump(mode="json")
                updated = _MEMORY.validate_python(updated)
            except Exception:
                answer = "추천 요청을 처리하지 못했습니다. 이전 대화에서 다시 시도할 수 있습니다."
                updated = memory
                result = {
                    "status": "failed", "answer": answer, "question": None,
                    "response": {"status": "failed", "ranking": [], "reasons": [], "citations": [], "limitations": [answer]},
                }
            try:
                storage.save_turn(session_id, version, updated, run_id, message, result, started_at)
            except SessionChanged:
                emit("run.failed", {"status": "conflict"})
                raise HTTPException(409, "다른 요청이 먼저 대화를 갱신했습니다. 대화를 확인한 뒤 다시 시도해 주세요.") from None
            except sqlite3.Error:
                emit("run.failed", {"status": "storage_error"})
                raise
            emit("run.failed" if result["status"] == "failed" else "run.finished", {"status": result["status"]})
        return {**result, "session_id": session_id, "run_id": run_id}

    @app.get("/api/sessions/{session_id}/history", tags=["대화"], summary="대화와 추천 결과 다시 보기",
             responses={200: {"model": History}})
    def history(session_id: UUID):
        return {"session_id": str(session_id), "messages": storage.history(str(session_id))}

    @app.get("/api/logs", response_model=LogSessions, tags=["실행 로그"], summary="실행 기록이 있는 세션 목록")
    def log_sessions():
        return {"sessions": storage.log_sessions()}

    @app.get("/api/logs/{session_id}", response_model=SessionEvents, tags=["실행 로그"], summary="세션의 실행 이벤트 조회")
    def session_log(session_id: UUID, after: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0):
        """마지막으로 받은 이벤트 ID를 after에 전달하면 이후에 저장한 이벤트를 실행 중에도 읽을 수 있다."""
        return {"session_id": str(session_id), "events": storage.events(str(session_id), after)}

    @app.delete("/api/logs/{session_id}", tags=["실행 로그"], summary="세션의 실행 기록 삭제")
    def delete_log(session_id: UUID) -> dict[str, int]:
        return {"deleted": storage.delete_events(str(session_id))}

    @app.get("/api/plans", response_model=Plans, tags=["테스트 일정"], summary="내 일정 또는 대화별 일정 목록")
    def list_plans(owner_id: UUID | None = None, session_id: UUID | None = None):
        """owner_id로 여러 대화에서 만든 내 일정을 조회한다. session_id를 함께 보내면 해당 대화의 일정만 조회한다."""
        if owner_id is None and session_id is None:
            raise HTTPException(422, "조회할 소유자 또는 대화 ID가 필요합니다.")
        plans = storage.plans(str(session_id) if session_id else None, str(owner_id) if owner_id else None)
        return {"plans": plans}

    @app.post("/api/plans", status_code=201, response_model=PlanSaved, tags=["테스트 일정"], summary="일정 생성과 중복 시간 확인")
    def add_plan(body: NewPlan):
        """한국 시간으로 같은 날의 시작·종료 시각을 저장한다. 사용자의 다른 대화를 포함해 겹치는 기존 일정을 conflicts에 담는다."""
        plan, conflicts = storage.save_plan(body.model_dump(mode="json"))
        return {"plan": plan, "conflicts": conflicts}

    @app.get("/api/plans/{plan_id}", response_model=PlanDetail, tags=["테스트 일정"], summary="일정 상세 조회",
             responses={404: {"model": ErrorResponse}})
    def get_plan(plan_id: UUID, owner_id: UUID | None = None):
        return {"plan": storage.plan(str(plan_id), str(owner_id) if owner_id else None)}

    @app.patch("/api/plans/{plan_id}", response_model=PlanSaved, tags=["테스트 일정"], summary="일정 수정과 중복 시간 확인",
               responses={404: {"model": ErrorResponse}})
    def update_plan(plan_id: UUID, body: PlanChanges):
        plan, conflicts = storage.save_plan(body.model_dump(mode="json", exclude_unset=True), str(plan_id))
        return {"plan": plan, "conflicts": conflicts}

    @app.delete("/api/plans/{plan_id}", tags=["테스트 일정"], summary="일정 삭제", responses={404: {"model": ErrorResponse}})
    def delete_plan(plan_id: UUID, owner_id: UUID | None = None) -> dict[str, bool]:
        storage.delete_plan(str(plan_id), str(owner_id) if owner_id else None)
        return {"deleted": True}

    return app


app = create_app()
