from pydantic import BaseModel, Field
from typing import Literal


class UserRequest(BaseModel):
    original_question: str
    clarification_answer: dict[str, str] = Field(default_factory=dict)

class Hardware(BaseModel): 
    memory_architecutre: Literal["deicated","unified","system"] | None = None
    installed_memory: float | None = Field(default=None, ge=0)
    available_memory: float | None = Field(default=None, ge=0) #ge=0이면 숫자가 들어오면 0이상이어야함

class Task(BaseModel):
    """사용자가 모델로 수행하려는 작업"""

    type: str | None = None
    goal: str | None = None
    domain: str | None = None

class DataSpec(BaseModel):
    """입력 출력할 데이터의 명세."""

    data_types: list[str] =Field(default_factory=list)
    formats: list[str] =Field(default_factory=list)
    description: str | None = None
    constraints: list[str] =Field(default_factory=list)

class Deployment(BaseModel):
    """추천받은 모델의 실행 방식과 사용 조건."""

    mode: Literal["self_hosted", "managed_api", "either"] | None = None
    environment: str | None = None
    commercial_use: bool | None = None
    open_weights_required: bool | None = None
    allow_external_data_transfer: bool | None = None
    constraints: list[str] = Field(default_factory=list)

class EvaluationCriterion(BaseModel):
    """모델을 평가할 기준 하나."""

    criterion_id: str = Field(min_length=1)
    requirement_ref: str = Field(min_length=1)
    kind: Literal["must", "preference"]
    question: str = Field(min_length=1)
    decision_rule: str = Field(min_length=1)
    required_context: list[str] = Field(default_factory=list)
    accepted_evidence: list[str] = Field(default_factory=list)


class Requirement(BaseModel):
    """분석 중이거나 분석된 사용자 요구사항."""

    task: Task = Field(default_factory=Task)
    language: list[str] = Field(default_factory=list)
    input_spec: DataSpec = Field(default_factory=DataSpec)
    output_spec: DataSpec = Field(default_factory=DataSpec)
    hardware: Hardware = Field(default_factory=Hardware)
    deployment: Deployment = Field(default_factory=Deployment)
    evaluation_criteria: list[EvaluationCriterion] = Field(
        default_factory=list
    )

# ──────────────────────────────
# Research에서 사용하는 자료형
# ──────────────────────────────

class ModelCandidate(BaseModel):
    """검색으로 찾은 모델 후보 하나."""

    model_id: str = Field(min_length=1)
    source_url: str | None = None
    task_type: str | None = None
    revision: str | None = None


class EvidenceReference(BaseModel):
    """특정 모델의 특정 평가 기준과 관련된 근거 위치."""

    model_id: str = Field(min_length=1)
    criterion_id: str = Field(min_length=1)
    chunk_ids: list[str] = Field(min_length=1)


class Research(BaseModel):
    """모델 후보와 수집한 근거."""

    model_candidate: list[ModelCandidate] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)

    search_status: Literal[
        "not_started",
        "searching",
        "completed",
        "partial",
        "failed",
    ] = "not_started"


# ──────────────────────────────
# Evaluation에서 사용하는 자료형
# ──────────────────────────────

class CheckResult(BaseModel):
    """평가 기준 하나에 대한 검사 결과."""

    criterion_id: str = Field(min_length=1)

    status: Literal[
        "pass",
        "fail",
        "unknown",
        "not_applicable",
    ] = "unknown"

    reason: str = Field(min_length=1)
    chunk_ids: list[str] = Field(default_factory=list)


class Evaluation(BaseModel):
    """모델 후보 하나에 대한 평가 결과."""

    model_id: str = Field(min_length=1)
    requirement_checks: list[CheckResult] = Field(default_factory=list)
    evidence_checks: list[CheckResult] = Field(default_factory=list)
    missing_evidence: dict[str, str] = Field(default_factory=dict)
    reason: str | None = None


# ──────────────────────────────
# Response에서 사용하는 자료형
# ──────────────────────────────

class ModelReason(BaseModel):
    """모델별 추천·제외·판단 보류 이유."""

    model_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    chunk_ids: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """최종 응답에서 사용하는 출처 하나."""

    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    chunk_ids: list[str] = Field(min_length=1)


class Response(BaseModel):
    """사용자에게 제공할 최종 결과."""

    status: Literal[
        "completed",
        "partial",
        "no_match",
        "failed",
    ]

    ranking: list[str] = Field(default_factory=list)
    reasons: list[ModelReason] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# ──────────────────────────────
# Control에서 사용하는 자료형
# ──────────────────────────────

class PendingQuestion(BaseModel):
    """사용자의 답변을 기다리는 질문 하나."""

    question_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    requirement_ref: str = Field(min_length=1)


class Control(BaseModel):
    """실행 흐름을 관리하기 위한 정보."""

    pending_questions: list[PendingQuestion] = Field(default_factory=list)
    model_search_retries: int = Field(default=0, ge=0)
    evidence_retries: int = Field(default=0, ge=0)
    last_error: str | None = None
    stop_reason: str | None = None
