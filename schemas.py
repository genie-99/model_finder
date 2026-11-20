from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, BeforeValidator, Field, JsonValue, field_validator


class UserRequest(BaseModel):
    original_question: str
    clarification_answer: dict[str, str] = Field(default_factory=dict)

class Hardware(BaseModel):
    """한 메모리 풀에 대해 사용자가 알려 주거나 실행 호스트에서 관측한 값(GiB)."""

    memory_architecture: Literal["dedicated", "unified", "system"] | None = Field(
        default=None,
        validation_alias=AliasChoices("memory_architecture", "memory_architecutre"),
    )
    source: Literal["user", "runtime_host"] | None = None
    installed_memory: float | None = Field(default=None, ge=0)
    available_memory: float | None = Field(default=None, ge=0)

    @field_validator("memory_architecture", mode="before")
    @classmethod
    def read_legacy_architecture(cls, value):
        return "dedicated" if value == "deicated" else value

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
    analysis_notes: list[str] = Field(default_factory=list)
    analysis_mode: Literal["local", "llm", "fallback"] = "local"


class StepResultRef(BaseModel, extra="forbid", strict=True):
    """앞선 도구 호출의 결과에서 인자로 가져올 위치."""

    from_step: str = Field(min_length=1)
    # [0, "model_id"]는 첫 후보의 model_id를, 빈 경로는 결과 전체를 가리킨다.
    path: list[str | int] = Field(default_factory=list)


def _parse_plan_argument(value: object) -> object:
    # from_step 키는 결과 참조를 나타내므로 일반 JSON 객체와 구분해 검증한다.
    if isinstance(value, dict) and "from_step" in value:
        return StepResultRef.model_validate(value)
    return value


PlanArgument = Annotated[StepResultRef | JsonValue, BeforeValidator(_parse_plan_argument)]


class PlanStep(BaseModel):
    """이번 계획에서 실행할 도구 호출 한 건."""

    step_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    agent: Literal["requirement", "research", "evaluation"] = "research"
    # 각 인자는 고정된 JSON 값이거나 실행 시 채울 앞 단계의 결과 참조다.
    arguments: dict[str, PlanArgument] = Field(default_factory=dict)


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
    # 구조화된 허브 메타데이터를 인용할 때는 원본 URL만 사용한다.
    chunk_ids: list[str] = Field(default_factory=list)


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
    synthesis_mode: Literal["extractive_llm", "local", "fallback", "metadata_only"] = "local"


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


class State(BaseModel, validate_assignment=True):
    """사용자 요청 한 건을 처리하면서 에이전트들이 공유하는 상태."""

    user_request: UserRequest
    requirement: Requirement = Field(default_factory=Requirement)
    # 재계획할 때 새 목록을 대입하면 단계 ID와 참조 순서를 다시 검증한다.
    plan: list[PlanStep] = Field(default_factory=list)
    research: Research = Field(default_factory=Research)
    evaluations: list[Evaluation] = Field(default_factory=list)
    response: Response | None = None
    control: Control = Field(default_factory=Control)

    @field_validator("plan")
    @classmethod
    def check_plan_order(cls, steps: list[PlanStep]) -> list[PlanStep]:
        previous_ids: set[str] = set()
        for step in steps:
            if step.step_id in previous_ids:
                raise ValueError(f"계획에 단계 ID '{step.step_id}'가 중복됩니다.")
            for name, argument in step.arguments.items():
                if isinstance(argument, StepResultRef) and argument.from_step not in previous_ids:
                    raise ValueError(
                        f"'{step.step_id}'의 '{name}' 인자가 참조한 "
                        f"'{argument.from_step}' 단계가 앞에 없습니다."
                    )
            previous_ids.add(step.step_id)
        return steps
