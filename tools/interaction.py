from langchain_core.tools import ToolException, tool
from langgraph.types import interrupt

from ..schemas import PendingQuestion


@tool
def ask_user(
    question_id: str,
    text: str,
    requirement_ref: str,
) -> dict:
    """확인되지 않은 요구사항을 사용자에게 묻고 답변을 반환한다.

    Args:
        question_id: 질문을 식별하는 ID.
        text: 사용자에게 보여줄 질문.
        requirement_ref: 확인할 Requirement 내부 경로.
    """
    if not all(value.strip() for value in (question_id, text, requirement_ref)):
        raise ToolException("질문 ID, 질문 문장, 요구사항 경로를 모두 입력해야 합니다.")

    question = PendingQuestion(
        question_id=question_id.strip(),
        text=text.strip(),
        requirement_ref=requirement_ref.strip(),
    )

    payload = question.model_dump()

    # 사용자 답변을 기다린다.
    # 빈 답변이나 잘못된 타입을 받으면 다시 질문한다.
    while True:
        answer = interrupt(payload)

        if isinstance(answer, str) and answer.strip():
            break

        payload = {
            **question.model_dump(),
            "validation_error": (
                "답변을 비어 있지 않은 문자열로 입력해 주세요."
            ),
        }

    return {
        "question_id": question.question_id,
        "requirement_ref": question.requirement_ref,
        "answer": answer.strip(),
    }