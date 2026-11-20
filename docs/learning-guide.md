# AI 다나와에서 맡은 일과 코드 학습 순서

## 지금 설명할 수 있는 기여

- **요구사항을 구체화했다.** 추천 모델의 이름뿐 아니라 어느 에이전트가 어떤 도구를 불렀고 어떤 값을 돌려받았는지 이벤트 한 줄씩 확인하고 싶다는 요구를 제시했다. 모델 카드와 논문에서 근거를 찾는 RAG를 구현 범위에 포함했다.
- **재계획 기준을 검토했다.** 후보가 부족하면 모델을 다시 찾고, 후보가 있는데 판단할 근거가 부족하면 같은 후보의 자료를 더 찾도록 흐름을 검토했다. Planner가 정하는 일과 개별 에이전트가 실행 시점에 정하는 일이 무엇인지 짚었다.
- **기존 코드 위에서 AI와 함께 완성본을 만들었다.** 통합 전 커밋에는 `Requirement`, `Research`, `Evaluation` 등 데이터 구조와 모델·논문·근거 조회 도구가 있었다. Codex가 이 기반을 LangGraph와 FastAPI로 연결하고, Chroma 근거 검색, 실행 로그, 일정 관리, 화면과 테스트를 구현·보완했다. [통합 전 코드](https://github.com/genie-99/model_finder/tree/09d4209185964081959f9ff8f2200e60bd49cdd6) · [앱 통합 커밋](https://github.com/genie-99/model_finder/commit/2ac66c5ad0146d1496bf33aadb30868f82f12315)

발표할 때는 이렇게 설명할 수 있다.

> 저는 사용자 조건에 맞는 모델을 찾는 서비스를 기획하면서, 후보를 다시 찾는 경우와 같은 후보의 근거만 보강하는 경우를 나누는 설계를 검토했습니다. 또 추천 과정을 따라갈 수 있도록 에이전트별 도구 입력과 반환값을 로그에 남기는 요구사항을 정했습니다. 기존 스키마와 도구를 실제 서비스로 연결하는 구현과 검증에는 Codex의 도움을 받았습니다.

## 첫 실습 · 검색 결과 하나가 다음 도구로 가는 과정

**질문은 “계획을 짤 때 모델 이름을 아직 모르는데 상세 조회는 어떤 이름으로 실행할까?” 하나다.** 저장된 공개 실행 로그로 확인할 수 있다. [8GB GPU 한국어 회의 녹취 요청 로그](examples/asr-8gb.jsonl)

| 로그에서 찾을 이벤트 | 실제로 기록된 값 | 읽는 방법 |
| --- | --- | --- |
| `step.exit`에서 `step`이 `plan`인 첫 줄 | `s2`의 `model_id` 인자가 `{"from_step":"s1","path":[0,"model_id"]}` | 상세 조회에는 앞선 검색 결과의 첫 번째 항목에서 모델 ID를 꺼내 쓰겠다는 계획이다. |
| `search_models`의 `tool.response` | `output[0].model_id`가 `Systran/faster-whisper-small` | 검색 도구를 실행하면서 비로소 모델 이름을 알게 됐다. |
| 첫 `get_model_details`의 `tool.request` | `arguments.model_id`가 `Systran/faster-whisper-small` | 실행기가 참조를 실제 값으로 바꿔 Research Agent의 다음 도구에 넘겼다. |

직접 해볼 일은 `s3`가 어떤 모델을 조회할지 먼저 적고, 두 번째 상세 조회 로그를 열어 맞춰보는 것이다. 그다음 `StepResultRef`와 `Execution.execute()`를 열면 방금 손으로 한 일을 코드가 어디서 하는지 찾을 수 있다. [스키마](../schemas.py) · [실행기](../agents/planner.py)

## 그다음 공부 순서

| 순서 | 직접 확인할 질문 | 읽을 곳 |
| --- | --- | --- |
| 1. 요청과 상태 | “모델 추천해줘”에 작업이 빠지면 어떤 질문을 반환할까? | [요구사항 분석](../agents/requirement.py) · [추가 질문 테스트](../tests/test_requirement_question.py) |
| 2. 평가와 재계획 | 후보가 0개일 때와 모델은 있지만 4GB 추론 근거가 없을 때, `plan.revised`의 `scope`가 어떻게 달라질까? | [그래프의 evaluate·replan](../agents/workflow.py) · [두 분기를 재현하는 테스트](../tests/test_workflow.py) |
| 3. RAG와 인용 | 모델 카드에서 찾은 문장 하나를 어떤 `chunk_id`와 출처 URL로 다시 읽을 수 있을까? | [근거 도구](../tools/evidence.py) · [원문 답변 생성](../agents/grounding.py) |
| 4. 대화 맥락 | 8GB를 4GB로 바꿨을 때 어떤 조건이 유지되고, 어느 도구 호출이 생략됐을까? | [4GB 후속 요청 로그](examples/followup-4gb.jsonl) · [세션 저장소](../storage.py) |
| 5. 일정 관리 | 추천이 끝난 뒤 사용자가 선택한 모델·장비·시간은 어디에 저장될까? | [일정 API](../main.py) · [겹치는 시간의 저장 테스트](../tests/test_service.py) |

테스트 일정은 추천 결과를 받은 뒤 선택하는 별도 기능이다. 과제의 ‘사용자가 계획을 저장하고 다시 관리하는 기능’을 모델 사용 일정으로 구현했다. 추천 원리를 공부할 때는 후보와 근거가 응답에 도달하는 과정부터 따라가면 된다.
