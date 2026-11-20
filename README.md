# AI 다나와 · model_finder

한국어로 작업과 사용 환경을 입력하면 Hugging Face 모델을 찾고, 모델 카드와 arXiv 자료를 검색해 모델별 추천·제외·판단 보류 사유를 보여주는 FastAPI 앱이다. 선택한 모델은 장비와 시간을 정해 테스트 일정으로 저장할 수 있다.

처음 코드를 읽을 때는 검색 결과의 모델 ID 하나가 다음 도구로 전달되는 과정을 실제 로그에서 따라가 볼 수 있다. [프로젝트 기여와 첫 실습](docs/learning-guide.md)

## 실행

Python 3.12로 검증했다. 프로젝트 디렉터리에서 다음을 실행한다.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp -n .env.example .env
.venv/bin/python -m uvicorn model_finder.main:app --app-dir .. --host 127.0.0.1 --port 8000
```

Windows PowerShell에서는 다음 명령을 사용한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m uvicorn model_finder.main:app --app-dir .. --host 127.0.0.1 --port 8000
```

브라우저에서 [모델 추천 화면](http://127.0.0.1:8000/)을 연다. 실행 중인 서버의 [API 문서](http://127.0.0.1:8000/docs)와 [도구 명세](http://127.0.0.1:8000/api/tools)도 확인할 수 있다.

## 설정

| 설정 | 용도 |
| --- | --- |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | 자유 형식의 요구사항 분석, 복합 조건의 보조 도구 선택, 근거 원문에 기반한 답변 생성. SSAFY GMS에서 발급받은 키와 사용 가능한 모델명을 입력한다. |
| `EMBEDDING_MODE=api` | `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`로 OpenAI 호환 임베딩을 호출한다. 예제는 GMS API 주소를 사용한다. |
| `EMBEDDING_MODE=local` | 로컬 임베딩을 쓰려면 `EMBEDDING_MODEL`을 비워 두거나 Sentence Transformers 모델 ID를 지정한다. 처음에는 해당 모델을 다운로드한다. |
| `HF_TOKEN` | Hugging Face 공개 정보는 익명 조회할 수 있다. 필요할 때 계정에서 읽기 토큰을 발급해 입력한다. |
| `CHROMA_PATH`, `CHROMA_COLLECTION` | 기본 위치는 `data/chroma`이다. 임베딩 모델·설정이 같은 영구 색인을 재사용한다. |
| `MODEL_FINDER_DB` | SQLite 서비스 DB 경로를 바꾸는 서버 환경변수. 기본 경로는 `.data/model_finder.sqlite3`이다. |
| `MAX_MODEL_REPLANS`, `MAX_EVIDENCE_REPLANS` | 최초 조사 후 후보 재탐색과 근거 보강 상한. 각각 기본 1회이고 0~3을 지정할 수 있다. |

GMS 접속 주소는 API 기본 경로 또는 예제의 전체 엔드포인트로 입력할 수 있다. 프로젝트의 실행 로그는 로컬 SQLite에 남는다. [SSAFY GMS](https://gms.ssafy.io/web/) · [Hugging Face 토큰](https://huggingface.co/docs/hub/security-tokens)

## 사용 예

1. **“모델 추천해줘”**라고 입력하면 Requirement Agent가 필요한 작업을 묻는다. 같은 대화에서 **“8GB GPU에서 한국어 회의 녹취를 전사하고 싶어”**라고 답한다.
2. 추천 카드에서 확인된 조건, 미확인 조건, 제외 사유와 출처를 살펴본다. **“그중에서 4GB에서도 되는 것만 골라줘”**라고 하면 앞선 후보와 작업·언어를 유지한 채 메모리 조건을 바꿔 평가한다. 문서로 입증된 후보가 없으면 순위가 비어 있을 수 있다.
3. **“openai/whisper-base 모델 카드에 나온 환각의 한계와 출처를 보여줘”**처럼 자료 자체를 물으면 모델 ID로 문서를 조회하고 실제 원문과 출처를 돌려준다.
4. 원하는 후보에서 **테스트 일정에 추가**를 누르고 장비와 시작·종료 일시를 입력한다. 같은 브라우저에서 새 대화를 열어도 내 일정을 함께 조회할 수 있다. 다른 대화에서 만든 일정과 시간이 겹쳐도 양쪽 일정을 저장하고 충돌을 알려준다. 시간은 한국 시간으로 표시한다.
5. **실행 로그**에서 이벤트를 펼치면 담당 에이전트, 도구 인자·반환값, 재계획 이유, 소요 시간을 볼 수 있다. 최근 대화에서 이전 답변과 일정을 다시 연다.

## 실행 구조

| 단계 | 입력과 결과 |
| --- | --- |
| Requirement Agent | 새 발화, 이전 요구사항, 추가 답변 → 작업 유형·언어·배포·장비·필수/선호 조건. 작업이 비면 `ask_user`가 중단하고 다음 요청에서 재개한다. |
| Planner | 조건과 이전 결과 → 담당 에이전트, 예정 도구 순서와 실행 가능한 `PlanStep`. `from_step`과 `path`가 앞 단계의 반환값을 다음 도구 인자로 연결한다. |
| Research Agent | 후보 ID → 상세 메타데이터와 버전이 고정된 모델 카드. 자료를 분할·임베딩한 뒤 평가 질문으로 Chroma를 검색하고 선택된 청크를 읽는다. |
| Evaluation Agent | 후보의 메타데이터·원문·메모리 계산 → 조건별 `pass/fail/unknown`, 후보 순위, 근거와 한계. 실제 근거 범위에서만 답한다. |
| 재계획 | 후보가 없거나 필수 조건에서 모두 탈락하면 새 후보를 찾는다. 후보가 있는데 판단할 자료가 부족하면 그 후보들의 근거만 보강한다. 같은 입력의 성공한 도구 결과를 재사용하고 자료가 갱신된 색인은 다시 검색한다. |
| Response · Logging | 결과와 출처를 응답한다. 독립된 로깅 구독자가 세션·실행 ID별 이벤트를 저장한다. 대기 질문·후보·추천 결과를 세션에 보존해 서버 재시작 후에도 후속 대화를 이어간다. |

사용자가 제공한 장비 정보를 우선한다. `inspect_hardware`는 서버 장비를 조회해 달라는 요청에만 실행한다. 가중치 저장량의 하한은 `파라미터 수 × 비트 수 / 8 / 2³⁰` GiB다. 4GB 안에 가중치를 담을 수 있어도 추론 시 최대 메모리를 확인할 자료가 부족하면 판정을 보류한다.

## 구현과 검증

- `main.py`는 FastAPI 진입점, `schemas.py`는 에이전트 사이의 계약이다.
- `agents/workflow.py`가 LangGraph 분기를 구성한다. `agents/planner.py`, `agents/research.py`, `agents/requirement.py`, `agents/evaluation.py`, `agents/grounding.py`가 계획, 조사, 조건 추출, 평가, 원문 질문을 담당한다.
- `tools/`에서 모델, 논문, 임베딩, Chroma, 장비 도구를 관리한다. `event.py`, `agents/logger.py`, `storage.py`가 실행 이벤트와 저장을 담당한다. 브라우저 클라이언트는 `web/`에 있다.
- 회귀 테스트는 `PYTHONPATH=.. .venv/bin/python -m unittest discover -s tests -v`로 실행한다. 원격 API를 재현하는 테스트와 실제 로컬 Chroma 색인을 사용하는 테스트를 포함한다.
- 과제 기능별 구현·검증 위치는 [요구사항과 검증](docs/verification.md), 공개 API 실측과 이용 조건은 [외부 도구](docs/external-tools.md)에서 확인할 수 있다.
