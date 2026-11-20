# 외부 자료와 근거 검색

도구는 `.invoke({...})`로 호출한다. 아래 결과는 2026년 11월 20일에 공개 모델과 논문으로 확인했다. 모델 검색 결과의 순위와 저장소의 최신 커밋은 이후 바뀔 수 있다.

| 도구 | 요청과 반환값 | 확인한 결과 |
| --- | --- | --- |
| `search_models` | Hugging Face `GET /api/models`. `search`, `pipeline_tag`, 언어 태그 `filter`, `limit`를 받아 다운로드 수 내림차순으로 조회한다. 각 후보에 `model_id`, `source_url`, `task_type`, `revision`을 담는다. | `automatic-speech-recognition`, `ko`, `limit=1`로 `Systran/faster-whisper-small`을 찾았다. [해당 Hugging Face 검색 요청](https://huggingface.co/api/models?pipeline_tag=automatic-speech-recognition&filter=ko&sort=downloads&direction=-1&limit=1&expand=sha&expand=pipeline_tag) |
| `get_model_details` | Hugging Face `GET /api/models/{model_id}`. 특정 버전은 `/revision/{revision}`으로 조회한다. `candidate`, `license`, `languages`, `tags`, `card_data`, `gated`, `parameter_count`, `parameter_count_source`, `model_card_url`, `model_card_page_url`, `metadata_url`, `warnings`를 반환한다. 파라미터 수는 `safetensors.total`이 있을 때 제공한다. | `openai/whisper-tiny`에서 커밋 `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`를 확인했다. 메타데이터와 README를 같은 커밋으로 다시 열 수 있다. [메타데이터](https://huggingface.co/api/models/openai/whisper-tiny/revision/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) · [모델 카드 원문](https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/README.md) |
| `search_papers` | arXiv `GET /api/query`. 검색식 `search_query`와 `max_results`로 Atom 피드를 요청한다. 각 논문의 `paper_id`, `title`, `authors`, `abstract`, `url`, `pdf_url`, `published`, `updated`, `kind`를 반환한다. | `id:2212.04356`으로 *Robust Speech Recognition via Large-Scale Weak Supervision*의 `2212.04356v1`을 찾았다. [arXiv 검색 요청](https://export.arxiv.org/api/query?search_query=id%3A2212.04356&start=0&max_results=1&sortBy=relevance&sortOrder=descending) · [논문 초록](https://arxiv.org/abs/2212.04356v1) |

## 인용이 만들어지는 과정

1. `ingest_source(model_id, source_url, title, model_revision)`가 공개 원문을 내려받아 겹치는 청크로 나눈다. 각 청크에 원문 URL, 모델 ID, 버전, 본문 위치와 내용 해시를 붙여 Chroma에 저장한다. 같은 내용의 재수집은 기존 벡터를 사용한다.
2. `retrieve_evidence(model_id, criterion_id, query, limit)`가 평가 질문을 같은 모델로 임베딩하고, 해당 후보의 활성 청크 안에서 가까운 순서로 검색한다. 응답의 `evidence.chunk_ids`는 `matches`의 본문·거리·출처와 연결된다. 해당 모델에 검색할 청크가 없으면 `status=NO_INDEX`, `evidence=null`, `matches=[]`를 반환한다.
3. `read_evidence_chunks(model_id, chunk_ids)`가 지정된 청크의 실제 본문과 출처를 요청 순서대로 읽는다. 다른 모델의 ID나 존재하지 않는 ID는 오류로 처리한다. 과거에 인용한 청크는 소스가 갱신되어도 ID로 다시 열 수 있다.

실제 검증에서는 위 Whisper Tiny 모델 카드의 청크 17개를 임시 영구 Chroma 데이터베이스에 색인했다. 설정된 API가 1,536차원 임베딩을 반환했고, 음성 인식 질문의 상위 2개 청크를 원문 URL과 함께 다시 읽었다.

## 조회 범위와 설정

- 모델과 논문 검색은 한 번에 각각 1~20건을 요청한다. 공개 모델의 목록과 메타데이터는 익명 조회를 지원한다. Hugging Face는 계정과 요청 유형별로 한도를 적용하며 한도를 넘으면 HTTP 429를 반환한다. [Hugging Face Hub 호출 한도](https://huggingface.co/docs/hub/rate-limits)
- arXiv 도구는 한 프로세스에서 연결을 하나씩 사용하고, 요청 시작 시점 사이에 3초 이상 간격을 둔다. arXiv가 운영하는 레거시 API의 사용 한도는 같은 운영자가 사용하는 장비 전체에 적용된다. [arXiv API 이용 조건](https://info.arxiv.org/help/api/tou.html#rate-limits)
- 프로젝트의 기본 원문 다운로드 한도는 문서당 8 MiB이고, Hugging Face와 arXiv의 검색 메타데이터 응답은 최대 2 MiB까지 읽는다. 기본 청크 길이는 1,400자, 겹침은 180자, 문서당 최대 청크 수는 192개다. 텍스트가 없는 스캔 PDF는 OCR이 필요하다는 오류를 반환한다.
- 근거 검색 한 번에 최대 100개 청크를 요청할 수 있다. 원문 재확인은 최대 1,000개 ID를 받는다. Chroma의 벡터 거리는 질의와 청크 사이의 거리이며, 추천 점수와 근거의 신뢰도는 별도로 평가한다. [Chroma 검색과 원문 조회](https://docs.trychroma.com/docs/querying-collections/query-and-get)

API 임베딩에 필요한 설정이 비어 있으면 해당 환경 변수 이름을 알려 준다. 원문 서버와 임베딩 API가 HTTP 오류를 반환하면 어느 작업에서 어떤 상태 코드를 받았는지 표시한다.
