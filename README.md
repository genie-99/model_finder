# model_finder

사용자 요구사항과 하드웨어 환경을 바탕으로 AI 모델 추천을 지원하기 위한 Python 프로젝트입니다.

현재 요구사항·모델 후보·평가 결과를 표현하는 데이터 스키마와 모델 검색, 하드웨어 조회, 가중치 메모리 추정, 사용자 추가 질문 도구를 개발하고 있습니다.

- `schemas.py`: 요구사항, 하드웨어, 검색 근거, 평가 결과 및 응답 데이터 모델
- `tools/hardware.py`: 실행 호스트의 메모리 조회와 모델 가중치 메모리 추정
- `tools/interaction.py`: LangGraph의 실행 중단 기능을 활용한 추가 질문
- `tools/models.py`: Hugging Face 모델 후보 검색과 메타데이터 조회
- `tools/papers.py`: 논문 검색 도구
- `tools/evidence.py`: 자료 수집과 근거 검색 도구
- `requirements.txt`: Python 의존성 목록

Windows PowerShell에서 개발 환경을 준비하는 방법입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

시스템 메모리 조회 기능에는 `psutil`이 별도로 필요합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install psutil
```

NVIDIA GPU 메모리 조회에는 실행 환경에서 `nvidia-smi`를 사용할 수 있어야 합니다. 메모리 추정값은 가중치 저장량의 이론적 하한이며, 실제 모델 실행 가능성을 보장하지 않습니다.

현재 전체 서비스를 실행하는 진입점은 아직 구성되지 않았습니다. 필요한 환경 변수는 로컬 `.env`에 설정하며, `.venv`, `.env`, Python 캐시는 Git에 포함하지 않습니다.
