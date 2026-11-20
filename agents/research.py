"""후보 탐색과 특정 후보의 근거 보강 경로. 두 경로 모두 같은 도구 실행 기록을 쓴다."""

from __future__ import annotations

import re

from ..schemas import EvidenceReference, ModelCandidate, PlanStep
from .planner import Execution, ref

LANGUAGE_TAGS = {"한국어": "ko", "영어": "en", "일본어": "ja", "중국어": "zh",
                 "프랑스어": "fr", "독일어": "de", "스페인어": "es", "korean": "ko", "english": "en"}
SEARCH_HINTS = {
    "task": "intended uses pipeline tasks limitations",
    "language": "supported languages multilingual language coverage",
    "memory": "hardware requirements GPU VRAM inference precision batch size memory usage",
    "deployment": "inference usage local installation hosted API availability",
    "commercial_use": "license commercial use restrictions",
    "license": "license open weights model access terms",
}
BATCH_SIZE = 2


def paper_query(model_id, details):
    tags = details.get("tags") or []
    references = [tag.split(":", 1)[1] for tag in tags if re.fullmatch(r"arxiv:\d{4}\.\d{4,5}(v\d+)?", tag)]
    if references:
        return " OR ".join(f"id:{identifier}" for identifier in references[:3]), set(references[:3])
    name = model_id.rsplit("/", 1)[-1]
    safe_name = re.sub(r"[^\w. -]", " ", name)
    return f'ti:"{safe_name}"', set()


def linked_paper(paper, model_id, identifiers):
    paper_id = re.sub(r"v\d+$", "", paper["paper_id"])
    if any(re.sub(r"v\d+$", "", item) == paper_id for item in identifiers):
        return True
    normalize = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.casefold()))
    name = normalize(model_id.rsplit("/", 1)[-1])
    return len(name) >= 4 and f" {name} " in f" {normalize(paper['title'])} "


class ResearchAgent:
    def __init__(self, runner: Execution, memory: dict, reuse: bool):
        self.run = runner
        self.state = runner.state
        self.details = dict(memory.get("details", {})) if reuse else {}
        self.chunks: dict[str, list[dict]] = {}
        self.indexed = dict(memory.get("indexed", {})) if reuse else {}
        self.fits: dict[str, dict] = {}
        self.seen = set(self.details)
        self.new_ids: list[str] = []
        self.planned_details: dict[int, PlanStep] = {}
        self.warnings: list[str] = []
        self.search_failed = False
        for model_id, detail in self.details.items():
            if detail.get("candidate"):
                self.state.research.model_candidate.append(ModelCandidate.model_validate(detail["candidate"]))

    def plan_search(self, message, *, retry=False):
        requirement = self.state.requirement
        # Hub의 search는 문장 검색이 아니라 저장소 이름 검색이다.
        named = re.search(r"(?<![\w/])([A-Za-z0-9_-]+/[A-Za-z0-9_.-]+)", message)
        query = named[1].rstrip(".") if named else ""
        if not query and not requirement.task.type:
            query = (requirement.task.goal or "").strip()[:100]
        args = {"query": query, "task_type": requirement.task.type,
                "limit": BATCH_SIZE * (self.state.control.model_search_retries + 1)}
        if requirement.language and not retry:
            language = requirement.language[0].casefold()
            tag = LANGUAGE_TAGS.get(language) or (language if re.fullmatch("[a-z]{2}", language) else None)
            if tag:
                args["language"] = tag
        search = self.run.add("research", "search_models", args)
        self.planned_details = {}
        if not retry:
            for idx in range(BATCH_SIZE):
                self.planned_details[idx] = self.run.add("research", "get_model_details", {
                    "model_id": ref(search.step_id, idx, "model_id"),
                    "revision": ref(search.step_id, idx, "revision"),
                })
        return search

    def search(self, step: PlanStep):
        self.state.research.search_status = "searching"
        hits = self.run.execute(step)
        self.search_failed = hits is None
        self.new_ids = []
        if hits is not None:
            hits = [ModelCandidate.model_validate(item).model_dump(mode="json") for item in hits]
            self.run.outputs[step.step_id] = hits
        for index, item in enumerate(hits or []):
            candidate = ModelCandidate.model_validate(item)
            if candidate.model_id in self.seen:
                continue
            self.seen.add(candidate.model_id)
            planned = self.planned_details.get(index)
            detail = self.run.execute(planned) if planned else self.run.call(
                "research", "get_model_details", model_id=ref(step.step_id, index, "model_id"), revision=item.get("revision"))
            if detail is None:
                detail = {"candidate": item, "metadata_url": item.get("source_url"),
                          "warnings": ["검색 목록의 메타데이터만 확인했습니다."]}
            # 원본 cardData의 위젯/평가지표 전체는 세션 메모리에 복제할 필요가 없다.
            self.details[candidate.model_id] = {k: v for k, v in detail.items() if k != "card_data"}
            self.state.research.model_candidate.append(candidate)
            self.new_ids.append(candidate.model_id)
            if len(self.new_ids) == BATCH_SIZE:
                break
        for index, planned in self.planned_details.items():
            if index >= len(hits or []):
                self.run.execute(planned)  # 참조할 후보가 없으면 tool.skipped 기록만 남긴다.
        return self.new_ids

    def lookup(self, step):
        result = self.run.execute(step)
        if not result:
            self.search_failed = True
            # 명시한 저장소는 과거에 색인해 둔 자료가 있을 수 있다.
            candidate = ModelCandidate(model_id=step.arguments["model_id"])
            result = {"candidate": candidate.model_dump(mode="json")}
        else:
            candidate = ModelCandidate.model_validate(result["candidate"])
        self.details[candidate.model_id] = {k: v for k, v in result.items() if k != "card_data"}
        self.state.research.model_candidate.append(candidate)
        return [candidate.model_id]

    def index(self, model_id, url, title, *, revision=None):
        if not url or url in self.indexed.get(model_id, []):
            return
        result = self.run.call("research", "ingest_source", model_id=model_id, source_url=url,
                               title=title, model_revision=revision)
        if result and result.get("count", 0) > 0:
            self.indexed[model_id] = [*self.indexed.get(model_id, []), url]

    def supplement(self, model_id):
        query, identifiers = paper_query(model_id, self.details[model_id])
        papers = self.run.call("research", "search_papers", query=query, limit=3)
        for paper in papers or []:
            if linked_paper(paper, model_id, identifiers):
                self.index(model_id, paper["url"], paper["title"])
                return
        self.warnings.append(f"{model_id}에 연결해 인용할 추가 논문을 확보하지 못했습니다.")

    def gather(self, model_ids, *, missing=None, papers=False, question=None):
        requirement = self.state.requirement
        for model_id in model_ids:
            detail = self.details[model_id]
            candidate = detail["candidate"]
            self.index(model_id, detail.get("model_card_url"), f"{model_id} 모델 카드",
                       revision=candidate.get("revision"))
            if papers:
                self.supplement(model_id)
            selected: dict[str, list[str]] = {}
            queries = {c.criterion_id: f"{c.question} {SEARCH_HINTS.get(c.criterion_id, '')} {' '.join(requirement.language)}".strip()
                       for c in requirement.evaluation_criteria}
            if question:
                queries = {"source_question": question}
            for cid, query in queries.items():
                if missing is not None and cid not in missing.get(model_id, {}):
                    continue
                result = self.run.call("research", "retrieve_evidence", model_id=model_id,
                                       criterion_id=cid, query=query, limit=6 if question else 2)
                if not result or not result.get("evidence"):
                    if result and result.get("status") == "NO_INDEX":
                        self.indexed.pop(model_id, None)
                        self.warnings.append(f"{model_id}의 검색 가능한 문서 색인이 없습니다.")
                    continue
                reference = EvidenceReference.model_validate(result["evidence"])
                if reference.model_id != model_id or reference.criterion_id != cid:
                    continue
                self.state.research.evidence = [
                    item for item in self.state.research.evidence
                    if (item.model_id, item.criterion_id) != (model_id, cid)
                ] + [reference]
                for chunk_id in reference.chunk_ids:
                    selected.setdefault(chunk_id, []).append(cid)
            if selected:
                chunks = self.run.call("research", "read_evidence_chunks", model_id=model_id, chunk_ids=list(selected))
                retained = {item["chunk_id"]: item for item in self.chunks.get(model_id, [])}
                for item in chunks or []:
                    if item.get("model_id") == model_id and item["chunk_id"] in selected:
                        previous = retained.get(item["chunk_id"], {}).get("criterion_ids", [])
                        retained[item["chunk_id"]] = {**item, "criterion_ids": list(dict.fromkeys([*previous, *selected[item["chunk_id"]]]))}
                self.chunks[model_id] = list(retained.values())
        self.state.research.search_status = "partial" if self.run.errors or self.warnings else "completed"

    def estimate(self):
        req = self.state.requirement
        if req.deployment.mode != "self_hosted" and not req.hardware.model_dump(exclude_none=True):
            return
        precision = re.search(r"(?:int|fp|bf|float)(4|8|16|32)\b|\b(4|8|16|32)[- ]?(?:bit|비트)",
                              " ".join([req.task.goal or "", *(c.decision_rule for c in req.evaluation_criteria)]), re.I)
        bits = int(precision[1] or precision[2]) if precision else 16
        for model_id, detail in self.details.items():
            if model_id not in self.fits:
                self.fits[model_id] = self.run.call(
                    "evaluation", "estimate_runtime_fit", parameter_count=detail.get("parameter_count"),
                    hardware=req.hardware.model_dump(exclude_none=True), deployment_mode=req.deployment.mode, bits_per_parameter=bits,
                ) or {}
