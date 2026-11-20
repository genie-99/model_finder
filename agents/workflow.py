"""FastAPI에서 호출하는 한 대화 턴. 그래프의 분기와 공개 가능한 입출력을 이벤트로 발행한다."""

from __future__ import annotations

import re
from time import monotonic
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langsmith import tracing_context

from ..config import get_settings
from ..schemas import Hardware, PendingQuestion, Requirement, Response, State, UserRequest
from ..tools.interaction import ask_user
from .evaluation import evaluate_candidates
from .grounding import answer_documents, question_hints
from .planner import Emit, Execution, preview, select_supplement
from .requirement import analyze_turn, criteria_for, next_requirement_question
from .research import ResearchAgent

class TurnFrame(TypedDict, total=False):
    state: State
    route: str


class QuestionFrame(TypedDict, total=False):
    question: dict
    reply: dict


def question_exchange(question: dict, answer: str | None = None) -> dict:
    """대기 질문은 SQLite 세션에 보관한다. 재시작 후에도 같은 질문에서 재개할 수 있다."""
    def ask(frame):
        return {"reply": ask_user.invoke(frame["question"])}

    graph = StateGraph(QuestionFrame)
    graph.add_node("ask", ask)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    app = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "clarification"}}
    interrupted = app.invoke({"question": question}, config)
    pending = interrupted["__interrupt__"][0].value
    if answer is None:
        return pending
    return app.invoke(Command(resume=answer), config)["reply"]


def uses_previous(message: str) -> bool:
    return bool(re.search(r"그\s*중|그\s*모델|그럼|거기|이어서|이전|앞(?:서|의)|아까|같은\s*조건|대신|다시|바꿔|바꾸|변경|추가|빼고|만\s*(?:다시|골라|추천|보여)|"
                          r"근거|출처|논문|왜\s*(?:이|추천|제외)|(?:언어|장비|메모리)(?:만|는|를)\s|^\s*\d+(?:\.\d+)?\s*(?:gi?b|기가)\s*[.!?]?$|[\d.]\s*(?:gi?b|기가)\s*(?:에서도?|로|만)|"
                          r"among|of (?:those|these)|instead|evidence|sources", message, re.I))


def only_previous(message: str) -> bool:
    return bool(re.search(r"그\s*중|이\s*중|(?:이전|기존|앞의)\s*후보|among|of (?:those|these)", message, re.I))


def requests_host(message: str) -> bool:
    # 서버가 돌고 있는 장비라는 명시적 지시와 조회 동사가 모두 필요하다.
    return bool(re.search(r"서버|실행\s*호스트|현재\s*호스트|이\s*서버와\s*같은\s*장비|runtime host", message, re.I)
                and re.search(r"조회|검사|측정|감지|확인|읽어|inspect|detect", message, re.I)
                and not re.search(r"(?:조회|검사|측정|확인)\s*하지\s*(?:마|말)", message))


def answer_text(response):
    if response.status == "failed":
        return "모델 정보를 조회할 수 없었습니다. 실행 로그에서 실패한 도구를 확인할 수 있어요."
    if response.status == "no_match":
        return "이번에 확인한 후보 중 필수 조건을 모두 충족하는 모델을 찾지 못했어요."
    if response.status == "partial":
        if response.ranking:
            return "확인한 근거를 바탕으로 후보를 추렸어요. 모델별로 아직 확인해야 할 조건을 함께 표시했어요."
        return "필수 조건을 충족한다고 확인된 후보가 아직 없어요. 모델별로 확인된 내용과 부족한 근거를 표시했어요."
    return f"필수 조건을 충족한 모델 {len(response.ranking)}개를 확인했어요."


class Turn:
    def __init__(self, message, memory, emit, tools, use_llm):
        self.message = message
        self.memory = memory
        self.emit = emit
        self.use_llm = use_llm
        self.pending = memory.get("pending")
        self.reuse = bool(memory.get("requirement")) and (uses_previous(message) or bool(self.pending))
        self.subset = only_previous(message)
        self.state = State(user_request=UserRequest(original_question=message))
        self.run = Execution(self.state, emit, tools)
        settings = get_settings()
        self.model_budget = settings.max_model_replans
        self.evidence_budget = settings.max_evidence_replans
        self.info: ResearchAgent
        self.question: PendingQuestion | None = None
        self.mode = "candidates"
        self.search_step = None
        self.intent = "recommend"
        self.missing: dict = {}
        self.result = {}
        self.next_memory = dict(memory)
        self.direct_id = None
        self.judged_inputs = None
        self.early_papers = False

    def frame(self, route):
        return {"state": self.state, "route": route}

    def analyze(self):
        previous = None
        clarification = None
        if self.reuse:
            previous = Requirement.model_validate(self.memory["requirement"])
        if self.pending:
            reply = question_exchange(self.pending["question"], self.message)
            clarification = {**self.pending.get("answers", {}), reply["requirement_ref"]: reply["answer"]}
            self.emit("tool.response", {"agent": "requirement", "tool": "ask_user",
                      "step_id": self.pending["step_id"], "code": "OK", "ok": True,
                      "output": {"requirement_ref": reply["requirement_ref"], "answered": True}})
            self.state.user_request = UserRequest(original_question=self.pending["original_question"],
                                                  clarification_answer=clarification)
        original = self.state.user_request.original_question
        named = re.search(r"(?<![\w/])([A-Za-z0-9_-]+/[A-Za-z0-9_.-]+)", original)
        asks_for_document = re.search(r"모델\s*카드|근거|논문|출처|한계|주의사항|model card|sources?|limitations?", original, re.I)
        if (not clarification and asks_for_document and (named or self.memory.get("details"))
                and not re.search(r"추천해|추천해줘|recommend", original, re.I)):
            self.intent = "evidence"
            self.direct_id = named[1].rstrip(".") if named else None
            req = previous or Requirement.model_validate(self.memory.get("requirement", {}))
        else:
            req, self.intent = analyze_turn(original, previous, clarification, use_llm=self.use_llm)
        self.state.requirement = req
        reasons = {"help": "서비스 사용법을 물었습니다.", "greeting": "간단한 인사로 분류했습니다.",
                   "evidence": "후보의 근거 자료를 요청했습니다.", "recommend": "작업과 제약으로 모델 후보를 평가할 요청입니다."}
        self.emit("agent.decision", {"agent": "requirement", "decision": self.intent, "method": req.analysis_mode,
                                     "reason": reasons[self.intent]})
        if self.intent in {"greeting", "help"}:
            return self.frame("answer")
        if self.intent == "evidence" and self.memory.get("details"):
            self.reuse = self.subset = True
        elif previous and previous.task.type and req.task.type != previous.task.type and not self.subset:
            self.reuse = False
        self.question = None if self.direct_id or self.intent == "evidence" and self.memory.get("details") else next_requirement_question(req)
        if self.question:
            return self.frame("clarify")
        if requests_host(self.state.user_request.original_question):
            host = self.run.call("requirement", "inspect_hardware", target="auto")
            if host:
                req.hardware = Hardware.model_validate({**host["hardware"], "source": "runtime_host"})
                req.analysis_notes.extend(host.get("warnings", []))
                req.evaluation_criteria = criteria_for(req)
        context = self.memory
        if self.reuse and self.subset and self.memory.get("last_ranking") is not None:
            ids = set(self.memory["last_ranking"])
            if self.intent == "evidence":
                ids = {self.direct_id} if self.direct_id else set(self.memory.get("details", {}))
            context = {**context, "details": {k: v for k, v in context.get("details", {}).items() if k in ids}}
        self.info = ResearchAgent(self.run, context, self.reuse)
        if self.direct_id and self.direct_id not in self.info.details:
            self.mode = "named"
        elif self.info.details or self.reuse and self.subset:
            self.mode = "previous"
        return self.frame("plan")

    def clarify(self):
        step = self.run.add("requirement", "ask_user", self.question.model_dump())
        self.state.control.pending_questions = [self.question]
        self.state.control.stop_reason = "waiting_for_user"
        self.emit("tool.request", {"agent": "requirement", "step_id": step.step_id, "tool": "ask_user",
                                   "arguments": self.question.model_dump()})
        self.next_memory.update(requirement=self.state.requirement.model_dump(mode="json"), pending={
            "question": self.question.model_dump(), "step_id": step.step_id,
            "original_question": self.state.user_request.original_question,
            "answers": self.state.user_request.clarification_answer,
        })
        self.result = {"status": "needs_input", "answer": self.question.text, "question": self.question.model_dump(),
                       "response": None}
        return self.frame("end")

    def plan(self):
        if self.mode == "candidates" and self.state.control.model_search_retries == 0:
            self.early_papers, method, reason = select_supplement(
                self.state.requirement, self.state.user_request.original_question, self.use_llm)
            self.emit("agent.decision", {"agent": "planner", "decision": "search_papers" if self.early_papers else "model_card",
                                         "method": method, "reason": reason})
            if method == "fallback":
                self.state.requirement.analysis_notes.append(reason)
        if self.mode == "named":
            self.search_step = self.run.add("research", "get_model_details", {"model_id": self.direct_id})
            tools = ["get_model_details", "ingest_source", "retrieve_evidence", "read_evidence_chunks"]
        elif self.mode == "candidates":
            self.search_step = self.info.plan_search(self.state.user_request.original_question,
                                                    retry=self.state.control.model_search_retries > 0)
            tools = ["search_models", "get_model_details", "ingest_source", "retrieve_evidence", "read_evidence_chunks"]
        elif self.mode == "evidence":
            tools = ["search_papers", "ingest_source", "retrieve_evidence", "read_evidence_chunks"]
        else:
            tools = ["retrieve_evidence", "read_evidence_chunks"]
        if self.mode != "evidence" and (self.early_papers or self.intent == "evidence" and re.search(r"논문|paper", self.message, re.I)):
            tools.insert(tools.index("retrieve_evidence"), "search_papers")
        stages = [{"agent": "research", "tools": tools}]
        if self.state.requirement.deployment.mode == "self_hosted" or self.state.requirement.hardware.source:
            stages.append({"agent": "evaluation", "tools": ["estimate_runtime_fit"]})
        self.emit("plan.selected", {"agent": "planner", "scope": self.mode, "stages": stages,
                                    "model_ids": list(self.info.details), "budget": {
                                        "candidate_replans_left": self.model_budget - self.state.control.model_search_retries,
                                        "evidence_replans_left": self.evidence_budget - self.state.control.evidence_retries}})
        return self.frame("research")

    def research(self):
        if self.mode == "named":
            targets = self.info.lookup(self.search_step)
        elif self.mode == "candidates":
            targets = self.info.search(self.search_step)
        elif self.mode == "evidence":
            targets = list(self.missing)
        else:
            targets = list(self.info.details)
            self.emit("context.reused", {"agent": "research", "model_ids": targets,
                      "requirement": self.state.requirement.model_dump(mode="json", exclude_defaults=True)})
        doc_query = None
        if self.intent == "evidence":
            doc_query = " ".join([self.message, *question_hints(self.message)])
        self.info.gather(targets, missing=self.missing if self.mode == "evidence" else None, question=doc_query,
                         papers=self.early_papers or self.mode == "evidence" or bool(doc_query and re.search(r"논문|paper", self.message, re.I)))
        return self.frame("evaluate")

    def evaluate(self):
        if self.intent == "evidence":
            response = answer_documents(self.message, self.info.chunks, self.info.details, self.use_llm)
            self.state.response = response
            self.missing = {mid: {"source_question": self.message} for mid in self.info.details if mid not in response.ranking}
            if self.missing and self.state.control.evidence_retries < self.evidence_budget:
                self.state.control.evidence_retries += 1
                return self.replan("evidence", "질문에 직접 답할 원문이 부족해 해당 후보의 추가 자료를 찾습니다.")
            self.state.control.stop_reason = "cited_passages" if response.status == "completed" else "insufficient_source_material"
            return self.frame("answer")
        self.info.estimate()
        inputs = tuple((mid, tuple(d["chunk_id"] for d in self.info.chunks.get(mid, []))) for mid in self.info.details)
        if self.judged_inputs != inputs:
            self.state.evaluations, self.state.response = evaluate_candidates(
                self.state.requirement, self.info.details, self.info.chunks, self.info.fits, use_llm=self.use_llm)
            self.judged_inputs = inputs
        assessments, response = self.state.evaluations, self.state.response
        self.emit("agent.decision", {"agent": "evaluation", "decision": response.status, "method": response.synthesis_mode,
                  "reason": answer_text(response), "model_checks": {r.model_id: {c.criterion_id: c.status for c in r.requirement_checks} for r in assessments}})
        self.missing = {row.model_id: row.missing_evidence for row in assessments if row.missing_evidence
                        and not any(check.status == "fail" for check in row.requirement_checks
                                    if check.criterion_id in self.must_ids)}
        exhausted_candidates = not self.info.details or response.status == "no_match"
        failed_auth = self.search_step and self.run.error_codes.get(self.search_step.step_id) in {"HTTP_401","HTTP_403","INVALID_ARGUMENTS"}
        if exhausted_candidates and not failed_auth and not self.subset and self.state.control.model_search_retries < self.model_budget:
            self.state.control.model_search_retries += 1
            return self.replan("candidates", "후보가 없거나 기존 후보가 필수 조건에서 탈락해 새 모델을 찾습니다.")
        if self.missing and response.status == "partial" and self.state.control.evidence_retries < self.evidence_budget:
            self.state.control.evidence_retries += 1
            return self.replan("evidence", "남은 후보의 필수 조건을 판단할 근거가 부족해 같은 후보의 자료를 더 찾습니다.")
        if not self.info.details and self.info.search_failed:
            self.state.response = Response(status="failed", limitations=["Hugging Face에서 후보 목록을 조회하지 못했습니다."])
        self.state.control.stop_reason = (
            "requirements_met" if self.state.response.status == "completed" else
            "source_unavailable" if self.state.response.status == "failed" else
            "evidence_budget_exhausted" if self.state.control.evidence_retries else
            "requested_candidate_scope" if self.subset else "candidate_budget_exhausted"
        )
        return self.frame("answer")

    @property
    def must_ids(self):
        return {c.criterion_id for c in self.state.requirement.evaluation_criteria if c.kind == "must"}

    def replan(self, scope, reason):
        self.mode = scope
        self.emit("plan.revised", {"from": "evaluation", "to": "planner", "scope": scope, "reason": reason,
                                   "model_ids": list(self.missing if scope == "evidence" else self.info.details),
                                   "missing": self.missing})
        return self.frame("plan")

    def respond(self):
        if self.intent in {"greeting", "help"}:
            self.result = {"status": "completed", "answer": "원하는 작업과 사용 환경을 알려주세요. 예를 들어 ‘8GB GPU에서 한국어 회의 녹취를 전사할 모델을 추천해줘’라고 시작할 수 있어요.",
                           "question": None, "response": None}
        else:
            response = self.state.response
            response.limitations = list(dict.fromkeys([*response.limitations, *self.state.requirement.analysis_notes,
                                                       *self.info.warnings, *self.run.errors.values()]))
            answer = answer_text(response)
            if self.intent == "evidence":
                answer = "질문에 해당하는 원문과 출처를 확인했어요." if response.ranking else "찾은 자료에서 이 질문에 답할 원문을 확인하지 못했어요."
            self.result = {"status": response.status, "answer": answer, "question": None,
                           "response": response.model_dump(mode="json")}
            if self.intent == "evidence" and self.reuse:
                self.next_memory["indexed"] = {**self.next_memory.get("indexed", {}), **self.info.indexed}
            else:
                self.next_memory = {"requirement": self.state.requirement.model_dump(mode="json"),
                                "details": self.info.details, "indexed": self.info.indexed,
                                "last_ranking": response.ranking}
        return self.frame("end")

    def snapshot(self, step):
        state = self.state
        if step == "analyze":
            return {"intent": self.intent, "requirement": state.requirement.model_dump(mode="json", exclude_defaults=True)}
        if step == "plan":
            return {"scope": self.mode, "steps": [s.model_dump(mode="json") for s in state.plan[-3:]]}
        if step == "research":
            return {"candidates": [c.model_id for c in state.research.model_candidate],
                    "evidence": [e.model_dump() for e in state.research.evidence]}
        if step == "evaluate":
            return {"evaluations": [e.model_dump() for e in state.evaluations], "status": state.response.status,
                    "ranking": state.response.ranking}
        return {"status": self.result.get("status"), "answer": self.result.get("answer"),
                "stop_reason": state.control.stop_reason}

    def inputs_for(self, step):
        if step == "analyze":
            return {"previous_task": self.memory.get("requirement", {}).get("task", {}).get("type"),
                    "pending_question": self.pending["question"]["question_id"] if self.pending else None}
        if step == "clarify":
            return self.question.model_dump()
        if step == "plan":
            return {"scope": self.mode, "criteria": [c.criterion_id for c in self.state.requirement.evaluation_criteria],
                    "missing_evidence": self.missing}
        if step == "research":
            return {"scope": self.mode, "model_ids": list(self.info.details),
                    "next_step": self.search_step.step_id if self.mode in {"candidates", "named"} else None}
        if step == "evaluate":
            return {"model_ids": list(self.info.details), "chunk_ids": {
                mid: [c["chunk_id"] for c in chunks] for mid, chunks in self.info.chunks.items()}}
        return {"status": self.state.response.status if self.state.response else self.intent,
                "ranking": self.state.response.ranking if self.state.response else []}

    def execute(self):
        graph = StateGraph(TurnFrame)
        nodes = {"analyze": ("requirement", self.analyze), "clarify": ("requirement", self.clarify),
                 "plan": ("planner", self.plan), "research": ("research", self.research),
                 "evaluate": ("evaluation", self.evaluate), "answer": ("response", self.respond)}
        def traced(step, agent, handler):
            def node(frame):
                started = monotonic()
                self.emit("step.enter", {"step": step, "agent": agent, "from": getattr(self, "last_step", "request"),
                                         "input": preview(self.inputs_for(step))})
                outcome = handler()
                self.emit("step.exit", {"step": step, "agent": agent, "to": outcome["route"],
                          "duration_ms": round((monotonic() - started) * 1000), "output": preview(self.snapshot(step))})
                self.last_step = step
                return outcome
            return node
        for step, (agent, handler) in nodes.items():
            graph.add_node(step, traced(step, agent, handler))
        graph.add_edge(START, "analyze")
        for step in nodes:
            graph.add_conditional_edges(step, lambda frame: frame["route"], {**{n: n for n in nodes}, "end": END})
        graph.compile().invoke({"state": self.state}, {"recursion_limit": 32})
        if self.result["status"] == "needs_input":
            question_exchange(self.result["question"])
        self.result["plan"] = [s.model_dump(mode="json") for s in self.state.plan]
        self.result["stop_reason"] = self.state.control.stop_reason
        self.result["evaluations"] = [e.model_dump(mode="json") for e in self.state.evaluations]
        return self.result, self.next_memory


def run_turn(message: str, memory: dict, emit: Emit, *, tools=None, use_llm=True) -> tuple[dict, dict]:
    with tracing_context(enabled=False):
        return Turn(message.strip(), memory, emit, tools, use_llm).execute()
