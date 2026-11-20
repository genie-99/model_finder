"""실제 그래프와 평가기를 사용한다. 외부 도구의 응답만 작은 공개 형식 예제로 고정한다."""

import unittest
from collections import Counter

from langchain_core.tools import ToolException

from model_finder.agents.workflow import run_turn
from model_finder.schemas import Hardware, State, UserRequest
from model_finder.tools.hardware import estimate_runtime_fit

ASR = "automatic-speech-recognition"


class Catalog:
    def __init__(self):
        self.ids = ["sample/asr-small", "sample/asr-large"]
        self.models = {mid: {"model_id": mid, "task_type": ASR, "revision": "abc",
                             "source_url": "https://example.org/" + mid} for mid in self.ids}
        self.tags = ["ko"]
        self.peak = None
        self.fault = None
        self.calls = Counter()
        self.tools = {n: getattr(self, n) for n in ("search_models", "get_model_details", "search_papers",
                      "ingest_source", "retrieve_evidence", "read_evidence_chunks")}
        self.tools["estimate_runtime_fit"] = estimate_runtime_fit
        self.index = {}

    def search_models(self, query, task_type=None, limit=2, language=None):
        self.calls["search"] += 1
        return [self.models[k] for k in self.ids[:limit]]

    def get_model_details(self, model_id, revision=None):
        self.calls["detail"] += 1
        if self.fault == "details":
            raise ToolException("HTTP 503")
        row = self.models[model_id]
        return {"candidate": row, "model_card_url": row["source_url"] + "/README.md", "metadata_url": row["source_url"],
                "parameter_count": 80000000, "parameter_count_source": "safetensors.total",
                "license": "mit", "languages": self.tags, "tags": ["safetensors"], "gated": False}

    def ingest_source(self, model_id, source_url, title, model_revision=None):
        self.index[model_id] = (source_url,title)
        return {"source_id": "src", "chunk_ids": ["passage-" + model_id], "count": 1}

    def retrieve_evidence(self, model_id, criterion_id, query, limit=2):
        if model_id not in self.index:
            return {"status":"NO_INDEX", "matches":[], "evidence":None}
        return {"status":"OK","evidence":{"model_id":model_id,"criterion_id":criterion_id,
                                          "chunk_ids":["passage-"+model_id]},"matches":[]}

    def read_evidence_chunks(self, model_id, chunk_ids):
        url, title = self.index[model_id]
        task = self.models[model_id]["task_type"].replace("-", " ")
        return [{"model_id":model_id,"chunk_id":i,"source_url":url,"title":title,
                 "text":self.peak or f"{task.capitalize()} model."} for i in chunk_ids]

    def search_papers(self, query, limit=3):
        self.calls["paper"] += 1
        return []


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.catalog = Catalog()
        self.events = []

    def turn(self, message, memory=None):
        self.events = []
        return run_turn(message, memory or {}, lambda e, p: self.events.append((e,p)),
                        tools=self.catalog.tools, use_llm=False)

    def revisions(self):
        return [p["scope"] for e,p in self.events if e == "plan.revised"]

    def test_help_and_greeting_avoid_tools(self):
        for message in ("안녕하세요", "도움말"):
            result, _ = self.turn(message)
            self.assertEqual((result["status"],result["plan"]),("completed",[]))

    def test_actual_interrupt_can_resume_from_the_saved_question(self):
        first, memory = self.turn("모델 추천해줘")
        self.assertEqual((first["status"],first["question"]["requirement_ref"]),("needs_input","task.goal"))
        second, _ = self.turn("한국어 음성 인식",memory)
        self.assertEqual(second["status"],"completed")
        self.assertTrue(any(e == "tool.response" and p["tool"] == "ask_user" for e,p in self.events))

    def test_complete_chain_resolves_real_id_and_reads_rag_documents(self):
        result, _ = self.turn("한국어 음성인식 모델 추천해줘")
        self.assertEqual(result["status"],"completed")
        self.assertEqual(set(result["response"]["ranking"]),set(self.catalog.ids))
        self.assertEqual(self.revisions(),[])
        steps = result["plan"]
        State(user_request=UserRequest(original_question="test"),plan=steps)
        first_detail = next(s for s in steps if s["tool_name"] == "get_model_details")
        self.assertEqual(first_detail["arguments"]["model_id"],{"from_step":steps[0]["step_id"],"path":[0,"model_id"]})
        self.assertTrue(any(e == "tool.request" and p["tool"] == "read_evidence_chunks" for e,p in self.events))

    def test_zero_candidates_replans_once_and_reports_no_match(self):
        self.catalog.ids = []
        result, _ = self.turn("한국어 음성인식")
        self.assertEqual(self.revisions(),["candidates"])
        self.assertEqual(self.catalog.calls["search"],2)
        self.assertEqual(result["status"],"no_match")
        self.assertEqual(result["stop_reason"],"candidate_budget_exhausted")

    def test_evidence_only_and_memory_change_preserve_scope(self):
        first, memory = self.turn("8GB GPU에서 한국어 회의 녹취를 전사할 모델을 추천해줘")
        self.assertEqual(first["status"],"partial")
        self.assertEqual((self.revisions(),self.catalog.calls["search"]),(["evidence"],1))
        self.assertTrue(any(e == "tool.reused" for e,p in self.events))
        second, later = self.turn("그중에서 4GB에서도 되는 것만 골라줘",memory)
        self.assertEqual(later["requirement"]["hardware"]["installed_memory"],4)
        self.assertEqual(later["requirement"]["language"],["한국어"])
        self.assertEqual(later["requirement"]["task"]["type"],ASR)
        self.assertEqual(self.catalog.calls["search"],1)
        self.assertEqual(self.catalog.calls["detail"],2)
        self.assertEqual(second["response"]["ranking"],[])
        self.assertEqual(second["stop_reason"],"evidence_budget_exhausted")

    def test_partial_failure_is_visible_without_aborting_a_turn(self):
        self.catalog.fault = "details"
        result, _ = self.turn("한국어 음성인식 모델 추천해줘")
        errors = [p for e,p in self.events if e == "tool.response" and p["ok"] is False]
        self.assertTrue(any(p["code"] == "HTTP_503" for p in errors))
        self.assertEqual(result["status"],"partial")
        self.assertTrue(result["response"]["limitations"])

    def test_source_question_retrieves_and_quotes_the_named_model_card(self):
        self.catalog.peak = "A limitation is that the model can hallucinate text during silence."
        message = "sample/asr-small 모델 카드에서 무음 중 환각에 대해 뭐라고 하나요?"
        result, _ = self.turn(message)
        response = result["response"]
        self.assertEqual(response["ranking"], ["sample/asr-small"])
        self.assertEqual(response["citations"][0]["chunk_ids"], ["passage-sample/asr-small"])
        self.assertIn("hallucinate", response["reasons"][0]["text"])
        self.assertEqual(self.catalog.calls["search"], 0)
        requested = [p for e, p in self.events if e == "tool.request" and p["tool"] == "retrieve_evidence"]
        self.assertIn(message, requested[0]["arguments"]["query"])

    def test_definite_rejections_trigger_new_candidates_and_reuse_prior_details(self):
        for model in self.catalog.models.values():
            model["task_type"] = "text-to-speech"
        mid = "sample/new-candidate"
        self.catalog.ids.append(mid)
        self.catalog.models[mid] = {"model_id": mid, "task_type": ASR, "source_url": "https://example.org/" + mid}
        result, _ = self.turn("한국어 음성인식 모델 추천해줘")
        self.assertEqual(self.revisions(), ["candidates"])
        self.assertEqual(result["response"]["ranking"], [mid])
        self.assertEqual(self.catalog.calls["detail"], 3)

    def test_legacy_hardware_survives_typo_migration(self):
        hw = Hardware.model_validate({"memory_architecutre":"deicated","installed_memory":8})
        self.assertEqual(hw.model_dump()["memory_architecture"],"dedicated")
