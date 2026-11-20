import json
import unittest
from unittest.mock import patch

import httpx
from langchain_openai import ChatOpenAI
from model_finder.agents import requirement as analysis
from model_finder.config import Settings
from model_finder.schemas import EvaluationCriterion, Hardware, Requirement, Task, UserRequest


ASR = "automatic-speech-recognition"


def model(model_id, task=ASR, languages=("ko",), license_id="mit"):
    url = f"https://huggingface.co/{model_id}"
    return {
        "candidate": {"model_id": model_id, "task_type": task, "source_url": url},
        "metadata_url": url.replace(".co/", ".co/api/models/"),
        "model_card_url": url + "/resolve/main/README.md",
        "model_card_page_url": url + "/blob/main/README.md",
        "parameter_count": 100_000_000,
        "parameter_count_source": "safetensors.total",
        "license": license_id,
        "languages": list(languages),
        "tags": ["safetensors"],
    }


def passage(model_id, chunk_id, text):
    return {
        "model_id": model_id,
        "chunk_id": chunk_id,
        "text": text,
        "title": model_id + " model card",
        "source_url": model(model_id)["model_card_url"],
    }


def completion_client(test, make_arguments):
    """대화 완성 API의 경계에서만 외부 서비스를 대체한다."""
    def complete(request):
        body = json.loads(request.content)
        schema = body["tools"][0]["function"]["name"]
        arguments = make_arguments(json.loads(body["messages"][-1]["content"]))
        return httpx.Response(200, json={
            "id": "test-chat", "object": "chat.completion", "created": 1, "model": "fixture",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{"id": "test-call", "type": "function",
                "function": {"name": schema, "arguments": json.dumps(arguments)}}],
            }}],
        })
    client = test.enterContext(httpx.Client(transport=httpx.MockTransport(complete)))
    return ChatOpenAI(model="fixture", api_key="offline-fixture", base_url="https://example.invalid/v1",
                      http_client=client, max_retries=0, use_responses_api=False)


class RequirementsTest(unittest.TestCase):
    def test_gpu_refinement_preserves_work_and_known_language(self):
        first, intent = analysis.analyze_turn("GPU 8GB에서 돌릴 한국어 음성 인식 모델 추천해줘", None)
        revised, _ = analysis.analyze_turn("그중 4GB에서도 되는 것만", first)
        self.assertEqual(intent, "recommend")
        self.assertEqual(first.hardware.installed_memory, 8.0)
        self.assertEqual(revised.hardware.installed_memory, 4.0)
        self.assertIsNone(revised.hardware.available_memory)
        self.assertEqual(revised.hardware.memory_architecture, "dedicated")
        self.assertEqual(revised.hardware.source, "user")
        self.assertEqual(revised.task, first.task)
        self.assertEqual(revised.task.type, ASR)
        self.assertEqual(revised.language, ["한국어"])
        self.assertEqual(revised.deployment.mode, "self_hosted")
        self.assertTrue({"task", "language", "memory"} <= {c.criterion_id for c in revised.evaluation_criteria})

    def test_greetings_evidence_and_missing_goal(self):
        with patch.object(analysis, "_load_model", side_effect=AssertionError("unexpected network")):
            self.assertEqual(analysis.analyze_turn("안녕하세요!", None)[1], "greeting")
            self.assertEqual(analysis.analyze_turn("도움말", None)[1], "help")
            req, _ = analysis.analyze_turn("모델 추천해줘", None)
            self.assertEqual(analysis.next_requirement_question(req).requirement_ref, "task.goal")
            previous = Requirement(task=Task(goal="transcribe", type=ASR))
            same, intent = analysis.analyze_turn("아까 말한 모델의 근거와 출처를 보여줘", previous)
            self.assertEqual((same, intent), (previous, "evidence"))
            self.assertEqual(analysis.analyze_turn("그 모델 카드에서 4GB 실측 근거를 뭐라고 했어?", previous)[1], "evidence")

    def test_clarification_and_target_language_take_precedence(self):
        with patch.object(analysis, "get_settings", return_value=Settings()):
            req = analysis.analyze_requirement(UserRequest(
                original_question="영어 모델 추천해줘",
                clarification_answer={"task.goal": "회의록을 세 문장으로 요약", "language": "한국어"},
            ))
        self.assertEqual(req.language, ["한국어"])
        self.assertEqual(req.task.type, "summarization")
        self.assertIn("세 문장", req.task.goal)
        request, _ = analysis.analyze_turn("음성 인식 모델 추천해줘", None, use_llm=False)
        self.assertEqual(request.language, [])

    def test_license_streaming_and_external_data_policy(self):
        req, _ = analysis.analyze_turn(
            "외부 전송 없이 상업용으로 쓸 MIT 라이선스 한국어 실시간 음성인식 모델", None, use_llm=False
        )
        self.assertTrue(req.deployment.commercial_use)
        self.assertFalse(req.deployment.allow_external_data_transfer)
        self.assertTrue({"commercial_use", "license", "privacy", "realtime"} <=
                        {c.criterion_id for c in req.evaluation_criteria})

    def test_native_extractor_supplies_freeform_target_and_custom_criteria(self):
        question = "병원 PDF 문서에서 제품명을 뽑아 목록으로 보고 싶어요"
        def extract(payload):
            if payload["message"] != question:
                return {}
            return {"task": {"type": "token-classification", "goal": "문서에서 제품명 추출", "domain": "병원"}, "language":["한국어"],
                    "input_spec": {"formats": ["PDF"]}, "evaluation_criteria": [{
                        "criterion_id": "product_names", "requirement_ref": "task.domain", "kind": "must",
                        "question": "제품명 추출을 지원하나요?", "decision_rule": "제품명 추출에 관한 모델별 문서가 있다.",
                    }]}
        with patch.object(analysis, "_load_model", return_value=completion_client(self, extract)):
            req, _ = analysis.analyze_turn(question, None)
        self.assertEqual(req.task.type, "token-classification")
        self.assertEqual(req.language, [])
        self.assertEqual(req.input_spec.formats, ["PDF"])
        self.assertIn("product_names", [c.criterion_id for c in req.evaluation_criteria])
        self.assertEqual(req.analysis_mode, "llm")

    def test_offline_format_and_new_hardware_conditions_are_explicit(self):
        req, _ = analysis.analyze_turn("한국어 WAV 음성인식 결과를 JSON으로 출력하는 모델", None, use_llm=False)
        self.assertIn("WAV", req.input_spec.formats)
        self.assertIn("JSON", req.output_spec.formats)
        self.assertTrue({"input_format", "output_format"} <= {c.criterion_id for c in req.evaluation_criteria})

    def test_system_ram_cannot_replace_a_gpu_budget(self):
        req, _ = analysis.analyze_turn("GPU VRAM 8GB, 시스템 RAM 32GB에서 한국어 음성인식", None, use_llm=False)
        self.assertEqual((req.hardware.memory_architecture, req.hardware.installed_memory), ("dedicated", 8))


class EvidenceJudgmentTest(unittest.TestCase):
    def judge(self, *args):
        from model_finder.agents.evaluation import evaluate_candidates
        return evaluate_candidates(*args, use_llm=False)

    def test_measured_peak_and_small_weight_estimate_have_different_verdicts(self):
        req, _ = analysis.analyze_turn("한국어 음성인식 GPU 4GB에서 되는 것만", None, use_llm=False)
        measured, estimated, too_large = "org/tested", "org/estimated", "org/large"
        cards = {
            measured: [passage(measured, "measured-peak",
                "For this model, FP16 inference measured peak GPU memory of 3.1 GiB at batch size 1.")],
            estimated: [passage(estimated, "download-size", "Download size is 2 GB. Training uses 4 GB of VRAM.")],
        }
        details = {mid: model(mid) for mid in (measured, estimated, too_large)}
        fits = {mid: {"status": "unknown", "weights_memory_gib": gb} for mid, gb in
                ((measured, 1), (estimated, 1.5), (too_large, 8))}
        evaluations, answer = self.judge(req, details, cards, fits)
        verdicts = {ev.model_id: next(c for c in ev.requirement_checks if c.criterion_id == "memory")
                    for ev in evaluations}
        self.assertEqual(answer.ranking, [measured])
        self.assertEqual(answer.status, "partial")
        self.assertEqual(verdicts[measured].chunk_ids, ["measured-peak"])
        self.assertEqual(verdicts[estimated].status, "unknown")
        self.assertEqual(verdicts[too_large].status, "fail")
        self.assertTrue(any("제외" in r.text and r.model_id == too_large for r in answer.reasons))
        self.assertTrue(any("measured-peak" in c.chunk_ids and measured in c.url for c in answer.citations))

    def test_wrong_pipeline_and_noncommercial_license_are_explained_exclusions(self):
        req, _ = analysis.analyze_turn("상업 서비스용 한국어 음성 인식 모델", None, use_llm=False)
        details = {"org/nc": model("org/nc", license_id="cc-by-nc-4.0"),
                   "org/tts": model("org/tts", task="text-to-speech")}
        checks, answer = self.judge(req, details, {}, {})
        self.assertEqual((answer.status, answer.ranking), ("no_match", []))
        self.assertEqual({c.criterion_id for e in checks for c in e.requirement_checks if c.status == "fail"},
                         {"task", "commercial_use"})
        self.assertTrue(all("제외" in r.text for r in answer.reasons))
        self.assertTrue(all(not c.chunk_ids for c in answer.citations))
        self.assertTrue(any("org/nc" in c.url for c in answer.citations))

    def test_missing_language_is_unknown_and_other_models_passages_are_rejected(self):
        req, _ = analysis.analyze_turn("한국어 음성인식", None, use_llm=False)
        mid = "org/multi"
        details = {mid: model(mid, languages=("en",))}
        cards = {mid: [passage("other/model", "foreign", "This model supports Korean speech recognition.")]}
        evidence, answer = self.judge(req, details, cards, {})
        check = next(c for c in evidence[0].requirement_checks if c.criterion_id == "language")
        self.assertEqual(check.status, "unknown")
        self.assertEqual(answer.status, "partial")
        self.assertFalse(any("foreign" in c.chunk_ids for c in answer.citations))

    def test_unevaluated_language_does_not_become_supported_from_an_incidental_mention(self):
        mid = "org/asr"
        req, _ = analysis.analyze_turn("한국어 음성인식", None, use_llm=False)
        ev, _ = self.judge(req, {mid: model(mid, languages=[])},
                           {mid: [passage(mid, "limits", "This model has not been evaluated for Korean.")]}, {})
        self.assertEqual(next(c for c in ev[0].requirement_checks if c.criterion_id == "language").status, "unknown")

    def test_contradictory_primary_task_and_card_example_stay_unresolved(self):
        mid = "org/ambiguous"
        req, _ = analysis.analyze_turn("음성인식 모델", None, use_llm=False)
        ev, _ = self.judge(req, {mid: model(mid, task="text-to-speech")},
                           {mid: [passage(mid, "example", "Automatic speech recognition model.")]}, {})
        check = next(c for c in ev[0].requirement_checks if c.criterion_id == "task")
        self.assertEqual((check.status, check.chunk_ids), ("unknown", ["example"]))

    def test_unverifiable_custom_requests_remain_visible(self):
        req = Requirement(task=Task(type=ASR, goal="대화 전사"), evaluation_criteria=[
            EvaluationCriterion(criterion_id="hospital", requirement_ref="task.domain", kind="must",
                                question="병원 소음 환경의 실측 결과가 있나요?", decision_rule="병원 평가 결과 필요")
        ])
        _, answer = self.judge(req, {"org/stt": model("org/stt")}, {}, {})
        self.assertEqual(answer.status, "partial")
        self.assertTrue(any("병원" in r.text for r in answer.reasons))

    def test_only_verified_quotes_from_generation_can_satisfy_new_criteria(self):
        from model_finder.agents import evaluation
        mid = "org/asr-clinic"
        quote = "This model was evaluated on Korean hospital conversations."
        req = Requirement(task=Task(type=ASR, goal="병원 녹취 전사"), evaluation_criteria=[
            EvaluationCriterion(criterion_id=key, requirement_ref="task.domain", kind="must",
                                question=question, decision_rule=question)
            for key, question in (("hospital", "병원 대화로 평가했나요?"), ("dialect", "사투리 평가 결과가 있나요?"))])
        def synthesize(payload):
            source = payload["candidates"][0]["passages"][0]
            if source["text"] != quote:
                return {}
            return {"findings": [
                {"model_id": mid, "status": "unsupported status"},
                {"model_id": mid, "criterion_id": "hospital", "status": "pass", "chunk_id": source["chunk_id"], "quote": quote},
                {"model_id": mid, "criterion_id": "dialect", "status": "pass", "chunk_id": "imaginary", "quote": "사투리 평가 결과가 있습니다."},
            ]}
        with patch.object(evaluation, "_load_model", return_value=completion_client(self, synthesize)):
            ev, result = evaluation.evaluate_candidates(req, {mid: model(mid)}, {mid: [passage(mid, "read", quote)]}, {})
        outcomes = {c.criterion_id: c.status for c in ev[0].requirement_checks}
        self.assertEqual((outcomes["hospital"], outcomes["dialect"]), ("pass", "unknown"))
        self.assertEqual(result.synthesis_mode, "extractive_llm")
        self.assertEqual(result.reasons[0].chunk_ids, ["read"])
        self.assertIn(quote, result.reasons[0].text)
        self.assertNotIn("imaginary", result.model_dump_json())

    def test_short_language_code_is_an_evidence_citation_with_or_without_generation(self):
        from model_finder.agents import evaluation
        mid = "org/base"
        req, _ = analysis.analyze_turn("한국어 음성 인식", None, use_llm=False)
        card = passage(mid, "language-yaml", "---\nlanguage:\n  - en\n  - ko\n---\n")
        def generate(_):
            return {"findings": [{"model_id": mid, "criterion_id": "language", "status": "pass",
                                  "chunk_id": "language-yaml", "quote": "ko"}]}
        with patch.object(evaluation, "_load_model", return_value=completion_client(self, generate)):
            for use_llm, mode in [(False, "local"), (True, "extractive_llm")]:
                ev, out = evaluation.evaluate_candidates(req, {mid: model(mid, languages=[])}, {mid: [card]}, {}, use_llm=use_llm)
                self.assertEqual(next(c for c in ev[0].requirement_checks if c.criterion_id == "language").status, "pass")
                self.assertIn("language-yaml", out.reasons[0].chunk_ids)
                self.assertEqual(out.synthesis_mode, mode)

    def test_exact_quote_about_another_model_does_not_validate_a_custom_criterion(self):
        from model_finder.agents import evaluation
        mid = "org/target-asr"
        req = Requirement(task=Task(type=ASR, goal="전사"), evaluation_criteria=[
            EvaluationCriterion(criterion_id="dialect", kind="must", requirement_ref="task.domain",
                                question="사투리 평가를 했나요?", decision_rule="해당 모델의 사투리 평가 자료 필요")])
        quote = "The baseline model was evaluated on regional dialects."
        doc = {**passage(mid, "other-row", quote), "source_url": "https://example.org/linked-paper"}
        def generate(_):
            return {"findings": [{"model_id": mid, "criterion_id": "dialect", "status":"pass",
                                  "chunk_id": "other-row", "quote": quote}]}
        with patch.object(evaluation, "_load_model", return_value=completion_client(self, generate)):
            ev, out = evaluation.evaluate_candidates(req, {mid: model(mid)}, {mid: [doc]}, {})
        self.assertEqual(next(c for c in ev[0].requirement_checks if c.criterion_id == "dialect").status, "unknown")
        self.assertNotIn("other-row", out.reasons[0].chunk_ids)

    def test_server_observation_is_labeled_and_compared_on_its_own_device(self):
        req, _ = analysis.analyze_turn("서버 장비를 조회해서 한국어 음성인식을 직접 실행", None, use_llm=False)
        req.hardware = Hardware(memory_architecture="dedicated", installed_memory=8, available_memory=5, source="runtime_host")
        ev, _ = self.judge(req, {"org/server": model("org/server")}, {},
                           {"org/server": {"status": "insufficient", "weights_memory_gib": 10.0}})
        check = next(c for c in ev[0].requirement_checks if c.criterion_id == "memory")
        self.assertEqual(check.status, "fail")
        self.assertIn("서버", check.reason)

    def test_estimates_or_another_models_measurement_never_confirm_runtime(self):
        req, _ = analysis.analyze_turn("RTX 3060 GPU 4GB 한국어 음성 인식 모델", None, use_llm=False)
        mid = "org/tested"
        for line in ["Expected FP16 inference peak GPU memory of 3.1 GiB on RTX 3060.",
                     "This model on an A100 measured peak GPU memory of 3.1 GiB during inference.",
                     "The baseline model on RTX 3060 measured peak GPU memory of 3.1 GiB during inference.",
                     "Same-card inference on RTX 3060 was not tested; peak GPU memory of 3.1 GiB is a projection."]:
            with self.subTest(line=line):
                ev, _ = self.judge(req, {mid: model(mid)}, {mid: [passage(mid, "unverified", line)]}, {})
                self.assertEqual(next(c for c in ev[0].requirement_checks if c.criterion_id == "memory").status, "unknown")
