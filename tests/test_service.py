import json
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from uuid import UUID, uuid4

from fastapi.testclient import TestClient


def echo_turn(message, memory, emit):
    previous = memory.get("previous", "첫 요청")
    emit("tool.finished", {"tool": "search", "model_ids": ["org/model"]})
    return (
        {
            "status": "completed",
            "answer": previous,
            "question": None,
            "response": {
                "status": "completed",
                "ranking": ["org/model"],
                "reasons": [],
                "citations": [],
                "limitations": [],
            },
        },
        {"previous": message},
    )


class ServiceTest(unittest.TestCase):
    def setUp(self):
        from model_finder.main import create_app

        self.create_app = create_app
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "service.sqlite3"
        self.sid = str(uuid4())
        self.client = self.open_client()

    def open_client(self, workflow=echo_turn):
        return self.enterContext(TestClient(self.create_app(self.path, workflow)))

    def plan(self, start, end, **changes):
        values = {
            "session_id": self.sid,
            "model_id": "org/model",
            "device": "M2 Mac",
            "starts_at": f"2026-11-21T{start}:00+09:00",
            "ends_at": f"2026-11-21T{end}:00+09:00",
        }
        return self.client.post("/api/plans", json=values | changes)

    def test_session_memory_history_and_results_survive_a_restart(self):
        first = self.client.post("/api/chat", json={"message": "처음"}).json()
        self.assertEqual(first["answer"], "첫 요청")
        session_id = str(UUID(first["session_id"]))
        restarted = self.open_client()
        other = restarted.post("/api/chat", json={"message": "별도", "session_id": self.sid}).json()
        self.assertEqual(other["answer"], "첫 요청")
        second = restarted.post("/api/chat", json={"message": "계속", "session_id": session_id}).json()
        self.assertEqual(second["answer"], "처음")
        self.assertNotEqual(second["run_id"], first["run_id"])
        history = restarted.get(f"/api/sessions/{session_id}/history").json()["messages"]
        self.assertEqual([(m["role"], m["content"]) for m in history], [
            ("user", "처음"), ("assistant", "첫 요청"), ("user", "계속"), ("assistant", "처음"),
        ])
        self.assertEqual(history[-1]["response"]["ranking"], ["org/model"])

    def test_routing_plan_and_evaluations_can_be_reopened_from_history(self):
        def annotated(message, memory, emit):
            result, updated = echo_turn(message, memory, emit)
            result.update(plan=[{"step_id": "s1"}], evaluations=[{"model_id": "org/model"}],
                          stop_reason="requirements_met")
            return result, updated

        client = self.open_client(annotated)
        result = client.post("/api/chat", json={"message": "모델 추천", "session_id": self.sid}).json()
        saved = client.get(f"/api/sessions/{self.sid}/history").json()["messages"][-1]
        for data in (result, saved):
            self.assertEqual(data.get("plan"), [{"step_id": "s1"}])
            self.assertEqual(data.get("evaluations"), [{"model_id": "org/model"}])
            self.assertEqual(data.get("stop_reason"), "requirements_met")

    def test_separate_workers_cannot_overwrite_a_newer_turn(self):
        running, release = Event(), Event()

        def delayed(message, memory, emit):
            running.set()
            if not release.wait(8):
                raise TimeoutError()
            return echo_turn(message, memory, emit)

        worker = self.open_client(delayed)
        with ThreadPoolExecutor(max_workers=1) as executor:
            stale = executor.submit(worker.post, "/api/chat", json={"message": "이전", "session_id": self.sid})
            try:
                self.assertTrue(running.wait(4))
                recent = self.client.post("/api/chat", json={"message": "최신", "session_id": self.sid})
                self.assertTrue(recent.is_success)
            finally:
                release.set()
            self.assertEqual(stale.result(timeout=4).status_code, 409)
        resumed = self.client.post("/api/chat", json={"message": "계속", "session_id": self.sid})
        self.assertEqual(resumed.json()["answer"], "최신")
        history = self.client.get(f"/api/sessions/{self.sid}/history").json()["messages"]
        self.assertEqual([m["content"] for m in history if m["role"] == "user"], ["최신", "계속"])

    def test_tool_catalog_includes_source_use_and_input_contract(self):
        catalog = self.client.get("/api/tools").json()["tools"]
        search = next(entry for entry in catalog if entry["name"] == "search_models")
        self.assertTrue(search["when"])
        self.assertEqual(search["source"], "Hugging Face Hub")
        self.assertEqual(search.get("category"), "external")
        self.assertIn("properties", search["input_schema"])
        self.assertEqual(search["output_schema"]["type"], "array")

    def test_openapi_describes_request_success_and_conflict_responses(self):
        spec = self.client.get("/openapi.json").json()
        chat = spec["paths"]["/api/chat"]["post"]
        self.assertIn("requestBody", chat)
        self.assertIn("409", chat["responses"])
        for path, method, status in [
            ("/api/chat", "post", "200"), ("/api/sessions/{session_id}/history", "get", "200"),
            ("/api/logs/{session_id}", "get", "200"), ("/api/plans", "post", "201"),
        ]:
            result = spec["paths"][path][method]["responses"][status]["content"]["application/json"]["schema"]
            self.assertTrue(result.get("$ref") or result.get("properties"))

    def test_subscribers_receive_events_even_when_another_subscriber_fails(self):
        from model_finder.event import EventBus, RunEvent

        seen = []
        bus = EventBus()

        def broken(event):
            raise RuntimeError("private diagnostic")

        bus.subscribe(broken)
        bus.subscribe(seen.append)
        event = RunEvent(session_id=self.sid, run_id=str(uuid4()), event="agent.started", payload={})
        with self.assertLogs("model_finder.event", level="WARNING") as captured:
            bus.publish(event)
        self.assertEqual(seen, [event])
        self.assertNotIn("private diagnostic", "".join(captured.output))

    def test_logs_keep_order_safe_evidence_and_can_be_deleted_without_erasing_history(self):
        def with_metadata(message, memory, emit):
            emit("agent.handoff", {
                "from": "Research", "to": "Evaluation",
                "arguments": {"task": "summarization", "api_key": "private-fixture", "HF_TOKEN": "opaque-fixture"},
                "evidence": {"url": "https://example.org/model", "excerpt": "문서 근거"},
                "prompt": message,
                "diagnostic": "Authorization: Bearer fixture-credential, HF_TOKEN=inline-fixture",
                "very_long": "x" * 100000,
            })
            return echo_turn(message, memory, emit)

        client = self.open_client(with_metadata)
        sent = client.post("/api/chat", json={"session_id": self.sid, "message": "원시 입력"}).json()
        log_url = f"/api/logs/{self.sid}"
        events = client.get(log_url).json()["events"]
        self.assertEqual([entry["event"] for entry in events], [
            "run.started", "agent.handoff", "tool.finished", "run.finished",
        ])
        self.assertTrue(all(entry["run_id"] == sent["run_id"] for entry in events))
        self.assertEqual(events[1]["payload"]["evidence"]["excerpt"], "문서 근거")
        self.assertEqual(events[1]["payload"]["arguments"]["task"], "summarization")
        encoded = json.dumps(events, ensure_ascii=False)
        for sensitive in ("원시 입력", "private-fixture", "fixture-credential", "opaque-fixture", "inline-fixture"):
            self.assertNotIn(sensitive, encoded)
        self.assertLess(len(encoded), 20000)
        self.assertEqual(client.get(log_url, params={"after": events[1]["id"]}).json()["events"], events[2:])
        summary = client.get("/api/logs").json()["sessions"]
        self.assertEqual([(s["session_id"], s["event_count"]) for s in summary], [(self.sid, 4)])
        self.assertTrue(client.delete(log_url).is_success)
        self.assertEqual(client.get(log_url).json()["events"], [])
        self.assertEqual(client.get("/api/logs").json()["sessions"], [])
        self.assertEqual(len(client.get(f"/api/sessions/{self.sid}/history").json()["messages"]), 2)

    def test_same_session_turns_serialize_while_events_and_other_sessions_stay_available(self):
        running, release = Event(), Event()

        def slow_turn(message, memory, emit):
            if message == "첫 번째":
                emit("agent.started", {"agent": "Research"})
                running.set()
                if not release.wait(8):
                    raise TimeoutError()
            return echo_turn(message, memory, emit)

        client = self.open_client(slow_turn)
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/api/chat", json={"message": "첫 번째", "session_id": self.sid})
            try:
                self.assertTrue(running.wait(4))
                second = executor.submit(client.post, "/api/chat", json={"message": "두 번째", "session_id": self.sid})
                self.assertEqual(client.get("/api/health").json()["status"], "ok")
                live = client.get(f"/api/logs/{self.sid}").json()["events"]
                self.assertEqual([e["event"] for e in live], ["run.started", "agent.started"])
                other = client.post("/api/chat", json={"message": "다른 대화"}).json()
                self.assertEqual(other["answer"], "첫 요청")
            finally:
                release.set()
            self.assertEqual(first.result(timeout=4).json()["answer"], "첫 요청")
            self.assertEqual(second.result(timeout=4).json()["answer"], "첫 번째")

    def test_failed_turn_preserves_prior_memory_and_returns_safe_history(self):
        def sometimes_fails(message, memory, emit):
            if message == "실패":
                memory["previous"] = "미완료"
                raise RuntimeError("private-fixture")
            return echo_turn(message, memory, emit)

        client = self.open_client(sometimes_fails)
        for message in ("요약", "실패", "다시"):
            response = client.post("/api/chat", json={"message": message, "session_id": self.sid})
            self.assertTrue(response.is_success)
            if message == "실패":
                self.assertEqual(response.json()["status"], "failed")
                self.assertNotIn("private-fixture", response.text)
        self.assertEqual(response.json()["answer"], "요약")
        logs = client.get(f"/api/logs/{self.sid}")
        self.assertIn("run.failed", logs.text)
        self.assertNotIn("private-fixture", logs.text)
        history = client.get(f"/api/sessions/{self.sid}/history").json()["messages"]
        self.assertEqual(history[3]["status"], "failed")

    def test_invalid_chat_never_echoes_the_request_or_creates_logs(self):
        self.assertEqual(self.client.post("/api/chat", json={"message": "  "}).status_code, 422)
        invalid = self.client.post("/api/chat", json={"message": "data", "session_id": "private-fixture"})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn("private-fixture", invalid.text)
        self.assertEqual(self.client.get("/api/logs").json()["sessions"], [])

    def test_unserializable_workflow_memory_does_not_commit_a_partial_turn(self):
        def invalid_memory(message, memory, emit):
            result, updated = echo_turn(message, memory, emit)
            return result, {**updated, "bad_value": float("nan")}

        client = self.open_client(invalid_memory)
        result = client.post("/api/chat", json={"message": "첫 시도", "session_id": self.sid})
        self.assertTrue(result.is_success)
        self.assertEqual(result.json()["status"], "failed")
        resumed = self.client.post("/api/chat", json={"message": "재시도", "session_id": self.sid})
        self.assertEqual(resumed.json()["answer"], "첫 요청")

    def test_plan_crud_reports_and_saves_overlaps_in_seoul_time(self):
        first = self.plan("09:00", "10:00").json()
        first_id = first["plan"]["id"]
        self.assertEqual(first["conflicts"], [])
        other = str(uuid4())
        self.assertEqual(self.plan("09:00", "10:00", session_id=other).json()["conflicts"], [])
        adjacent = self.plan("10:00", "11:00").json()
        self.assertEqual(adjacent["conflicts"], [])
        overlapping = self.plan("09:30", "10:00", device="GPU 서버", starts_at="2026-11-21T00:30:00Z").json()
        self.assertEqual([p["id"] for p in overlapping["conflicts"]], [first_id])
        plan_id = overlapping["plan"]["id"]
        self.assertEqual(overlapping["plan"]["starts_at"], "2026-11-21T09:30:00+09:00")
        plan_url = f"/api/plans/{plan_id}"
        restarted = self.open_client()
        self.assertEqual(restarted.get(plan_url).json()["plan"]["device"], "GPU 서버")
        revised = restarted.patch(plan_url, json={"starts_at": "2026-11-21T11:00", "ends_at": "2026-11-21T12:00"})
        self.assertEqual(revised.json()["conflicts"], [])
        self.assertEqual(revised.json()["plan"]["model_id"], "org/model")
        rows = restarted.get("/api/plans", params={"session_id": self.sid}).json()["plans"]
        self.assertEqual([p["id"] for p in rows], [first_id, adjacent["plan"]["id"], plan_id])
        self.assertTrue(restarted.delete(plan_url).is_success)
        self.assertEqual(restarted.get(plan_url).status_code, 404)
        self.assertEqual(len(restarted.get("/api/plans", params={"session_id": other}).json()["plans"]), 1)

    def test_invalid_plan_changes_do_not_damage_saved_slots(self):
        for change in (
            {"device": "  "}, {"model_id": ""}, {"starts_at": "2026-02-30T12:00"},
            {"starts_at": "2026-11-21"}, {"ends_at": "2026-11-21T09:00:00+09:00"},
        ):
            with self.subTest(change=change):
                self.assertEqual(self.plan("09:00", "10:00", **change).status_code, 422)
        saved = self.plan("09:00", "10:00").json()["plan"]
        url = f"/api/plans/{saved['id']}"
        self.assertEqual(self.client.patch(url, json={"ends_at": "2026-11-21T08:00"}).status_code, 422)
        self.assertEqual(self.client.patch(url, json={"device": None}).status_code, 422)
        self.assertEqual(self.client.get(url).json()["plan"], saved)
        self.assertEqual(self.client.get("/api/plans", params={"session_id": self.sid}).json()["plans"], [saved])

    def test_simultaneous_plan_inserts_see_the_committed_conflict(self):
        barrier = Barrier(2)

        def write(device):
            barrier.wait(timeout=5)
            return self.plan("12:00", "13:00", device=device).json()

        with ThreadPoolExecutor(max_workers=2) as executor:
            rows = list(executor.map(write, ["Mac", "서버"]))
        self.assertEqual(sorted(len(row["conflicts"]) for row in rows), [0, 1])
        self.assertEqual(len(self.client.get("/api/plans", params={"session_id": self.sid}).json()["plans"]), 2)

    def test_owner_calendar_spans_chats_and_excludes_other_owners(self):
        owner, other, next_session = (str(uuid4()) for _ in range(3))
        first = self.plan("13:00", "14:00", owner_id=owner)
        self.assertTrue(first.is_success, first.text)
        first_id = first.json()["plan"]["id"]
        another = self.plan("13:30", "14:30", owner_id=other, session_id=str(uuid4())).json()
        self.assertEqual(another["conflicts"], [])
        second = self.plan("13:30", "15:00", owner_id=owner, session_id=next_session).json()
        self.assertEqual([p["id"] for p in second["conflicts"]], [first_id])
        second_id = second["plan"]["id"]
        listed = self.client.get("/api/plans", params={"owner_id": owner}).json()["plans"]
        self.assertEqual([p["id"] for p in listed], [first_id, second_id])
        self.assertEqual([p["session_id"] for p in listed], [self.sid, next_session])
        combined = self.client.get("/api/plans", params={"owner_id": owner, "session_id": next_session})
        self.assertEqual([p["id"] for p in combined.json()["plans"]], [second_id])
        self.assertEqual(self.client.get("/api/plans", params={"owner_id": other, "session_id": next_session}).json()["plans"], [])
        url = f"/api/plans/{second_id}"
        revised = self.client.patch(url, json={"owner_id": owner, "device": "워크스테이션"}).json()
        self.assertEqual([p["id"] for p in revised["conflicts"]], [first_id])
        self.assertEqual(revised["plan"]["owner_id"], owner)
        self.assertEqual(self.client.get(url, params={"owner_id": other}).status_code, 404)
        self.assertEqual(self.client.patch(url, json={"owner_id": other, "device": "타인 장비"}).status_code, 404)
        self.assertEqual(self.client.delete(url, params={"owner_id": other}).status_code, 404)
        self.assertEqual(self.client.get(url, params={"owner_id": owner}).json()["plan"]["device"], "워크스테이션")
        self.assertEqual(self.client.get("/api/plans").status_code, 422)

    def test_legacy_plan_migration_preserves_dates_and_uses_its_original_session_as_owner(self):
        old_file = self.path.with_name("legacy.sqlite3")
        plan_id = str(uuid4())
        with sqlite3.connect(old_file) as db:
            db.execute("""CREATE TABLE plans (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL, model_id TEXT NOT NULL, device TEXT NOT NULL,
                starts_at TEXT NOT NULL, ends_at TEXT NOT NULL, created_at TEXT NOT NULL)""")
            db.execute("INSERT INTO plans VALUES (?, ?, ?, ?, ?, ?, ?)", (
                plan_id, self.sid, "org/legacy", "첫 장비", "2026-11-21T09:00:00+09:00",
                "2026-11-21T10:00:00+09:00", "2026-11-01T01:02:03+00:00",
            ))
        with TestClient(self.create_app(old_file, echo_turn)) as client:
            for query in ({"session_id": self.sid}, {"owner_id": self.sid}):
                plans = client.get("/api/plans", params=query).json()["plans"]
                self.assertEqual([(p["id"], p["model_id"], p["owner_id"]) for p in plans], [(plan_id, "org/legacy", self.sid)])
            self.assertTrue(client.patch(f"/api/plans/{plan_id}", json={"device": "수정 장비"}).is_success)
        with TestClient(self.create_app(old_file, echo_turn)) as reopened:
            row = reopened.get(f"/api/plans/{plan_id}").json()["plan"]
            self.assertTrue(row["created_at"].startswith("2026-11-01T01:02:03"))
            self.assertEqual(row["starts_at"], "2026-11-21T09:00:00+09:00")
            self.assertEqual(row["device"], "수정 장비")

    def test_workers_can_initialize_the_same_database_at_once(self):
        from model_finder.storage import Storage

        with ThreadPoolExecutor(max_workers=8) as threads:
            for generation in range(8):
                path = self.path.with_name(f"new-{generation}.sqlite3")
                ready = Barrier(8)

                def start(_):
                    database = Storage(path)
                    ready.wait(timeout=5)
                    return database.memory(self.sid)

                self.assertEqual(list(threads.map(start, range(8))), [({}, 0)] * 8)
