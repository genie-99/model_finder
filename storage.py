"""로컬 SQLite에 대화, 실행 기록, 테스트 일정을 저장한다."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .event import RunEvent, utc_now


class SessionChanged(Exception):
    """다른 서버 프로세스가 같은 대화의 다음 턴을 먼저 저장했다."""


class PlanNotFound(Exception):
    pass


class InvalidSlot(ValueError):
    pass


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    memory TEXT NOT NULL DEFAULT '{}',
    version INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    run_id TEXT NOT NULL UNIQUE,
    user_message TEXT NOT NULL,
    result TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, id);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    event TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_session ON events(session_id, id);
CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    owner_id TEXT,
    model_id TEXT NOT NULL,
    device TEXT NOT NULL,
    starts_at TEXT NOT NULL,
    ends_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS plans_session ON plans(session_id, starts_at, ends_at);
"""

_PLAN_OWNER = "COALESCE(owner_id, session_id)"


def _json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Storage:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._ready = False
        self._schema_lock = Lock()

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def initialize(self) -> None:
        if self._ready:
            return
        with self._schema_lock:
            if self._ready:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._open()) as conn, conn:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                except sqlite3.OperationalError as exc:
                    # 다른 연결이 동시에 저널을 전환하면 SQLite가 대기 없이 BUSY를 반환할 수 있다.
                    if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                        raise
                conn.executescript(_SCHEMA)
                conn.execute("BEGIN IMMEDIATE")
                if "owner_id" not in {row["name"] for row in conn.execute("PRAGMA table_info(plans)")}:
                    # 기존 일정의 소유자는 그 일정을 만든 대화 ID로 계속 조회할 수 있다.
                    conn.execute("ALTER TABLE plans ADD COLUMN owner_id TEXT")
                conn.execute(f"CREATE INDEX IF NOT EXISTS plans_owner ON plans({_PLAN_OWNER}, starts_at, ends_at)")
            self._ready = True

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        self.initialize()
        with closing(self._open()) as conn, conn:
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn

    def memory(self, session_id: str) -> tuple[dict, int]:
        with self._connection() as conn:
            row = conn.execute("SELECT memory, version FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return (json.loads(row["memory"]), row["version"]) if row else ({}, 0)

    def save_turn(
        self, session_id: str, version: int, memory: dict, run_id: str,
        message: str, result: dict, started_at: str,
    ) -> None:
        # 메모리와 양쪽 발화를 한 트랜잭션으로 확정한다.
        with self._connection(write=True) as conn:
            conn.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)", (session_id,))
            changed = conn.execute(
                "UPDATE sessions SET memory = ?, version = version + 1 WHERE session_id = ? AND version = ?",
                (_json(memory), session_id, version),
            )
            if not changed.rowcount:
                raise SessionChanged()
            conn.execute(
                """INSERT INTO turns (session_id, run_id, user_message, result, started_at, finished_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, run_id, message, _json(result), started_at, utc_now()),
            )

    def history(self, session_id: str) -> list[dict]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY id", (session_id,),
            ).fetchall()
        messages = []
        for row in rows:
            result = json.loads(row["result"])
            messages.append({
                "role": "user", "content": row["user_message"], "run_id": row["run_id"], "ts": row["started_at"],
            })
            answer = result.pop("answer")
            messages.append({**result, "role": "assistant", "content": answer, "run_id": row["run_id"], "ts": row["finished_at"]})
        return messages

    def append_event(self, event: RunEvent) -> None:
        with self._connection(write=True) as conn:
            conn.execute(
                "INSERT INTO events (session_id, run_id, ts, event, payload) VALUES (?, ?, ?, ?, ?)",
                (event.session_id, event.run_id, event.ts, event.event, _json(event.payload)),
            )

    def log_sessions(self) -> list[dict]:
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT session_id, COUNT(*) AS event_count, MAX(ts) AS updated_at
                   FROM events GROUP BY session_id ORDER BY MAX(id) DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def events(self, session_id: str, after: int) -> list[dict]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE session_id = ? AND id > ? ORDER BY id", (session_id, after),
            ).fetchall()
        return [dict(row) | {"payload": json.loads(row["payload"])} for row in rows]

    def delete_events(self, session_id: str) -> int:
        with self._connection(write=True) as conn:
            return conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,)).rowcount

    @staticmethod
    def _public_plan(row: sqlite3.Row | dict) -> dict:
        return dict(row) | {"owner_id": row["owner_id"] or row["session_id"]}

    def plans(self, session_id: str | None, owner_id: str | None) -> list[dict]:
        filters = []
        values = []
        if owner_id:
            filters.append(f"{_PLAN_OWNER} = ?")
            values.append(owner_id)
        if session_id:
            filters.append("session_id = ?")
            values.append(session_id)
        if not filters:
            raise ValueError("조회할 소유자 또는 대화 ID가 필요합니다.")
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM plans WHERE " + " AND ".join(filters) + " ORDER BY starts_at, created_at, id", values,
            ).fetchall()
        return [self._public_plan(row) for row in rows]

    @staticmethod
    def _plan(conn: sqlite3.Connection, plan_id: str, owner_id: str | None) -> dict:
        row = conn.execute("SELECT * FROM plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None or owner_id is not None and owner_id != (row["owner_id"] or row["session_id"]):
            raise PlanNotFound()
        return dict(row)

    def plan(self, plan_id: str, owner_id: str | None) -> dict:
        with self._connection() as conn:
            return self._public_plan(self._plan(conn, plan_id, owner_id))

    def save_plan(self, fields: dict, plan_id: str | None = None) -> tuple[dict, list[dict]]:
        with self._connection(write=True) as conn:
            if plan_id is None:
                plan = {"id": str(uuid4()), "created_at": utc_now(), "owner_id": None, **fields}
            else:
                # 수정에 포함된 소유자 ID는 소유권 확인에 사용한다.
                current = self._plan(conn, plan_id, fields.get("owner_id"))
                plan = current | {key: value for key, value in fields.items() if key != "owner_id"}
            start, end = plan["starts_at"], plan["ends_at"]
            if start[:10] != end[:10] or start >= end:
                raise InvalidSlot("같은 날짜에서 종료 시간을 시작 시간보다 늦게 입력해 주세요.")

            # 같은 소유자의 모든 대화에서 서울 시각을 비교한다. 맞닿는 슬롯은 충돌하지 않는다.
            rows = conn.execute(
                f"""SELECT * FROM plans WHERE {_PLAN_OWNER} = :effective_owner AND id != :id
                   AND starts_at < :ends_at AND ends_at > :starts_at ORDER BY starts_at, created_at, id""",
                {**plan, "effective_owner": plan["owner_id"] or plan["session_id"]},
            ).fetchall()
            conn.execute(
                """INSERT INTO plans (id, session_id, owner_id, model_id, device, starts_at, ends_at, created_at)
                   VALUES (:id, :session_id, :owner_id, :model_id, :device, :starts_at, :ends_at, :created_at)
                   ON CONFLICT(id) DO UPDATE SET
                      session_id = excluded.session_id, model_id = excluded.model_id, device = excluded.device,
                      starts_at = excluded.starts_at, ends_at = excluded.ends_at""",
                plan,
            )
        return self._public_plan(plan), [self._public_plan(row) for row in rows]

    def delete_plan(self, plan_id: str, owner_id: str | None) -> None:
        with self._connection(write=True) as conn:
            self._plan(conn, plan_id, owner_id)
            conn.execute("DELETE FROM plans WHERE id = ?", (plan_id,))
