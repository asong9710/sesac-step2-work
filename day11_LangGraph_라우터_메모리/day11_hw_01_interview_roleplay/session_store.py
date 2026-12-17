"""SQLite 세션 목록과 LangGraph 체크포인터를 연결합니다."""

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver

from interview_graph import build_graph, new_session_state

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "checkpoint.db"


def _connect() -> sqlite3.Connection:
    """체크포인터와 세션 테이블이 함께 쓸 SQLite 연결을 엽니다."""
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def _create_sessions_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE IF NOT EXISTS sessions (
            thread_id TEXT PRIMARY KEY,
            company TEXT NOT NULL,
            job TEXT NOT NULL,
            interviewer TEXT,
            created_at TEXT NOT NULL
        )"""
    )


def create_session(company: str, job: str) -> str:
    """새 thread_id를 만들고 목록에 회사와 직무를 기록합니다."""
    company = company.strip()
    job = job.strip()
    if not company or not job:
        raise ValueError("회사와 직무를 입력해 주세요.")

    thread_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as connection:
        _create_sessions_table(connection)
        connection.execute(
            """INSERT INTO sessions (thread_id, company, job, interviewer, created_at)
               VALUES (?, ?, ?, NULL, ?)""",
            (thread_id, company, job, created_at),
        )
        connection.commit()
    return thread_id


def _require_session(connection: sqlite3.Connection, thread_id: str) -> sqlite3.Row:
    connection.row_factory = sqlite3.Row
    session = connection.execute(
        "SELECT * FROM sessions WHERE thread_id = ?", (thread_id,)
    ).fetchone()
    if session is None:
        raise ValueError(f"세션을 찾을 수 없습니다: {thread_id}")
    return session


def get_session_info(thread_id: str) -> dict:
    """세션 목록에 저장한 회사, 직무, 면접관, 만든 때를 반환합니다."""
    with closing(_connect()) as connection:
        _create_sessions_table(connection)
        session = _require_session(connection, thread_id)
        return dict(session)


def run_session(
    thread_id: str,
    message: str,
    company: str | None = None,
    job: str | None = None,
) -> dict:
    """첫 실행은 회사·직무와 함께 시작하고, 이후에는 같은 thread를 이어갑니다."""
    with closing(_connect()) as connection:
        _create_sessions_table(connection)
        session = _require_session(connection, thread_id)
        if company is not None and company != session["company"]:
            raise ValueError("세션을 만든 뒤에는 회사를 바꿀 수 없습니다.")
        if job is not None and job != session["job"]:
            raise ValueError("세션을 만든 뒤에는 직무를 바꿀 수 없습니다.")

        checkpointer = SqliteSaver(connection)
        graph = build_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": thread_id}}
        saved_state = graph.get_state(config).values

        if saved_state:
            result = graph.invoke({"messages": [("user", message)]}, config)
        else:
            initial_state = new_session_state(session["company"], session["job"])
            initial_state["messages"] = [("user", message)]
            result = graph.invoke(initial_state, config)

        interviewer = result.get("interviewer")
        if interviewer:
            connection.execute(
                "UPDATE sessions SET interviewer = ? WHERE thread_id = ? AND interviewer IS NULL",
                (interviewer, thread_id),
            )
            connection.commit()
        return result


def _read_states(thread_ids: list[str]) -> dict[str, dict]:
    """새 SQLite 연결에서 지정한 세션들의 최신 State를 읽습니다."""
    if not thread_ids:
        return {}
    with closing(_connect()) as connection:
        checkpointer = SqliteSaver(connection)
        graph = build_graph(checkpointer=checkpointer)
        return {
            thread_id: graph.get_state(
                {"configurable": {"thread_id": thread_id}}
            ).values
            for thread_id in thread_ids
        }


def get_session_state(thread_id: str) -> dict:
    """새 연결에서 한 세션의 체크포인트 State를 읽습니다."""
    with closing(_connect()) as connection:
        _create_sessions_table(connection)
        _require_session(connection, thread_id)
    return _read_states([thread_id])[thread_id]


def list_sessions(
    search: str = "",
    page: int = 1,
    page_size: int = 10,
) -> tuple[list[dict], int]:
    """검색어와 페이지에 맞는 세션 및 전체 개수를 반환합니다."""
    page = max(1, page)
    page_size = max(1, page_size)
    search = search.strip()
    where = ""
    parameters: tuple = ()
    if search:
        escaped_search = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped_search}%"
        where = "WHERE company LIKE ? ESCAPE '\\' OR job LIKE ? ESCAPE '\\'"
        parameters = (pattern, pattern)

    with closing(_connect()) as connection:
        _create_sessions_table(connection)
        total = connection.execute(
            f"SELECT COUNT(*) FROM sessions {where}", parameters
        ).fetchone()[0]
        rows = connection.execute(
            f"""SELECT thread_id, company, job, interviewer, created_at
                FROM sessions {where}
                ORDER BY created_at DESC, thread_id
                LIMIT ? OFFSET ?""",
            (*parameters, page_size, (page - 1) * page_size),
        ).fetchall()

    states = _read_states([row[0] for row in rows])
    sessions = []
    for thread_id, company, job, interviewer, created_at in rows:
        state = states.get(thread_id, {})
        scores = list(state.get("scores", []))
        sessions.append(
            {
                "thread_id": thread_id,
                "company": company,
                "job": job,
                "interviewer": interviewer,
                "created_at": created_at,
                "round": state.get("round", 0),
                "scores": scores,
                "total_score": sum(scores),
            }
        )
    return sessions, total
