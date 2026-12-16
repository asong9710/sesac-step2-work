"""SQLite에 할 일을 저장하고 조회·수정·삭제하는 LangChain 도구입니다."""

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from langchain_core.tools import tool
from pydantic import BaseModel, Field


DB_PATH = Path(__file__).resolve().with_name("todos.db")


@contextmanager
def _database() -> Iterator[sqlite3.Connection]:
    """데이터베이스를 열고 테이블을 준비한 뒤 연결을 닫습니다."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS todos (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                due_date TEXT NOT NULL,
                is_done INTEGER NOT NULL DEFAULT 0 CHECK (is_done IN (0, 1)),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        yield connection
        connection.commit()
    finally:
        connection.close()


def _validate_title(value: str) -> str | None:
    """제목을 다듬고 비어 있으면 안내 문장을 돌려줍니다."""
    if not value.strip():
        return "할 일 제목은 비워 둘 수 없습니다. 제목을 입력합니다."
    return None


def _validate_date(value: str) -> str | None:
    """YYYY-MM-DD 형식과 실제 달력 날짜인지 확인합니다."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식으로 입력합니다."
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return f"{value}은 존재하지 않는 날짜입니다. 날짜를 확인합니다."
    return None


class AddTodoInput(BaseModel):
    """새 할 일의 제목과 필수 마감일입니다."""

    title: str = Field(description="등록할 할 일의 내용")
    due_date: str = Field(description="필수 마감일, YYYY-MM-DD 형식")


class ListTodosInput(BaseModel):
    """전체 할 일 또는 특정 날짜의 할 일을 찾는 인자입니다."""

    due_date: str | None = Field(default=None, description="조회할 날짜(YYYY-MM-DD). 생략하면 전체 조회")


class UpdateTodoInput(BaseModel):
    """수정할 할 일 ID와 새 제목 또는 날짜입니다."""

    todo_id: int = Field(ge=1, description="수정할 할 일의 ID")
    title: str | None = Field(default=None, description="바꿀 제목. 생략하면 기존 제목 유지")
    due_date: str | None = Field(default=None, description="바꿀 마감일(YYYY-MM-DD). 생략하면 기존 날짜 유지")


class DeleteTodoInput(BaseModel):
    """삭제할 할 일 ID입니다."""

    todo_id: int = Field(ge=1, description="삭제할 할 일의 ID")


@tool(args_schema=AddTodoInput)
def add_todo(title: str, due_date: str) -> str:
    """필수 마감일이 있는 새 할 일을 등록합니다."""
    title_error = _validate_title(title)
    if title_error:
        return title_error
    date_error = _validate_date(due_date)
    if date_error:
        return date_error

    with _database() as connection:
        cursor = connection.execute(
            "INSERT INTO todos (title, due_date) VALUES (?, ?)",
            (title.strip(), due_date),
        )
        todo_id = cursor.lastrowid
    return f"할 일을 등록했습니다. (ID: {todo_id}, 마감일: {due_date})"


@tool(args_schema=ListTodosInput)
def list_todos(due_date: str | None = None) -> str:
    """할 일 전체를 보거나 특정 날짜의 할 일을 조회합니다."""
    if due_date is not None:
        date_error = _validate_date(due_date)
        if date_error:
            return date_error

    with _database() as connection:
        if due_date is None:
            rows = connection.execute(
                "SELECT id, title, due_date, is_done FROM todos ORDER BY due_date, id"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT id, title, due_date, is_done FROM todos WHERE due_date = ? ORDER BY id",
                (due_date,),
            ).fetchall()

    if not rows:
        return "등록된 할 일이 없습니다." if due_date is None else f"{due_date}에 등록된 할 일이 없습니다."
    return "\n".join(
        f"ID {row['id']}: {row['title']} (마감일: {row['due_date']}, {'완료' if row['is_done'] else '미완료'})"
        for row in rows
    )


@tool(args_schema=UpdateTodoInput)
def update_todo(todo_id: int, title: str | None = None, due_date: str | None = None) -> str:
    """할 일 ID를 지정해 제목이나 마감일을 수정합니다."""
    if title is None and due_date is None:
        return "수정할 제목이나 마감일을 입력합니다."
    if title is not None:
        title_error = _validate_title(title)
        if title_error:
            return title_error
    if due_date is not None:
        date_error = _validate_date(due_date)
        if date_error:
            return date_error

    updates = []
    values = []
    if title is not None:
        updates.append("title = ?")
        values.append(title.strip())
    if due_date is not None:
        updates.append("due_date = ?")
        values.append(due_date)
    values.append(todo_id)

    with _database() as connection:
        cursor = connection.execute(
            f"UPDATE todos SET {', '.join(updates)} WHERE id = ?", values
        )
    if cursor.rowcount == 0:
        return f"ID {todo_id}인 할 일을 찾지 못했습니다."
    return f"ID {todo_id}인 할 일을 수정했습니다."


@tool(args_schema=DeleteTodoInput)
def delete_todo(todo_id: int) -> str:
    """할 일 ID를 지정해 삭제합니다."""
    with _database() as connection:
        cursor = connection.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
    if cursor.rowcount == 0:
        return f"ID {todo_id}인 할 일을 찾지 못했습니다."
    return f"ID {todo_id}인 할 일을 삭제했습니다."


for todo_tool in (add_todo, list_todos, update_todo, delete_todo):
    todo_tool.handle_validation_error = "할 일 인자를 확인합니다. 날짜는 YYYY-MM-DD 형식, ID는 1 이상의 정수로 입력합니다."
