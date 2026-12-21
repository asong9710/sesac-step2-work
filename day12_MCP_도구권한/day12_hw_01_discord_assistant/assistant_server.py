"""할 일과 일정을 다루는 비서 MCP 서버."""

import calendar
import os
import re
import sqlite3
from datetime import date
from pathlib import Path

import requests
from dotenv import dotenv_values
from fastmcp import FastMCP
from mcp.types import ToolAnnotations


ROOT = Path(__file__).resolve().parent
TODO_DB = Path(os.environ.get("TODO_DB_PATH", ROOT / "todos.db"))
TODAY = None
SPCDE_URL = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"
DATA_KEY = dotenv_values(ROOT.parents[2] / ".env").get("DATA_GO_KR_KEY")

mcp = FastMCP("assistant")


def _connect():
    return sqlite3.connect(TODO_DB)


def _initialize_db():
    TODO_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(TODO_DB)
    conn.execute("CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY, date TEXT, task TEXT)")
    conn.close()


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False))
def add_todo(date: str, task: str) -> str:
    """date(YYYY-MM-DD) 날짜에 할 일 task를 등록하고 번호를 알려 줍니다."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    conn = _connect()
    cursor = conn.execute("INSERT INTO todos (date, task) VALUES (?, ?)", (date, task))
    conn.commit()
    conn.close()
    return f"{cursor.lastrowid}번 할 일로 {date}에 '{task}'를 등록했습니다."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def list_todos(date: str = "") -> str:
    """등록한 할 일을 번호와 함께 날짜순으로 돌려줍니다. 날짜를 비우면 전체를 봅니다."""
    conn = _connect()
    if date:
        rows = conn.execute("SELECT id, date, task FROM todos WHERE date = ? ORDER BY id", (date,)).fetchall()
    else:
        rows = conn.execute("SELECT id, date, task FROM todos ORDER BY date, id").fetchall()
    conn.close()
    if not rows:
        return "등록된 할 일이 없습니다."
    return "\n".join(f"{todo_id}번 {row_date} {task}" for todo_id, row_date, task in rows)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False))
def update_todo(todo_id: int, date: str = "", task: str = "") -> str:
    """번호로 할 일을 찾아 날짜나 내용을 바꿉니다. 비워 둔 값은 그대로 둡니다."""
    if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    conn = _connect()
    row = conn.execute("SELECT date, task FROM todos WHERE id = ?", (todo_id,)).fetchone()
    if row is None:
        conn.close()
        return f"{todo_id}번 할 일이 없습니다. list_todos로 번호 확인이 필요합니다."
    new_date, new_task = date or row[0], task or row[1]
    conn.execute("UPDATE todos SET date = ?, task = ? WHERE id = ?", (new_date, new_task, todo_id))
    conn.commit()
    conn.close()
    return f"{todo_id}번 할 일을 {new_date} '{new_task}'로 바꿨습니다."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
def delete_todo(todo_id: int) -> str:
    """번호로 할 일을 지웁니다."""
    conn = _connect()
    deleted = conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,)).rowcount
    conn.commit()
    conn.close()
    if not deleted:
        return f"{todo_id}번 할 일이 없습니다. list_todos로 번호 확인이 필요합니다."
    return f"{todo_id}번 할 일을 지웠습니다."


def _fetch_special_days(year: int, month: int):
    if not DATA_KEY:
        return None
    response = requests.get(
        SPCDE_URL + "/getRestDeInfo",
        params={"solYear": year, "solMonth": f"{month:02d}", "ServiceKey": DATA_KEY,
                "_type": "json", "numOfRows": 50},
        timeout=10,
    )
    if not response.text.startswith("{"):
        return None
    items = response.json()["response"]["body"]["items"] or {"item": []}
    found = items["item"]
    found = found if isinstance(found, list) else [found]
    return [f"{str(item['locdate'])[:4]}-{str(item['locdate'])[4:6]}-{str(item['locdate'])[6:]} {item['dateName']}" for item in found]


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
def find_public_holidays(year: int, month: int) -> str:
    """그 해 그 달의 공휴일 날짜와 이름을 찾아 돌려줍니다."""
    if not 1 <= month <= 12:
        return "월은 1 이상 12 이하 정수입니다."
    lines = _fetch_special_days(year, month)
    if lines is None:
        return "특일 정보를 받지 못했습니다. DATA_GO_KR_KEY와 공공데이터 응답을 확인해 주세요."
    if not lines:
        return f"{year}년 {month}월에는 공휴일이 없습니다."
    return "\n".join(lines)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def days_until(target_date: str) -> str:
    """오늘부터 target_date(YYYY-MM-DD)까지 남은 날수를 셉니다."""
    text = str(target_date).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    year, month, day = (int(part) for part in text.split("-"))
    if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:
        return f"{text}은 존재하지 않는 날짜입니다. 날짜 확인이 필요합니다."
    left = (date(year, month, day) - (TODAY or date.today())).days
    if left < 0:
        return f"{text}은 이미 지난 날짜입니다."
    return f"오늘부터 {text}까지 {left}일 남았습니다."


if __name__ == "__main__":
    _initialize_db()
    mcp.run(transport="stdio")
