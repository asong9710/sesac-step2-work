"""STDIO로 비서 MCP 서버를 띄워 각 도구를 직접 확인합니다."""

import asyncio
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from fastmcp import Client
from fastmcp.client.transports import StdioTransport


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[2]


async def main():
    source_env = dotenv_values(REPO_ROOT / ".env")
    child_env = {}
    if source_env.get("DATA_GO_KR_KEY"):
        child_env["DATA_GO_KR_KEY"] = source_env["DATA_GO_KR_KEY"]

    with tempfile.TemporaryDirectory(prefix="assistant-check-") as temp_dir:
        child_env["TODO_DB_PATH"] = str(Path(temp_dir) / "check_todos.db")
        transport = StdioTransport(
            command="uv",
            args=["run", "python", str(ROOT / "assistant_server.py")],
            cwd=str(ROOT),
            env=child_env,
        )
        async with Client(transport) as client:
            tools = await client.list_tools()
            print("도구 목록:")
            for tool in tools:
                annotations = tool.annotations
                print(
                    f"- {tool.name}: readOnlyHint={annotations.readOnlyHint}, "
                    f"destructiveHint={annotations.destructiveHint}"
                )

            async def call(name, arguments):
                result = await client.call_tool(name, arguments)
                rendered = "\n".join(item.text for item in result.content if hasattr(item, "text"))
                print(f"\n{name}:\n{rendered}")
                return rendered

            added = await call("add_todo", {"date": "2099-12-30", "task": "테스트 할 일"})
            todo_id = int(added.split("번", 1)[0])
            await call("list_todos", {})
            await call("update_todo", {"todo_id": todo_id, "date": "2099-12-31", "task": "수정한 테스트 할 일"})
            await call("list_todos", {})
            await call("delete_todo", {"todo_id": todo_id})
            await call("list_todos", {})
            await call("find_public_holidays", {"year": 2026, "month": 12})
            await call("days_until", {"target_date": "2099-12-31"})


if __name__ == "__main__":
    asyncio.run(main())
