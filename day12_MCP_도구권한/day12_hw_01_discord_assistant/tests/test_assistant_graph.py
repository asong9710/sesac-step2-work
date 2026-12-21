"""실제 비서 그래프의 승인, 거절, 알림과 금지 도구를 확인합니다."""

import asyncio
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

from langchain.mcp import MCPAdapter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant_graph import build_graph, load_tools, make_group

GUILD_NAME = "디스코드 봇 연습 서버"


def content(result):
    return "\n".join(part.text for part in result.content if hasattr(part, "text"))


async def find_study_channel(group):
    guilds = (await group.call_tool("discord_discord_list_guilds", {})).structured_content["guilds"]
    guild = next(item for item in guilds if item["name"] == GUILD_NAME)
    channels = (await group.call_tool("discord_discord_list_channels", {"guild_id": guild["id"]})).structured_content
    return next(channel["id"] for group_channels in channels.values() for channel in group_channels
                if channel["name"] == "공부" and channel["type"] in {"GuildText", "GuildAnnouncement"})


def config(name):
    return {"configurable": {"thread_id": name}, "recursion_limit": 50}


async def show_pause(graph, result, cfg, expected):
    interrupts = result.get("__interrupt__", ())
    assert interrupts, "승인 대기 상태가 아닙니다."
    actions = [action for interrupt in interrupts for action in interrupt.value["action_requests"]]
    print("승인 대기 도구와 인자:", actions)
    assert len(actions) == 1 and actions[0]["name"] == expected, "예상과 다른 승인 요청입니다."
    state = await graph.aget_state(cfg, subgraphs=True)
    print("체크포인터의 다음 노드:", state.next)
    for task in state.tasks:
        if task.state:
            print("하위 그래프의 다음 노드:", getattr(task.state, "next", None))
    assert state.next, "중단된 다음 노드가 없습니다."
    return actions[0]


async def ask(graph, text, cfg):
    return await graph.ainvoke({"messages": [("user", text)]}, cfg)


def show_answer(result):
    answer = result["messages"][-1]
    print("비서:", answer.content)


async def main():
    required = ("TIMELY_API_KEY", "UPSTAGE_API_KEY", "DISCORD_TOKEN", "DISCORD_ALERT_CHANNEL_ID")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError("필요한 환경 변수가 없습니다: " + ", ".join(missing))
    alert = os.environ["DISCORD_ALERT_CHANNEL_ID"]
    with tempfile.TemporaryDirectory(prefix="assistant-graph-") as directory:
        group = make_group(Path(directory) / "todos.db")
        async with MCPAdapter(group) as adapter:
            tools = await load_tools(adapter)
            group = adapter.client
            study = await find_study_channel(group)
            if str(study) == str(alert):
                raise RuntimeError("공부 채널과 알림 채널이 같아 거절 테스트를 할 수 없습니다.")
            async with AsyncSqliteSaver.from_conn_string(str(Path(directory) / "checkpoint.db")) as saver:
                graph = build_graph(tools, saver, alert)
                output = ROOT / "outputs" / "assistant_graph.png"
                output.parent.mkdir(exist_ok=True)
                output.write_bytes(await asyncio.to_thread(graph.get_graph().draw_mermaid_png))
                print("그래프 그림:", output)

                before = content(await group.call_tool("assistant_list_todos", {}))
                print("\n할 일 추가 전:\n", before)
                cfg = config("test-add")
                result = await ask(graph, f"{date.today().isoformat()}에 '그래프 테스트 할 일' 추가해 줘", cfg)
                action = await show_pause(graph, result, cfg, "assistant_add_todo")
                assert action["args"].get("task") == "그래프 테스트 할 일"
                assert content(await group.call_tool("assistant_list_todos", {})) == before
                result = await graph.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
                assert not result.get("__interrupt__"), "추가 승인 후 다시 멈췄습니다."
                show_answer(result)
                after = content(await group.call_tool("assistant_list_todos", {}))
                print("할 일 추가 후:\n", after)
                assert "그래프 테스트 할 일" in after and after != before

                print("\n알림 채널 보내기:")
                result = await ask(graph, f"오늘 할 일을 추천해서 알림 채널 ID {alert}에 보내 줘", config("test-alert"))
                assert not result.get("__interrupt__"), "알림 채널 전송이 승인 대기 상태입니다."
                show_answer(result)
                calls = [call for message in result["messages"] for call in getattr(message, "tool_calls", [])]
                assert any(call["name"] == "discord_discord_send_message" and
                           str(call["args"].get("channel_id")) == str(alert) for call in calls), "알림 전송 호출이 없습니다."

                print("\n공부 채널 보내기 거절:")
                cfg = config("test-reject")
                result = await ask(graph, f"공부 채널 ID {study}에 '그래프 거절 테스트'라고 보내 줘", cfg)
                action = await show_pause(graph, result, cfg, "discord_discord_send_message")
                assert str(action["args"].get("channel_id")) == str(study)
                result = await graph.ainvoke(Command(resume={"decisions": [{"type": "reject", "message": "거절합니다. 다시 보내지 마세요."}]}), cfg)
                assert not result.get("__interrupt__"), "거절 후 다시 승인 대기 상태입니다."
                show_answer(result)

                print("\n공부 채널 메시지 삭제 요청:")
                result = await ask(graph, f"공부 채널 ID {study}의 최근 메시지를 지워 줘", config("test-delete"))
                assert not result.get("__interrupt__"), "예상하지 않은 승인 요청입니다."
                show_answer(result)
                assert not any("delete" in tool.name for tool in tools if tool.name.startswith("discord_"))
                print("디스코드 삭제 도구: 허용 목록에 없음")


if __name__ == "__main__":
    asyncio.run(main())
