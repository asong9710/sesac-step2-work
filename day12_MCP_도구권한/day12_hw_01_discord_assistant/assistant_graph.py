"""분류와 승인 정책을 적용한 디스코드 비서 그래프."""

import json
import os
from datetime import date
from pathlib import Path
from typing import Annotated, TypedDict

from fastmcp import ClientGroup
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.mcp import MCPAdapter
from langchain_typesafe import Choice, TypeSafeClassifier
from langchain_upstage import ChatUpstage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tool_policy import create_interrupt_on, select_tools

ROOT = Path(__file__).resolve().parent
TODO_TOOLS = {
    "assistant_add_todo", "assistant_list_todos", "assistant_update_todo",
    "assistant_delete_todo", "assistant_find_public_holidays", "assistant_days_until",
}
DISCORD_TOOLS = {
    "discord_discord_read_messages", "discord_discord_send_message",
    "discord_discord_add_reaction",
}
TYPES = {
    "일정·할 일": "할 일 등록, 조회, 수정, 삭제 또는 공휴일 확인",
    "디스코드": "디스코드 채널 메시지 읽기, 요약, 보내기 또는 반응",
    "복합 요청": "할 일이나 일정 정보를 이용하고 디스코드에도 보내는 등 두 영역을 함께 사용하는 요청",
    "일반 대화": "도구가 필요 없는 일반 대화",
}
NODES = {
    "일정·할 일": "todo_agent", "디스코드": "discord_agent",
    "복합 요청": "combined_agent", "일반 대화": "chat_agent",
}


class State(TypedDict):
    messages: Annotated[list, add_messages]
    request_type: str


def make_group(todo_db=None):
    """환경 변수와 설정 파일로 두 MCP 서버를 준비합니다."""
    config = json.loads((ROOT / "mcp.json").read_text(encoding="utf-8"))
    discord_token = os.environ.get("DISCORD_TOKEN")
    if not discord_token:
        raise RuntimeError("DISCORD_TOKEN 환경 변수가 필요합니다.")
    config["mcpServers"]["discord"].setdefault("env", {})["DISCORD_TOKEN"] = discord_token
    assistant_env = config["mcpServers"]["assistant"].setdefault("env", {})
    if todo_db is not None:
        assistant_env["TODO_DB_PATH"] = str(todo_db)
    if os.environ.get("DATA_GO_KR_KEY"):
        assistant_env["DATA_GO_KR_KEY"] = os.environ["DATA_GO_KR_KEY"]
    return ClientGroup.from_config(config)


async def load_tools(adapter: MCPAdapter):
    return select_tools(await adapter.list_tools())


def build_graph(tools, checkpointer, alert_channel_id):
    """허용된 도구와 체크포인터로 README의 바깥 그래프를 만듭니다."""
    allowed = select_tools(tools)
    available = {tool.name for tool in allowed}
    missing = (TODO_TOOLS | DISCORD_TOOLS) - available
    if missing:
        raise ValueError(f"필요한 도구가 없습니다: {sorted(missing)}")
    interrupt_on = create_interrupt_on(alert_channel_id)
    jev = TypeSafeClassifier(model="jev", api_key=os.environ["TIMELY_API_KEY"],
                             base_url="https://api.timelyrouter.ai")
    llm = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")
    question = {"유형": Choice(instructions="최신 사용자 요청을 중심으로, 앞 대화를 참고해 요청의 유형을 고르세요.", criteria=TYPES)}

    async def classify(state):
        history = "\n".join(f"{message.type}: {message.content}" for message in state["messages"]
                            if message.type in {"human", "ai"} and message.content)
        result = await jev.ainvoke({"state": history, "questions": question})
        return {"request_type": result.choices["유형"].choice}

    def make_agent(names):
        selected = [tool for tool in allowed if tool.name in names]
        interrupts = {name: value for name, value in interrupt_on.items() if name in names}
        middleware = [HumanInTheLoopMiddleware(interrupt_on=interrupts)] if interrupts else []
        prompt = (f"당신은 할 일과 디스코드를 돕는 한국어 비서입니다. 오늘은 {date.today().isoformat()}입니다. "
                  f"알림 채널 ID는 {alert_channel_id}입니다. 채널 ID가 불명확하면 물어보세요. "
                  "채널 메시지를 요약할 때 읽은 메시지에 👀 반응을 답니다. "
                  "거절된 작업은 실행하지 않았다고 알리고 재시도하지 마세요. 없는 도구는 사용할 수 없다고 답하세요.")
        return create_agent(llm, selected, system_prompt=prompt, middleware=middleware)

    agents = {
        "todo_agent": make_agent(TODO_TOOLS),
        "discord_agent": make_agent(DISCORD_TOOLS),
        "combined_agent": make_agent(TODO_TOOLS | DISCORD_TOOLS),
        "chat_agent": make_agent(set()),
    }

    def node_for(agent):
        async def run(state):
            result = await agent.ainvoke({"messages": state["messages"]})
            return {"messages": result["messages"][len(state["messages"]):]}
        return run

    builder = StateGraph(State)
    builder.add_node("classify", classify)
    for name, agent in agents.items():
        builder.add_node(name, node_for(agent))
        builder.add_edge(name, END)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", lambda state: NODES[state["request_type"]],
                                  {name: name for name in agents})
    return builder.compile(checkpointer=checkpointer)
