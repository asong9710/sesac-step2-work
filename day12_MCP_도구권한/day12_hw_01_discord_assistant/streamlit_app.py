"""Streamlit 대화 화면 기본 예시: Solar 가 미니 비서로 대화합니다. 5단계에서 답을 만드는 자리에 4단계 그래프를 연결하고, 승인과 거절 버튼을 둡니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values
from langchain_upstage import ChatUpstage

HERE = Path(__file__).resolve().parent  # 이 과제 폴더. 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다


def load_env():
    """이 폴더에서 위로 올라가며 .env 와 pyproject.toml 이 함께 있는 저장소 맨 위 폴더를 찾아 그 .env 를 환경 변수로 둡니다. 없으면 가장 가까운 위쪽 .env 를 읽습니다."""
    folders = [HERE, *HERE.parents]  # 이 폴더부터 맨 위 폴더까지
    tops = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]  # 저장소 맨 위
    nearest = [folder for folder in folders if (folder / ".env").is_file()]  # 맨 위를 못 찾으면 가장 가까운 위쪽 .env
    for folder in (tops or nearest)[:1]:  # 찾은 폴더 하나의 .env 만 읽습니다
        for key, value in dotenv_values(folder / ".env").items():  # 키 이름과 값(UPSTAGE_API_KEY 등)
            if value:  # 빈 값은 쓰지 않습니다
                os.environ[key] = value


load_env()

SYSTEM_PROMPT = "너는 스터디 디스코드 서버와 내 할 일을 돕는 미니 비서다. 한국어 두세 문장으로 답한다."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_llm():
    """대화에 쓸 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5",                # 답을 만들 채팅 모델 이름
                       base_url="https://api.upstage.ai/v1")  # 수업에서 쓰는 주소


def make_reply(messages):
    """대화 기록을 받아 비서의 답을 돌려줍니다."""
    # TODO 5단계: 대화를 저장한 그래프를 비동기로 부릅니다
    service = graph_service()
    thread_id = st.session_state.thread_id
    result = service.call(service.ask(thread_id, messages[-1]["content"]))
    state = service.call(service.state(thread_id))
    st.session_state.pending = result.get("__interrupt__", ())
    if st.session_state.pending:
        return "승인 또는 거절을 선택해 주세요."
    answer = state.values["messages"][-1].content
    return answer if isinstance(answer, str) else str(answer)


st.set_page_config(page_title="디스코드 미니 비서",          # 브라우저 탭에 보이는 제목
                   page_icon=":material/forum:")          # 브라우저 탭에 보이는 아이콘
st.title("디스코드 미니 비서")  # 화면 맨 위 제목
st.caption("지금은 Solar 가 그래프와 MCP 도구 없이 답합니다. 내 할 일과 디스코드 채널을 모르고, 알림을 보내지 못합니다.")

if not os.getenv("UPSTAGE_API_KEY"):  # 값을 화면에 보이지 않고 있는지만 확인합니다
    st.warning("저장소 맨 위 .env 에 UPSTAGE_API_KEY 를 적고 앱을 다시 켭니다.")
    st.stop()
later = [name for name in ("TIMELY_API_KEY", "DATA_GO_KR_KEY", "YOUTUBE_API_KEY", "DISCORD_TOKEN", "DISCORD_ALERT_CHANNEL_ID") if not os.getenv(name)]  # 그래프와 MCP 서버를 연결하면 쓰는 키
if later:
    st.info(f"저장소 맨 위 .env 에 아직 {', '.join(later)} 가 없습니다. 준비 절과 2단계를 마치면 적습니다.")

# TODO 5단계: 비동기 그래프 서비스와 저장된 thread_id를 준비합니다
import asyncio
import atexit
import uuid
import sqlite3
import threading
from concurrent.futures import Future
from contextlib import AsyncExitStack
from langchain.mcp import MCPAdapter
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from assistant_graph import build_graph, load_tools, make_group

class GraphService:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.ready = Future()
        threading.Thread(target=self._run, daemon=True).start()
        self.ready.result()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._open())
        self.loop.run_forever()

    async def _open(self):
        self.stack = AsyncExitStack()
        await self.stack.__aenter__()
        self.adapter = await self.stack.enter_async_context(MCPAdapter(make_group()))
        self.saver = await self.stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(HERE / "checkpoint.db")))
        self.graph = build_graph(await load_tools(self.adapter), self.saver, os.environ["DISCORD_ALERT_CHANNEL_ID"])
        self.ready.set_result(True)

    async def close(self):
        await self.stack.aclose()
        self.loop.stop()

    def call(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    async def ask(self, thread_id, question):
        return await self.graph.ainvoke({"messages": [("user", question)]}, {"configurable": {"thread_id": thread_id}})

    async def decide(self, thread_id, decisions):
        return await self.graph.ainvoke(Command(resume={"decisions": decisions}), {"configurable": {"thread_id": thread_id}})

    async def state(self, thread_id):
        return await self.graph.aget_state({"configurable": {"thread_id": thread_id}}, subgraphs=True)

@st.cache_resource
def graph_service():
    service = GraphService()
    atexit.register(lambda: service.call(service.close()))
    return service

@st.cache_resource
def _conversation_db_ready():
    with sqlite3.connect(HERE / "conversations.db") as db:
        db.execute("CREATE TABLE IF NOT EXISTS conversations (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)")
    return True

_conversation_db_ready()
with sqlite3.connect(HERE / "conversations.db") as db:
    conversations = db.execute("SELECT thread_id, title FROM conversations ORDER BY rowid DESC").fetchall()
if "thread_id" not in st.session_state:
    if conversations:
        st.session_state.thread_id = conversations[0][0]
    else:
        st.session_state.thread_id = str(uuid.uuid4())
        with sqlite3.connect(HERE / "conversations.db") as db:
            db.execute("INSERT OR IGNORE INTO conversations VALUES (?, ?)", (st.session_state.thread_id, "새 대화"))
        with sqlite3.connect(HERE / "conversations.db") as db:
            conversations = db.execute("SELECT thread_id, title FROM conversations ORDER BY rowid DESC").fetchall()
if st.sidebar.button("새 대화"):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.pending = ()
    with sqlite3.connect(HERE / "conversations.db") as db:
        db.execute("INSERT INTO conversations VALUES (?, ?)", (st.session_state.thread_id, "새 대화"))
    st.rerun()
labels = {f"{title} · {tid[:8]}": tid for tid, title in conversations}
selected = st.sidebar.selectbox("대화", list(labels), index=next((i for i, (tid, _) in enumerate(conversations) if tid == st.session_state.thread_id), 0))
if labels[selected] != st.session_state.thread_id:
    st.session_state.thread_id = labels[selected]
    st.session_state.pending = ()
    if os.getenv("DISCORD_TOKEN") and os.getenv("TIMELY_API_KEY") and os.getenv("DISCORD_ALERT_CHANNEL_ID"):
        snapshot = graph_service().call(graph_service().state(st.session_state.thread_id))
        st.session_state.messages = [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": str(m.content)}
                                     for m in snapshot.values.get("messages", []) if isinstance(m, (HumanMessage, AIMessage))]
        st.session_state.pending = tuple(i for task in snapshot.tasks if task.state for i in task.state.interrupts)
    else:
        st.session_state.messages = []
    st.rerun()

if "messages" not in st.session_state and os.getenv("DISCORD_TOKEN") and os.getenv("TIMELY_API_KEY") and os.getenv("DISCORD_ALERT_CHANNEL_ID"):
    service = graph_service()
    snapshot = service.call(service.state(st.session_state.thread_id))
    st.session_state.messages = [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": str(m.content)}
                                 for m in snapshot.values.get("messages", []) if isinstance(m, (HumanMessage, AIMessage))]
    st.session_state.pending = tuple(i for task in snapshot.tasks if task.state for i in task.state.interrupts)

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 비서, user 는 나입니다
    st.markdown("할 일과 일정, 디스코드 채널에 대해 말로 부탁합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# TODO 5단계: 승인·거절을 같은 thread_id로 재개합니다
pending = st.session_state.get("pending", ())
if pending:
    interrupt = pending[0]
    requests = interrupt.value.get("action_requests", [])
    st.warning("도구 실행 승인 대기")
    for action in requests:
        st.code(f"{action['name']}\n{action['args']}")
    approve, reject = st.columns(2)
    approved = approve.button("승인", type="primary")
    rejected = reject.button("거절")
    if approved or rejected:
        decisions = [{"type": "approve" if approved else "reject", **({} if approved else {"message": "사용자가 거절했습니다."})} for _ in requests]
        st.session_state.pending = ()
        service = graph_service()
        outcome = service.call(service.decide(st.session_state.thread_id, decisions))
        snap = service.call(service.state(st.session_state.thread_id))
        st.session_state.messages = [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": str(m.content)}
                                     for m in snap.values.get("messages", []) if isinstance(m, (HumanMessage, AIMessage))]
        st.session_state.pending = outcome.get("__interrupt__", ())
        st.rerun()
question = st.chat_input("예: 오늘 할 일 추천해 줘", disabled=bool(pending))  # 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 내 말을 대화 기록에 더합니다
    with st.chat_message("user"):
        st.markdown(question)  # 내 말 말풍선
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):  # 답을 기다리는 동안 도는 표시
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)  # 답 말풍선
    st.session_state.messages.append({"role": "assistant", "content": reply})  # 답도 기록에 더해 다음 화면에 다시 보입니다
    if len(st.session_state.messages) == 2:
        with sqlite3.connect(HERE / "conversations.db") as db:
            db.execute("UPDATE conversations SET title = ? WHERE thread_id = ?", (question[:32], st.session_state.thread_id))
