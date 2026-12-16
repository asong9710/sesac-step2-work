"""Streamlit 대화 화면 기본 예시: Solar 와 대화합니다. 6단계에서 답을 만드는 자리에 4단계 에이전트를 연결합니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values
from langchain_upstage import ChatUpstage

HERE = Path(__file__).resolve().parent  # 이 과제 폴더. 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다
for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):  # 저장소 맨 위, 내작업, 10일차 폴더, 과제 폴더의 .env 를 차례로 읽습니다
    if (folder / ".env").exists():
        for key, value in dotenv_values(folder / ".env").items():
            if value:  # 빈 값은 건너뛰어, 같은 키는 가까운 폴더의 값이 남습니다
                os.environ[key] = value

SYSTEM_PROMPT = "너는 취업 준비생의 일정과 공부를 돕는 도우미다. 한국어로 두세 문장으로 답한다."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_llm():
    """대화에 쓸 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5",                # 답을 만들 채팅 모델 이름
                       base_url="https://api.upstage.ai/v1")  # 수업에서 쓰는 주소


def make_reply(messages):
    """지난 대화와 마지막 질문을 받아 답 글을 돌려줍니다."""
    # TODO 6단계: 아래 두 줄 대신 4단계 에이전트를 부릅니다. 앞 대화는 에이전트가 돌려준 메시지 목록을 대화 기록으로 두었다가 다음 질문과 함께 넘겨 잇습니다
    # 답에 나온 영상을 st.video 로 띄우고 사용한 도구를 보이려면 답 말풍선을 그리는 곳과 대화 기록 저장도 함께 고칩니다
    history = [("system", SYSTEM_PROMPT)] + [(m["role"], m["content"]) for m in messages]  # 시스템 지시 뒤에 지난 대화를 잇습니다
    return load_llm().invoke(history).content  # Solar 의 답 글


st.set_page_config(page_title="내 일정과 공부 도우미",  # 브라우저 탭에 보이는 제목
                   page_icon=":material/event:")      # 브라우저 탭에 보이는 아이콘
st.title("내 일정과 공부 도우미")  # 화면 맨 위 제목
st.caption("지금은 Solar 가 도구 없이 답합니다. 6단계에서 에이전트를 연결하면 공휴일, 할 일, 유튜브 영상을 찾아 답합니다.")

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("공휴일, 할 일, 공부할 영상을 물으면 답합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("예: 이번 달 공휴일에 볼 면접 준비 영상 하나 찾아 줘")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 질문을 대화 기록에 더합니다
    with st.chat_message("user"):
        st.markdown(question)  # 질문 말풍선
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):  # 답을 기다리는 동안 도는 표시
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)  # 답 말풍선
    st.session_state.messages.append({"role": "assistant", "content": reply})  # 답도 기록에 더해 다음 화면에 다시 보입니다
