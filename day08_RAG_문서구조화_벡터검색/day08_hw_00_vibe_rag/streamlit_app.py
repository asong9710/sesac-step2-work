"""Streamlit 대화 화면 기본 예시: Solar 와 대화합니다. 7단계에서 답을 만드는 자리에 6단계 답 함수를 연결합니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import streamlit as st
from dotenv import load_dotenv
from langchain_upstage import ChatUpstage

load_dotenv()  # 위쪽 폴더로 올라가며 8일차 폴더의 .env 를 찾아 키를 읽습니다

SYSTEM_PROMPT = "너는 청년 복지서비스를 안내하는 도우미다. 한국어로 두세 문장으로 답한다."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_llm():
    """대화에 쓸 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5",                # 답을 만들 채팅 모델 이름
                       base_url="https://api.upstage.ai/v1")  # 수업에서 쓰는 주소


def make_reply(messages):
    """지난 대화와 마지막 질문을 받아 답 글을 돌려줍니다."""
    # TODO 7단계: 아래 두 줄 대신 6단계 답 함수에 마지막 질문 messages[-1]["content"] 를 넘겨, 안내서 근거와 쪽 번호가 붙은 답을 돌려줍니다
    history = [("system", SYSTEM_PROMPT)] + [(m["role"], m["content"]) for m in messages]
    return load_llm().invoke(history).content


st.set_page_config(page_title="청년 복지 안내",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/chat:")  # 브라우저 탭에 보이는 아이콘
st.title("청년 복지서비스 안내")
st.caption("지금은 Solar 가 안내서 없이 답합니다. 7단계에서 6단계 답 함수를 연결하면 안내서 근거와 쪽 번호가 붙은 답을 줍니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("청년 고용, 주거 지원에 관해 궁금한 것을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("예: 청년월세 지원은 얼마까지 받을 수 있어?")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
