"""Streamlit 대화 화면 기본 예시: Solar 가 면접관이 되어 대화합니다. 5단계에서 답을 만드는 자리에 4단계 그래프를 연결하고, 사이드바에 새 세션과 세션 목록을 둡니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

from session_store import (
    create_session,
    get_session_info,
    get_session_state,
    list_sessions,
    run_session,
)

HERE = Path(__file__).resolve().parent  # 이 과제 폴더. 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다


def load_env():
    """이 폴더에서 위로 올라가며 저장소 맨 위(.env 와 pyproject.toml 이 함께 있는 폴더)의 .env 를 읽어 환경 변수로 둡니다."""
    folders = [HERE, *HERE.parents]  # 이 폴더부터 맨 위 폴더까지
    tops = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]  # 저장소 맨 위
    nearest = [folder for folder in folders if (folder / ".env").is_file()]  # 맨 위를 못 찾으면 가장 가까운 위쪽 .env
    for folder in (tops or nearest)[:1]:  # 찾은 폴더 하나의 .env 만 읽습니다
        for key, value in dotenv_values(folder / ".env").items():
            if value:  # 빈 값은 쓰지 않습니다
                os.environ[key] = value


load_env()

def _reset_session_page() -> None:
    """검색어가 바뀌면 첫 페이지부터 보입니다."""
    st.session_state["session_page"] = 1


def _set_session_page(page: int) -> None:
    """세션 목록 페이지를 바꿉니다."""
    st.session_state["session_page"] = page


def _format_created_at(value: str) -> str:
    """UTC 저장 시각을 기기 현지 시각으로 짧게 표시합니다."""
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%m/%d %H:%M")
    except ValueError:
        return value


def _message_role_and_content(message) -> tuple[str, str]:
    """LangChain 대화 메시지를 화면의 말풍선 역할과 글로 바꿉니다."""
    if isinstance(message, dict):
        role = message.get("role", "assistant")
        content = message.get("content", "")
    else:
        role = "user" if getattr(message, "type", "") == "human" else "assistant"
        content = getattr(message, "content", str(message))
    return ("user" if role in ("user", "human") else "assistant"), str(content)


st.set_page_config(page_title="면접 롤플레잉",      # 브라우저 탭에 보이는 제목
                   page_icon=":material/record_voice_over:")  # 브라우저 탭에 보이는 아이콘
st.title("면접 롤플레잉")  # 화면 맨 위 제목
st.caption("회사와 직무를 정하고 면접을 연습해 보세요.")

missing = [name for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY") if not os.getenv(name)]  # 값을 화면에 보이지 않고 있는지만 확인합니다
if missing:  # TIMELY_API_KEY 는 Jev 분류 노드를 연결하면 씁니다
    st.warning(f"저장소 맨 위 .env 에 {', '.join(missing)} 를 적고 앱을 다시 켭니다.")
    st.stop()

if "selected_thread_id" not in st.session_state:
    st.session_state["selected_thread_id"] = None
if "session_page" not in st.session_state:
    st.session_state["session_page"] = 1
if "session_search" not in st.session_state:
    st.session_state["session_search"] = ""

page_size = 10
with st.sidebar:
    st.header("면접 세션")
    company = st.text_input("회사", key="new_session_company", placeholder="예: 당근")
    job = st.text_input("직무", key="new_session_job", placeholder="예: 백엔드 개발자")
    if st.button("+ 새 면접", type="primary", width="stretch"):
        try:
            st.session_state["selected_thread_id"] = create_session(company, job)
            st.session_state["session_search"] = ""
            st.session_state["session_page"] = 1
        except ValueError as error:
            st.error(str(error))

    st.divider()
    st.text_input(
        "세션 검색",
        placeholder="회사 또는 직무 검색",
        key="session_search",
        on_change=_reset_session_page,
    )
    page = st.session_state["session_page"]
    sessions, total_sessions = list_sessions(
        search=st.session_state["session_search"],
        page=page,
        page_size=page_size,
    )
    total_pages = max(1, (total_sessions + page_size - 1) // page_size)
    if page > total_pages:
        page = total_pages
        st.session_state["session_page"] = page
        sessions, total_sessions = list_sessions(
            search=st.session_state["session_search"],
            page=page,
            page_size=page_size,
        )

    st.caption(f"세션 {total_sessions}개")
    if not sessions:
        empty_message = (
            "검색 결과가 없습니다."
            if st.session_state["session_search"].strip()
            else "아직 만든 세션이 없습니다."
        )
        st.caption(empty_message)
    else:
        for session in sessions:
            thread_id = session["thread_id"]
            selected = thread_id == st.session_state["selected_thread_id"]
            if st.button(
                f"{session['company']} · {session['job']}",
                key=f"select_session_{thread_id}",
                type="primary" if selected else "secondary",
                width="stretch",
            ):
                st.session_state["selected_thread_id"] = thread_id
            interviewer = session["interviewer"] or "면접관 미선택"
            scores = " · ".join(str(score) for score in session["scores"]) or "점수 없음"
            st.caption(
                f"{interviewer} · {session['round']}/5라운드 · "
                f"{session['total_score']}/25점 · {scores} · "
                f"{_format_created_at(session['created_at'])}"
            )

    if total_pages > 1:
        previous, page_label, following = st.columns([1, 2, 1])
        previous.button(
            "‹",
            key="previous_session_page",
            disabled=page <= 1,
            on_click=_set_session_page,
            args=(page - 1,),
        )
        page_label.caption(f"{page} / {total_pages} 페이지")
        following.button(
            "›",
            key="next_session_page",
            disabled=page >= total_pages,
            on_click=_set_session_page,
            args=(page + 1,),
        )

thread_id = st.session_state["selected_thread_id"]
if thread_id:
    session = get_session_info(thread_id)
    state = get_session_state(thread_id)
    st.subheader(f"{session['company']} · {session['job']}")
    interviewer = state.get("interviewer") or session["interviewer"] or "면접관 미선택"
    st.caption(f"{interviewer} 면접 · {_format_created_at(session['created_at'])} 시작")

    scores = list(state.get("scores", []))
    round_number = state.get("round", len(scores))
    st.progress(
        min(round_number / 5, 1.0),
        text=f"라운드 {round_number}/5",
    )
    score_text = " · ".join(f"{index}라운드 {score}점" for index, score in enumerate(scores, start=1))
    st.caption(f"라운드별 점수: {score_text or '아직 없음'} · 총점 {sum(scores)}/25점")

    for message in state.get("messages", []):
        role, content = _message_role_and_content(message)
        with st.chat_message(role):
            st.markdown(content)

    question = st.chat_input("면접관을 고르거나 답변을 입력하세요")
    if question:
        with st.spinner("면접 그래프가 답변을 처리하고 있습니다"):
            run_session(thread_id, question)
        st.rerun()
else:
    st.info("새 면접을 만들거나 사이드바에서 세션을 선택해 주세요.")
