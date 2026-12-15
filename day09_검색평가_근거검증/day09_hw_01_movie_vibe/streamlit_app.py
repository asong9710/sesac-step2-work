"""2026년 영화 정보를 근거로 답하는 Streamlit 대화 화면.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
import re
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

from rag import NO_ANSWER, answer_movie_question_with_selected_config

HERE = Path(__file__).resolve().parent  # 이 과제 폴더. 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다
for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):  # 저장소 맨 위, 내작업, 9일차 폴더, 과제 폴더의 .env 를 차례로 읽습니다
    if (folder / ".env").exists():
        for key, value in dotenv_values(folder / ".env").items():
            if value:  # 빈 값은 건너뛰어, 같은 키는 가까운 폴더의 값이 남습니다
                os.environ[key] = value

NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."  # TMDB 이용약관이 요구하는 출처 고지


def make_reply(messages):
    """마지막 질문을 9단계 답 함수에 넘겨 답과 검색 영화를 돌려줍니다."""
    return answer_movie_question_with_selected_config(messages[-1]["content"])


def _cited_ranks(answer: str) -> set[int]:
    """답변에 표시된 근거 순위를 정수 집합으로 반환합니다."""
    return {int(rank) for rank in re.findall(r"\[(\d+)위\]", answer)}


def render_movie_card(movie: dict) -> None:
    """검색 순위와 영화 정보를 한 카드로 표시합니다."""
    with st.container(border=True):
        poster_column, details_column = st.columns([1, 3])
        poster_path = movie.get("poster_path")
        with poster_column:
            if poster_path:
                st.image(
                    f"https://image.tmdb.org/t/p/w185/{poster_path.lstrip('/')}",
                    width=110,
                )
            else:
                st.caption("포스터 정보 없음")

        with details_column:
            st.markdown(f"**[{movie['rank']}위] {movie['title']}**")
            details = []
            if movie.get("release_date"):
                details.append(f"개봉일 {movie['release_date']}")
            if movie.get("genres"):
                details.append(" · ".join(movie["genres"]))
            if movie.get("runtime"):
                details.append(f"{movie['runtime']}분")
            if movie.get("vote_average") is not None:
                details.append(f"평점 {movie['vote_average']:.1f}")
            st.caption(" · ".join(details))


def render_assistant_message(message: dict) -> None:
    """답을 표시하고 답변에서 실제 인용한 영화만 카드로 보여줍니다."""
    answer = message["content"]
    st.markdown(answer)
    if answer.strip() == NO_ANSWER:
        return

    cited_ranks = _cited_ranks(answer)
    cited_movies = [
        movie
        for movie in message.get("retrieved_movies", [])
        if movie["rank"] in cited_ranks
    ]
    if cited_movies:
        st.caption("근거 영화")
        for movie in cited_movies:
            render_movie_card(movie)


st.set_page_config(page_title="2026 영화 안내",    # 브라우저 탭에 보이는 제목
                   page_icon=":material/chat:")  # 브라우저 탭에 보이는 아이콘
st.title("2026 개봉 영화 안내")  # 화면 맨 위 제목
st.caption("2026년 개봉 영화 정보에서 근거를 찾아 답합니다.")

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("2026년 개봉 영화에 관해 궁금한 것을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_assistant_message(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 크리스토퍼 놀란이 감독한 영화는 어떤 이야기야?")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 질문을 대화 기록에 더합니다
    with st.chat_message("user"):
        st.markdown(question)  # 질문 말풍선
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):  # 답을 기다리는 동안 도는 표시
            result = make_reply(st.session_state.messages)
        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "retrieved_movies": result["retrieved_movies"],
        }
        st.session_state.messages.append(assistant_message)  # 답과 근거 영화를 함께 기록해 다음 화면에서도 다시 그립니다
        render_assistant_message(assistant_message)

st.caption(NOTICE)  # 화면 아래 TMDB 고지(지우지 않음)
