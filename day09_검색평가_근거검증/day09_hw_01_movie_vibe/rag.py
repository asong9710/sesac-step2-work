"""검색된 영화 글을 근거로 답변합니다."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from vector_store import search_movies


HERE = Path(__file__).resolve().parent
NO_ANSWER = "제공된 영화 정보만으로는 답변할 수 없습니다."

SYSTEM_PROMPT = """너는 2026년 개봉 영화 정보를 안내하는 도우미다.

[규칙]
- 사용자의 질문에는 아래에 제공된 검색 결과만 근거로 답한다.
- 검색 결과에 없는 영화 정보나 배경지식을 추측해 덧붙이지 않는다.
- 검색 결과가 직접 뒷받침하는 내용만 답한다.
- 답변 단락의 맨 앞에 그 단락을 뒷받침하는 검색 순위를 [1위], [2위], [3위] 형식으로 한 번만 붙인다.
- 같은 영화의 근거로 답할 때는 한 단락으로 쓰고, 같은 순위 표시는 답변 전체에서 한 번만 쓴다.
- 여러 검색 결과를 근거로 쓰면 영화별로 단락을 나누고 각 단락 앞에 해당 순위를 붙인다.
- 검색 결과의 순위와 번호를 바꾸지 않는다.
- 검색 결과만으로 답을 확인할 수 없으면 아래 문장만 그대로 출력한다.
  제공된 영화 정보만으로는 답변할 수 없습니다.
- 답할 수 없는 경우에는 근거 번호, 이유, 추가 설명을 덧붙이지 않는다."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "질문: {question}\n\n검색된 영화 글:\n{context}",
        ),
    ]
)


def _load_env() -> None:
    """과제 폴더와 상위 폴더의 .env 값을 파일 위치 기준으로 읽습니다."""
    for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
        env_path = folder / ".env"
        if env_path.exists():
            for key, value in dotenv_values(env_path).items():
                if value:
                    os.environ[key] = value


@lru_cache(maxsize=1)
def load_llm() -> ChatUpstage:
    """답변 생성에 쓸 Solar 채팅 모델을 한 번 불러옵니다."""
    _load_env()
    return ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )


def answer_with_evidence(question: str, search_results: list[dict]) -> str:
    """검색 결과만 근거로 답하고, 각 문장 앞에 검색 순위를 표시합니다."""
    if not search_results:
        return NO_ANSWER

    context = "\n\n".join(
        f"[{result['rank']}위]\n{result['page_content']}"
        for result in search_results
    )
    chain = ANSWER_PROMPT | load_llm()
    response = chain.invoke({"question": question, "context": context})
    return response.content


def answer_movie_question(question: str) -> str:
    """의미 검색 상위 3편을 찾아 근거 답변을 만듭니다."""
    search_results = search_movies(question, k=3)
    return answer_with_evidence(question, search_results)


def answer_movie_question_with_metadata(question: str) -> str:
    """metadata 조건 안에서 검색한 상위 3편을 근거로 답합니다."""
    from metadata_search import search_movies_with_metadata

    search_results = search_movies_with_metadata(question, k=3)["results"]
    return answer_with_evidence(question, search_results)


def answer_movie_question_with_selected_config(question: str) -> dict:
    """선택한 검색 설정으로 찾은 영화와 근거 답변을 함께 돌려줍니다."""
    from search_configs import SELECTED_SEARCH_CONFIG, search_movies_by_config

    search = search_movies_by_config(
        question,
        SELECTED_SEARCH_CONFIG,
        k=3,
    )
    return {
        "config_name": search["config_name"],
        "criteria": search["criteria"],
        "name_match": search["name_match"],
        "metadata_filter": search["metadata_filter"],
        "fallback": search["fallback"],
        "retrieved_movies": search["results"],
        "answer": answer_with_evidence(question, search["results"]),
    }
