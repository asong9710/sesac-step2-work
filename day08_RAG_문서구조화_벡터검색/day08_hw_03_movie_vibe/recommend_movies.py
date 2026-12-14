"""Extract movie-search conditions, retrieve matching movies, and write a grounded reply."""

from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field

from embed_and_store_movies import load_vector_store
from search_movies import RESULT_LIMIT, search_movies


class MovieConditions(BaseModel):
    """Search conditions extracted from one Korean movie question."""

    search_query: str = Field(description="줄거리 의미 검색에 사용할 짧은 검색어")
    genre_name: str | None = Field(
        default=None,
        description="DB 장르 목록에 있는 정확한 장르명. 조건이 없으면 null",
    )
    release_months: list[int] | None = Field(
        default=None,
        description="개봉 월 조건. 겨울은 [12, 1, 2], 상반기는 [1, 2, 3, 4, 5, 6], 두 달 전은 [10]",
    )
    rating_target: float | None = Field(
        default=None,
        description="가까운 순으로 정렬할 목표 평점. 평점 조건이 없으면 null",
    )


class RecommendationAnswer(BaseModel):
    """A concise recommendation grounded in retrieved movie records."""

    answer: str = Field(description="검색된 영화만 근거로 쓴 한국어 추천 답변")


CONDITION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "질문에서 영화 검색 조건을 추출한다. genre_name은 다음 DB 장르 중 정확한 이름만 사용한다: "
            "SF, TV 영화, 가족, 공포, 다큐멘터리, 드라마, 로맨스, 모험, 미스터리, 범죄, "
            "서부, 스릴러, 애니메이션, 액션, 역사, 음악, 전쟁, 코미디, 판타지. "
            "겨울은 12, 1, 2월이고 상반기는 1~6월이다. 이 과제에서 '개봉한 지 두 달'은 "
            "10월 개봉으로 해석한다. 평점이 목표값에 가깝다는 요청은 rating_target으로 추출한다. "
            "질문에서 찾을 영화의 주제나 의미를 search_query에 짧게 적고, 없는 조건은 null로 둔다.",
        ),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "너는 영화 추천 도우미다. 제공된 검색 결과에 있는 영화만 추천한다. "
            "제목을 정확히 쓰고, 장르·개봉일·평점·줄거리 정보는 컨텍스트에 있을 때만 언급한다. "
            "검색 결과가 없으면 조건에 맞는 영화를 찾지 못했다고 답한다. 한국어로 간결하게 답한다.",
        ),
        (
            "human",
            "사용자 질문: {question}\n"
            "추출 조건: {conditions}\n"
            "검색된 영화:\n{movies}",
        ),
    ]
)


@lru_cache(maxsize=1)
def load_recommender_models() -> tuple[Any, Any, Any]:
    """Create and reuse the vector store and Solar models for this process."""
    load_dotenv()
    condition_model = ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    ).with_structured_output(MovieConditions)
    answer_model = ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    ).with_structured_output(RecommendationAnswer)
    return load_vector_store(), condition_model, answer_model


def conditions_to_filter(conditions: MovieConditions) -> dict[str, Any] | None:
    """Convert extracted genre and month values into a Chroma where filter."""
    clauses: list[dict[str, Any]] = []

    if conditions.genre_name:
        clauses.append({"genre_names": {"$contains": conditions.genre_name}})

    months = sorted(set(conditions.release_months or []))
    if months:
        invalid_months = [month for month in months if month < 1 or month > 12]
        if invalid_months:
            raise ValueError(f"개봉 월은 1~12여야 합니다: {invalid_months}")
        if len(months) == 1:
            clauses.append({"release_month": {"$eq": months[0]}})
        else:
            clauses.append(
                {
                    "$or": [
                        {"release_month": {"$eq": month}}
                        for month in months
                    ]
                }
            )

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def format_movie_context(movies: list[dict[str, Any]]) -> str:
    """Format retrieved records without adding facts from outside the database."""
    if not movies:
        return "검색 결과 없음"

    entries = []
    for index, movie in enumerate(movies, start=1):
        entries.append(
            f"{index}. 제목: {movie['title']}\n"
            f"   장르: {', '.join(movie['genre_names']) or '미분류'}\n"
            f"   개봉일: {movie['release_date']}\n"
            f"   평점: {movie['vote_average']}\n"
            f"   줄거리: {movie['page_content']}"
        )
    return "\n".join(entries)


def recommend_movie(question: str) -> dict[str, Any]:
    """Extract conditions, search Chroma, and return movies with a grounded answer."""
    vector_store, condition_model, answer_model = load_recommender_models()
    conditions: MovieConditions = (CONDITION_PROMPT | condition_model).invoke(
        {"question": question}
    )
    where = conditions_to_filter(conditions)

    # Retrieve all matching candidates when ranking by target rating so the top five
    # are chosen by rating closeness, not only from the semantic top five.
    search_limit = (
        len(vector_store.get()["ids"])
        if conditions.rating_target is not None
        else RESULT_LIMIT
    )
    movies = search_movies(
        vector_store,
        query=conditions.search_query,
        where=where,
        k=search_limit,
    )

    if conditions.rating_target is not None:
        movies.sort(
            key=lambda movie: (
                abs(movie["vote_average"] - conditions.rating_target),
                movie["distance"],
            )
        )
        movies = movies[:RESULT_LIMIT]

    answer: RecommendationAnswer = (ANSWER_PROMPT | answer_model).invoke(
        {
            "question": question,
            "conditions": conditions.model_dump(),
            "movies": format_movie_context(movies),
        }
    )

    return {
        "question": question,
        "search_query": conditions.search_query,
        "conditions": conditions.model_dump(),
        "filter": where,
        "movies": movies,
        "answer": answer.answer,
    }


def main() -> None:
    questions = [
        "겨울에 개봉한 영화 중에 공포 영화 있어?",
        "개봉한지 두달 된 영화 중에 로맨스 영화 추천해줘",
        "상반기에 개봉한 영화 중에 평점이 7.77에 가까운 영화 추천해줘",
    ]
    for question in questions:
        result = recommend_movie(question)
        print(f"질문: {result['question']}")
        print(f"검색어: {result['search_query']}")
        print(f"조건: {result['conditions']}")
        print(f"필터: {result['filter']}")
        print(f"찾은 영화: {[movie['title'] for movie in result['movies']]}")
        print(f"추천 답: {result['answer']}\n")


if __name__ == "__main__":
    main()
