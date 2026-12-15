"""6단계 metadata 필터를 공통으로 쓰는 네 가지 검색 설정."""

from functools import lru_cache

from langchain_core.documents import Document

from hybrid_search import search_movies_hybrid
from metadata_search import build_metadata_search_scope
from rerank import rerank_documents
from vector_store import load_movie_documents, search_movies


CONFIG_NAMES = ("기법 없음", "하이브리드만", "리랭킹만", "둘 다")
SELECTED_SEARCH_CONFIG = "기법 없음"
RERANK_CANDIDATE_K = 10
CARD_METADATA_FIELDS = (
    "poster_path",
    "release_date",
    "genres",
    "runtime",
    "vote_average",
    "vote_count",
)


@lru_cache(maxsize=1)
def _load_movie_card_metadata() -> dict[str, dict]:
    """영화 ID별 카드 표시 metadata를 한 번 읽어 재사용합니다."""
    return {
        str(document.metadata["id"]): {
            field: document.metadata[field]
            for field in CARD_METADATA_FIELDS
        }
        for document in load_movie_documents()
    }


def _add_card_metadata(results: list[dict]) -> list[dict]:
    """검색 결과에 화면에서 쓸 포스터와 영화 정보를 보탭니다."""
    metadata_by_id = _load_movie_card_metadata()
    return [
        {**result, **metadata_by_id.get(str(result["id"]), {})}
        for result in results
    ]


def _as_documents(results: list[dict]) -> list[Document]:
    return [
        Document(
            page_content=result["page_content"],
            metadata={"id": result["id"], "title": result["title"]},
        )
        for result in results
    ]


def _search(question: str, config_name: str, k: int, metadata_filter: dict | None) -> list[dict]:
    """설정별로 검색하고 필요하면 후보 10편을 리랭킹합니다."""
    if config_name == "기법 없음":
        return search_movies(question, k=k, metadata_filter=metadata_filter)
    if config_name == "하이브리드만":
        return search_movies_hybrid(question, k=k, metadata_filter=metadata_filter)

    candidate_k = max(RERANK_CANDIDATE_K, k)
    if config_name == "리랭킹만":
        candidates = search_movies(question, k=candidate_k, metadata_filter=metadata_filter)
    elif config_name == "둘 다":
        candidates = search_movies_hybrid(question, k=candidate_k, metadata_filter=metadata_filter)
    else:
        raise ValueError(f"알 수 없는 검색 설정: {config_name}. 사용할 수 있는 설정: {', '.join(CONFIG_NAMES)}")
    return rerank_documents(question, _as_documents(candidates))


def search_movies_by_config(
    question: str,
    config_name: str,
    k: int = 3,
    scope: dict | None = None,
) -> dict:
    """공통 metadata 필터를 적용해 지정한 검색 설정의 상위 영화를 돌려줍니다.

    같은 질문의 여러 설정을 비교할 때 scope를 한 번 만들고 공유하면
    metadata 추출 결과가 설정별로 달라지지 않습니다.
    """
    if config_name not in CONFIG_NAMES:
        raise ValueError(f"알 수 없는 검색 설정: {config_name}. 사용할 수 있는 설정: {', '.join(CONFIG_NAMES)}")
    if scope is None:
        scope = build_metadata_search_scope(question)
    criteria = scope["criteria"]
    metadata_filter = scope["metadata_filter"]
    results = _search(question, config_name, k, metadata_filter)
    fallback = None
    applied_filter = metadata_filter

    if metadata_filter is not None and not results:
        if criteria.get("movie_title"):
            applied_filter = {"title": criteria["movie_title"]}
            results = _search(question, config_name, k, applied_filter)
            fallback = "조건 조합에 맞는 영화가 없어 제목 조건만 적용했습니다."
        else:
            applied_filter = None
            results = _search(question, config_name, k, applied_filter)
            fallback = "조건에 맞는 영화가 없어 필터를 풀고 검색했습니다."

    return {
        "config_name": config_name,
        "criteria": criteria,
        "name_match": scope["name_match"],
        "metadata_filter": applied_filter,
        "fallback": fallback,
        "results": _add_card_metadata(results),
    }
