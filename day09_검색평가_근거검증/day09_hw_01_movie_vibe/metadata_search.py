"""질문에서 metadata 필터를 만들고 필터 안에서 영화를 검색합니다."""

import json
import re
from collections.abc import Iterable
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from rag import load_llm
from vector_store import load_movie_documents, search_movies


class FilterCriteria(BaseModel):
    """자연어 질문에서 뽑은 metadata 조건입니다."""

    movie_title: str | None = None
    genres: list[str] = Field(default_factory=list)
    genre_match: Literal["all", "any"] = "all"
    person_name: str | None = None
    person_role: Literal["감독", "출연"] | None = None
    months: list[int] = Field(default_factory=list)
    original_language: str | None = None
    vote_average_min: float | None = None
    vote_average_max: float | None = None


class NameSelection(BaseModel):
    """역할별 저장 이름 후보 중 선택한 정확한 표기입니다."""

    selected_name: str | None = None


def _unique(values: Iterable[str]) -> list[str]:
    return sorted(set(value.strip() for value in values if value and value.strip()))


def _find_movie_title(question: str, documents: list[Document]) -> str | None:
    """질문에 저장된 영화 제목이 직접 언급됐는지 확인합니다."""
    normalized_question = re.sub(r"\s+", " ", question.casefold()).strip()
    titles = sorted(
        {
            document.metadata["title"]
            for document in documents
            if document.metadata.get("title")
        },
        key=len,
        reverse=True,
    )
    for title in titles:
        normalized_title = re.sub(r"\s+", " ", title.casefold()).strip()
        if normalized_title in normalized_question:
            return title
    return None


def _remove_movie_title(question: str, movie_title: str | None) -> str:
    """사람 이름을 검증할 때 영화 제목 문자열을 질문에서 제외합니다."""
    normalized_question = re.sub(r"\s+", " ", question.casefold()).strip()
    if not movie_title:
        return normalized_question
    normalized_title = re.sub(r"\s+", " ", movie_title.casefold()).strip()
    return normalized_question.replace(normalized_title, " ", 1)


def _has_person_filter_intent(question: str) -> bool:
    """특정 인물의 영화들을 찾는 표현인지 확인합니다."""
    patterns = (
        r"(?:감독|연출)\s*(?:한|한\s*)?(?:영화|작품)",
        r"(?:출연|배우)\s*(?:한|한\s*)?(?:영화|작품)",
        r"(?:감독|연출|출연|배우)\s*작품",
    )
    return any(re.search(pattern, question) for pattern in patterns)


def _extract_criteria(question: str, documents: list[Document]) -> FilterCriteria:
    genres = _unique(
        genre
        for document in documents
        for genre in document.metadata.get("genres", [])
    )
    languages = _unique(
        document.metadata.get("original_language", "") for document in documents
    )
    prompt = f"""사용자 질문에서 영화 메타데이터 검색 조건만 추출하세요.
질문에 명시된 조건만 채우고, 알 수 없거나 언급되지 않은 값은 비워 둡니다.
장르와 원어는 반드시 아래 후보 중 하나를 그대로 고릅니다.
영화 제목을 직접 언급하고 그 영화의 감독이나 출연을 묻는 경우, 제목은 movie_title에 넣고 person_name은 비웁니다.
특정 감독이나 배우가 만든 영화들을 찾는 질문일 때만 그 이름을 person_name에 넣고 person_role을 채웁니다.
질문에 적힌 영화 제목을 사람 이름으로 해석하지 않습니다.
계절은 한국 기준 봄=3~5월, 여름=6~8월, 가을=9~11월, 겨울=12·1·2월로 월 숫자 목록에 넣습니다.
개봉 월을 직접 말하면 해당 월 숫자를 넣습니다.
평점은 질문에 있는 이상/초과/이하/미만 조건을 vote_average_min/max로 나타냅니다.
여러 장르의 조건이 모두 필요하면 genre_match=all, 하나라도 해당하면 any로 둡니다.

장르 후보: {json.dumps(genres, ensure_ascii=False)}
원어 코드 후보: {json.dumps(languages, ensure_ascii=False)}

질문: {question}"""
    criteria = load_llm().with_structured_output(FilterCriteria).invoke(prompt)
    criteria.movie_title = _find_movie_title(question, documents)
    return _keep_only_explicit_conditions(question, criteria, genres)


def _keep_only_explicit_conditions(
    question: str,
    criteria: FilterCriteria,
    available_genres: list[str],
) -> FilterCriteria:
    """모델이 질문에 없는 metadata 조건을 추론해 추가하지 않게 검증합니다."""
    normalized_question = re.sub(r"\s+", " ", question.casefold())
    person_question = _remove_movie_title(question, criteria.movie_title)

    if (
        not criteria.person_name
        or criteria.person_name.casefold() not in person_question
        or not _has_person_filter_intent(person_question)
    ):
        criteria.person_name = None
        criteria.person_role = None

    criteria.genres = [
        genre
        for genre in criteria.genres
        if genre in available_genres and genre.casefold() in normalized_question
    ]

    if not (
        any(word in normalized_question for word in ("봄", "여름", "가을", "겨울"))
        or re.search(r"\d{1,2}\s*월", normalized_question)
    ):
        criteria.months = []

    language_cues = (
        "원어",
        "원래 언어",
        "영화 언어",
        "한국 영화",
        "한국어 영화",
        "영어 영화",
        "일본 영화",
    )
    if not any(word in normalized_question for word in language_cues):
        criteria.original_language = None

    has_rating_comparison = any(
        word in normalized_question
        for word in ("이상", "초과", "이하", "미만", "넘는", "보다 높은", "보다 낮은")
    )
    has_number = re.search(r"\d+(?:\.\d+)?", normalized_question)
    if not has_rating_comparison or not has_number:
        criteria.vote_average_min = None
        criteria.vote_average_max = None

    return criteria


def _name_fields(role: str) -> tuple[str, str]:
    if role == "감독":
        return "directors", "directors_original"
    return "cast", "cast_original"


def _name_pairs(documents: list[Document], role: str) -> list[tuple[str, str]]:
    local_field, original_field = _name_fields(role)
    pairs = []
    for document in documents:
        local_names = document.metadata.get(local_field, [])
        original_names = document.metadata.get(original_field, [])
        pairs.extend(zip(local_names, original_names))
    return pairs


def _aliases_for_name(
    name: str,
    pairs: list[tuple[str, str]],
) -> list[str]:
    """같은 영화 행의 저장 표기와 원어 표기에서 이름 후보를 모읍니다."""
    normalized_name = name.strip().casefold()
    aliases = set()
    for local_name, original_name in pairs:
        if normalized_name in {local_name.strip().casefold(), original_name.strip().casefold()}:
            aliases.update((local_name, original_name))
    return sorted(aliases)


def _resolve_person_name(
    requested_name: str,
    role: str,
    documents: list[Document],
) -> tuple[list[str], str]:
    pairs = _name_pairs(documents, role)
    exact_aliases = _aliases_for_name(requested_name, pairs)
    if exact_aliases:
        return exact_aliases, "저장된 이름과 정확히 일치"

    candidates = _unique(name for pair in pairs for name in pair)
    prompt = f"""질문의 {role} 이름을 영화 데이터의 이름 후보와 맞춥니다.
질문 이름을 한글 발음으로 읽었을 때 가리키는 후보가 있으면 하나를 고르세요.
후보 문자열을 철자 그대로 selected_name에 넣으세요.
확실히 연결할 후보가 없으면 selected_name은 null로 둡니다.
후보 밖의 새 이름을 만들지 마세요.

질문 속 이름: {requested_name}
후보 목록: {json.dumps(candidates, ensure_ascii=False)}"""
    selection = load_llm().with_structured_output(NameSelection).invoke(prompt)
    selected = (selection.selected_name or "").strip()
    if selected not in candidates:
        return [], "이름 후보와 일치하지 않음"

    aliases = _aliases_for_name(selected, pairs)
    if not aliases:
        return [], "선택한 표기의 저장 위치를 찾지 못함"
    return aliases, f"후보 중 모델 선택: {selected}"


def _valid_criteria(
    criteria: FilterCriteria,
    documents: list[Document],
) -> tuple[list[str], list[int], str | None]:
    available_genres = {
        genre
        for document in documents
        for genre in document.metadata.get("genres", [])
    }
    available_languages = {
        document.metadata.get("original_language") for document in documents
    }
    genres = [genre for genre in criteria.genres if genre in available_genres]
    months = sorted({month for month in criteria.months if 1 <= month <= 12})
    language = (
        criteria.original_language
        if criteria.original_language in available_languages
        else None
    )
    return genres, months, language


def _build_where(
    criteria: FilterCriteria,
    genres: list[str],
    months: list[int],
    language: str | None,
    person_aliases: list[str],
) -> dict | None:
    conditions = []
    if criteria.movie_title:
        conditions.append({"title": criteria.movie_title})

    if genres:
        genre_conditions = [{"genres": {"$contains": genre}} for genre in genres]
        if criteria.genre_match == "any" and len(genre_conditions) > 1:
            conditions.append({"$or": genre_conditions})
        else:
            conditions.extend(genre_conditions)

    if criteria.person_role and person_aliases:
        local_field, original_field = _name_fields(criteria.person_role)
        conditions.append(
            {
                "$or": [
                    {local_field: {"$contains": alias}}
                    for alias in person_aliases
                ]
                + [
                    {original_field: {"$contains": alias}}
                    for alias in person_aliases
                ]
            }
        )

    if months:
        conditions.append({"release_month": {"$in": months}})
    if language:
        conditions.append({"original_language": language})

    rating = {}
    if criteria.vote_average_min is not None:
        rating["$gte"] = criteria.vote_average_min
    if criteria.vote_average_max is not None:
        rating["$lte"] = criteria.vote_average_max
    if rating:
        conditions.append({"vote_average": rating})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def build_metadata_search_scope(question: str) -> dict:
    """질문의 metadata 조건과 필터를 만들고 검색에 재사용할 범위를 돌려줍니다."""
    documents = load_movie_documents()
    criteria = _extract_criteria(question, documents)
    genres, months, language = _valid_criteria(criteria, documents)

    person_aliases = []
    name_match = None
    if criteria.person_name and criteria.person_role:
        person_aliases, name_match = _resolve_person_name(
            criteria.person_name,
            criteria.person_role,
            documents,
        )
        if not person_aliases:
            criteria.person_name = None
            criteria.person_role = None

    metadata_filter = _build_where(
        criteria,
        genres,
        months,
        language,
        person_aliases,
    )
    return {
        "criteria": criteria.model_dump(),
        "name_match": name_match,
        "metadata_filter": metadata_filter,
    }


def search_movies_with_metadata(question: str, k: int = 3) -> dict:
    """질문 조건을 metadata 필터로 바꾸고 그 안에서 의미 검색합니다."""
    scope = build_metadata_search_scope(question)
    criteria = scope["criteria"]
    metadata_filter = scope["metadata_filter"]
    results = search_movies(question, k=k, metadata_filter=metadata_filter)
    fallback = None
    applied_filter = metadata_filter
    if metadata_filter is not None and not results:
        if criteria["movie_title"]:
            title_filter = {"title": criteria["movie_title"]}
            results = search_movies(question, k=k, metadata_filter=title_filter)
            applied_filter = title_filter
            fallback = "조건 조합에 맞는 영화가 없어 제목 조건만 적용했습니다."
        else:
            results = search_movies(question, k=k)
            applied_filter = None
            fallback = "조건에 맞는 영화가 없어 필터를 풀고 의미 검색했습니다."

    return {
        "criteria": scope["criteria"],
        "name_match": scope["name_match"],
        "metadata_filter": applied_filter,
        "fallback": fallback,
        "results": results,
    }


def main() -> None:
    questions = [
        "제이크 시만스키 감독 영화",
        "가을에 개봉하는 SF 영화",
        "한국어 원어이고 평점 7점 이상인 영화",
    ]
    for question in questions:
        result = search_movies_with_metadata(question, k=3)
        print(f"질문: {question}")
        print(f"추출 조건: {json.dumps(result['criteria'], ensure_ascii=False)}")
        print(f"이름 매칭: {result['name_match']}")
        print(f"적용 필터: {json.dumps(result['metadata_filter'], ensure_ascii=False)}")
        print(f"fallback: {result['fallback']}")
        print(f"검색 영화: {[movie['title'] for movie in result['results']]}")
        print()


if __name__ == "__main__":
    main()
