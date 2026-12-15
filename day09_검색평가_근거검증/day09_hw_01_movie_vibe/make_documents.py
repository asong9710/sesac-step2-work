"""영화 JSONL을 LangChain Document 목록으로 변환합니다."""

import json
import re
from pathlib import Path

from langchain_core.documents import Document


HERE = Path(__file__).resolve().parent
MOVIES_PATH = HERE / "data" / "movies_2026.jsonl"
DOCUMENTS_PATH = HERE / "outputs" / "movies_2026_documents.jsonl"
HANGUL_PATTERN = re.compile(r"[가-힣]")
ENGLISH_PATTERN = re.compile(r"[A-Za-z]")


def _join_names(names: list[str]) -> str:
    return ", ".join(names) if names else "정보 없음"


def make_movie_document(movie: dict) -> Document:
    """영화 한 건을 검색용 본문과 구조화 metadata를 가진 Document로 만듭니다."""
    runtime = f"{movie['runtime']}분" if movie["runtime"] is not None else "정보 없음"

    page_content = "\n".join(
        [
            f"제목: {movie['title']}",
            f"원제: {movie['original_title']}",
            f"개봉일: {movie['release_date']}",
            f"장르: {_join_names(movie['genres'])}",
            f"상영 시간: {runtime}",
            f"평점: {movie['vote_average']} (평가 수 {movie['vote_count']})",
            f"원어: {movie['original_language']}",
            f"감독(저장된 표기): {_join_names(movie['directors'])}",
            f"감독(원어 표기): {_join_names(movie['directors_original'])}",
            f"출연(저장된 표기): {_join_names(movie['cast'])}",
            f"출연(원어 표기): {_join_names(movie['cast_original'])}",
            f"줄거리: {movie['overview']}",
        ]
    )

    metadata = {
        "id": movie["id"],
        "title": movie["title"],
        "original_title": movie["original_title"],
        "release_date": movie["release_date"],
        "release_month": int(movie["release_date"][5:7]),
        "genres": movie["genres"],
        "runtime": movie["runtime"],
        "vote_average": movie["vote_average"],
        "vote_count": movie["vote_count"],
        "original_language": movie["original_language"],
        "directors": movie["directors"],
        "directors_original": movie["directors_original"],
        "cast": movie["cast"],
        "cast_original": movie["cast_original"],
        "poster_path": movie["poster_path"],
    }
    return Document(page_content=page_content, metadata=metadata)


def load_movie_documents() -> list[Document]:
    """영화 JSONL 파일의 각 행을 Document 하나로 변환합니다."""
    documents = []
    with MOVIES_PATH.open(encoding="utf-8") as movies_file:
        for line in movies_file:
            movie = json.loads(line)
            documents.append(make_movie_document(movie))
    return documents


def save_movie_documents(documents: list[Document]) -> None:
    """Document 목록을 다음 단계에서 다시 읽을 수 있도록 JSONL로 저장합니다."""
    with DOCUMENTS_PATH.open("w", encoding="utf-8") as output_file:
        for document in documents:
            row = {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _has_only_english_names(movie: dict) -> bool:
    names = movie["directors"] + movie["cast"]
    return bool(names) and all(
        ENGLISH_PATTERN.search(name) and not HANGUL_PATTERN.search(name)
        for name in names
    )


def main() -> None:
    documents = load_movie_documents()
    save_movie_documents(documents)
    print(f"영화 수: {len(documents)}")
    print(f"Document 수: {len(documents)}")
    print(f"결과 파일: {DOCUMENTS_PATH}")

    with MOVIES_PATH.open(encoding="utf-8") as movies_file:
        movies = [json.loads(line) for line in movies_file]
    example_index = next(
        index for index, movie in enumerate(movies) if _has_only_english_names(movie)
    )
    example = documents[example_index]
    print("감독과 출연 이름이 모두 영어 표기인 영화의 Document:")
    print("page_content:")
    print(example.page_content)
    print("metadata:")
    print(json.dumps(example.metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
