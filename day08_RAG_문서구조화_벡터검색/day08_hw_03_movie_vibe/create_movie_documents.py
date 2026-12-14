"""Build one LangChain Document per collected movie."""

import json
from pathlib import Path

from langchain_core.documents import Document


def main() -> None:
    folder = Path(__file__).resolve().parent
    output_dir = folder / "outputs"
    movies = json.loads(
        (output_dir / "tmdb_movies_2026.json").read_text(encoding="utf-8")
    )
    genres = json.loads(
        (output_dir / "tmdb_movie_genres.json").read_text(encoding="utf-8")
    )
    genre_names_by_id = {genre["id"]: genre["name"] for genre in genres}

    documents = []
    for movie in movies:
        genre_names = [
            genre_names_by_id[genre_id]
            for genre_id in movie.get("genre_ids", [])
            if genre_id in genre_names_by_id
        ]
        genre_text = ", ".join(genre_names) if genre_names else "미분류"
        page_content = (
            f"제목: {movie['title']}\n"
            f"장르: {genre_text}\n"
            f"줄거리: {movie['overview']}"
        )
        metadata = {
            "movie_id": int(movie["id"]),
            "title": movie["title"],
            "release_date": movie["release_date"],
            "release_month": int(movie["release_date"][5:7]),
            "genre_names": genre_names,
            "vote_average": float(movie["vote_average"]),
        }
        documents.append(Document(page_content=page_content, metadata=metadata))

    output_path = output_dir / "tmdb_movie_documents.jsonl"
    with output_path.open("w", encoding="utf-8") as output_file:
        for document in documents:
            record = {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    saved_documents = [
        Document(**json.loads(line))
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    expected_metadata_keys = {
        "movie_id",
        "title",
        "release_date",
        "release_month",
        "genre_names",
        "vote_average",
    }
    expected_types = {
        "movie_id": int,
        "title": str,
        "release_date": str,
        "release_month": int,
        "genre_names": list,
        "vote_average": float,
    }
    assert len(saved_documents) == len(movies)
    assert all(
        set(document.metadata) == expected_metadata_keys
        and all(
            type(document.metadata[key]) is expected_type
            for key, expected_type in expected_types.items()
        )
        and all(isinstance(name, str) for name in document.metadata["genre_names"])
        for document in saved_documents
    )

    first_document = saved_documents[0]
    print(f"저장 경로: {output_path}")
    print(f"Document 수: {len(saved_documents)} / 영화 수: {len(movies)}")
    print("첫 Document:")
    print(
        json.dumps(
            {
                "page_content": first_document.page_content,
                "metadata": first_document.metadata,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("첫 Document metadata 자료형:")
    for key, value in first_document.metadata.items():
        value_type = "list[str]" if key == "genre_names" else type(value).__name__
        print(f"{key}: {value_type}")


if __name__ == "__main__":
    main()
