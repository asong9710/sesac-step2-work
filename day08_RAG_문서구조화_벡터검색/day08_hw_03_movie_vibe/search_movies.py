"""Search 2026 movies by plot meaning and Chroma metadata filters."""

import json
from pathlib import Path
from typing import Any

from embed_and_store_movies import load_vector_store


FOLDER = Path(__file__).resolve().parent
OUTPUT_PATH = FOLDER / "outputs" / "movie_search_missions_ABC.json"
RESULT_LIMIT = 5


def ensure_release_month_metadata(vector_store: Any) -> int:
    """Add release_month to the existing collection without re-embedding documents."""
    records = vector_store.get(include=["metadatas"])
    ids_to_update = []
    metadatas_to_update = []

    for record_id, metadata in zip(records["ids"], records["metadatas"]):
        if "release_month" in metadata:
            continue
        updated_metadata = dict(metadata)
        updated_metadata["release_month"] = int(metadata["release_date"][5:7])
        ids_to_update.append(record_id)
        metadatas_to_update.append(updated_metadata)

    if ids_to_update:
        # Metadata-only update keeps the existing embeddings unchanged.
        vector_store._collection.update(
            ids=ids_to_update,
            metadatas=metadatas_to_update,
        )

    return len(ids_to_update)


def search_movies(
    vector_store: Any,
    query: str,
    where: dict[str, Any] | None = None,
    k: int = RESULT_LIMIT,
) -> list[dict[str, Any]]:
    """Return matching movies with their Chroma cosine distances."""
    matches = vector_store.similarity_search_with_score(
        query,
        k=k,
        filter=where,
    )
    results = []
    for document, distance in matches:
        metadata = document.metadata
        results.append(
            {
                "title": metadata["title"],
                "release_date": metadata["release_date"],
                "release_month": metadata["release_month"],
                "genre_names": metadata.get("genre_names", []),
                "vote_average": metadata["vote_average"],
                "distance": float(distance),
                "page_content": document.page_content,
            }
        )
    return results


def run_missions() -> tuple[int, dict[str, Any]]:
    vector_store = load_vector_store()
    updated_count = ensure_release_month_metadata(vector_store)

    missions = {
        "A": {
            "query": "종교적인 영화",
            "filter": None,
        },
        "B": {
            "query": "12월에 개봉한 영화",
            "filter": {"release_month": {"$eq": 12}},
        },
        "C": {
            "query": "7월에 개봉한 영화",
            "filter": {
                "$and": [
                    {"release_month": {"$eq": 7}},
                    {
                        "$or": [
                            {"vote_average": {"$gte": 7.0}},
                            {
                                "$and": [
                                    {"vote_average": {"$gt": 0.0}},
                                    {"vote_average": {"$lte": 3.0}},
                                ]
                            },
                        ]
                    },
                ]
            },
        },
    }

    for mission in missions.values():
        mission["results"] = search_movies(
            vector_store,
            query=mission["query"],
            where=mission["filter"],
        )

    return updated_count, missions


def main() -> None:
    updated_count, missions = run_missions()
    OUTPUT_PATH.write_text(
        json.dumps(missions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"release_month 메타데이터 추가: {updated_count}편")
    print(f"결과 저장: {OUTPUT_PATH.relative_to(FOLDER)}")
    for label, mission in missions.items():
        print(f"미션 {label} 검색 결과: {len(mission['results'])}편")


if __name__ == "__main__":
    main()
