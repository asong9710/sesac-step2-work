"""영화 Document를 Bekko 임베딩으로 Chroma에 적재하고 검색합니다."""

import json
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


HERE = Path(__file__).resolve().parent
DOCUMENTS_PATH = HERE / "outputs" / "movies_2026_documents.jsonl"
CHROMA_PATH = HERE / "chroma_db"
COLLECTION_NAME = "movies_2026"
MODEL_NAME = "hotchpotch/bekko-embedding-v1-a25m"


@lru_cache(maxsize=1)
def load_embeddings() -> HuggingFaceEmbeddings:
    """Bekko 임베딩 모델을 한 번 불러옵니다."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def load_vector_store() -> Chroma:
    """정규화된 Bekko 임베딩과 cosine 거리를 쓰는 로컬 Chroma를 엽니다."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=load_embeddings(),
        persist_directory=str(CHROMA_PATH),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def load_movie_documents() -> list[Document]:
    """1단계에서 저장한 JSONL을 LangChain Document 목록으로 읽습니다."""
    documents = []
    with DOCUMENTS_PATH.open(encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue
            row = json.loads(line)
            documents.append(
                Document(
                    page_content=row["page_content"],
                    metadata=row["metadata"],
                )
            )
    return documents


def make_movie_ids(documents: list[Document]) -> list[str]:
    """영화 metadata의 고정 ID로 중복 적재를 막을 문서 ID를 만듭니다."""
    ids = [f"movie:{document.metadata['id']}" for document in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("영화 ID가 중복됩니다. 원본 metadata를 확인하세요.")
    return ids


def ingest_documents() -> tuple[int, int, int]:
    """Document를 안정적인 ID로 적재하고 적재 전후 영화 수를 돌려줍니다."""
    documents = load_movie_documents()
    ids = make_movie_ids(documents)
    vector_store = load_vector_store()

    before_count = len(vector_store.get()["ids"])
    vector_store.add_documents(documents=documents, ids=ids)
    after_count = len(vector_store.get()["ids"])
    return len(documents), before_count, after_count


def search_movies(
    query: str, k: int = 3, metadata_filter: dict | None = None
) -> list[dict]:
    """질문과 가까운 영화 최대 k편을 선택적 metadata 필터와 함께 검색합니다."""
    vector_store = load_vector_store()
    matches = vector_store.similarity_search_with_score(
        query,
        k=k,
        filter=metadata_filter,
    )
    results = []
    for rank, (document, raw_distance) in enumerate(matches, start=1):
        distance = float(raw_distance)
        results.append(
            {
                "rank": rank,
                "id": document.metadata["id"],
                "title": document.metadata["title"],
                "similarity": 1.0 - distance,
                "distance": distance,
                "page_content": document.page_content,
            }
        )
    return results


def main() -> None:
    document_count, before_count, after_count = ingest_documents()
    print(f"Document 수: {document_count}")
    print(f"Chroma 적재 전 영화 수: {before_count}")
    print(f"Chroma 적재 후 영화 수: {after_count}")
    print(f"Chroma 저장 경로: {CHROMA_PATH.relative_to(HERE)}")


if __name__ == "__main__":
    main()
