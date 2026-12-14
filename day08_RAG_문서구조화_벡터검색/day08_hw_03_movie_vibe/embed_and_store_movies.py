"""Embed movie Documents and store them in a persistent Chroma collection."""

import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_upstage import UpstageEmbeddings


FOLDER = Path(__file__).resolve().parent
DOCUMENTS_PATH = FOLDER / "outputs" / "tmdb_movie_documents.jsonl"
CHROMA_PATH = FOLDER / "chroma_db"
COLLECTION_NAME = "movies_2026"


def load_documents() -> list[Document]:
    """Read the saved JSONL and omit empty genre arrays from Chroma metadata."""
    documents = []
    with DOCUMENTS_PATH.open(encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue

            record = json.loads(line)
            metadata = dict(record["metadata"])
            if not metadata["genre_names"]:
                metadata.pop("genre_names")
            documents.append(
                Document(page_content=record["page_content"], metadata=metadata)
            )
    return documents


def load_vector_store() -> Chroma:
    """Open the persistent Chroma collection with Solar embeddings and cosine distance."""
    load_dotenv()
    embeddings = UpstageEmbeddings(model="solar-embedding-2")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def ingest_movies() -> tuple[int, int, int]:
    """Upsert all movies by stable TMDB IDs and remove records no longer in the input."""
    documents = load_documents()
    ids = [f"tmdb-{document.metadata['movie_id']}" for document in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("영화 ID가 중복됩니다. 입력 Document를 확인하세요.")

    vector_store = load_vector_store()
    before_count = len(vector_store.get()["ids"])
    existing_ids = set(vector_store.get()["ids"])

    vector_store.add_documents(documents=documents, ids=ids)

    stale_ids = existing_ids - set(ids)
    if stale_ids:
        vector_store.delete(ids=sorted(stale_ids))

    after_count = len(vector_store.get()["ids"])
    return len(documents), before_count, after_count


def main() -> None:
    movie_count, before_count, after_count = ingest_movies()
    print(f"읽은 영화 Document 수: {movie_count}")
    print(f"적재 전 Chroma 영화 수: {before_count}")
    print(f"적재 후 Chroma 영화 수: {after_count}")
    print(f"저장 위치: {CHROMA_PATH.relative_to(FOLDER)}")


if __name__ == "__main__":
    main()
