"""청크를 임베딩해 로컬 Chroma 벡터 저장소에 적재합니다."""

import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
import streamlit as st

from embeddings import load_embeddings


PROJECT_DIR = Path(__file__).parent
CHUNKS_PATH = PROJECT_DIR / "outputs" / "youth_welfare_2026_chunks.jsonl"
CHROMA_PATH = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "youth_welfare_2026"
DATASET_ID = "youth_welfare_2026"
METADATA_KEYS = ("id", "page", "pdf_page", "category", "section")


def load_chunk_documents(path: Path = CHUNKS_PATH) -> list[Document]:
    """청크 JSONL을 읽고 검색에 쓸 scalar metadata만 남깁니다."""
    documents = []
    with path.open(encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue

            record = json.loads(line)
            source_metadata = record["metadata"]
            metadata = {
                key: source_metadata[key]
                for key in METADATA_KEYS
                if key in source_metadata
            }
            metadata["source"] = DATASET_ID
            documents.append(
                Document(page_content=record["page_content"], metadata=metadata)
            )
    return documents


def make_chunk_id(document: Document) -> str:
    """페이지, 원본 ID, 분류, 본문으로 같은 청크에 같은 ID를 만듭니다."""
    identity = {
        "source": DATASET_ID,
        "metadata": {
            key: document.metadata.get(key)
            for key in METADATA_KEYS
        },
        "page_content": document.page_content,
    }
    canonical_identity = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical_identity.encode("utf-8")).hexdigest()
    return f"{DATASET_ID}:{digest}"


@st.cache_resource
def load_vector_store() -> Chroma:
    """Bekko 임베딩과 cosine 거리를 쓰는 로컬 Chroma 저장소를 엽니다."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=load_embeddings(),
        persist_directory=str(CHROMA_PATH),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def ingest_chunks() -> tuple[int, int, int]:
    """청크를 안정적인 ID로 upsert하고 적재 전후 개수를 돌려줍니다."""
    documents = load_chunk_documents()
    ids = [make_chunk_id(document) for document in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("청크 ID가 중복됩니다. ID 생성 기준을 확인하세요.")

    vector_store = load_vector_store()
    before_count = len(vector_store.get()["ids"])
    existing_ids = set(
        vector_store.get(where={"source": DATASET_ID})["ids"]
    )
    vector_store.add_documents(documents=documents, ids=ids)
    stale_ids = existing_ids - set(ids)
    if stale_ids:
        vector_store.delete(ids=sorted(stale_ids))
    after_count = len(vector_store.get()["ids"])
    return len(documents), before_count, after_count


def main() -> None:
    chunk_count, before_count, after_count = ingest_chunks()
    print(f"읽은 청크 수: {chunk_count}")
    print(f"적재 전 Chroma 청크 수: {before_count}")
    print(f"적재 후 Chroma 청크 수: {after_count}")
    print(f"저장 위치: {CHROMA_PATH.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
