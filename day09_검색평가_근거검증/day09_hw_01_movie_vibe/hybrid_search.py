"""Kiwi 명사 키워드 검색과 Chroma 의미 검색을 RRF로 합칩니다."""

from functools import lru_cache

from kiwipiepy import Kiwi
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from vector_store import load_movie_documents, load_vector_store


KEYWORD_TAGS = {"NNG", "NNP", "NNB"}
FUSION_CANDIDATE_K = 10


@lru_cache(maxsize=1)
def _load_kiwi() -> Kiwi:
    """키워드 검색에 쓸 Kiwi 분석기를 한 번 불러옵니다."""
    return Kiwi()


def _tokenize_nouns(text: str) -> list[str]:
    """질문과 영화 글에서 일반명사, 고유명사, 의존명사를 뽑습니다."""
    return [
        token.form
        for token in _load_kiwi().tokenize(text)
        if token.tag in KEYWORD_TAGS
    ]


def _filtered_documents(metadata_filter: dict | None):
    """BM25 후보를 Chroma metadata 필터와 같은 영화 집합으로 제한합니다."""
    documents = load_movie_documents()
    if metadata_filter is None:
        return documents

    filtered = load_vector_store().get(
        where=metadata_filter,
        include=["metadatas"],
    )
    allowed_ids = {
        str(metadata["id"])
        for metadata in filtered["metadatas"]
        if metadata and "id" in metadata
    }
    return [
        document
        for document in documents
        if str(document.metadata["id"]) in allowed_ids
    ]


def _make_keyword_retriever(documents, k: int) -> BM25Retriever:
    """주어진 영화 집합에 대한 Kiwi 명사 BM25 검색기를 만듭니다."""
    retriever = BM25Retriever.from_documents(
        documents,
        preprocess_func=_tokenize_nouns,
    )
    retriever.k = k
    return retriever


def search_movies_hybrid(
    question: str,
    k: int = 3,
    metadata_filter: dict | None = None,
) -> list[dict]:
    """동일한 metadata 범위에서 BM25와 Chroma 순위를 RRF로 합칩니다."""
    documents = _filtered_documents(metadata_filter)
    if not documents:
        return []

    candidate_k = max(FUSION_CANDIDATE_K, k)
    keyword_retriever = _make_keyword_retriever(documents, candidate_k)
    semantic_retriever = load_vector_store().as_retriever(
        search_kwargs={
            "k": candidate_k,
            "filter": metadata_filter,
        }
    )
    hybrid_retriever = EnsembleRetriever(
        retrievers=[keyword_retriever, semantic_retriever],
        weights=[0.5, 0.5],
        c=60,
        id_key="id",
    )

    matches = hybrid_retriever.invoke(question)[:k]
    return [
        {
            "rank": rank,
            "id": document.metadata["id"],
            "title": document.metadata["title"],
            "page_content": document.page_content,
        }
        for rank, document in enumerate(matches, start=1)
    ]
