"""CrossEncoder로 영화 후보를 재정렬합니다."""

from functools import lru_cache

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


MODEL_NAME = "dragonkue/bge-reranker-v2-m3-ko"


@lru_cache(maxsize=1)
def load_reranker() -> CrossEncoder:
    """리랭커 모델을 한 번 불러와 재사용합니다."""
    return CrossEncoder(MODEL_NAME)


def rerank_documents(question: str, documents: list[Document]) -> list[dict]:
    """후보 영화를 관련도 순으로 정렬해 상위 3편과 점수를 돌려줍니다."""
    if not documents:
        return []

    pairs = [(question, document.page_content) for document in documents]
    scores = load_reranker().predict(pairs)
    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:3]

    return [
        {
            "rank": rank,
            "id": document.metadata["id"],
            "title": document.metadata["title"],
            "score": float(score),
            "page_content": document.page_content,
        }
        for rank, (document, score) in enumerate(ranked, start=1)
    ]
