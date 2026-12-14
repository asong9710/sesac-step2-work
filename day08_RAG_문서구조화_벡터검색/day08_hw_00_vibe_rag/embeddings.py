from langchain_huggingface import HuggingFaceEmbeddings


MODEL_NAME = "hotchpotch/bekko-embedding-v1-a25m"
EVALUATION_QUESTION = (
    "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 "
    "받는 구직촉진수당은 한 달에 얼마입니까?"
)


def load_embeddings() -> HuggingFaceEmbeddings:
    """Bekko 임베딩 객체를 만듭니다."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )


def main() -> None:
    embedding = load_embeddings()
    vector = embedding.embed_query(EVALUATION_QUESTION)
    vector_length = sum(value**2 for value in vector) ** 0.5

    print(f"벡터 앞 5개 값: {vector[:5]}")
    print(f"벡터 차원: {len(vector)}")
    print(f"벡터 길이: {vector_length:.6f}")


if __name__ == "__main__":
    main()
