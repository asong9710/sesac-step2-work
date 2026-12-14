"""질문과 절 이름 필터로 Chroma 청크를 검색합니다."""

import json
from pathlib import Path

from vector_store import load_vector_store


PROJECT_DIR = Path(__file__).parent
OUTPUT_PATH = PROJECT_DIR / "outputs" / "youth_welfare_2026_search_results.jsonl"
RESULT_COUNT = 3

EVALUATION_QUESTIONS = [
    {
        "question": (
            "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 "
            "받는 구직촉진수당은 한 달에 얼마입니까?"
        ),
        "section": "고용지원",
    },
    {
        "question": (
            "국민내일배움카드로 훈련을 받을 때 근로장려금 수급자는 "
            "훈련비를 최대 몇 퍼센트까지 지원받습니까?"
        ),
        "section": "고용지원",
    },
    {
        "question": "창업기숙사 서울센터의 정원은 몇 명입니까?",
        "section": "고용지원",
    },
    {
        "question": "해외일경험지원사업(WELL)으로 호주에 가면 국가별 지원금은 얼마입니까?",
        "section": "고용지원",
    },
    {
        "question": "청년월세 지원으로 받을 수 있는 임대료 지원 한도는 모두 얼마입니까?",
        "section": "주거대출",
    },
]


def search_chunks(
    query: str,
    metadata_filter: dict | None = None,
    k: int = RESULT_COUNT,
    vector_store=None,
) -> list[dict]:
    """질문에 가까운 청크를 최대 k개 검색하고 거리 점수와 함께 돌려줍니다."""
    if vector_store is None:
        vector_store = load_vector_store()
    search_options = {"k": k}
    if metadata_filter is not None:
        search_options["filter"] = metadata_filter

    matches = vector_store.similarity_search_with_score(query, **search_options)
    return [
        {
            "rank": rank,
            "distance": float(distance),
            "page": document.metadata.get("page"),
            "section": document.metadata.get("section"),
            "chunk_id": document.metadata.get("id"),
            "page_content": document.page_content,
        }
        for rank, (document, distance) in enumerate(matches, start=1)
    ]


def run_evaluation_searches() -> int:
    """평가 질문을 필터 없이, 그리고 지정한 절 필터로 각각 검색해 저장합니다."""
    result_count = 0
    vector_store = load_vector_store()
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for item in EVALUATION_QUESTIONS:
            query = item["question"]
            searches = [
                ("unfiltered", None),
                ("filtered", {"section": item["section"]}),
            ]
            for search_type, metadata_filter in searches:
                for match in search_chunks(query, metadata_filter, vector_store=vector_store):
                    record = {
                        "question": query,
                        "search_type": search_type,
                        "filter": metadata_filter,
                        **match,
                    }
                    output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    result_count += 1
    return result_count


def main() -> None:
    result_count = run_evaluation_searches()
    print(f"평가 질문 수: {len(EVALUATION_QUESTIONS)}")
    print(f"검색 횟수: {len(EVALUATION_QUESTIONS) * 2}")
    print(f"저장한 검색 결과 수: {result_count}")
    print(f"결과 파일: {OUTPUT_PATH.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
