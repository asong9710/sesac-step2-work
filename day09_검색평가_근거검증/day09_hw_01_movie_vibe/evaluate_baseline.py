"""골든셋으로 영화 RAG의 DeepEval 기준선 6지표를 계산합니다."""

import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "120")

import pandas as pd
from deepeval.test_case import LLMTestCase

from eval_tools import METRIC_NAMES, run_metrics, score_table, six_metrics
from rag import answer_with_evidence
from vector_store import search_movies

GOLDEN_PATH = HERE / "outputs" / "golden_dataset.jsonl"
OUTPUT_PATH = HERE / "outputs" / "baseline_deepeval.json"
GENERATIVE_METRICS = ["Faithfulness", "Answer Relevancy", "Answer Correctness"]
RETRIEVAL_METRICS = ["Context Precision", "Context Recall", "Context Relevancy"]


def load_goldens():
    with GOLDEN_PATH.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def evaluate_baseline():
    """RAG 실행 결과와 DeepEval 문항별 점수, 이유, 평균을 JSON으로 저장합니다."""
    goldens = load_goldens()
    metrics = six_metrics()
    case_metadata = {}
    inside_cases = []
    outside_cases = []

    for number, golden in enumerate(goldens, start=1):
        retrieved = search_movies(golden["input"], k=3)
        answer = answer_with_evidence(golden["input"], retrieved)
        metric_answer = re.sub(r"(?m)^\s*\[\d+위\]\s*", "", answer).strip()
        retrieval_context = [
            f"[{item['rank']}위]\n{item['page_content']}" for item in retrieved
        ]
        test_case = LLMTestCase(
            input=golden["input"],
            actual_output=metric_answer,
            expected_output=golden["expected_output"],
            retrieval_context=retrieval_context,
            name=str(number),
        )
        case_metadata[number] = {
            "id": golden["id"],
            "question_type": golden["question_type"],
            "input": golden["input"],
            "expected_output": golden["expected_output"],
            "actual_output": answer,
            "metric_actual_output": metric_answer,
            "retrieved_movies": [
                {"rank": item["rank"], "id": item["id"], "title": item["title"]}
                for item in retrieved
            ],
            "in_doc": golden.get("source_movie_id") is not None,
        }
        if case_metadata[number]["in_doc"]:
            inside_cases.append(test_case)
        else:
            outside_cases.append(test_case)

    inside_scores = run_metrics(inside_cases, metrics, max_concurrent=3)
    score_tables = [inside_scores]
    if outside_cases:
        score_tables.append(
            run_metrics(outside_cases, {"Answer Correctness": metrics["Answer Correctness"]}, max_concurrent=3)
        )
    scores = pd.concat(score_tables, ignore_index=True)
    scores["문항"] = scores["문항"].astype(int)

    scored_by_number = {}
    for number, group in scores.groupby("문항", sort=True):
        metric_rows = group.to_dict(orient="records")
        scored_by_number[number] = {
            row["지표"]: {"score": row["점수"], "success": row["통과"], "reason": row["이유"]}
            for row in metric_rows
        }

    item_results = []
    for number, original in case_metadata.items():
        meta = dict(original)
        expected_metrics = METRIC_NAMES if meta["in_doc"] else ["Answer Correctness"]
        observed = scored_by_number.get(number, {})
        meta["metrics"] = {
            name: observed.get(name, {"score": None, "success": False, "reason": "판정 결과가 생성되지 않았습니다."})
            for name in expected_metrics
        }
        available = [
            value["score"] for value in meta["metrics"].values()
            if isinstance(value["score"], (int, float)) and math.isfinite(value["score"])
        ]
        meta["mean_score"] = round(sum(available) / len(available), 4) if available else None
        meta["valid_metric_count"] = len(available)
        item_results.append(meta)

    metric_means = score_table(scores).dropna().to_dict()
    in_doc_scores = scores[scores["문항"].isin(
        [number for number, meta in case_metadata.items() if meta["in_doc"]]
    )]
    metric_group_means = {
        "생성": round(in_doc_scores[in_doc_scores["지표"].isin(GENERATIVE_METRICS)]["점수"].mean(), 4),
        "검색": round(in_doc_scores[in_doc_scores["지표"].isin(RETRIEVAL_METRICS)]["점수"].mean(), 4),
    }
    by_type = {meta["question_type"]: {} for meta in case_metadata.values()}
    for question_type, group in scores.groupby(
        scores["문항"].map(lambda number: case_metadata[number]["question_type"]), sort=True
    ):
        by_type[question_type] = {
            name: round(value, 4)
            for name, value in group.groupby("지표")["점수"].mean().items()
            if pd.notna(value) and math.isfinite(value)
        }

    in_doc_items = [
        item for item in item_results
        if item["in_doc"] and item["valid_metric_count"] == len(METRIC_NAMES)
    ]
    lowest_three = sorted(in_doc_items, key=lambda item: (item["mean_score"], item["id"]))[:3]
    result = {
        "judge_model": "solar-pro-4",
        "metrics": METRIC_NAMES,
        "evaluation_note": "문서 안 문항은 6지표, 문서 밖 문항은 Answer Correctness만 평가했습니다. 문항 평균과 생성/검색 비교는 문서 안 문항만 포함합니다.",
        "means_by_metric": metric_means,
        "means_by_question_type": by_type,
        "means_by_group_in_doc": metric_group_means,
        "lowest_three_in_doc": lowest_three,
        "items": item_results,
    }
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    result = evaluate_baseline()
    print(f"평가 결과 저장: {OUTPUT_PATH}")
    print(json.dumps({
        "means_by_metric": result["means_by_metric"],
        "means_by_question_type": result["means_by_question_type"],
        "means_by_group_in_doc": result["means_by_group_in_doc"],
        "lowest_three_in_doc": result["lowest_three_in_doc"],
    }, ensure_ascii=False, indent=2))
