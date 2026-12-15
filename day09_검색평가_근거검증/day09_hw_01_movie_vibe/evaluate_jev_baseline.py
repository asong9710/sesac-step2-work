"""DeepEval 기준선과 같은 RAG 출력을 Jev로 평가합니다."""

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))

import pandas as pd
from deepeval.test_case import LLMTestCase

from eval_tools import METRIC_NAMES, run_metrics, score_table
from jev_tools import jev_metrics
from vector_store import search_movies

GOLDEN_PATH = HERE / "outputs" / "golden_dataset.jsonl"
DEEPEVAL_PATH = HERE / "outputs" / "baseline_deepeval.json"
OUTPUT_PATH = HERE / "outputs" / "baseline_jev.json"
GENERATIVE_METRICS = ["Faithfulness", "Answer Relevancy", "Answer Correctness"]
RETRIEVAL_METRICS = ["Context Precision", "Context Recall", "Context Relevancy"]


def load_goldens():
    with GOLDEN_PATH.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def run_with_retries(cases, metrics, max_retries=2, wait_seconds=30):
    """빈 점수가 있는 문항·지표만 재평가합니다."""
    table = run_metrics(cases, metrics, max_concurrent=5)
    for _ in range(max_retries):
        scores = {(int(row["문항"]), row["지표"]): row["점수"] for row in table.to_dict(orient="records")}
        missing = [
            (int(case.name), metric_name)
            for case in cases
            for metric_name in metrics
            if not isinstance(scores.get((int(case.name), metric_name)), (int, float))
            or not math.isfinite(scores[(int(case.name), metric_name)])
        ]
        if not missing:
            break
        time.sleep(wait_seconds)
        replacements = []
        for case_number, metric_name in missing:
            case = next(case for case in cases if int(case.name) == case_number)
            replacements.append(run_metrics([case], {metric_name: metrics[metric_name]}, max_concurrent=1))
        retry_table = pd.concat(replacements, ignore_index=True)
        retry_keys = {(int(row["문항"]), row["지표"]) for row in retry_table.to_dict(orient="records")}
        table = table[
            ~table.apply(lambda row: (int(row["문항"]), row["지표"]) in retry_keys, axis=1)
        ]
        table = pd.concat([table, retry_table], ignore_index=True).sort_values(["문항", "지표"]).reset_index(drop=True)
    return table


def evaluate_jev_baseline():
    goldens = load_goldens()
    deepeval = json.loads(DEEPEVAL_PATH.read_text(encoding="utf-8"))
    baseline_items = {item["id"]: item for item in deepeval["items"]}
    metrics = jev_metrics()
    case_metadata = {}
    inside_cases = []
    outside_cases = []

    for number, golden in enumerate(goldens, start=1):
        baseline_item = baseline_items[golden["id"]]
        retrieved = search_movies(golden["input"], k=3)
        movie_ids = [item["id"] for item in retrieved]
        baseline_movie_ids = [item["id"] for item in baseline_item["retrieved_movies"]]
        if movie_ids != baseline_movie_ids:
            raise RuntimeError(f"{golden['id']}의 검색 결과가 DeepEval 기준선과 달라 같은 조건으로 비교할 수 없습니다.")

        test_case = LLMTestCase(
            input=golden["input"],
            actual_output=baseline_item["metric_actual_output"],
            expected_output=golden["expected_output"],
            retrieval_context=[f"[{item['rank']}위]\n{item['page_content']}" for item in retrieved],
            name=str(number),
        )
        case_metadata[number] = {
            "id": golden["id"],
            "question_type": golden["question_type"],
            "input": golden["input"],
            "actual_output": baseline_item["actual_output"],
            "retrieved_movies": baseline_item["retrieved_movies"],
            "in_doc": baseline_item["in_doc"],
        }
        (inside_cases if baseline_item["in_doc"] else outside_cases).append(test_case)

    tables = [run_with_retries(inside_cases, metrics)]
    if outside_cases:
        tables.append(run_with_retries(outside_cases, {"Answer Correctness": metrics["Answer Correctness"]}))
    scores = pd.concat(tables, ignore_index=True)
    scores["문항"] = scores["문항"].astype(int)

    metric_rows = {}
    for number, group in scores.groupby("문항", sort=True):
        metric_rows[number] = {
            row["지표"]: {"score": row["점수"], "success": row["통과"], "reason": row["이유"]}
            for row in group.to_dict(orient="records")
        }

    items = []
    for number, original in case_metadata.items():
        item = dict(original)
        expected = METRIC_NAMES if item["in_doc"] else ["Answer Correctness"]
        item["metrics"] = {
            name: metric_rows.get(number, {}).get(
                name, {"score": None, "success": False, "reason": "판정 결과가 생성되지 않았습니다."}
            )
            for name in expected
        }
        values = [
            metric["score"] for metric in item["metrics"].values()
            if isinstance(metric["score"], (int, float)) and math.isfinite(metric["score"])
        ]
        item["mean_score"] = round(sum(values) / len(values), 4) if values else None
        item["valid_metric_count"] = len(values)
        items.append(item)

    in_doc_numbers = [number for number, item in case_metadata.items() if item["in_doc"]]
    in_doc_scores = scores[scores["문항"].isin(in_doc_numbers)]
    means_by_group = {
        "생성": round(in_doc_scores[in_doc_scores["지표"].isin(GENERATIVE_METRICS)]["점수"].mean(), 4),
        "검색": round(in_doc_scores[in_doc_scores["지표"].isin(RETRIEVAL_METRICS)]["점수"].mean(), 4),
    }
    means_by_type = {item["question_type"]: {} for item in case_metadata.values()}
    for question_type, group in scores.groupby(
        scores["문항"].map(lambda number: case_metadata[number]["question_type"]), sort=True
    ):
        means_by_type[question_type] = {
            name: round(value, 4)
            for name, value in group.groupby("지표")["점수"].mean().items()
            if pd.notna(value) and math.isfinite(value)
        }

    complete_inside = [item for item in items if item["in_doc"] and item["valid_metric_count"] == len(METRIC_NAMES)]
    result = {
        "judge_model": "jev (Timely Router)",
        "metrics": METRIC_NAMES,
        "evaluation_note": "DeepEval 기준선에 저장된 동일 답변과 동일 검색 결과를 사용했습니다. 문서 안 문항은 6지표, 문서 밖 문항은 Answer Correctness만 평가했습니다.",
        "means_by_metric": score_table(scores).dropna().to_dict(),
        "means_by_question_type": means_by_type,
        "means_by_group_in_doc": means_by_group,
        "lowest_three_in_doc": sorted(complete_inside, key=lambda item: (item["mean_score"], item["id"]))[:3],
        "items": items,
    }
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    result = evaluate_jev_baseline()
    print(f"평가 결과 저장: {OUTPUT_PATH}")
    print(json.dumps({
        "means_by_metric": result["means_by_metric"],
        "means_by_question_type": result["means_by_question_type"],
        "means_by_group_in_doc": result["means_by_group_in_doc"],
        "lowest_three_in_doc": result["lowest_three_in_doc"],
    }, ensure_ascii=False, indent=2))
