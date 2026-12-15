"""검색 설정 네 가지를 Jev RAGAS 6지표로 비교합니다."""

import json
import math
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pandas as pd
from deepeval.test_case import LLMTestCase

from eval_tools import METRIC_NAMES, run_metrics
from jev_tools import jev_metrics
from metadata_search import build_metadata_search_scope
from rag import NO_ANSWER, answer_with_evidence
from search_configs import CONFIG_NAMES, search_movies_by_config


GOLDEN_PATH = HERE / "outputs" / "golden_dataset.jsonl"
BASELINE_PATH = HERE / "outputs" / "baseline_jev.json"
OUTPUT_PATH = HERE / "outputs" / "search_configs_jev.json"
RANK_PREFIX = re.compile(r"(?m)^\s*\[\d+위\]\s*")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _run_with_retries(cases, metrics, max_retries=2, wait_seconds=30):
    """Jev 점수가 비어 있는 문항·지표만 재평가합니다."""
    table = run_metrics(cases, metrics, max_concurrent=5)
    for _ in range(max_retries):
        scores = {
            (int(row["문항"]), row["지표"]): row["점수"]
            for row in table.to_dict(orient="records")
        }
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
        retry_keys = {
            (int(row["문항"]), row["지표"])
            for row in retry_table.to_dict(orient="records")
        }
        table = table[
            ~table.apply(
                lambda row: (int(row["문항"]), row["지표"]) in retry_keys,
                axis=1,
            )
        ]
        table = pd.concat([table, retry_table], ignore_index=True)
        table = table.sort_values(["문항", "지표"]).reset_index(drop=True)
    return table


def _valid_score(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _means(items: list[dict], metric_names: list[str]) -> dict:
    means = {}
    for metric_name in metric_names:
        values = [
            item.get("metrics", {}).get(metric_name, {}).get("score")
            for item in items
        ]
        valid = [value for value in values if _valid_score(value)]
        means[metric_name] = round(sum(valid) / len(valid), 4) if valid else None
    return means


def _means_by_type(items: list[dict]) -> dict:
    by_type = {}
    for question_type in sorted({item["question_type"] for item in items}):
        typed = [item for item in items if item["question_type"] == question_type]
        by_type[question_type] = _means(typed, METRIC_NAMES)
    return by_type


def _refusal_summary(items: list[dict]) -> dict:
    return {
        "passed": sum(item["actual_output"].strip() == NO_ANSWER for item in items),
        "total": len(items),
        "items": [
            {
                "id": item["id"],
                "input": item["input"],
                "actual_output": item["actual_output"],
                "passed": item["actual_output"].strip() == NO_ANSWER,
            }
            for item in items
        ],
    }


def _baseline_row(baseline: dict) -> dict:
    """기준선의 문서 안 문항만 재집계해 설정별 평균과 같은 모집단으로 맞춥니다."""
    inside = [item for item in baseline["items"] if item.get("in_doc")]
    outside = [item for item in baseline["items"] if not item.get("in_doc")]
    return {
        "config_name": "베이스라인",
        "means_by_metric_in_doc": _means(inside, METRIC_NAMES),
        "means_by_question_type_in_doc": _means_by_type(inside),
        "outside_refusal": {
            "passed": sum(item.get("actual_output", "").strip() == NO_ANSWER for item in outside),
            "total": len(outside),
            "items": [
                {
                    "id": item["id"],
                    "input": item["input"],
                    "actual_output": item.get("actual_output", ""),
                    "passed": item.get("actual_output", "").strip() == NO_ANSWER,
                }
                for item in outside
            ],
        },
        "items": inside,
    }


def evaluate_search_configs() -> dict:
    """베이스라인과 네 검색 설정의 문항별·유형별 Jev 결과를 JSON으로 저장합니다."""
    goldens = _load_jsonl(GOLDEN_PATH)
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    metrics = jev_metrics()
    results = {"baseline": _baseline_row(baseline), "configs": {}}

    # 질문마다 필터 조건을 한 번만 추출해 네 검색 설정이 같은 범위를 쓰게 합니다.
    scopes = {
        golden["id"]: build_metadata_search_scope(golden["input"])
        for golden in goldens
    }

    for config_name in CONFIG_NAMES:
        cases = []
        items = []
        for number, golden in enumerate(goldens, start=1):
            search = search_movies_by_config(
                golden["input"],
                config_name,
                k=3,
                scope=scopes[golden["id"]],
            )
            retrieved = search["results"]
            answer = answer_with_evidence(golden["input"], retrieved)
            in_doc = golden.get("source_movie_id") is not None
            item = {
                "id": golden["id"],
                "question_type": golden["question_type"],
                "input": golden["input"],
                "expected_output": golden["expected_output"],
                "actual_output": answer,
                "in_doc": in_doc,
                "criteria": search["criteria"],
                "name_match": search["name_match"],
                "metadata_filter": search["metadata_filter"],
                "fallback": search["fallback"],
                "retrieved_movies": [
                    {"rank": row["rank"], "id": row["id"], "title": row["title"]}
                    for row in retrieved
                ],
            }
            if in_doc:
                metric_answer = RANK_PREFIX.sub("", answer).strip()
                cases.append(
                    LLMTestCase(
                        input=golden["input"],
                        actual_output=metric_answer,
                        expected_output=golden["expected_output"],
                        retrieval_context=[
                            f"[{row['rank']}위]\n{row['page_content']}"
                            for row in retrieved
                        ],
                        name=str(number),
                    )
                )
            else:
                item["abstention_pass"] = answer.strip() == NO_ANSWER
            items.append(item)

        scores = _run_with_retries(cases, metrics)
        scores["문항"] = scores["문항"].astype(int)
        scored_items = {int(case.name): item for case, item in zip(cases, [item for item in items if item["in_doc"]])}
        for number, group in scores.groupby("문항", sort=True):
            item = scored_items[int(number)]
            item["metrics"] = {
                row["지표"]: {
                    "score": row["점수"],
                    "success": row["통과"],
                    "reason": row["이유"],
                }
                for row in group.to_dict(orient="records")
            }
            valid = [
                metric["score"] for metric in item["metrics"].values()
                if _valid_score(metric.get("score"))
            ]
            item["mean_score"] = round(sum(valid) / len(valid), 4) if valid else None

        inside_items = [item for item in items if item["in_doc"]]
        outside_items = [item for item in items if not item["in_doc"]]
        results["configs"][config_name] = {
            "means_by_metric_in_doc": _means(inside_items, METRIC_NAMES),
            "means_by_question_type_in_doc": _means_by_type(inside_items),
            "outside_refusal": _refusal_summary(outside_items),
            "items": items,
        }

    OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    result = evaluate_search_configs()
    print(f"평가 결과 저장: {OUTPUT_PATH}")
    for label, row in [("베이스라인", result["baseline"]), *result["configs"].items()]:
        print(f"\n{label}")
        print(json.dumps({
            "means_by_metric_in_doc": row["means_by_metric_in_doc"],
            "means_by_question_type_in_doc": row["means_by_question_type_in_doc"],
            "outside_refusal": {
                "passed": row["outside_refusal"]["passed"],
                "total": row["outside_refusal"]["total"],
            },
        }, ensure_ascii=False, indent=2))
