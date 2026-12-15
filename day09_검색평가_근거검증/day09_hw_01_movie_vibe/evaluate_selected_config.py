"""선택한 검색 설정을 DeepEval 판사 모델로 평가해 5단계 기준선과 비교합니다."""

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from deepeval.test_case import LLMTestCase

from eval_tools import METRIC_NAMES, run_metrics, six_metrics
from metadata_search import build_metadata_search_scope
from rag import NO_ANSWER, answer_with_evidence
from search_configs import SELECTED_SEARCH_CONFIG, search_movies_by_config


GOLDEN_PATH = HERE / "outputs" / "golden_dataset.jsonl"
BASELINE_PATH = HERE / "outputs" / "baseline_deepeval.json"
OUTPUT_PATH = HERE / "outputs" / "selected_config_deepeval.json"
RANK_PREFIX = re.compile(r"(?m)^\s*\[\d+위\]\s*")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _valid_score(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _mean_for_metric(items: list[dict], metric_name: str) -> float | None:
    values = [
        item.get("metrics", {}).get(metric_name, {}).get("score")
        for item in items
    ]
    valid = [value for value in values if _valid_score(value)]
    return round(sum(valid) / len(valid), 4) if valid else None


def _means(items: list[dict]) -> dict:
    return {name: _mean_for_metric(items, name) for name in METRIC_NAMES}


def _outside_refusal(items: list[dict]) -> dict:
    checked = [
        {
            "id": item["id"],
            "input": item["input"],
            "actual_output": item.get("actual_output", ""),
            "passed": item.get("actual_output", "").strip() == NO_ANSWER,
        }
        for item in items
    ]
    return {
        "passed": sum(item["passed"] for item in checked),
        "total": len(checked),
        "items": checked,
    }


def _baseline_means(baseline: dict) -> dict:
    inside = [item for item in baseline["items"] if item.get("in_doc")]
    return _means(inside)


def evaluate_selected_config() -> dict:
    goldens = _load_jsonl(GOLDEN_PATH)
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    metrics = six_metrics()
    cases = []
    items = []
    case_to_item = {}

    scopes = {
        golden["id"]: build_metadata_search_scope(golden["input"])
        for golden in goldens
    }

    for number, golden in enumerate(goldens, start=1):
        search = search_movies_by_config(
            golden["input"],
            SELECTED_SEARCH_CONFIG,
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
            "metadata_filter": search["metadata_filter"],
            "fallback": search["fallback"],
            "retrieved_movies": [
                {"rank": row["rank"], "id": row["id"], "title": row["title"]}
                for row in retrieved
            ],
        }
        items.append(item)
        if in_doc:
            test_case = LLMTestCase(
                input=golden["input"],
                actual_output=RANK_PREFIX.sub("", answer).strip(),
                expected_output=golden["expected_output"],
                retrieval_context=[
                    f"[{row['rank']}위]\n{row['page_content']}" for row in retrieved
                ],
                name=str(number),
            )
            cases.append(test_case)
            case_to_item[number] = item

    scores = run_metrics(cases, metrics, max_concurrent=3)
    scores["문항"] = scores["문항"].astype(int)
    for number, group in scores.groupby("문항", sort=True):
        item = case_to_item[int(number)]
        item["metrics"] = {
            row["지표"]: {
                "score": row["점수"],
                "success": row["통과"],
                "reason": row["이유"],
            }
            for row in group.to_dict(orient="records")
        }
        item["valid_metric_count"] = sum(
            _valid_score(value.get("score")) for value in item["metrics"].values()
        )

    inside_items = [item for item in items if item["in_doc"]]
    outside_items = [item for item in items if not item["in_doc"]]
    for item in outside_items:
        item["abstention_pass"] = item["actual_output"].strip() == NO_ANSWER

    by_type = {}
    for question_type in sorted({item["question_type"] for item in inside_items}):
        by_type[question_type] = _means(
            [item for item in inside_items if item["question_type"] == question_type]
        )

    result = {
        "judge_model": baseline["judge_model"],
        "selected_config": SELECTED_SEARCH_CONFIG,
        "metrics": METRIC_NAMES,
        "evaluation_note": "문서 안 질문은 여섯 지표를 평가했습니다. 문서 밖 질문은 확인 불가 문장과 정확히 일치하는지만 따로 확인했습니다. 베이스라인과 설정 점수는 문서 안 질문으로 집계했습니다.",
        "baseline_means_in_doc": _baseline_means(baseline),
        "selected_means_in_doc": _means(inside_items),
        "means_by_question_type_in_doc": by_type,
        "outside_refusal": _outside_refusal(outside_items),
        "items": items,
    }
    result["comparison"] = {
        name: {
            "baseline": result["baseline_means_in_doc"][name],
            SELECTED_SEARCH_CONFIG: result["selected_means_in_doc"][name],
            "difference": round(
                result["selected_means_in_doc"][name] - result["baseline_means_in_doc"][name],
                4,
            )
            if result["selected_means_in_doc"][name] is not None
            and result["baseline_means_in_doc"][name] is not None
            else None,
        }
        for name in METRIC_NAMES
    }
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    result = evaluate_selected_config()
    print(f"평가 결과 저장: {OUTPUT_PATH}")
    print(json.dumps(result["comparison"], ensure_ascii=False, indent=2))
    print(json.dumps({"outside_refusal": result["outside_refusal"]}, ensure_ascii=False, indent=2))
