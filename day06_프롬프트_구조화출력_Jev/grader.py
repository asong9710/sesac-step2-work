"""6일차 채점 스크립트: 뽑은 값이 정답 JSON 과 얼마나 맞는지(일치율) 항목별로 잽니다.

노트북이 가져와 씁니다. 이 파일은 고치지 않습니다. 일치율은 비교용 숫자이고 합격 기준이 아닙니다.

- 값 하나(직무, 경력 구분, 마감일): 정답과 같으면 100%, 다르면 0%
- 목록(필수, 우대, 기술 스택): 짝 수 ÷ (정답 수 + 짝 없는 뽑은 항목 수). 정답도 뽑은 것도 비었으면 100%
  예: 정답 4개, 뽑은 5개, 짝 3개면 3 ÷ (4 + 2) = 50%
- JSON 으로 읽지 못하거나 답이 없으면(검증 실패) 그 공고는 모든 항목 0%. 키가 빠지면 그 항목 0%
- 같은지 볼 때 앞뒤 공백, 띄어쓰기, 글머리 기호, 끝 마침표, 영문 대소문자 차이는 따지지 않습니다
- 공고별 항목 일치율을 평균하고, "전체"는 여섯 항목의 평균입니다
"""

import json
import re
import unicodedata
from collections import Counter

FIELDS = {"role": "직무", "career_level": "경력 구분", "required": "필수", "preferred": "우대",
          "tech_stack": "기술 스택", "deadline": "마감일"}
LISTS = ("required", "preferred", "tech_stack")
BULLET = re.compile(r"^[-*•·▶》①②③④⑤⑥⑦⑧⑨⑩✅⭐\s]+")


def read_json(output):
    """모델의 답을 딕셔너리로 읽습니다. 못 읽으면 None 을 돌려줍니다.

    글이면 JSON 으로 읽습니다. 답 전체가 코드 블록 표시(```)로 감싸여 있으면 그 표시만 떼고 읽습니다.
    """
    if output is None:
        return None
    if isinstance(output, dict):
        return output
    if hasattr(output, "content"):  # LangChain 의 AIMessage: 답 글(content)을 읽습니다
        output = output.content
    elif hasattr(output, "model_dump"):  # PostingInfo 같은 Pydantic 객체
        return output.model_dump()
    text = str(output).strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _norm(value):
    text = BULLET.sub("", str(value).strip())  # NFKC 가 ①을 1로 바꾸기 전에 글머리를 먼저 뗍니다
    text = unicodedata.normalize("NFKC", text).strip()
    text = BULLET.sub("", text).rstrip(".")
    return "".join(text.split()).casefold()


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]  # 목록 자리에 글 하나가 오면 항목 하나로 봅니다


def score_value(got, want):
    """값 하나의 일치율(0 또는 1)."""
    if want is None or got is None:
        return 1.0 if want is None and got is None else 0.0
    return 1.0 if _norm(got) == _norm(want) else 0.0


def score_list(got, want):
    """목록의 일치율: 짝 수 ÷ (정답 수 + 짝 없는 뽑은 항목 수)."""
    got = [_norm(x) for x in _as_list(got)]
    want = [_norm(x) for x in _as_list(want)]
    pairs = sum((Counter(got) & Counter(want)).values())
    total = len(want) + (len(got) - pairs)
    return 1.0 if total == 0 else pairs / total


def score_one(output, answer):
    """공고 한 건의 항목별 일치율과 알림 글을 돌려줍니다."""
    data = read_json(output)
    if data is None:
        note = "답 없음(검증 실패)" if output is None else "JSON 으로 읽지 못함"
        return {field: 0.0 for field in FIELDS}, note + ", 모든 항목 0%"
    scores, missing = {}, []
    for field in FIELDS:
        if field not in data:
            missing.append(field)
            scores[field] = 0.0
        elif field in LISTS:
            scores[field] = score_list(data[field], answer.get(field))
        else:
            scores[field] = score_value(data[field], answer.get(field))
    return scores, ("빠진 키 " + ", ".join(missing) + "(그 항목 0%)") if missing else ""


def grade(outputs, answers, quiet=False):
    """공고별 답(outputs)을 정답(answers)과 비교해 항목별 평균 일치율을 돌려줍니다.

    outputs 의 값은 모델의 답 글, AIMessage, 딕셔너리, PostingInfo, None(검증 실패) 모두 됩니다.
    """
    totals = {field: 0.0 for field in FIELDS}
    for name, answer in answers.items():
        scores, note = score_one(outputs.get(name), answer)
        for field in FIELDS:
            totals[field] += scores[field]
        if note and not quiet:
            print(f"{name}: {note}")
    result = {field: totals[field] / len(answers) for field in FIELDS}
    result["전체"] = sum(result[field] for field in FIELDS) / len(FIELDS)
    return result


def show(scores):
    """방식별 항목 일치율을 한 표로 보여 줍니다. scores 는 {방식 이름: grade 의 결과}."""
    print("방식 | " + " | ".join(FIELDS.values()) + " | 전체")
    for name, result in scores.items():
        cells = [f"{result[field]:.0%}" for field in FIELDS] + [f"{result['전체']:.0%}"]
        print(name + " | " + " | ".join(cells))


def compare(outputs, answers, field):
    """한 항목을 공고별로 뽑은 값과 정답 값으로 나란히 봅니다."""
    print(f"[{FIELDS[field]}({field})]")
    for name, answer in answers.items():
        data = read_json(outputs.get(name))
        got = "(읽지 못함)" if data is None else data.get(field, "(키 없음)")
        scores, _ = score_one(outputs.get(name), answer)
        print(f"{name} | 일치율 {scores[field]:.0%}")
        print(f"  뽑은 값: {json.dumps(got, ensure_ascii=False)}")
        print(f"  정답 값: {json.dumps(answer.get(field), ensure_ascii=False)}")


def check_shape(output):
    """답의 형식을 검사합니다: 읽었는지, 코드 블록 표시, 빠진 키, 목록 자리에 온 글."""
    raw = output.content if hasattr(output, "content") else output
    data = read_json(output)
    shape = {"읽음": data is not None, "빠진 키": [], "목록 자리에 글": [],
             "코드 블록": isinstance(raw, str) and "```" in raw}
    if data is not None:
        shape["빠진 키"] = [field for field in FIELDS if field not in data]
        shape["목록 자리에 글"] = [field for field in LISTS if field in data and not isinstance(data[field], list)]
    return shape


def shape_report(name, outputs):
    """여러 번 받은 답의 형식을 한 줄씩 보여 주고, 읽지 못한 횟수와 빠진 키 수를 셉니다."""
    unreadable = missing = 0
    print(f"[{name}]")
    for i, output in enumerate(outputs, start=1):
        if output is None:
            print(f"{i}번: 답 없음(검증 실패)")
            unreadable += 1
            continue
        shape = check_shape(output)
        notes = ["읽음" if shape["읽음"] else "읽지 못함"]
        if shape["코드 블록"]:
            notes.append("코드 블록 표시 있음")
        if shape["빠진 키"]:
            notes.append("빠진 키 " + ", ".join(shape["빠진 키"]))
        if shape["목록 자리에 글"]:
            notes.append("목록 자리에 글 " + ", ".join(shape["목록 자리에 글"]))
        unreadable += not shape["읽음"]
        missing += len(shape["빠진 키"])
        print(f"{i}번: " + ", ".join(notes))
    print(f"모두 {len(outputs)}번 가운데 읽지 못함 {unreadable}번, 빠진 키 {missing}개")
    return {"읽지 못함": unreadable, "빠진 키": missing}
