"""노트북이 가져와 씁니다. 이 파일은 고치지 않습니다.

10일차 확인 도구: 질문별 도구 호출 순서와 D-day 값을 표로 보여 줍니다.

- 도구 호출 순서: 질문 하나에서 에이전트가 호출한 도구 이름을 차례로 적은 것입니다. 도구를 쓰지 않았으면 "없음"입니다.
- 같음과 다름은 도구의 D-day와 내가 센 값을 비교한 표시이고 점수가 아닙니다.
"""

import re


def _short(text, size=24):
    """긴 질문을 size 글자까지만 보여 줍니다."""
    text = " ".join(str(text).split())
    return text if len(text) <= size else text[:size] + "..."


def tool_order(messages):
    """에이전트가 돌려준 메시지 목록에서 도구 요청(AIMessage 의 tool_calls)의 도구 이름을 차례로 모읍니다."""
    return [call["name"] for message in messages for call in (getattr(message, "tool_calls", None) or [])]


def show_orders(questions, tool_orders):
    """질문별 도구 호출 순서를 표로 찍습니다."""
    print("번호 | 질문 | 도구 호출 순서")
    used = 0
    for number, question in enumerate(questions, start=1):
        order = tool_orders.get(question, [])
        if order:
            used += 1
        print(f"{number} | {_short(question)} | {', '.join(order) if order else '없음'}")
    print(f"도구를 쓴 질문 {used}개, 쓰지 않은 질문 {len(questions) - used}개")


def _days_left(dday_value):
    """도구가 돌려준 글에서 남은 날을 읽습니다. 읽을 수 없으면 None 입니다."""
    found = re.match(r"D-(\d+)", str(dday_value))
    if found:
        return int(found.group(1))
    if str(dday_value).startswith("D-DAY"):
        return 0
    return None


def show_dday(posting_number, dday_value, my_days):
    """도구의 D-day 와 내가 센 값을 나란히 찍습니다."""
    tool_days = _days_left(dday_value)
    if tool_days is None:
        print(f"공고 {posting_number}번 | 남은 날 없음: 안내 문장 | {dday_value}")
        return
    verdict = "같음" if tool_days == my_days else "다름"
    print(f"공고 {posting_number}번 | 도구의 남은 날 {tool_days} | 내가 센 남은 날 {my_days} | {verdict}")
