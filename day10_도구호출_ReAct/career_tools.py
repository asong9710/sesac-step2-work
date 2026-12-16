"""10일차 제공 도구: 공시 조회 도구와 D-day 도구.

노트북 01 응용 1 에서 강사와 함께 만든 두 도구와 같은 도구입니다. 노트북 02 가 가져와 씁니다. 이 파일은 고치지 않습니다.
"""

import calendar
import json
import re
from datetime import date
from pathlib import Path

from langchain_core.tools import tool

DISCLOSURES = json.loads(Path("data/sample_disclosures.json").read_text(encoding="utf-8"))  # 공시 목록(기업, 날짜, 제목)


@tool
def find_disclosures(company: str) -> str:
    """기업 이름으로 그 기업의 최근 공시 3건을 찾습니다. 공시나 공시 목록을 물을 때 씁니다."""
    mine = [item for item in DISCLOSURES if item["company"] == company]  # 그 기업의 공시만 고릅니다
    if not mine:  # 없는 기업은 예외 대신 안내 문장
        return "기업을 찾을 수 없습니다. 기업 이름 확인이 필요합니다."
    mine.sort(key=lambda item: item["date"], reverse=True)  # 날짜(YYYY-MM-DD)가 최근인 공시가 위로 오게 정렬합니다
    lines = [item["date"] + " " + item["title"] for item in mine[:3]]  # 최근 3건을 "날짜 제목" 줄로
    return "\n".join(lines)


@tool
def get_dday(deadline: str) -> str:
    """마감일(YYYY-MM-DD)까지 남은 날을 알려 줍니다. D-day 를 물을 때 씁니다."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", deadline):  # YYYY-MM-DD 꼴이 아니면 안내 문장
        return "마감일 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    year, month, day = (int(part) for part in deadline.split("-"))  # 연, 월, 일을 숫자로 나눕니다
    if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:  # 그달에 없는 날이면 안내 문장
        return "존재하지 않는 날짜입니다. 마감일 확인이 필요합니다."
    left = (date(year, month, day) - date.today()).days  # 마감일에서 오늘을 뺀 날수
    if left < 0:  # 이미 지난 마감일
        return f"마감일이 지났습니다(마감일 {deadline})"
    return f"D-{left} (마감일 {deadline})" if left > 0 else f"D-DAY (마감일 {deadline})"
