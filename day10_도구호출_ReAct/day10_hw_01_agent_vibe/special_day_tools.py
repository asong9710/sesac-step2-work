"""특일 정보 API 도구와 날짜 계산 도구입니다."""

import calendar
import re
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


API_URL = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"
TIMEOUT_SECONDS = 10
SEOUL_TIMEZONE = ZoneInfo("Asia/Seoul")


@tool
def get_today_date() -> str:
    """오늘 날짜를 YYYY-MM-DD 형식으로 알려줍니다. 오늘, 이번 달, 다음 달처럼 상대 날짜를 해석할 때 사용합니다."""
    return datetime.now(SEOUL_TIMEZONE).date().isoformat()


def _service_key() -> str | None:
    """이 파일 위치에서 상위 폴더를 찾아 .env의 일반 인증키를 읽습니다."""
    for folder in Path(__file__).resolve().parents:
        env_path = folder / ".env"
        if env_path.is_file():
            value = dotenv_values(env_path).get("DATA_GO_KR_KEY")
            if value and value.strip():
                return value.strip()
    return None


def _fetch_special_days(operation: str, year: int, month: int) -> list[dict] | str:
    """특일 정보 API에서 항목 목록을 읽고, 실패하면 안내 문장을 돌려줍니다."""
    key = _service_key()
    if not key:
        return "특일 정보를 조회할 수 없습니다. 저장소 상위 .env에 DATA_GO_KR_KEY를 설정합니다."

    try:
        response = requests.get(
            f"{API_URL}/{operation}",
            params={
                "solYear": year,
                "solMonth": f"{month:02d}",
                "ServiceKey": key,
                "_type": "json",
                "numOfRows": 100,
            },
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        return "특일 정보 API에 연결하지 못했습니다. 인터넷 연결을 확인하고 잠시 뒤 다시 시도합니다."

    if response.status_code != 200:
        return f"특일 정보 API 요청에 실패했습니다(상태 코드 {response.status_code}). 인증키와 요청 주소를 확인합니다."

    try:
        data = response.json()
    except ValueError:
        return "특일 정보 API 응답을 JSON으로 읽지 못했습니다. 잠시 뒤 다시 시도합니다."

    result = data.get("response", {})
    if not result:
        return "특일 정보 API에서 오류 응답을 받았습니다. 인증키와 요청 정보를 확인합니다."
    header = result.get("header", {})
    if header.get("resultCode") != "00":
        return f"특일 정보 API 오류: {header.get('resultMsg', '알 수 없는 오류')}"

    item_container = result.get("body", {}).get("items", {})
    if not isinstance(item_container, dict):
        return []
    items = item_container.get("item", [])
    if not items:
        return []
    return items if isinstance(items, list) else [items]


class MonthInput(BaseModel):
    """연도와 월별 특일 조회 인자입니다."""

    year: int = Field(ge=1, description="조회할 연도(예: 2027)")
    month: int = Field(ge=1, le=12, description="조회할 월(1 이상 12 이하)")


@tool(args_schema=MonthInput)
def find_public_holidays(year: int, month: int) -> str:
    """요청한 연도와 월의 공휴일 날짜와 이름을 찾습니다. 공휴일이나 그달에 쉬는 날을 물으면 사용합니다."""
    items = _fetch_special_days("getRestDeInfo", year, month)
    if isinstance(items, str):
        return items
    if not items:
        return f"{year}년 {month}월에는 공휴일이 없습니다."
    return "\n".join(
        f"{_format_api_date(item.get('locdate'))} {item.get('dateName', '이름 미상')}"
        for item in items
    )


@tool(args_schema=MonthInput)
def find_anniversaries(year: int, month: int) -> str:
    """요청한 연도와 월의 기념일 날짜와 이름을 찾습니다. 기념일이나 기념일 날짜를 물으면 사용합니다. 공휴일 여부도 함께 표시합니다."""
    items = _fetch_special_days("getAnniversaryInfo", year, month)
    if isinstance(items, str):
        return items
    if not items:
        return (
            f"{year}년 {month}월 기념일 자료가 없습니다. 기념일 자료는 연 1회 갱신되므로 "
            "다음 해 자료가 아직 반영되지 않았을 수 있습니다."
        )
    return "\n".join(
        f"{_format_api_date(item.get('locdate'))} {item.get('dateName', '이름 미상')} "
        f"(공휴일 여부: {'예' if item.get('isHoliday') == 'Y' else '아니요'})"
        for item in items
    )


class DateInput(BaseModel):
    """남은 날 계산 인자입니다."""

    target_date: str = Field(description="계산할 날짜(YYYY-MM-DD 형식)")


@tool(args_schema=DateInput)
def days_until(target_date: str) -> str:
    """오늘부터 target_date까지 남은 날수를 계산합니다. 특정 날짜까지 며칠 남았는지 물으면 사용합니다."""
    text = str(target_date).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    year, month, day = (int(part) for part in text.split("-"))
    if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:
        return f"{text}은 존재하지 않는 날짜입니다. 날짜 확인이 필요합니다."
    today = datetime.now(SEOUL_TIMEZONE).date()
    left = (date(year, month, day) - today).days
    if left < 0:
        return f"{text}은 이미 지난 날짜입니다."
    return f"오늘부터 {text}까지 {left}일 남았습니다."


def _format_api_date(value) -> str:
    """API의 YYYYMMDD 숫자를 YYYY-MM-DD로 보기 좋게 표시합니다."""
    raw = str(value or "")
    if len(raw) == 8 and raw.isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    return raw or "날짜 미상"


find_public_holidays.handle_validation_error = "연도는 양의 정수, 월은 1 이상 12 이하의 정수로 입력합니다."
find_anniversaries.handle_validation_error = "연도는 양의 정수, 월은 1 이상 12 이하의 정수로 입력합니다."
days_until.handle_validation_error = "날짜는 YYYY-MM-DD 형식으로 입력합니다."
