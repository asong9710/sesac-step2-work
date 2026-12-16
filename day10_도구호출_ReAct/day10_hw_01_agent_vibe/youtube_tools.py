"""YouTube 영상 검색과 상세 조회 LangChain 도구입니다."""

import re
from datetime import datetime
from pathlib import Path

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


API_URL = "https://www.googleapis.com/youtube/v3"
TIMEOUT_SECONDS = 10


def _api_key() -> str | None:
    """이 파일 위치에서 상위 폴더를 찾아 .env의 YouTube API 키를 읽습니다."""
    for folder in Path(__file__).resolve().parents:
        env_path = folder / ".env"
        if env_path.is_file():
            value = dotenv_values(env_path).get("YOUTUBE_API_KEY")
            if value and value.strip():
                return value.strip()
    return None


def _get(endpoint: str, params: dict) -> dict | str:
    """YouTube Data API를 호출하고 응답을 반환하거나 안내 문장을 돌려줍니다."""
    key = _api_key()
    if not key:
        return "YouTube 영상을 조회할 수 없습니다. 저장소 상위 .env에 YOUTUBE_API_KEY를 설정합니다."

    try:
        response = requests.get(
            f"{API_URL}/{endpoint}",
            params={**params, "key": key},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        return "YouTube API에 연결하지 못했습니다. 인터넷 연결을 확인하고 잠시 뒤 다시 시도합니다."

    if response.status_code != 200:
        return (
            f"YouTube API 요청에 실패했습니다(상태 코드 {response.status_code}). "
            "API 키와 하루 할당량을 확인합니다."
        )

    try:
        data = response.json()
    except ValueError:
        return "YouTube API 응답을 JSON으로 읽지 못했습니다. 잠시 뒤 다시 시도합니다."
    if not isinstance(data, dict):
        return "YouTube API에서 예상하지 못한 응답을 받았습니다. 잠시 뒤 다시 시도합니다."
    return data


class VideoSearchInput(BaseModel):
    """YouTube 영상 검색에 사용할 검색어입니다."""

    query: str = Field(description="찾을 영상의 주제나 검색어")
    published_after: datetime | None = Field(
        default=None,
        description="게시 시각 범위 시작(RFC 3339 날짜·시각, 예: 2026-12-14T00:00:00+09:00)",
    )
    published_before: datetime | None = Field(
        default=None,
        description="게시 시각 범위 끝(RFC 3339 날짜·시각, 예: 2026-12-20T23:59:59.999999+09:00)",
    )


class VideoDetailsInput(BaseModel):
    """YouTube 영상 상세 조회에 사용할 영상 ID입니다."""

    video_id: str = Field(description="검색 결과에 포함된 YouTube 영상 ID")


@tool(args_schema=VideoSearchInput)
def search_youtube_videos(
    query: str,
    published_after: datetime | None = None,
    published_before: datetime | None = None,
) -> str:
    """YouTube에서 영상 검색. 날짜 범위가 있으면 게시 시각을 함께 필터링합니다."""
    search_query = query.strip()
    if not search_query:
        return "검색어가 비어 있습니다. 찾을 영상의 주제를 입력합니다."
    if (published_after is None) != (published_before is None):
        return "게시 기간을 검색하려면 시작 시각과 끝 시각을 모두 지정합니다."
    if published_after and published_before:
        if published_after.tzinfo is None or published_before.tzinfo is None:
            return "게시 기간은 시간대가 포함된 RFC 3339 날짜·시각으로 지정합니다."
        if published_after > published_before:
            return "게시 기간의 시작 시각은 끝 시각보다 앞서야 합니다."

    params = {
        "part": "snippet",
        "type": "video",
        "q": search_query,
        "maxResults": 5,
    }
    if published_after:
        params["publishedAfter"] = published_after.isoformat()
    if published_before:
        params["publishedBefore"] = published_before.isoformat()

    data = _get(
        "search",
        params,
    )
    if isinstance(data, str):
        return data

    items = data.get("items", [])
    if not items:
        return f"‘{search_query}’로 찾은 영상이 없습니다. 다른 검색어를 입력합니다."

    results = []
    for item in items:
        video_id = item.get("id", {}).get("videoId")
        snippet = item.get("snippet", {})
        if video_id:
            results.append(
                f"제목: {snippet.get('title', '제목 없음')}\n"
                f"채널: {snippet.get('channelTitle', '채널명 없음')}\n"
                f"게시 시각: {snippet.get('publishedAt', '정보 없음')}\n"
                f"영상 ID: {video_id}\n"
                f"주소: https://www.youtube.com/watch?v={video_id}"
            )
    if not results:
        return f"‘{search_query}’ 검색 결과에서 영상 정보를 찾지 못했습니다."
    return "\n\n".join(results)


@tool(args_schema=VideoDetailsInput)
def get_youtube_video_details(video_id: str) -> str:
    """YouTube 영상의 조회수, 좋아요 수, 길이를 조회합니다. 검색 결과의 영상 ID를 사용합니다."""
    clean_id = video_id.strip()
    if not clean_id:
        return "영상 ID가 비어 있습니다. 검색 결과에 나온 영상 ID를 입력합니다."

    data = _get(
        "videos",
        {"part": "statistics,contentDetails", "id": clean_id},
    )
    if isinstance(data, str):
        return data

    items = data.get("items", [])
    if not items:
        return f"영상 ID {clean_id}의 정보를 찾을 수 없습니다. 영상 ID를 확인합니다."

    video = items[0]
    statistics = video.get("statistics", {})
    raw_duration = video.get("contentDetails", {}).get("duration", "")
    return (
        f"영상 ID: {video.get('id', clean_id)}\n"
        f"조회수: {statistics.get('viewCount', '정보 없음')}회\n"
        f"좋아요: {statistics.get('likeCount', '정보 없음')}개\n"
        f"길이: {_format_duration(raw_duration)} ({raw_duration or '정보 없음'})"
    )


def _format_duration(value: str) -> str:
    """ISO 8601 영상 길이를 한국어 시·분·초 형식으로 바꿉니다."""
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", value)
    if not match:
        return "정보 없음"
    hours, minutes, seconds = (int(part or 0) for part in match.groups())
    parts = []
    if hours:
        parts.append(f"{hours}시간")
    if minutes:
        parts.append(f"{minutes}분")
    if seconds or not parts:
        parts.append(f"{seconds}초")
    return " ".join(parts)


search_youtube_videos.handle_validation_error = "검색어는 문자열로, 게시 시각은 시간대가 포함된 RFC 3339 형식으로 입력합니다."
get_youtube_video_details.handle_validation_error = "영상 ID를 문자열로 입력합니다."
