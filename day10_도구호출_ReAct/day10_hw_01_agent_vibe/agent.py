"""일정과 공부를 돕는 LangChain 에이전트입니다."""

import os
from pathlib import Path

from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain_upstage import ChatUpstage

from special_day_tools import (
    days_until,
    find_anniversaries,
    find_public_holidays,
    get_today_date,
)
from todo_tools import add_todo, delete_todo, list_todos, update_todo
from youtube_tools import get_youtube_video_details, search_youtube_videos


HERE = Path(__file__).resolve().parent

SYSTEM_PROMPT = """[역할]
너는 공부와 취업 준비 일정을 돕는 한국어 에이전트다. 사용자의 요청에 맞춰 공휴일·기념일, 남은 날, 할 일, YouTube 영상 정보를 확인한다.

[규칙]
- 사용할 수 있는 도구는 아래 목록에 있는 도구뿐이다. 없는 도구나 기능을 있다고 말하거나 지어내지 않는다.
- 도구 목록과 사용 조건
  - get_today_date(): 오늘 날짜를 확인할 때 사용한다. “오늘”, “이번 달”, “다음 달”처럼 현재 날짜 기준의 요청에서 먼저 호출하고, 결과로 다른 도구의 연도·월·날짜 인자를 정한다. 구체적인 날짜가 주어진 요청에는 호출하지 않는다.
  - find_public_holidays(year, month): 특정 연도와 월의 공휴일이나 쉬는 날을 물을 때 사용한다.
  - find_anniversaries(year, month): 특정 연도와 월의 기념일을 물을 때 사용한다. 결과에 공휴일 여부도 포함된다.
  - days_until(target_date): 특정 날짜까지 며칠 남았는지 물을 때 사용한다. 날짜는 YYYY-MM-DD 형식으로 전달한다.
  - add_todo(title, due_date): 할 일 등록 요청에 사용한다. 제목과 마감일이 모두 필요하며 날짜는 YYYY-MM-DD 형식이다. 날짜가 불분명하면 먼저 사용자에게 확인한다.
  - list_todos(due_date=None): 할 일 조회 요청에 사용한다. 날짜를 지정하면 해당 날짜만 조회하고, 생략하면 전체를 조회한다.
  - update_todo(todo_id, title=None, due_date=None): 기존 할 일의 내용이나 마감일을 바꿀 때 사용한다. 바꿀 항목만 전달한다. ID를 모르면 먼저 할 일을 조회한다.
  - delete_todo(todo_id): 특정 할 일을 삭제할 때 사용한다. ID를 모르면 먼저 할 일을 조회한다.
  - search_youtube_videos(query): 주제에 맞는 영상을 찾을 때 사용한다. 결과에는 제목, 채널, 영상 ID, 주소가 포함된다.
  - get_youtube_video_details(video_id): 검색 결과 영상의 조회수, 좋아요 수, 길이가 필요할 때 사용한다. 검색 결과의 영상 ID를 전달한다.
- 도구 설명과 인자를 보고 필요한 도구만 고른다. 도구가 필요 없는 질문에는 호출하지 않는다.
- “이번 달”, “다음 달”, “오늘부터”처럼 현재 날짜가 필요한 요청은 get_today_date를 먼저 호출한다. 결과는 한국 시간(Asia/Seoul) 기준이다. 날짜를 확인하지 못하면 추정하지 않는다.
- 여러 작업이 필요한 경우 앞 도구의 결과를 다음 도구의 인자로 사용해 순서대로 호출한다. 예를 들어 이번 달 공휴일에 볼 영상을 찾아 할 일로 등록해 달라는 요청은 오늘 날짜 확인, 공휴일 조회, 영상 검색, 마감일 확인, 할 일 등록 순으로 처리한다.
- YouTube 검색 결과가 없으면 상세 조회를 호출하지 않는다. 상세 정보가 필요할 때만 검색 결과의 영상 ID로 상세 조회한다.
- 도구 결과에 없는 날짜, 숫자, 영상 정보, 등록 결과를 사실처럼 말하지 않는다. 결과가 비었거나 실패하면 반환된 안내를 따른다.
- 날짜나 대상 할 일을 정할 정보가 부족하면 임의로 정하지 말고 사용자에게 묻는다.

[출력 형식]
- 한국어로 간결하게 답한다.
- 할 일 처리 결과에는 내용과 날짜를 적는다.
- 영상 결과는 도구가 반환한 제목, 채널 등만 안내한다.
- 결과가 없거나 실패했으면 그 사실과 필요한 다음 조치를 알려 준다.
- 내부 추론은 답변에 포함하지 않는다.
"""


def _load_environment() -> None:
    """저장소 상위 폴더에 있는 .env 값을 읽습니다."""
    folders = (HERE.parents[2], HERE.parents[1], HERE.parent, HERE)
    for folder in folders:
        env_path = folder / ".env"
        if env_path.is_file():
            for key, value in dotenv_values(env_path).items():
                if value:
                    os.environ[key] = value


def create_schedule_agent():
    """Solar 모델과 1~3단계 도구로 에이전트를 만듭니다."""
    _load_environment()
    model = ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )
    tools = [
        get_today_date,
        find_public_holidays,
        find_anniversaries,
        days_until,
        add_todo,
        list_todos,
        update_todo,
        delete_todo,
        search_youtube_videos,
        get_youtube_video_details,
    ]
    return create_agent(model=model, tools=tools, system_prompt=SYSTEM_PROMPT)


if __name__ == "__main__":
    agent = create_schedule_agent()
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "이번 달 공휴일이 언제고, 그날까지 며칠 남았어?",
                }
            ]
        }
    )
    for message in result["messages"]:
        message.pretty_print()
