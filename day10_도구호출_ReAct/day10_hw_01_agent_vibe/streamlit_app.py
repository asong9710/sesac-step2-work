"""Streamlit 대화 화면: 일정 에이전트의 답과 영상 검색 결과를 보여 줍니다."""

import streamlit as st

from agent import create_schedule_agent


@st.cache_resource
def load_agent():
    """앱이 켜져 있는 동안 같은 에이전트를 재사용합니다."""
    return create_schedule_agent()


def make_reply(messages):
    """대화 기록을 에이전트에 보내고, 반환된 전체 메시지를 돌려줍니다."""
    result = load_agent().invoke({"messages": messages})
    return result["messages"]


def _message_text(message):
    """LangChain 메시지의 텍스트 내용을 화면용 문자열로 만듭니다."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("text")
        )
    return str(content) if content else ""


def _tool_details(messages):
    """에이전트가 호출한 도구의 이름, 인자, 결과를 모읍니다."""
    details = []
    for message in messages:
        for call in getattr(message, "tool_calls", []) or []:
            name = call.get("name")
            if name:
                details.append(
                    {
                        "name": name,
                        "args": call.get("args", {}),
                        "result": "",
                    }
                )

        if getattr(message, "type", None) == "tool":
            name = getattr(message, "name", None)
            if not name:
                continue
            matching = next(
                (tool for tool in details if tool["name"] == name and not tool["result"]),
                None,
            )
            if matching is None:
                matching = {"name": name, "args": {}, "result": ""}
                details.append(matching)
            matching["result"] = _message_text(message)
    return details


def _youtube_videos(messages):
    """YouTube 검색 도구 결과에서 화면에 표시할 영상 최대 3개를 뽑습니다."""
    videos = []
    for message in messages:
        if getattr(message, "type", None) != "tool":
            continue
        if getattr(message, "name", None) != "search_youtube_videos":
            continue

        content = getattr(message, "content", "")
        if not isinstance(content, str):
            continue

        for block in content.split("\n\n"):
            video = {}
            for line in block.splitlines():
                label, separator, value = line.partition(":")
                if not separator:
                    continue
                if label in {"제목", "채널", "주소"}:
                    video[label] = value.strip()
            if video.get("주소", "").startswith("https://www.youtube.com/watch?v="):
                videos.append(
                    {
                        "title": video.get("제목", "제목 없음"),
                        "channel": video.get("채널", "채널명 없음"),
                        "url": video["주소"],
                    }
                )
                if len(videos) == 3:
                    return videos
    return videos


def _show_assistant_message(message):
    """답변, 영상 목록, 접을 수 있는 도구 내역을 표시합니다."""
    st.markdown(message["content"])

    for video in message.get("videos", []):
        st.write(f"**{video['title']}**")
        st.caption(f"채널: {video['channel']}")
        st.video(video["url"])

    tools = message.get("tools", [])
    if tools:
        with st.expander(f"사용한 도구 ({len(tools)})"):
            for tool in tools:
                if isinstance(tool, str):
                    st.write(f"- `{tool}`")
                    continue
                st.write(f"**{tool['name']}**")
                st.write("인자:", tool["args"])
                if tool["result"]:
                    st.write("결과:")
                    st.text(tool["result"])


st.set_page_config(page_title="내 일정과 공부 도우미", page_icon=":material/event:")
st.title("내 일정과 공부 도우미")
st.caption("공휴일, 할 일, 공부 영상을 물어보세요.")

if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []

with st.chat_message("assistant"):
    st.markdown("공휴일, 할 일, 공부할 영상을 물으면 답합니다.")

for message in st.session_state.display_messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            _show_assistant_message(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 이번 달 공휴일에 볼 면접 준비 영상 하나 찾아 줘")
if question:
    st.session_state.display_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    previous_count = len(st.session_state.agent_messages)
    request_messages = [
        *st.session_state.agent_messages,
        {"role": "user", "content": question},
    ]

    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            all_messages = make_reply(request_messages)

        new_messages = all_messages[previous_count:]
        st.session_state.agent_messages = all_messages

        answer = ""
        for message in reversed(new_messages):
            if getattr(message, "type", None) == "ai" and not getattr(message, "tool_calls", []):
                answer = _message_text(message)
                break
        if not answer:
            for message in reversed(new_messages):
                if getattr(message, "type", None) == "ai":
                    answer = _message_text(message)
                    break

        display_message = {
            "role": "assistant",
            "content": answer,
            "videos": _youtube_videos(new_messages),
            "tools": _tool_details(new_messages),
        }
        _show_assistant_message(display_message)
        st.session_state.display_messages.append(display_message)
