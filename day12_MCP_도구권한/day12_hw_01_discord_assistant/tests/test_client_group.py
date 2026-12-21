"""두 MCP 서버를 ClientGroup으로 묶어 도구 목록과 Discord 읽기를 확인합니다."""

import asyncio
import json
from pathlib import Path

from dotenv import dotenv_values
from fastmcp import ClientGroup


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[2]
GUILD_NAME = "디스코드 봇 연습 서버"


def _structured(result):
    return result.structured_content


async def main():
    env_values = dotenv_values(REPO_ROOT / ".env")
    discord_token = env_values.get("DISCORD_TOKEN")
    if not discord_token:
        raise RuntimeError("저장소 맨 위 .env에 DISCORD_TOKEN 설정이 필요합니다.")

    config = json.loads((ROOT / "mcp.json").read_text(encoding="utf-8"))
    config["mcpServers"]["discord"].setdefault("env", {})["DISCORD_TOKEN"] = discord_token

    group = ClientGroup.from_config(config)
    async with group:
        tools = await group.list_tools()
        print("도구 목록:")
        for tool in tools:
            print(f"- {tool.name}")

        guild_result = await group.call_tool("discord_discord_list_guilds", {})
        guilds = _structured(guild_result)["guilds"]
        for guild in guilds:
            print(f"서버: {guild['name']} (id={guild['id']})")
        guild = next((item for item in guilds if item["name"] == GUILD_NAME), None)
        if guild is None:
            raise RuntimeError(f"{GUILD_NAME} 서버를 봇이 볼 수 없습니다.")

        channels_result = await group.call_tool(
            "discord_discord_list_channels", {"guild_id": guild["id"]}
        )
        channels = _structured(channels_result)
        text_channels = [
            channel
            for category_channels in channels.values()
            for channel in category_channels
            if channel["type"] in {"GuildText", "GuildAnnouncement"}
        ]
        print("텍스트 채널:")
        for channel in text_channels:
            print(f"- #{channel['name']} (id={channel['id']}, type={channel['type']})")

        study_channel = next((item for item in text_channels if item["name"] == "공부"), None)
        if study_channel is None:
            raise RuntimeError("공부 텍스트 채널을 찾지 못했습니다.")

        messages_result = await group.call_tool(
            "discord_discord_read_messages",
            {"channel_id": study_channel["id"], "limit": 10},
        )
        messages = _structured(messages_result)["messages"]
        print(f"공부 채널 최근 메시지 (#{study_channel['name']}, id={study_channel['id']}):")
        for message in messages:
            print(f"- {message['timestamp']} {message['author']}: {message['content']}")


if __name__ == "__main__":
    asyncio.run(main())
