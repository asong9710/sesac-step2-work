"""정책에 따른 도구 선별과 메시지 채널 승인 조건을 모델 없이 확인합니다."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from dotenv import dotenv_values
from fastmcp import ClientGroup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tool_policy import APPROVAL_TOOLS, POLICY, create_interrupt_on, select_tools


REPO_ROOT = ROOT.parents[2]


async def main():
    env_values = dotenv_values(REPO_ROOT / ".env")
    discord_token = env_values.get("DISCORD_TOKEN")
    alert_channel_id = env_values.get("DISCORD_ALERT_CHANNEL_ID")
    if not discord_token:
        raise RuntimeError("저장소 맨 위 .env에 DISCORD_TOKEN 설정이 필요합니다.")

    config = json.loads((ROOT / "mcp.json").read_text(encoding="utf-8"))
    config["mcpServers"]["discord"].setdefault("env", {})["DISCORD_TOKEN"] = discord_token

    async with ClientGroup.from_config(config) as group:
        discovered = await group.list_tools()
        tools = select_tools(discovered)
        tool_names = {tool.name for tool in tools}
        unknown = tool_names - POLICY.keys()
        if unknown:
            raise AssertionError(f"정책표에 없는 도구가 포함됨: {sorted(unknown)}")

        print("모델에 넘길 도구:")
        for tool in tools:
            print(f"- {tool.name}")
        excluded = sorted({tool.name for tool in discovered} - tool_names)
        print("\n넘기지 않는 도구:")
        for name in excluded:
            print(f"- {name}")

        interrupt_on = create_interrupt_on(alert_channel_id)
        print("\n승인 설정에 넣을 도구:")
        for name in interrupt_on:
            print(f"- {name}")

        send_policy = interrupt_on["discord_discord_send_message"]
        should_interrupt = send_policy["when"]

        for label, channel_id in (
            ("알림 채널", alert_channel_id),
            ("다른 채널", "test-other-channel"),
            ("채널 ID 없음", None),
        ):
            request = SimpleNamespace(
                tool_call={"name": "discord_discord_send_message", "args": {"channel_id": channel_id}}
            )
            paused = should_interrupt(request)
            print(f"{label}: {'승인 대기(멈춤)' if paused else '바로 실행(멈추지 않음)'}")


if __name__ == "__main__":
    asyncio.run(main())
