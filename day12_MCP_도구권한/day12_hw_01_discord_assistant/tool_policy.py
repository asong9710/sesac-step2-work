"""README의 3단계 권한 정책을 도구 이름에 적용합니다."""

from langchain.agents.middleware.human_in_the_loop import InterruptOnConfig


POLICY = {
    "assistant_add_todo": "승인 후 실행",
    "assistant_list_todos": "바로 실행",
    "assistant_update_todo": "승인 후 실행",
    "assistant_delete_todo": "승인 후 실행",
    "assistant_find_public_holidays": "바로 실행",
    "assistant_days_until": "바로 실행",
    "discord_discord_read_messages": "바로 실행",
    "discord_discord_send_message": "조건부 실행",
    "discord_discord_add_reaction": "바로 실행",
    "discord_discord_list_channel_threads": "금지",
    "discord_discord_create_thread": "금지",
    "discord_discord_add_thread_member": "금지",
    "discord_discord_remove_thread_member": "금지",
    "discord_discord_bulk_delete_messages": "금지",
}

APPROVAL_TOOLS = {
    name for name, policy in POLICY.items() if policy == "승인 후 실행"
}
ALLOWED_TOOLS = {
    name for name, policy in POLICY.items() if policy != "금지"
}


def select_tools(tools):
    """정책에 허용된 도구만 원래 순서대로 돌려줍니다."""
    return [tool for tool in tools if tool.name in ALLOWED_TOOLS]


def create_interrupt_on(alert_channel_id):
    """정책상 승인이 필요한 도구와 조건부 메시지 도구의 interrupt 설정."""
    if not alert_channel_id:
        raise RuntimeError("저장소 맨 위 .env에 DISCORD_ALERT_CHANNEL_ID 설정이 필요합니다.")

    def send_outside_alert_channel(request):
        channel_id = request.tool_call["args"].get("channel_id")
        return str(channel_id or "") != str(alert_channel_id)

    interrupt_on = {name: True for name in APPROVAL_TOOLS}
    interrupt_on["discord_discord_send_message"] = InterruptOnConfig(
        allowed_decisions=["approve", "reject"],
        when=send_outside_alert_channel,
    )
    return interrupt_on
