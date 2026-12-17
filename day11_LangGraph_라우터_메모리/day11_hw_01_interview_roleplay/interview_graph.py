"""면접 롤플레잉 1단계: 발화 분류와 면접관 선택 그래프."""

import os
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import dotenv_values
from langchain_typesafe import Choice, TypeSafeClassifier
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

HERE = Path(__file__).resolve().parent


class InterviewState(TypedDict):
    """그래프 입력과 1단계 분류 결과."""

    messages: Annotated[list, add_messages]
    company: str | None
    job: str | None
    kind: str
    kind_probabilities: dict[str, float]
    interviewer: str | None
    interviewer_probabilities: dict[str, float]
    interviewer_status: str
    pending_question: str | None
    scores: list[int]
    visited_nodes: Annotated[list[str], add]


REQUEST_KIND = {
    "kind": Choice(
        instructions="사용자의 이번 말은 면접 롤플레잉 앱에서 어떤 유형인가?",
        criteria={
            "면접관 선택": "기술, 인성, 압박 가운데 면접관을 고르거나 바꿔 달라는 말",
            "면접 답변": "면접관의 질문에 대한 답변. 잘 모르겠다는 짧은 답도 포함",
            "결과 확인": "면접 진행 상황이나 결과 리포트를 보여 달라는 말",
            "잡담": "위 세 유형에 해당하지 않는 말",
        },
    )
}

INTERVIEWER_KIND = {
    "interviewer": Choice(
        instructions="사용자가 새 면접 세션에서 선택하려는 면접관은 누구인가?",
        criteria={
            "기술": "기술 지식과 직무 역량을 묻는 면접관",
            "인성": "경험, 협업 방식, 가치관과 태도를 묻는 면접관",
            "압박": "압박 질문으로 논리와 대응 방식을 확인하는 면접관",
        },
    )
}


def load_env() -> None:
    """저장소 맨 위의 .env 값을 환경 변수로 읽습니다."""
    folders = [HERE, *HERE.parents]
    roots = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    for key, value in dotenv_values((roots or folders[:1])[0] / ".env").items():
        if value:
            os.environ.setdefault(key, value)


def make_jev() -> TypeSafeClassifier:
    """Jev 분류기를 만듭니다."""
    load_env()
    api_key = os.getenv("TIMELY_API_KEY")
    if not api_key:
        raise RuntimeError("저장소 맨 위 .env에 TIMELY_API_KEY를 설정해 주세요.")
    return TypeSafeClassifier(model="jev", api_key=api_key, base_url="https://api.timelyrouter.ai")


def build_graph(jev: TypeSafeClassifier | None = None):
    """분류, 면접관 선택, 이후 단계의 자리 표시 노드로 그래프를 만듭니다."""
    classifier = jev or make_jev()

    def classify_utterance(state: InterviewState) -> dict:
        result = classifier.invoke({"state": state["messages"][-1].content, "questions": REQUEST_KIND})
        answer = result.choices["kind"]
        return {
            "kind": answer.choice,
            "kind_probabilities": answer.probabilities,
            "visited_nodes": ["발화 분류"],
        }

    def choose_interviewer(state: InterviewState) -> dict:
        if state.get("interviewer"):
            return {"interviewer_status": "already_set", "visited_nodes": ["면접관 고르기"]}
        result = classifier.invoke({"state": state["messages"][-1].content, "questions": INTERVIEWER_KIND})
        answer = result.choices["interviewer"]
        return {
            "interviewer": answer.choice,
            "interviewer_probabilities": answer.probabilities,
            "interviewer_status": "selected",
            "visited_nodes": ["면접관 고르기"],
        }

    def route_by_kind(state: InterviewState) -> str:
        return {
            "면접관 선택": "면접관 고르기",
            "면접 답변": "답변 상태 확인",
            "결과 확인": "결과 조회",
            "잡담": "잡담 응답",
        }[state["kind"]]

    def route_after_interviewer(state: InterviewState) -> str:
        return "안내" if state["interviewer_status"] == "already_set" else "질문 생성"

    def route_after_answer_check(state: InterviewState) -> str:
        can_score = bool(state.get("interviewer") and state.get("pending_question") and len(state.get("scores", [])) < 5)
        return "답변 채점" if can_score else "안내"

    def route_after_grading(state: InterviewState) -> str:
        return "결과 리포트" if len(state.get("scores", [])) >= 5 else "질문 생성"

    def placeholder(name: str):
        def run(_: InterviewState) -> dict:
            return {"visited_nodes": [name]}

        run.__name__ = f"placeholder_{name}"
        return run

    builder = StateGraph(InterviewState)
    builder.add_node("발화 분류", classify_utterance)
    builder.add_node("면접관 고르기", choose_interviewer)
    for name in ("답변 상태 확인", "답변 채점", "결과 조회", "잡담 응답", "질문 생성", "안내", "결과 리포트"):
        builder.add_node(name, placeholder(name))

    builder.add_edge(START, "발화 분류")
    builder.add_conditional_edges(
        "발화 분류",
        route_by_kind,
        {
            "면접관 고르기": "면접관 고르기",
            "답변 상태 확인": "답변 상태 확인",
            "결과 조회": "결과 조회",
            "잡담 응답": "잡담 응답",
        },
    )
    builder.add_conditional_edges(
        "면접관 고르기",
        route_after_interviewer,
        {"질문 생성": "질문 생성", "안내": "안내"},
    )
    builder.add_conditional_edges(
        "답변 상태 확인",
        route_after_answer_check,
        {"답변 채점": "답변 채점", "안내": "안내"},
    )
    builder.add_conditional_edges(
        "답변 채점",
        route_after_grading,
        {"질문 생성": "질문 생성", "결과 리포트": "결과 리포트"},
    )
    for name in ("결과 조회", "잡담 응답", "질문 생성", "안내", "결과 리포트"):
        builder.add_edge(name, END)
    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    output = HERE / "outputs" / "interview_graph_stage1.mmd"
    output.parent.mkdir(exist_ok=True)
    output.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    print(f"그래프 구조도 저장: {output}")
