"""면접 롤플레잉 3단계: 라운드 분기와 결과 리포트 그래프."""

import os
from operator import add
from pathlib import Path
import re
from typing import Annotated, Literal, TypedDict
import unicodedata

from dotenv import dotenv_values
from langchain_upstage import ChatUpstage
from langchain_typesafe import Choice, TypeSafeClassifier
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent


class InterviewState(TypedDict):
    """그래프 입력, 면접 세션, 질문 및 채점 결과."""

    messages: Annotated[list, add_messages]
    company: str | None
    job: str | None
    kind: str
    kind_probabilities: dict[str, float]
    interviewer: str | None
    interviewer_probabilities: dict[str, float]
    interviewer_status: str
    pending_question: str | None
    pending_question_type: Literal["주질문", "꼬리질문"] | None
    follow_up_question: str | None
    asked_questions: list[str]
    round: int
    scores: list[int]
    grade_feedback: list[dict[str, str | int]]
    result_report: dict[str, int | list[str]] | None
    visited_nodes: Annotated[list[str], add]


class InterviewQuestion(BaseModel):
    """면접 질문 생성 결과."""

    question: str = Field(description="지원자에게 한 번에 할 면접 질문 하나")


class AnswerGrade(BaseModel):
    """답변 채점 및 필요할 때 이어 갈 꼬리질문."""

    score: int = Field(ge=1, le=5, description="답변 점수, 1점부터 5점")
    good_point: str = Field(description="답변에서 잘한 점")
    improvement: str = Field(description="답변 내용에 근거한 고칠 점")
    follow_up_question: str | None = Field(
        default=None,
        description="답변의 구체적인 내용을 더 확인할 필요가 있을 때 할 꼬리질문. 필요 없으면 null",
    )


class InterviewReport(BaseModel):
    """다섯 라운드 결과의 요약."""

    strengths: list[str] = Field(description="채점 기록에서 확인되는 지원자의 강점")
    weaknesses: list[str] = Field(description="채점 기록에서 확인되는 보완점")
    next_practice: list[str] = Field(description="다음에 연습할 구체적인 행동")


def new_session_state(company: str | None = None, job: str | None = None) -> InterviewState:
    """잡담이나 새 면접 시작 전에 쓸 빈 세션 상태를 만듭니다."""
    return {
        "messages": [],
        "company": company,
        "job": job,
        "kind": "",
        "kind_probabilities": {},
        "interviewer": None,
        "interviewer_probabilities": {},
        "interviewer_status": "not_selected",
        "pending_question": None,
        "pending_question_type": None,
        "follow_up_question": None,
        "asked_questions": [],
        "round": 0,
        "scores": [],
        "grade_feedback": [],
        "result_report": None,
        "visited_nodes": [],
    }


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


def make_solar() -> ChatUpstage:
    """Solar 면접 모델을 만듭니다."""
    load_env()
    if not os.getenv("UPSTAGE_API_KEY"):
        raise RuntimeError("저장소 맨 위 .env에 UPSTAGE_API_KEY를 설정해 주세요.")
    return ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")


def _normalized_question(question: str) -> str:
    """문장 부호와 공백 차이를 무시해 질문 중복을 확인합니다."""
    normalized = unicodedata.normalize("NFKC", question).casefold()
    return re.sub(r"[\W_]", "", normalized, flags=re.UNICODE)


def build_graph(
    jev: TypeSafeClassifier | None = None,
    solar: ChatUpstage | None = None,
    checkpointer=None,
):
    """분류, 질문 생성, 답변 채점 노드로 면접 그래프를 만듭니다."""
    classifier = jev or make_jev()
    solar_model = solar or make_solar()
    question_model = solar_model.with_structured_output(InterviewQuestion)
    grading_model = solar_model.with_structured_output(AnswerGrade)
    report_model = solar_model.with_structured_output(InterviewReport)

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
        completed_answers = len(state.get("scores", []))
        can_score = bool(
            state.get("interviewer")
            and state.get("pending_question")
            and completed_answers < 5
        )
        return "답변 채점" if can_score else "안내"

    def route_after_grading(state: InterviewState) -> str:
        return "결과 리포트" if len(state.get("scores", [])) >= 5 else "질문 생성"

    def question_prompt(state: InterviewState, *, retry: bool = False) -> str:
        interviewer = state.get("interviewer") or "기술"
        interviewer_focus = {
            "기술": "직무 지식과 문제 해결 과정을 확인한다.",
            "인성": "지원자의 경험, 협업 방식, 책임감과 배운 점을 확인한다.",
            "압박": "답변의 근거와 논리를 확인하되 모욕하거나 위협하지 않는다.",
        }.get(interviewer, "직무와 지원자의 역량을 확인한다.")
        company = state.get("company") or "미정"
        job = state.get("job") or "미정"
        upcoming_round = state.get("round", len(state.get("scores", []))) + 1
        previous_questions = state.get("asked_questions", [])
        retry_instruction = "방금 생성한 질문과도 겹치지 않게 새 질문을 만든다." if retry else ""
        return f"""[역할]
너는 {company}의 {job} 지원자를 면접하는 {interviewer} 면접관이다. {interviewer_focus}

[배경]
지원 회사: {company}
지원 직무: {job}
현재 라운드: {upcoming_round}/5
이미 한 질문: {previous_questions or "없음"}

[규칙]
회사와 직무에서 일반적으로 기대되는 역량에 맞춘다. 제공되지 않은 회사 내부 정보나 사실은 지어내지 않는다.
이미 한 질문과 표현뿐 아니라 핵심 주제도 겹치지 않게 한다.
꼬리질문이 아니라 새 주제를 묻는 주질문을 만든다. 꼬리질문이 필요하면 채점 결과의 꼬리질문을 사용한다.
한 번에 한국어 질문 하나만 작성한다. {retry_instruction}

[출력 형식]
question 필드에 질문 문장 하나를 넣는다."""

    def generate_question(state: InterviewState) -> dict:
        follow_up = state.get("follow_up_question")
        question_type: Literal["주질문", "꼬리질문"] = "꼬리질문" if follow_up else "주질문"
        if follow_up:
            question = follow_up
        else:
            generated = question_model.invoke(
                [
                    ("system", question_prompt(state)),
                    ("human", "다음 면접 질문을 만들어 주세요."),
                ]
            )
            question = generated.question.strip()

        asked_questions = list(state.get("asked_questions", []))
        if _normalized_question(question) in {_normalized_question(item) for item in asked_questions}:
            generated = question_model.invoke(
                [
                    ("system", question_prompt(state, retry=True)),
                    ("human", f"중복된 질문: {question}\n다른 질문을 만들어 주세요."),
                ]
            )
            question = generated.question.strip()
            question_type = "주질문"

        return {
            "pending_question": question,
            "pending_question_type": question_type,
            "follow_up_question": None,
            "asked_questions": asked_questions + [question],
            "messages": [("assistant", question)],
            "visited_nodes": ["질문 생성"],
        }

    def grade_answer(state: InterviewState) -> dict:
        question = state.get("pending_question") or ""
        answer_message = state["messages"][-1]
        answer = answer_message.content
        interviewer = state.get("interviewer") or "기술"
        focus = {
            "기술": "기술적 정확성, 분석 과정, 검증과 현실적인 실행 계획",
            "인성": "구체적인 경험, 본인의 역할과 행동, 배운 점",
            "압박": "주장의 근거, 논리의 일관성, 한계에 대한 인식",
        }.get(interviewer, "질문에 대한 관련성, 구체성, 근거")
        current_round = len(state.get("scores", [])) + 1
        result = grading_model.invoke(
            [
                (
                    "system",
                    f"""너는 {state.get("company") or "지원 회사 미정"}의 {state.get("job") or "지원 직무 미정"} 지원자를 평가하는 {interviewer} 면접관이다.
답변을 질문에 나온 내용만으로 평가하고, 근거 없는 역량을 추정하지 않는다.
공통 기준: 1점은 무응답 또는 무관, 2점은 관련 내용이 있으나 근거가 매우 부족함, 3점은 기본 방향은 타당하나 핵심이 일부 빠짐, 4점은 논리적이고 구체적이나 보완점이 있음, 5점은 질문에 맞고 근거·검증·실행 계획까지 충분함.
이 면접관의 중점 평가 기준은 {focus}이다. 답변의 길이 자체는 점수 기준으로 삼지 않는다.
good_point는 실제로 잘한 점만 적는다. 답변이 "잘 모르겠습니다"뿐이면 모르는 부분을 솔직히 밝힌 점을 긍정적으로 짚고, 답변하지 못한 사실은 improvement에 쓴다.
good_point와 improvement는 답변에서 확인되는 구체적인 내용으로 한국어로 쓴다.
답변에 구체적으로 더 물어볼 대목이 있고 아직 5라운드에 도달하지 않았으면 다음 라운드에서 물을 꼬리질문 하나를 제안한다. 필요 없거나 이번 답변이 5라운드면 follow_up_question은 null로 둔다.""",
                ),
                (
                    "human",
                    f"현재 라운드: {current_round}/5\n질문 유형: {state.get('pending_question_type') or '주질문'}\n면접 질문: {question}\n지원자 답변: {answer}",
                ),
            ]
        )
        follow_up_question = result.follow_up_question.strip() if result.follow_up_question else None
        if current_round >= 5:
            follow_up_question = None
        scores = list(state.get("scores", [])) + [result.score]
        feedback = list(state.get("grade_feedback", [])) + [
            {
                "round": current_round,
                "question": question,
                "question_type": state.get("pending_question_type") or "주질문",
                "answer": answer,
                "good_point": result.good_point,
                "improvement": result.improvement,
            }
        ]
        reply = (
            f"라운드 {current_round} 채점: {result.score}/5\n\n"
            f"잘한 점: {result.good_point}\n\n고칠 점: {result.improvement}"
        )
        return {
            "round": current_round,
            "scores": scores,
            "grade_feedback": feedback,
            "follow_up_question": follow_up_question,
            "messages": [("assistant", reply)],
            "visited_nodes": ["답변 채점"],
        }

    def format_report(report: dict[str, int | list[str]]) -> str:
        strengths = "\n".join(f"- {item}" for item in report["strengths"])
        weaknesses = "\n".join(f"- {item}" for item in report["weaknesses"])
        next_practice = "\n".join(f"- {item}" for item in report["next_practice"])
        return (
            f"최종 결과: {report['total_score']}/25\n\n"
            f"강점\n{strengths}\n\n"
            f"약점\n{weaknesses}\n\n"
            f"다음에 연습할 것\n{next_practice}"
        )

    def create_report(state: InterviewState) -> dict:
        scores = list(state.get("scores", []))
        feedback = state.get("grade_feedback", [])
        total_score = sum(scores)
        if state.get("result_report"):
            report = state["result_report"]
        else:
            records = "\n\n".join(
                f"라운드 {item['round']} ({item.get('question_type', '주질문')})\n"
                f"질문: {item['question']}\n"
                f"답변: {item['answer']}\n"
                f"점수: {scores[index]}/5\n"
                f"잘한 점: {item['good_point']}\n"
                f"고칠 점: {item['improvement']}"
                for index, item in enumerate(feedback)
            )
            result = report_model.invoke(
                [
                    (
                        "system",
                        "너는 면접 결과를 종합하는 코치다. 전달된 다섯 라운드 채점 기록만 근거로 강점, 약점, 다음에 연습할 것을 한국어로 작성한다. 기록에 없는 회사 내부 정보나 역량을 추측하지 않는다. 같은 내용의 반복을 줄이고, 다음 연습은 실행할 수 있는 행동으로 쓴다.",
                    ),
                    (
                        "human",
                        f"지원 회사: {state.get('company') or '미정'}\n"
                        f"지원 직무: {state.get('job') or '미정'}\n"
                        f"채점 기록:\n{records}",
                    ),
                ]
            )
            report = {
                "total_score": total_score,
                **result.model_dump(),
            }
        return {
            "result_report": report,
            "messages": [("assistant", format_report(report))],
            "visited_nodes": ["결과 리포트"],
        }

    def lookup_result(state: InterviewState) -> dict:
        report = state.get("result_report")
        if report:
            reply = format_report(report)
        else:
            scores = state.get("scores", [])
            if scores:
                reply = (
                    f"진행 상황: {len(scores)}/5라운드\n"
                    f"현재 점수: {', '.join(str(score) for score in scores)}\n"
                    f"누적 점수: {sum(scores)}/25"
                )
            else:
                reply = "아직 채점된 답변이 없습니다. 면접관을 선택해 면접을 시작해 주세요."
        return {
            "messages": [("assistant", reply)],
            "visited_nodes": ["결과 조회"],
        }

    def guide(state: InterviewState) -> dict:
        completed_answers = len(state.get("scores", []))
        if state.get("kind") == "면접관 선택" and state.get("interviewer_status") == "already_set":
            reply = "이 세션의 면접관은 이미 정해져 있어 변경할 수 없습니다. 다른 면접관으로 연습하려면 새 세션을 열어 주세요."
        elif state.get("kind") == "면접 답변" and completed_answers >= 5:
            reply = "이 면접은 5라운드까지 완료했습니다. 결과 리포트를 확인하거나 새 세션을 시작해 주세요."
        elif not state.get("interviewer"):
            reply = "먼저 회사와 직무를 정하고 기술, 인성, 압박 면접관 가운데 하나를 선택해 주세요."
        elif not state.get("pending_question"):
            reply = "현재 답변을 채점할 대기 중인 질문이 없습니다. 면접관을 선택해 면접을 시작해 주세요."
        else:
            reply = "현재 답변을 채점할 수 없습니다. 대기 중인 질문에 답해 주세요."
        return {
            "messages": [("assistant", reply)],
            "visited_nodes": ["안내"],
        }

    def placeholder(name: str):
        def run(_: InterviewState) -> dict:
            return {"visited_nodes": [name]}

        run.__name__ = f"placeholder_{name}"
        return run

    builder = StateGraph(InterviewState)
    builder.add_node("발화 분류", classify_utterance)
    builder.add_node("면접관 고르기", choose_interviewer)
    builder.add_node("답변 상태 확인", placeholder("답변 상태 확인"))
    builder.add_node("답변 채점", grade_answer)
    builder.add_node("질문 생성", generate_question)
    builder.add_node("결과 리포트", create_report)
    builder.add_node("결과 조회", lookup_result)
    builder.add_node("안내", guide)
    for name in ("잡담 응답",):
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
    for name in ("결과 조회", "잡담 응답", "안내", "결과 리포트"):
        builder.add_edge(name, END)
    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    graph = build_graph()
    output = HERE / "outputs" / "interview_graph_stage3.mmd"
    output.parent.mkdir(exist_ok=True)
    output.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    print(f"그래프 구조도 저장: {output}")
