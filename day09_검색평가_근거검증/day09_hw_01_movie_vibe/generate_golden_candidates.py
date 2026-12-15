"""DeepEval로 영화 질문 유형별 골든 후보를 생성해 JSONL로 저장합니다."""

import json
import re
from pathlib import Path

from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import StylingConfig
from langchain_core.documents import Document
from pydantic import BaseModel

from rag import load_llm


HERE = Path(__file__).resolve().parent
DOCUMENTS_PATH = HERE / "outputs" / "movies_2026_documents.jsonl"
CANDIDATES_PATH = HERE / "outputs" / "golden_candidates.jsonl"
CANDIDATES_PER_TYPE = 8
HANGUL_PATTERN = re.compile(r"[가-힣]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")

QUESTION_TYPES = {
    "줄거리": "영화의 줄거리, 인물의 목표, 사건의 원인이나 결과를 묻는 질문",
    "감독·출연": "감독이나 출연진을 묻는 질문. 이름이 영어 알파벳으로 저장된 경우에는 그 이름을 한글로 물어보고, 정답에는 Document에 저장된 이름을 그대로 쓸 것",
    "장르": "영화의 장르를 묻는 질문",
    "개봉일": "영화의 정확한 개봉일을 묻는 질문",
    "상영시간": "영화의 상영 시간을 분 단위로 묻는 질문",
    "평점": "영화의 데이터상 평점을 묻는 질문",
}


class UpstageDeepEvalLLM(DeepEvalBaseLLM):
    """기존 ChatUpstage 모델을 DeepEval Synthesizer에 연결합니다."""

    def __init__(self, model):
        self.model = model

    def load_model(self):
        return self.model

    def generate(self, prompt: str, schema=None):
        model = self.load_model()
        if schema is not None:
            return model.with_structured_output(schema).invoke(prompt)
        return model.invoke(prompt).content

    async def a_generate(self, prompt: str, schema=None):
        model = self.load_model()
        if schema is not None:
            model = model.with_structured_output(schema)
        response = await model.ainvoke(prompt)
        if isinstance(response, BaseModel):
            return response
        return response.content if hasattr(response, "content") else response

    def get_model_name(self) -> str:
        return "solar-mini-4-5"


class BoundedSynthesizer(Synthesizer):
    """DeepEval 진행 상태가 감당하는 수만큼 생성 입력을 제한합니다."""

    def __init__(self, max_goldens_per_context: int, **kwargs):
        self.max_goldens_per_context = max_goldens_per_context
        super().__init__(**kwargs)

    def _generate_inputs(self, prompt: str):
        inputs = super()._generate_inputs(prompt)
        return inputs[: self.max_goldens_per_context]


def load_documents() -> list[Document]:
    """저장된 영화 Document를 읽습니다."""
    documents = []
    with DOCUMENTS_PATH.open(encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue
            row = json.loads(line)
            documents.append(
                Document(
                    page_content=row["page_content"],
                    metadata=row["metadata"],
                )
            )
    return documents


def _has_english_only_person_name(document: Document) -> bool:
    names = document.metadata.get("directors", []) + document.metadata.get("cast", [])
    return any(
        LATIN_PATTERN.search(name) and not HANGUL_PATTERN.search(name)
        for name in names
    )


def _eligible_documents(question_type: str, documents: list[Document]) -> list[Document]:
    if question_type == "감독·출연":
        english_name_documents = [
            document
            for document in documents
            if _has_english_only_person_name(document)
        ]
        other_documents = [
            document
            for document in documents
            if document not in english_name_documents
        ]
        return english_name_documents + other_documents
    return documents


def _make_synthesizer(question_type: str, model: UpstageDeepEvalLLM) -> Synthesizer:
    details = QUESTION_TYPES[question_type]
    styling_config = StylingConfig(
        task=(
            "2026년 개봉 영화 Document 하나만 근거로 사용자가 물을 법한 질문과 "
            "그 질문에 대한 짧은 정답을 만드는 작업"
        ),
        scenario="한국어 영화 정보 도우미의 평가용 골든셋",
        input_format=f"한국어 질문 한 문장. 질문 유형: {details}.",
        expected_output_format=(
            "제공된 영화 Document에 직접 근거한 짧은 한국어 답변. "
            "이름은 저장된 표기를 그대로 쓰고, 근거에 없는 정보는 추가하지 않음."
        ),
    )
    return BoundedSynthesizer(
        max_goldens_per_context=2,
        model=model,
        async_mode=False,
        max_concurrent=1,
        styling_config=styling_config,
    )


def generate_candidates_by_type(
    documents: list[Document], model: UpstageDeepEvalLLM
) -> list[dict]:
    """각 질문 유형에서 서로 다른 영화 문맥으로 후보를 최대 8개씩 만듭니다."""
    candidates = []
    for question_type in QUESTION_TYPES:
        synthesizer = _make_synthesizer(question_type, model)
        type_candidates = []
        for document in _eligible_documents(question_type, documents):
            goldens = synthesizer.generate_goldens_from_contexts(
                contexts=[[document.page_content]],
                include_expected_output=True,
                max_goldens_per_context=2,
            )
            needed = CANDIDATES_PER_TYPE - len(type_candidates)
            for golden in goldens[:needed]:
                if not golden.input or not golden.expected_output:
                    continue
                type_candidates.append(
                    {
                        "candidate_id": f"{question_type}-{len(type_candidates) + 1:02d}",
                        "question_type": question_type,
                        "input": golden.input,
                        "expected_output": golden.expected_output,
                        "source_movie_id": document.metadata["id"],
                        "source_movie_title": document.metadata["title"],
                        "context": document.page_content,
                        "generator_model": model.get_model_name(),
                    }
                )
                if len(type_candidates) >= CANDIDATES_PER_TYPE:
                    break
            if len(type_candidates) >= CANDIDATES_PER_TYPE:
                break
        candidates.extend(type_candidates)
        print(f"{question_type} 후보: {len(type_candidates)}개")
    return candidates


def save_candidates(candidates: list[dict]) -> None:
    CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CANDIDATES_PATH.open("w", encoding="utf-8") as output_file:
        for candidate in candidates:
            output_file.write(json.dumps(candidate, ensure_ascii=False) + "\n")


def main() -> None:
    documents = load_documents()
    model = UpstageDeepEvalLLM(load_llm())
    candidates = generate_candidates_by_type(documents, model)
    save_candidates(candidates)

    counts = {question_type: 0 for question_type in QUESTION_TYPES}
    for candidate in candidates:
        counts[candidate["question_type"]] += 1
    print(f"Document 수: {len(documents)}")
    print(f"후보 수: {len(candidates)}")
    print(f"유형별 후보 수: {json.dumps(counts, ensure_ascii=False)}")
    print(f"저장 파일: {CANDIDATES_PATH}")


if __name__ == "__main__":
    main()
