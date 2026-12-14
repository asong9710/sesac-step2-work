"""서비스 층의 검색과 답 생성: 질문과 가까운 청크를 찾고, 검색된 문서만 근거로 Solar 에서 근거 번호가 붙은 답을 받습니다."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_upstage import ChatUpstage

from app.core.config import API_KEY, BASE_URL, CHAT_MODEL
from app.db.vector_store import connect_engine, open_store

ANSWER_PROMPT = """[역할]
당신은 문서 안내 챗봇입니다.

[할 일]
사용자가 보낸 [근거]에 적힌 내용만으로 질문에 답합니다. 근거에 없는 내용은 "근거에 없습니다"라고 답합니다.

[출력 형식]
마지막 줄에 "근거: " 뒤에 사용한 근거 번호를 적습니다."""


def connect():
    """검색에 쓸 store 와 답을 만들 Solar 채팅 모델을 만들어 돌려줍니다."""
    store = open_store(connect_engine())
    llm = ChatUpstage(model=CHAT_MODEL,   # 답을 만들 채팅 모델 이름
                      base_url=BASE_URL,  # 수업에서 쓰는 API 주소
                      api_key=API_KEY,    # .env 에서 읽은 키
                      temperature=0)      # 답의 무작위성(0 이면 되도록 같은 답)
    return store, llm


def search(store, question, k):
    """질문과 가까운 청크 k개를 (Document, 코사인 유사도) 리스트로 돌려줍니다."""
    # TODO 5: 질문과 가까운 청크를 찾습니다
    # 1) store 의 similarity_search_with_score 에 질문과 k 를 넘겨 (청크, 거리) 짝을 받습니다
    # 2) 짝마다 (청크, 1 - 거리) 를 리스트에 모아 돌려줍니다
    raise NotImplementedError("TODO 5: app/services/search.py 의 search 를 채웁니다")


def answer(llm, question, results):
    """검색된 문서만 근거로 Solar 에서 답을 받아, 마지막 줄에 근거 번호가 붙은 답 글을 돌려줍니다."""
    # TODO 6: 검색된 문서로 근거 글을 만들어 질문과 함께 보내고 답 글을 돌려줍니다
    # 1) 검색 결과마다 "[근거 번호, 쪽 번호]" 머리 줄 아래에 청크 글을 붙이고, 빈 줄로 이어 근거 글을 만듭니다
    # 2) ANSWER_PROMPT 를 시스템 프롬프트로, 근거 글과 질문을 사용자 메시지로 보내 답을 받습니다
    # 3) 받은 답의 글을 돌려줍니다
    raise NotImplementedError("TODO 6: app/services/search.py 의 answer 를 채웁니다")
