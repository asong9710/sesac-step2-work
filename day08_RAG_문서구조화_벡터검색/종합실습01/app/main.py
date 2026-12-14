"""화면 층: Streamlit 검색 화면. 벡터 DB 를 만들고, 질문과 가까운 청크를 찾고, 근거 번호가 붙은 답을 봅니다.

종합실습01 폴더에서 실행합니다: uv run python -m streamlit run app/main.py
"""

import streamlit as st

from app.core.config import PDF_PATH, TABLE_NAME, TOP_K   # 설정 core 에서 값을 가져옵니다
from app.services.indexing import build_vector_db        # 서비스 층에서 벡터 DB 구축 함수를 가져옵니다
from app.services.search import answer, connect, search  # 서비스 층에서 연결, 검색, 답 생성 함수를 가져옵니다


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 만들고 다시 씁니다
def connect_once():
    """검색에 쓸 store 와 Solar 채팅 모델을 한 번만 만듭니다."""
    return connect()


# Streamlit 은 버튼을 누르거나 값을 바꾸면 이 파일을 처음부터 다시 실행합니다

# 1. 제목: 앱 이름과 검색 대상 PDF 파일 이름을 보입니다
st.title("PDF 검색")
st.caption(f"검색 대상: {PDF_PATH.name}")

# 2. 사이드바: 화면 왼쪽의 버튼을 누르면 PDF 를 청크로 나눠 벡터 DB 테이블에 적재하고 청크 수를 보입니다
with st.sidebar:
    st.header("벡터 DB")
    if st.button("벡터 DB 만들기"):  # 버튼을 눌러 다시 실행될 때만 True 를 돌려줍니다
        with st.spinner("PDF 를 청크로 나눠 적재하고 있습니다"):  # 적재하는 동안 진행 표시를 보입니다
            chunks = build_vector_db()
        st.success(f"청크 {len(chunks)}개를 {TABLE_NAME} 테이블에 적재했습니다")  # 초록 상자로 결과를 알립니다

# 3. 질문 입력: 질문을 쓰고 Enter 를 누르거나 입력 칸 밖을 누르면 검색합니다
question = st.text_input("질문",
                         placeholder="예: 선택근무에서 의무적으로 일해야 하는 시간대는 무엇인가요?")  # 입력 칸이 비어 있을 때 흐리게 보이는 예시

if question:  # 질문이 비어 있으면 아래를 건너뜁니다
    store, llm = connect_once()

    # 4. 검색 결과: 질문과 가까운 청크를 최대 TOP_K 개 찾아, 청크마다 근거 번호, 쪽, 유사도와 글을 보입니다
    with st.spinner("검색하고 있습니다"):
        results = search(store, question, TOP_K)
    st.subheader("검색 결과")
    for n, (doc, similarity) in enumerate(results, start=1):  # n 은 1부터 시작하는 근거 번호입니다
        st.markdown(f"**[근거 {n}]** {doc.metadata['page']}쪽 | 유사도 {similarity:.3f}")
        st.text(doc.page_content)  # 청크 글 전체를 보입니다

    # 5. 답: 검색된 문서만 근거로 만든 답을 보입니다. 답 마지막 줄의 근거 번호는 위 검색 결과의 번호를 가리킵니다
    with st.spinner("답을 만들고 있습니다"):
        reply = answer(llm, question, results)
    st.subheader("답")
    st.write(reply)
