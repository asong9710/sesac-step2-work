"""8일차 완성 모듈: 연결과 검색.

문서 검색 도구(doc_search.py)가 가져와 씁니다. 연결은 import 때가 아니라 처음 호출할 때 만듭니다.
"""

from langchain_postgres import PGVectorStore
from langchain_upstage import UpstageEmbeddings

from db_tools import TABLE, connect_db, table_exists, load_env

engine = None  # 처음 get_store를 호출할 때 만듭니다
embeddings = None
store = None


def get_store():
    """처음 호출할 때 연결과 임베딩 모델을 만들고 store를 돌려줍니다."""
    global engine, embeddings, store
    if store is None:
        load_env()  # 이 폴더와 그 위 폴더의 .env 를 함께 읽습니다
        if not table_exists():
            raise ValueError("chunks 테이블이 없습니다. 내작업의 8일차 폴더에서 터미널을 열어 uv run python -m utils.prepare_db 를 한 번 실행하고, 8일차 노트북 03 의 응용 1(사업보고서 청크 적재)까지 마친 뒤 다시 실행합니다.")
        engine = connect_db()
        embeddings = UpstageEmbeddings(model="solar-embedding-2", base_url="https://api.upstage.ai/v1")
        store = PGVectorStore.create_sync(engine=engine, embedding_service=embeddings, table_name=TABLE, metadata_columns=["company", "doc_type", "page"])
    return store


def search_chunks(question, k=3, doc_type=None, company=None):
    """질문과 가까운 청크 k개를 (Document, 유사도) 목록으로 돌려줍니다. 유사도는 1에서 거리를 뺀 값입니다."""
    conditions = {}  # 값이 있는 것만 담습니다
    if doc_type:
        conditions["doc_type"] = doc_type
    if company:
        conditions["company"] = company
    results = get_store().similarity_search_with_score(question, k=k, filter=conditions or None)
    return [(doc, 1 - distance) for doc, distance in results]
