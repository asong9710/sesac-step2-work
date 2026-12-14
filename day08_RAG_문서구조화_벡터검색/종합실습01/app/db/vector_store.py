"""데이터 접근 층: Supabase(PostgreSQL 과 pgvector)에 연결하고, 청크 테이블을 만들고, 그 테이블을 가리키는 store 를 만듭니다."""

from langchain_postgres import Column, PGEngine, PGVectorStore
from langchain_upstage import UpstageEmbeddings

from app.core.config import API_KEY, BASE_URL, DB_URL, EMBEDDING_MODEL, TABLE_NAME, VECTOR_SIZE


def connect_engine():
    """.env 의 DB 접속 주소로 Supabase 에 연결하는 엔진을 만듭니다."""
    url = DB_URL.split("?")[0]  # ? 뒤 옵션(sslmode 등)은 LangChain 접속 방식에 맞지 않아 잘라 냅니다
    url = url.split("://", 1)[1]  # postgresql:// 같은 앞부분을 떼고 주소만 남깁니다
    return PGEngine.from_connection_string("postgresql+asyncpg://" + url)  # LangChain 은 asyncpg 로 접속하는 주소 형식을 씁니다


def create_table(engine):
    """청크 테이블을 새로 만듭니다. 같은 이름의 테이블이 있으면 지우고 만들므로 그 안의 행도 함께 지워집니다."""
    engine.init_vectorstore_table(
        table_name=TABLE_NAME,                                                       # 만들 테이블 이름
        vector_size=VECTOR_SIZE,                                                     # 벡터 칸에 담을 숫자 개수
        metadata_columns=[Column("source", "TEXT"), Column("page", "INTEGER")],  # 열로 따로 둘 메타데이터(출처, 쪽 번호)
        overwrite_existing=True,                                                     # 같은 이름의 테이블이 있으면 지우고 만듦
    )


def open_store(engine):
    """청크 테이블을 가리키는 store 를 만듭니다. 적재(add_documents)와 검색(similarity_search_with_score)에 씁니다."""
    # TODO 1: Solar 임베딩 모델을 만들고 청크 테이블을 가리키는 PGVectorStore 를 만들어 돌려줍니다
    # 1) UpstageEmbeddings 로 설정의 임베딩 모델 이름, API 주소, 키를 넣어 임베딩 모델을 만듭니다
    # 2) PGVectorStore.create_sync 에 엔진, 임베딩 모델, 테이블 이름, 열로 둔 메타데이터(source, page)를 넣어 store 를 만들어 돌려줍니다
    raise NotImplementedError("TODO 1: app/db/vector_store.py 의 open_store 를 채웁니다")
