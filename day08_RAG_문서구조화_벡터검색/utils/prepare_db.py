"""8일차 제공 도구: 청크 테이블을 한 번에 만듭니다.

8일차 폴더의 터미널에서 실행합니다.
  uv run python -m utils.prepare_db          테이블이 없으면 만들고, 있으면 "이미 있습니다"만 알립니다.
  uv run python -m utils.prepare_db --reset  테이블을 지우고 다시 만듭니다(적재한 청크도 지워집니다).
vector 확장은 테이블을 만드는 함수가 함께 켭니다. 이 파일은 고치지 않습니다.
"""

import sys

from langchain_postgres import Column

from utils.db_tools import TABLE, connect_db, table_exists

METADATA_COLUMNS = [
    Column("company", "TEXT"),
    Column("doc_type", "TEXT"),
    Column("page", "INTEGER"),
]


def prepare(reset=False):
    """청크 테이블이 없거나 reset 이면 만들고, 한 일을 글로 돌려줍니다."""
    exists = table_exists()
    if exists and not reset:
        return f"{TABLE} 테이블이 이미 있습니다. 다시 만들려면 --reset 을 붙입니다."
    engine = connect_db()
    engine.init_vectorstore_table(
        table_name=TABLE,
        vector_size=1024,  # solar-embedding-2의 숫자 리스트(벡터) 길이입니다
        metadata_columns=METADATA_COLUMNS,
        overwrite_existing=reset,
    )
    return f"{TABLE} 테이블을 " + ("지우고 다시 " if exists else "") + "만들었습니다."


if __name__ == "__main__":
    print(prepare(reset="--reset" in sys.argv))
