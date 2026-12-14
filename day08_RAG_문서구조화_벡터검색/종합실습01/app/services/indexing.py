"""서비스 층의 인덱싱: PDF 를 청크로 나누고, 원본 쪽 번호를 붙여 벡터 DB 에 적재합니다."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import CHUNK_OVERLAP, CHUNK_SIZE, PAGES, PDF_PATH
from app.db.vector_store import connect_engine, create_table, open_store


def split_pdf(pdf_path):
    """PDF 를 쪽마다 읽어 청크 Document 리스트로 나눕니다. 청크는 원래 쪽의 metadata(page, source)를 그대로 가집니다."""
    # TODO 2: PDF 를 읽어 청크로 나눕니다
    # 1) PyPDFLoader 로 pdf_path 의 PDF 를 쪽마다 Document 하나로 읽습니다
    # 2) 설정의 청크 크기와 겹침으로 RecursiveCharacterTextSplitter 를 만듭니다
    # 3) 쪽 Document 리스트를 청크로 나눠 돌려줍니다
    raise NotImplementedError("TODO 2: app/services/indexing.py 의 split_pdf 를 채웁니다")


def label_chunks(chunks):
    """청크마다 metadata 의 page 를 원본 쪽 번호로, source 를 PDF 파일 이름으로 바꿔 돌려줍니다."""
    # TODO 3: 청크마다 쪽 번호를 원본 쪽 번호로, 출처를 PDF 파일 이름으로 바꿉니다
    # 1) metadata 의 page 에 1을 더해 발췌 PDF 의 쪽(1부터)을 구합니다
    # 2) PAGES 대응으로 원본 쪽 번호를 찾아 page 에 넣습니다
    # 3) source 에서 경로를 빼고 파일 이름만 남긴 뒤, 청크 리스트를 돌려줍니다
    raise NotImplementedError("TODO 3: app/services/indexing.py 의 label_chunks 를 채웁니다")


def build_vector_db():
    """설정의 PDF 로 청크를 만들고, 청크 테이블을 새로 만든 뒤 적재합니다. 적재한 청크 리스트를 돌려줍니다."""
    # TODO 4: PDF 를 청크로 만들고 테이블을 새로 만든 뒤 청크를 적재합니다
    # 1) split_pdf 와 label_chunks 로 PDF_PATH 의 PDF 를 원본 쪽 번호가 붙은 청크로 만듭니다
    # 2) connect_engine 으로 엔진을 만들고, create_table 로 테이블을 새로 만든 뒤, open_store 로 store 를 엽니다
    # 3) store 의 add_documents 로 청크를 적재하고 청크 리스트를 돌려줍니다
    raise NotImplementedError("TODO 4: app/services/indexing.py 의 build_vector_db 를 채웁니다")
