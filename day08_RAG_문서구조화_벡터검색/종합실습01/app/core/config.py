"""설정: PDF 경로, 쪽 번호 대응, 테이블 이름, 모델 이름, 청크 크기를 한 곳에 모읍니다."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # 이 파일이 있는 폴더부터 위쪽으로 올라가며 찾은 .env(8일차 폴더의 .env)를 읽습니다
API_KEY = os.getenv("UPSTAGE_API_KEY")
DB_URL = os.getenv("SUPABASE_DB_URL")  # DB 접속 주소. 비밀번호가 들어 있어 .env 에만 둡니다

PROJECT_DIR = Path(__file__).resolve().parents[2]  # app/core/config.py 에서 두 단계 위인 종합실습01 폴더
PDF_PATH = PROJECT_DIR / "data" / "flexible_work.pdf"  # 실행 위치와 상관없이 이 파일 기준으로 찾습니다

PAGES = {1: 25, 2: 26, 3: 49, 4: 50, 5: 71, 6: 72}  # 발췌 PDF 의 쪽(1부터)에서 매뉴얼 원본 쪽으로

CHUNK_SIZE = 300  # 청크 하나의 최대 글자 수
CHUNK_OVERLAP = 50  # 이웃한 청크가 나눠 갖는 글자 수(겹침)

TABLE_NAME = "app_chunks"  # 청크를 저장할 테이블. 노트북의 chunks 테이블과 섞이지 않게 따로 둡니다
VECTOR_SIZE = 1024  # solar-embedding-2 벡터의 숫자 개수
TOP_K = 3  # 검색할 때 찾을 청크 수(상위 k)

BASE_URL = "https://api.upstage.ai/v1"
EMBEDDING_MODEL = "solar-embedding-2"
CHAT_MODEL = "solar-mini-4-5"
