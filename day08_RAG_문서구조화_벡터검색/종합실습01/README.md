# 8일차 종합실습01 PDF 검색 앱

노트북에서 해 본 RAG 흐름을 Streamlit 검색 앱으로 만듭니다. 유연근무 매뉴얼 발췌 PDF로 벡터 DB를 만들고, 질문과 가까운 청크를 찾은 뒤 근거 번호가 붙은 답을 받습니다. 화면은 완성되어 있고, 주요 로직은 코드의 TODO 주석을 따라 채웁니다.

## 01. Layered 아키텍처

Layered 아키텍처는 코드를 하는 일에 따라 층으로 나누는 구조입니다. 위층은 바로 아래층의 함수만 불러 쓰고, 아래층은 위층을 부르지 않습니다. 그래서 아래층일수록 의존하는 코드가 적습니다. 의존한다는 것은 다른 파일의 함수를 불러야 동작한다는 뜻입니다.

이 앱의 층은 위에서부터 화면 `main.py`, 서비스 `services/`, 데이터 접근 `db/`입니다. `main.py`는 `services/`의 함수를, `services/`는 `db/`의 함수를 불러 쓰고, `db/`는 다른 층을 부르지 않습니다. 설정 `core/`는 경로와 모델 이름 같은 값을 모아 둔 곳이라 모든 층이 함께 씁니다.

층을 나누면 한 층을 고칠 때 다른 층까지 고칠 일이 줄어듭니다. 예를 들어 화면 배치를 바꿀 때는 `main.py`만 고칩니다.

## 02. 파일 구조

```text
종합실습01/
├── README.md
├── data/
│   └── flexible_work.pdf
└── app/
    ├── __init__.py
    ├── main.py
    ├── core/
    │   ├── __init__.py
    │   └── config.py
    ├── db/
    │   ├── __init__.py
    │   └── vector_store.py
    └── services/
        ├── __init__.py
        ├── indexing.py
        └── search.py
```

| 파일 | 층 | 역할 | TODO |
|---|---|---|---|
| `app/main.py` | 화면 | 벡터 DB 만들기 버튼과 질문 입력 칸, 검색 결과와 답을 보여 주는 Streamlit 화면 | 없음 |
| `app/services/indexing.py` | 서비스 | PDF를 청크로 나누고 원본 쪽 번호를 붙여 적재 | 2, 3, 4 |
| `app/services/search.py` | 서비스 | 질문과 가까운 청크 검색, 검색된 문서만 근거로 한 답 | 5, 6 |
| `app/db/vector_store.py` | 데이터 접근 | Supabase 연결, 청크 테이블 만들기, store 만들기 | 1 |
| `app/core/config.py` | 설정 | PDF 경로, 쪽 번호 대응, 테이블 이름, 모델 이름, 청크 크기 | 없음 |
| `data/flexible_work.pdf` | 데이터 | 유연근무 매뉴얼 발췌 PDF(6쪽) | 없음 |

각 폴더의 `__init__.py`는 해당 폴더를 파이썬 패키지로 만드는 파일이므로 고치지 않습니다.

## 03. 준비와 실행

- 노트북에서 쓴 8일차 폴더의 `.env`에 `UPSTAGE_API_KEY`와 `SUPABASE_DB_URL`이 있는지 봅니다.
- 터미널에서 종합실습01 폴더(`app/`이 보이는 곳)로 이동해 실행합니다.

```bash
uv run python -m streamlit run app/main.py
```

코드는 `from app.core.config import ...`처럼 `app`을 기준으로 파일을 불러옵니다. `python -m`으로 실행할 때 현재 폴더가 가져오기 기준이므로, `app/`이 보이는 종합실습01 폴더에서 실행해야 `app`을 찾습니다.

## 04. TODO 정리

아래층부터 채웁니다. 아직 비어 있는 TODO를 실행하면 `NotImplementedError`로 멈추고, 오류 메시지에 TODO 번호와 파일이 나옵니다.

### 1단계 벡터 DB 구축

**목표:** PDF를 청크로 나누고 원본 쪽 번호를 붙여 `app_chunks` 테이블에 적재합니다.

- [ ] TODO 1 `app/db/vector_store.py` 의 `open_store`: Solar 임베딩 모델을 만들고 PGVectorStore 만들기
- [ ] TODO 2 `app/services/indexing.py` 의 `split_pdf`: PyPDFLoader로 읽고 재귀적 나누기로 청크 만들기
- [ ] TODO 3 `app/services/indexing.py` 의 `label_chunks`: 쪽 번호를 원본 쪽 번호로, 출처를 PDF 파일 이름으로 바꾸기
- [ ] TODO 4 `app/services/indexing.py` 의 `build_vector_db`: 테이블을 새로 만들고 청크 적재하기
- [ ] 확인: 사이드바의 "벡터 DB 만들기"를 누르면 적재한 청크 수가 나옵니다

### 2단계 검색

**목표:** 질문과 가까운 청크를 코사인 유사도와 함께 찾습니다.

- [ ] TODO 5 `app/services/search.py` 의 `search`: 질문과 가까운 청크를 찾고 유사도 구하기
- [ ] 확인: 질문을 넣으면 검색 결과에 근거 번호, 쪽, 유사도가 나옵니다. 그 아래 답 자리에는 아직 TODO 6 오류가 나옵니다

### 3단계 근거가 붙은 답

**목표:** 검색된 문서만 근거로 Solar에서 근거 번호가 붙은 답을 받습니다.

- [ ] TODO 6 `app/services/search.py` 의 `answer`: 검색된 문서에 근거 번호와 쪽 번호를 붙여 넘기고 답 받기
- [ ] 확인: 검색 결과 아래에 나오는 답의 마지막 줄에 근거 번호가 붙습니다

## 05. 확인할 것

- [ ] 적재한 청크 수가 Supabase의 Table Editor에서 확인한 `app_chunks` 테이블의 행 수와 같습니다
- [ ] 아래 질문 3개의 검색 결과 1위가 내용이 있는 원본 쪽의 청크입니다
- [ ] 답 마지막 줄의 근거 번호가 가리키는 청크에 답의 내용이 있습니다

| 질문 | 내용이 있는 원본 쪽 |
|---|---|
| 출근 시간을 내가 고를 수 있는 제도가 있나요? | 25, 26쪽 |
| 선택근무에서 의무적으로 일해야 하는 시간대는 무엇인가요? | 49, 50쪽 |
| 집에서 일하는 날은 보통 일주일에 며칠인가요? | 71쪽 |

`data/flexible_work.pdf` 출처: 고용노동부, 「일·생활 균형을 위한 유연근무 활용 매뉴얼」, 2024. 10. 의 25, 26, 49, 50, 71, 72쪽 발췌. 국가가 업무상 작성해 공표한 공공저작물(저작권법 제24조의2)이라 출처를 밝혀 씁니다.
