"""8일차 채점 스크립트: 평가 문항의 답과 검색 순위를 표로 봅니다.

노트북에서 가져와 사용합니다. 이 파일은 고치지 않습니다. 맞힌 문항 수와 순위는 방식끼리 비교하는 숫자이며 합격 기준이 아닙니다.

- 평가 문항: (질문, 정답 낱말, 정답 쪽) 세 칸입니다. 정답 쪽은 사람이 적은 원본 쪽 번호입니다.
- 맞힘: 모델의 답에 정답 낱말이 들어 있으면 맞힘입니다. 띄어쓰기와 영문 대소문자 차이는 따지지 않습니다.
- 보낸 글에 정답 낱말: 모델에 컨텍스트로 보낸 글 안에 정답 낱말이 있었는지를 나타냅니다.
- 원문의 쪽: 청크 목록에서 정답 낱말이 나온 사업보고서 청크의 쪽 번호입니다.
- 정답 청크 순위: 검색 결과에서 정답 낱말이 든 청크가 처음 나오는 위치(1부터)입니다. 없으면 "없음"입니다.
- 입력 토큰: 평가 문항을 보낸 호출의 입력 토큰(usage_metadata의 input_tokens)을 문항 수로 나눈 평균입니다.
"""

import json
import unicodedata


def normalize(text):
    """띄어쓰기를 지우고 영문을 소문자로 바꿉니다."""
    text = unicodedata.normalize("NFKC", str(text))
    return "".join(text.split()).casefold()


def contains(text, word):
    """text 에 word 가 들어 있으면 True. word 가 비었거나 None 이면 False."""
    if word is None:
        return False
    word = normalize(word)
    return bool(word) and word in normalize(text)


def _content(message):
    """메시지나 답에서 글자만 꺼냅니다."""
    content = getattr(message, "content", message)
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def chunk_pages(chunks, word):
    """사업보고서 청크 가운데 word가 나온 청크의 쪽 번호 목록입니다."""
    pages = {c.metadata["page"] for c in chunks if c.metadata.get("doc_type") == "사업보고서" and contains(c.page_content, word)}
    return sorted(pages)


def context_has(texts, word):
    """모델에 보낸 글(texts) 가운데 word가 있으면 True입니다."""
    return any(contains(text, word) for text in texts)


def _pages_text(pages):
    """쪽 번호 리스트를 '28, 71' 꼴의 글로 바꿉니다. 비었으면 '없음'."""
    return ", ".join(str(n) for n in pages) if pages else "없음"


def _short(text, size=60):
    """긴 답을 size 글자까지만 보여 줍니다."""
    text = " ".join(str(text).split())
    return text if len(text) <= size else text[:size] + "..."


def show_checks(name, runs, checks, chunks=None):
    """한 방식의 평가 문항 결과를 표로 보여 주고 요약을 돌려줍니다.

    runs 는 문항 순서대로 (보낸 글 목록, 모델의 답) 짝을 담은 리스트입니다.
    돌려주는 값: {"맞힘": 맞힌 문항 수, "문항": 문항 수, "입력 토큰": 평균, "빠진 사실": ["정답 낱말(쪽 n)", ...]}
    """
    print(f"[{name}]")
    if not runs:
        print("보낸 평가 문항이 없습니다. 평가 문항을 적은 셀과 앞 셀들을 먼저 실행합니다.")
        return {"맞힘": 0, "문항": 0, "입력 토큰": 0, "빠진 사실": []}
    print("문항 | 정답 낱말 | 정답 쪽 | 원문의 쪽 | 보낸 글에 정답 낱말 | 맞힘 | 답")
    hits, tokens, missed = 0, [], []
    for i, ((texts, response), (question, word, page)) in enumerate(zip(runs, checks), start=1):
        answer = _content(response)
        hit = contains(answer, word)
        hits += hit
        usage = getattr(response, "usage_metadata", None) or {}
        tokens.append(usage.get("input_tokens") or 0)
        found = chunk_pages(chunks, word) if chunks is not None else None
        found_text = "-" if found is None else _pages_text(found)
        if not hit:
            missed.append(f"{word}(쪽 {page if found is None else found_text})")
        sent = "있음" if context_has(texts, word) else "없음"
        print(f"{i} | {word} | {page} | {found_text} | {sent} | {'맞힘' if hit else '-'} | {_short(answer)}")
    average = round(sum(tokens) / len(tokens)) if tokens else 0
    print(f"맞힌 문항 {hits}개 / {len(tokens)}개, 평가 문항 호출의 입력 토큰 평균 {average:,}")
    return {"맞힘": hits, "문항": len(tokens), "입력 토큰": average, "빠진 사실": missed}


def show_ranks(name, runs, checks):
    """문항마다 정답 낱말이 든 청크의 검색 순위를 표로 보여 줍니다.

    runs 는 문항 순서대로 search_chunks 가 돌려준 (Document, 유사도) 목록입니다.
    돌려주는 값: {"순위": [문항마다 순위, 없으면 None], "문항": 문항 수}
    """
    print(f"[{name}]")
    if not runs:
        print("검색한 문항이 없습니다. 평가 문항을 적은 셀과 앞 셀들을 먼저 실행합니다.")
        return {"순위": [], "문항": 0}
    print("문항 | 정답 낱말 | 정답 청크 순위 | 정답 쪽 | 1위 청크의 쪽 | 1위 문서 종류")
    ranks = []
    for i, (results, (question, word, page)) in enumerate(zip(runs, checks), start=1):
        rank = next((n for n, (doc, similarity) in enumerate(results, start=1) if contains(doc.page_content, word)), None)
        ranks.append(rank)
        top = results[0][0] if results else None
        top_page = "-" if top is None or top.metadata.get("page") in (None, 0) else top.metadata["page"]  # 공고 청크는 쪽 번호가 0이므로 "-"로 보입니다
        top_type = top.metadata.get("doc_type", "-") if top is not None else "-"
        print(f"{i} | {word} | {rank if rank else '없음'} | {page} | {top_page} | {top_type}")
    in_top3 = sum(1 for rank in ranks if rank and rank <= 3)
    print(f"정답 청크가 상위 3개 안에 든 문항 {in_top3}개 / {len(ranks)}개")
    return {"순위": ranks, "문항": len(ranks)}


def show_methods(scores):
    """방식마다 맞힌 문항 수, 입력 토큰, 빠진 사실을 한 표로 보여 줍니다. scores 는 {방식 이름: show_checks 의 결과}."""
    print("방식 | 맞힌 문항 | 입력 토큰(평균) | 빠진 사실(쪽)")
    for name, result in scores.items():
        missed = ", ".join(result["빠진 사실"]) if result["빠진 사실"] else "-"
        print(f"{name} | {result['맞힘']}/{result['문항']} | {result['입력 토큰']:,} | {missed}")
