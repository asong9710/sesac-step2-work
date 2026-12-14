from langchain_core.documents import Document


def to_chunks(elements, company, doc_type, pages):
    """요소 목록을 쪽, 기업, 문서 종류 메타데이터가 붙은 청크(Document) 목록으로 바꿉니다."""
    chunks = []
    for element in elements:
        text = element.page_content.strip()
        if not text:
            continue
        metadata = dict(element.metadata)
        metadata["page"] = pages[str(element.metadata["page"])]
        metadata["company"] = company
        metadata["doc_type"] = doc_type
        chunks.append(Document(page_content=text, metadata=metadata))
    return chunks
