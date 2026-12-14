import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_upstage import UpstageDocumentParseLoader


PROJECT_DIR = Path(__file__).parent
PDF_PATH = PROJECT_DIR / "data" / "youth_welfare_2026.pdf"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "youth_welfare_2026_elements.jsonl"
SECTION_NAMES = ("고용지원", "주거지원", "주거대출")


def parse_elements(pdf_path: Path) -> list[Document]:
    """Upstage로 PDF를 파싱해 요소별 LangChain Document를 반환합니다."""
    load_dotenv()
    loader = UpstageDocumentParseLoader(
        str(pdf_path),
        split="element",
        output_format="markdown",
    )
    return list(loader.lazy_load())


def _coordinate_y_values(document: Document) -> list[float]:
    coordinates = document.metadata.get("coordinates")
    if isinstance(coordinates, dict):
        coordinates = coordinates.get("points", [])
    if not isinstance(coordinates, list):
        return []

    return [
        float(point["y"])
        for point in coordinates
        if isinstance(point, dict) and "y" in point
    ]


def _find_original_page(page_elements: list[Document]) -> int:
    elements = sorted(
        enumerate(page_elements),
        key=lambda item: (
            min(_coordinate_y_values(item[1]))
            if _coordinate_y_values(item[1])
            else float(item[0])
        ),
    )
    header_text = " ".join(document.page_content for _, document in elements[:12])
    header_text = re.sub(r"\s+", " ", header_text)
    page_text = re.sub(
        r"\s+",
        " ",
        " ".join(document.page_content for document in page_elements),
    )

    header_patterns = (
        r"\b(\d{1,3})\s*2026\s*나에게\s*힘이\s*되는\s*복지서비스",
        r"2026\s*나에게\s*힘이\s*되는\s*복지서비스\s*(\d{1,3})\b",
        r"청년층\s*(\d{1,3})\b",
    )
    for text in (header_text, page_text):
        for pattern in header_patterns:
            match = re.search(pattern, text)
            if match:
                return int(match.group(1))

    preview = " | ".join(
        re.sub(r"\s+", " ", document.page_content)[:100]
        for _, document in elements[:8]
    )
    raise ValueError(
        "파싱 결과에서 원본 쪽 번호를 찾지 못했습니다. "
        f"파서 쪽 번호={page_elements[0].metadata['page']}; "
        f"상단 요소 미리보기: {preview}"
    )


def _find_section(page_elements: list[Document]) -> str | None:
    bottom_elements = sorted(
        page_elements,
        key=lambda document: max(_coordinate_y_values(document), default=-1),
        reverse=True,
    )
    footer_elements = [
        document
        for document in bottom_elements
        if max(_coordinate_y_values(document), default=-1) >= 0.7
    ]

    for document in footer_elements + page_elements:
        for section in SECTION_NAMES:
            if section in document.page_content:
                return section
    return None


def attach_source_metadata(elements: list[Document]) -> list[Document]:
    """파싱된 머리글과 꼬리말에서 원본 쪽·절 정보를 찾아 각 요소에 붙입니다."""
    elements_by_pdf_page: dict[int, list[Document]] = defaultdict(list)
    for document in elements:
        elements_by_pdf_page[int(document.metadata["page"])].append(document)

    current_section = None
    for pdf_page_index in sorted(elements_by_pdf_page):
        page_elements = elements_by_pdf_page[pdf_page_index]
        original_page = _find_original_page(page_elements)
        current_section = _find_section(page_elements) or current_section
        if current_section is None:
            raise ValueError(f"원본 {original_page}쪽의 절 이름을 찾지 못했습니다.")

        for document in page_elements:
            document.metadata = {
                **document.metadata,
                "pdf_page": pdf_page_index + 1,
                "page": original_page,
                "section": current_section,
            }

    return elements


def save_documents(elements: list[Document], output_path: Path) -> None:
    """Document 하나를 JSONL 한 줄로 저장합니다."""
    with output_path.open("w", encoding="utf-8") as output_file:
        for document in elements:
            record = {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    elements = parse_elements(PDF_PATH)
    elements = attach_source_metadata(elements)
    save_documents(elements, OUTPUT_PATH)

    section_counts = Counter(
        document.metadata["section"] for document in elements
    )
    print(f"저장한 요소 수: {len(elements)}")
    for section, count in section_counts.items():
        print(f"{section}: {count}개")
    print(f"저장 위치: {OUTPUT_PATH.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
