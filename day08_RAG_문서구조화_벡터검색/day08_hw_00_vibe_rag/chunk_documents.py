import json
import re
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document


PROJECT_DIR = Path(__file__).parent
INPUT_PATH = PROJECT_DIR / "outputs" / "youth_welfare_2026_elements.jsonl"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "youth_welfare_2026_chunks.jsonl"
TABLE_SPLIT_THRESHOLD = 800


def load_documents(input_path: Path) -> list[Document]:
    """JSONL 파싱 결과를 LangChain Document 목록으로 읽습니다."""
    documents = []
    with input_path.open(encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue
            record = json.loads(line)
            documents.append(
                Document(
                    page_content=record["page_content"],
                    metadata=record["metadata"],
                )
            )
    return documents


def _first_cell(row: str) -> str:
    """Markdown 표 행에서 첫 번째 셀 값을 가져옵니다."""
    cells = row.strip().strip("|").split("|")
    return cells[0].strip() if cells else ""


def _is_separator_row(row: str) -> bool:
    cells = row.strip().strip("|").split("|")
    return bool(cells) and all(
        re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells
    )


def split_large_table(document: Document) -> list[Document]:
    """긴 Markdown 표를 첫 열 항목별로 묶고 머리글을 각 청크에 반복합니다."""
    lines = document.page_content.splitlines()
    separator_index = next(
        (index for index, line in enumerate(lines) if _is_separator_row(line)),
        None,
    )
    if separator_index is None:
        raise ValueError("긴 표에서 Markdown 머리글 구분선을 찾지 못했습니다.")

    header_lines = lines[: separator_index + 1]
    header_first_cell = _first_cell(lines[separator_index - 1])
    column_count = len(lines[separator_index - 1].strip().strip("|").split("|"))
    category_rows = []
    rows_by_category = defaultdict(list)
    previous_category = None

    for row in lines[separator_index + 1 :]:
        if not row.strip():
            continue
        if not row.strip().startswith("|"):
            raise ValueError(f"표 안에서 행으로 처리할 수 없는 줄이 있습니다: {row}")

        category = _first_cell(row)
        if category == header_first_cell:
            category_rows.append(row)
        else:
            previous_rows = rows_by_category.get(previous_category, [])
            country_table = re.search(r"<table\b.*?</table>", row, re.DOTALL)
            if (
                previous_category
                and previous_category != category
                and "WELL" in previous_category.upper()
                and any("국가별 지원금" in previous_row for previous_row in previous_rows)
                and country_table
            ):
                # Some parsed tables attach the WELL country table to the following
                # program row. Keep that table with the WELL rows that introduce it.
                support_cells = [previous_category, country_table.group()]
                support_cells.extend([""] * (column_count - len(support_cells)))
                previous_rows.append("| " + " | ".join(support_cells) + " |")
                row = row[: country_table.start()] + row[country_table.end() :]

            rows_by_category[category].append(row)
            previous_category = category

    if not rows_by_category:
        raise ValueError("긴 표에서 첫 열 기준의 데이터 행을 찾지 못했습니다.")

    chunks = []
    for category_rows_data in rows_by_category.values():
        page_content = "\n".join(
            header_lines + category_rows + category_rows_data
        )
        chunks.append(
            Document(
                page_content=page_content,
                metadata=dict(document.metadata),
            )
        )
    return chunks


def make_chunks(documents: list[Document]) -> list[Document]:
    """800자 이상인 표만 첫 열의 주요 항목별로 나눕니다."""
    chunks = []
    for document in documents:
        if (
            document.metadata.get("category") == "table"
            and len(document.page_content) >= TABLE_SPLIT_THRESHOLD
        ):
            chunks.extend(split_large_table(document))
        else:
            chunks.append(document)
    return chunks


def save_documents(documents: list[Document], output_path: Path) -> None:
    """Document 하나를 JSONL 한 줄로 저장합니다."""
    with output_path.open("w", encoding="utf-8") as output_file:
        for document in documents:
            record = {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    elements = load_documents(INPUT_PATH)
    chunks = make_chunks(elements)
    save_documents(chunks, OUTPUT_PATH)

    split_table_count = sum(
        document.metadata.get("category") == "table"
        and len(document.page_content) >= TABLE_SPLIT_THRESHOLD
        for document in elements
    )
    print(f"읽은 요소 수: {len(elements)}")
    print(f"800자 이상 표 수: {split_table_count}")
    print(f"저장한 청크 수: {len(chunks)}")
    print(f"가장 긴 청크: {max(map(lambda chunk: len(chunk.page_content), chunks))}자")
    print(f"저장 위치: {OUTPUT_PATH.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
