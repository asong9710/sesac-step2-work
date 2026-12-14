"""8일차 제공 도구: 원본 사업보고서 PDF에서 고른 쪽만 발췌해 PDF로 저장합니다.

8일차 폴더의 터미널에서 실행합니다. 뷰어에 보이는 쪽 번호(1부터)를 그대로 적습니다.
  uv run python -m utils.cut_pages 원본.pdf 12 13 14

- data/my/report_excerpt.pdf: 고른 쪽만 모은 PDF입니다(발췌 쪽 번호는 다시 1부터 매겨집니다).
- data/my/pages.json: 발췌 쪽 번호와 원본 쪽 번호의 대응을 담습니다(예: {"1": 12, "2": 13, "3": 14}).
이 파일은 고치지 않습니다.
"""

import json
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter

OUT_DIR = Path("data/my")


def cut_pages(source, pages, out_dir=OUT_DIR):
    """원본 PDF(source)에서 뷰어 기준 쪽 번호(pages)만 발췌해 out_dir 에 저장하고 쪽 대응을 돌려줍니다."""
    reader = PdfReader(source)
    total = len(reader.pages)  # 원본의 전체 쪽 수입니다
    outside = [p for p in pages if p < 1 or p > total]
    if outside:
        print(f"원본은 {total}쪽까지 있습니다. 범위 밖의 쪽 번호: {outside}")
        sys.exit(1)
    writer = PdfWriter()
    mapping = {}
    for new_number, page in enumerate(pages, start=1):
        writer.add_page(reader.pages[page - 1])  # pypdf의 쪽 번호는 0부터 시작하므로 1을 뺍니다
        mapping[str(new_number)] = page  # 발췌 쪽 번호(문자열 키)와 원본 쪽 번호의 대응입니다
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "report_excerpt.pdf", "wb") as f:
        writer.write(f)
    (out_dir / "pages.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    return mapping


if __name__ == "__main__":
    if len(sys.argv) < 3 or not all(a.isdigit() for a in sys.argv[2:]):
        print("사용법: uv run python -m utils.cut_pages 원본.pdf 12 13 14  (뷰어에 보이는 쪽 번호를 띄어 씁니다)")
        sys.exit(1)
    if not Path(sys.argv[1]).exists():
        print(f"파일이 없습니다: {sys.argv[1]}")
        sys.exit(1)
    result = cut_pages(sys.argv[1], [int(a) for a in sys.argv[2:]])
    print(f"저장했습니다: {OUT_DIR / 'report_excerpt.pdf'} (쪽 {len(result)}개), {OUT_DIR / 'pages.json'}")
    print("발췌 쪽에서 원본 쪽:", result)
