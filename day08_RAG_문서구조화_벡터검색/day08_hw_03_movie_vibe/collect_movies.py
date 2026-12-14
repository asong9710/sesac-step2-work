"""Collect date-sorted 2026 movies from TMDB within a request budget."""

import calendar
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv


TMDB_DISCOVER_URL = "https://api.themoviedb.org/3/discover/movie"
MAX_REQUESTS = 400
MAX_PAGE = 500
REQUEST_INTERVAL_SECONDS = 0.1


class TMDBCollector:
    def __init__(self, access_token: str) -> None:
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {access_token}"})
        self.request_count = 0
        self.last_request_at = 0.0

    def get_page(self, start: date, end: date, page: int) -> dict:
        if self.request_count >= MAX_REQUESTS:
            raise RuntimeError("요청 예산 400회에 도달했습니다.")

        wait = REQUEST_INTERVAL_SECONDS - (time.monotonic() - self.last_request_at)
        if wait > 0:
            time.sleep(wait)

        response = self.session.get(
            TMDB_DISCOVER_URL,
            params={
                "language": "ko-KR",
                "primary_release_date.gte": start.isoformat(),
                "primary_release_date.lte": end.isoformat(),
                "sort_by": "primary_release_date.asc",
                "page": page,
            },
            timeout=30,
        )
        self.request_count += 1
        self.last_request_at = time.monotonic()
        if response.status_code == 429:
            raise RuntimeError("TMDB가 429 요청 제한을 반환했습니다. 현재까지 받은 결과는 저장했습니다.")
        response.raise_for_status()
        return response.json()


def add_movies(movies_by_id: dict, results: list[dict]) -> int:
    added = 0
    for movie in results:
        release_date = movie.get("release_date", "")
        overview = movie.get("overview", "")
        movie_id = movie.get("id")
        if (
            movie_id is not None
            and release_date.startswith("2026-")
            and overview.strip()
            and movie_id not in movies_by_id
        ):
            movies_by_id[movie_id] = movie
            added += 1
    return added


def save_movies(output_path: Path, movies_by_id: dict) -> None:
    movies = sorted(
        movies_by_id.values(),
        key=lambda movie: (movie["release_date"], movie["id"]),
    )
    temporary_path = output_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(movies, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)


def month_ranges(year: int):
    for month in range(1, 13):
        last_day = calendar.monthrange(year, month)[1]
        yield date(year, month, 1), date(year, month, last_day)


def inspect_range(collector: TMDBCollector, start: date, end: date, ranges: list) -> None:
    first_page = collector.get_page(start, end, 1)
    total_pages = first_page.get("total_pages", 0)
    ranges.append(
        {
            "start": start,
            "end": end,
            "total_pages": min(total_pages, MAX_PAGE),
            "first_page": first_page,
        }
    )
    if total_pages > MAX_PAGE:
        ranges.pop()
        if start >= end:
            raise RuntimeError(f"{start} 날짜만으로 페이지 제한 {MAX_PAGE}를 넘었습니다.")
        midpoint = start + (end - start) // 2
        inspect_range(collector, start, midpoint, ranges)
        inspect_range(collector, midpoint + timedelta(days=1), end, ranges)


def allocate_extra_pages(ranges: list[dict], budget: int) -> list[int]:
    capacities = [max(0, item["total_pages"] - 1) for item in ranges]
    total_capacity = sum(capacities)
    budget = min(budget, total_capacity)
    if not budget or not total_capacity:
        return [0] * len(ranges)

    exact_shares = [budget * capacity / total_capacity for capacity in capacities]
    allocations = [int(share) for share in exact_shares]
    remaining = budget - sum(allocations)
    order = sorted(
        range(len(ranges)),
        key=lambda index: exact_shares[index] - allocations[index],
        reverse=True,
    )
    for index in order[:remaining]:
        allocations[index] += 1
    return allocations


def main() -> int:
    load_dotenv()
    access_token = os.getenv("TMDB_ACCESS_TOKEN")
    if not access_token:
        print("TMDB_ACCESS_TOKEN이 설정되지 않았습니다.")
        return 1

    folder = Path(__file__).resolve().parent
    output_dir = folder / "outputs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "tmdb_movies_2026.json"
    previous_paths = [
        output_path,
        output_dir / "tmdb_movies_2026_first_10_pages.json",
    ]
    movies_by_id = {}
    for previous_path in previous_paths:
        if previous_path.exists():
            for movie in json.loads(previous_path.read_text(encoding="utf-8")):
                movie_id = movie.get("id")
                if movie_id is not None:
                    movies_by_id[movie_id] = movie

    collector = TMDBCollector(access_token)
    ranges = []
    try:
        for start, end in month_ranges(2026):
            inspect_range(collector, start, end, ranges)
            print(
                f"조회 범위 {start}~{end}, 현재 요청 {collector.request_count}/{MAX_REQUESTS}",
                flush=True,
            )

        first_page_added = 0
        for item in ranges:
            first_page_added += add_movies(movies_by_id, item["first_page"].get("results", []))
        save_movies(output_path, movies_by_id)

        remaining_requests = MAX_REQUESTS - collector.request_count
        extra_pages = allocate_extra_pages(ranges, remaining_requests)
        for item, extra_count in zip(ranges, extra_pages):
            start = item["start"]
            end = item["end"]
            for page in range(2, 2 + extra_count):
                response = collector.get_page(start, end, page)
                added = add_movies(movies_by_id, response.get("results", []))
                save_movies(output_path, movies_by_id)
                print(
                    f"{start:%m월}: page {page}/{item['total_pages']}, "
                    f"신규 {added}편, 요청 {collector.request_count}/{MAX_REQUESTS}, "
                    f"누적 {len(movies_by_id)}편",
                    flush=True,
                )

    except (requests.RequestException, RuntimeError) as error:
        save_movies(output_path, movies_by_id)
        print(f"수집 중단: {error}")
        print(f"현재까지 요청: {collector.request_count}/{MAX_REQUESTS}")
        print(f"현재까지 저장된 영화: {len(movies_by_id)}편")
        print(f"저장 파일: {output_path.relative_to(folder)}")
        return 1

    print(f"페이지 요청 수: {collector.request_count}/{MAX_REQUESTS}")
    print(f"기존 영화 포함, 줄거리 있는 중복 제거 영화 수: {len(movies_by_id)}편")
    print(f"저장 파일: {output_path.relative_to(folder)}")
    if movies_by_id:
        movies = sorted(movies_by_id.values(), key=lambda movie: (movie["release_date"], movie["id"]))
        print(f"첫 개봉일: {movies[0]['release_date']}")
        print(f"마지막 개봉일: {movies[-1]['release_date']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
