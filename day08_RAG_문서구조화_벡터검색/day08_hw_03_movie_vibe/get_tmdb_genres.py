"""Fetch the Korean movie genre list from TMDB and save it under outputs/."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


TMDB_GENRES_URL = "https://api.themoviedb.org/3/genre/movie/list"


def main() -> int:
    load_dotenv()
    access_token = os.getenv("TMDB_ACCESS_TOKEN")
    print(f"TMDB_ACCESS_TOKEN 설정됨: {bool(access_token)}")
    if not access_token:
        print("8일차 폴더의 .env에 TMDB_ACCESS_TOKEN을 설정해 주세요.")
        return 1

    try:
        response = requests.get(
            TMDB_GENRES_URL,
            params={"language": "ko-KR"},
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=30,
        )
    except requests.RequestException as error:
        print(f"TMDB 요청 실패: {type(error).__name__}")
        return 1

    print(f"응답 상태 코드: {response.status_code}")
    if response.status_code != 200:
        print("장르 목록을 받지 못해 파일을 저장하지 않았습니다.")
        return 1

    try:
        genres = response.json()["genres"]
    except (requests.exceptions.JSONDecodeError, KeyError, TypeError):
        print("응답에서 장르 목록을 찾지 못해 파일을 저장하지 않았습니다.")
        return 1

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "tmdb_movie_genres.json"
    output_path.write_text(
        json.dumps(genres, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"저장 파일: {output_path.relative_to(Path(__file__).resolve().parent)}")
    print(f"장르 수: {len(genres)}")
    print("한국어 장르 이름: " + ", ".join(genre["name"] for genre in genres))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
