"""Fetch MIT Learn metadata and save raw JSON and processed CSV files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import certifi
import requests

API_URL = "https://api.learn.mit.edu/api/v1/courses/?platform=ocw"
DEFAULT_PAGE_SIZE = 100

# No empty placeholder columns here.
# Skill/goal columns should be created later by the mapping/recommender modules,
# not during raw MIT OCW metadata export.
CSV_COLUMNS = [
    "course_id",
    "source_platform",
    "source_course_id",
    "course_title",
    "course_url",
    "description",
    "level",
    "topics",
    "instructors",
    "semester",
    "year",
    "course_features",
    "raw_text_for_skill_extraction",
]


def get_system_root() -> Path:
    """Return the project root."""
    return Path(__file__).resolve().parents[2]


def request_json(url: str, params: dict[str, Any] | None = None, retries: int = 3) -> dict[str, Any]:
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=60, verify=certifi.where())
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # network/API errors can be temporary
            last_error = exc
            if attempt < retries:
                time.sleep(2 * attempt)

    raise RuntimeError(f"Failed to fetch {url}") from last_error


def normalize_api_url(url: str | None) -> str | None:
    """MIT Learn may return an http next URL; force https for safety."""
    if not url:
        return None

    parsed = urlsplit(url)
    if parsed.hostname == "api.learn.mit.edu" and parsed.scheme == "http":
        return urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, parsed.fragment))

    return url


def fetch_all_courses(page_size: int = DEFAULT_PAGE_SIZE, max_pages: int | None = None) -> list[dict[str, Any]]:
    courses: list[dict[str, Any]] = []
    next_url: str | None = API_URL
    page_number = 0

    while next_url:
        page_number += 1
        params = {"limit": page_size} if next_url == API_URL else None
        data = request_json(next_url, params=params)

        results = data.get("results", [])
        if not isinstance(results, list):
            raise ValueError("Unexpected API shape: 'results' is not a list.")

        courses.extend(results)
        total_count = data.get("count", "unknown")
        print(f"Fetched page {page_number}: total rows so far = {len(courses)} / {total_count}")

        if max_pages is not None and page_number >= max_pages:
            break

        next_url = normalize_api_url(data.get("next"))

    return courses


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def item_name(item: Any) -> str:
    """Extract a readable name from MIT Learn dict/string/list items."""
    if item is None:
        return ""

    if isinstance(item, str):
        return item.strip()

    if isinstance(item, dict):
        for key in ("name", "title", "value"):
            if item.get(key):
                return str(item[key]).strip()

        first = item.get("first_name", "")
        last = item.get("last_name", "")
        return f"{first} {last}".strip()

    return str(item).strip()


def join_names(items: Any) -> str:
    if items is None:
        return ""

    if isinstance(items, list):
        return " | ".join(name for name in (item_name(x) for x in items) if name)

    return item_name(items)


def first_run(course: dict[str, Any]) -> dict[str, Any]:
    runs = course.get("runs")
    if isinstance(runs, list) and runs and isinstance(runs[0], dict):
        return runs[0]
    return {}


def slug_from_url(url: str) -> str:
    parts = [part for part in url.strip("/").split("/") if part]

    if "courses" in parts:
        idx = parts.index("courses")
        if idx + 1 < len(parts):
            return parts[idx + 1]

    return parts[-1] if parts else ""


def stable_course_id(title: str, url: str) -> str:
    base = f"{title}|{url}".encode("utf-8")
    return "mit_ocw_" + hashlib.sha1(base).hexdigest()[:12]


def transform_course(course: dict[str, Any]) -> dict[str, str]:
    run = first_run(course)

    title = clean_text(course.get("title"))
    url = clean_text(run.get("url") or course.get("url"))
    description = clean_text(run.get("description") or course.get("description"))

    topics = join_names(course.get("topics"))
    level = join_names(run.get("level") or course.get("level"))
    instructors = join_names(run.get("instructors") or course.get("instructors"))
    semester = clean_text(run.get("semester"))
    year = clean_text(run.get("year"))
    course_features = join_names(course.get("course_feature") or course.get("course_features"))

    source_course_id = clean_text(
        course.get("id")
        or course.get("readable_id")
        or run.get("id")
        or slug_from_url(url)
    )

    raw_text = clean_text(
        ". ".join(
            part
            for part in [title, description, topics, level, course_features]
            if part
        )
    )

    return {
        "course_id": stable_course_id(title, url),
        "source_platform": "MIT OpenCourseWare",
        "source_course_id": source_course_id,
        "course_title": title,
        "course_url": url,
        "description": description,
        "level": level,
        "topics": topics,
        "instructors": instructors,
        "semester": semester,
        "year": year,
        "course_features": course_features,
        "raw_text_for_skill_extraction": raw_text,
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    system_root = get_system_root()

    parser = argparse.ArgumentParser(description="Export MIT OCW course metadata to CSV.")
    parser.add_argument(
        "--raw-output",
        default=str(system_root / "data" / "raw" / "mit_ocw_courses_raw.json"),
        help="Path where the raw MIT Learn API JSON will be saved.",
    )
    parser.add_argument(
        "--csv-output",
        default=str(system_root / "data" / "processed" / "01_fetched_mit_datasets" / "mit_ocw_courses.csv"),
        help="Path where the cleaned MIT OCW CSV will be saved.",
    )
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--max-pages", type=int, default=None, help="Debug option. Example: --max-pages 2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_courses = fetch_all_courses(page_size=args.page_size, max_pages=args.max_pages)
    rows = [transform_course(course) for course in raw_courses]

    raw_output = Path(args.raw_output)
    csv_output = Path(args.csv_output)

    write_json(raw_output, raw_courses)
    write_csv(csv_output, rows)

    print("\nDone.")
    print(f"Raw JSON: {raw_output}")
    print(f"CSV:      {csv_output}")
    print(f"Rows:     {len(rows)}")
    print("\nImportant: 'topics' are MIT metadata topics, not validated canonical skills yet.")


if __name__ == "__main__":
    main()
