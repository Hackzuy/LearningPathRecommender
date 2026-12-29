from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup


REQUEST_TIMEOUT = (5, 15)
SLEEP_SECONDS = 0.15

TARGET_FEATURES = {
    "Syllabus": ["syllabus"],
    "Calendar": ["calendar"],
    "Readings": ["readings", "reading"],
    "Lecture Notes": ["lecture notes"],
    "Lecture Slides": ["lecture slides", "lecture slide", "slides"],
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize(text: str) -> str:
    text = clean(text).lower()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return clean(text)


def safe_value(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def fetch_soup(url: str) -> BeautifulSoup | None:
    try:
        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()

        return BeautifulSoup(response.text, "html.parser")

    except requests.exceptions.RequestException:
        return None


def extract_links(course_url: str) -> list[dict]:
    soup = fetch_soup(course_url)

    if soup is None:
        return []

    links = []

    for a in soup.find_all("a", href=True):
        text = clean(a.get_text(" "))
        href = str(a.get("href", ""))

        if not href:
            continue

        links.append(
            {
                "text": text,
                "text_norm": normalize(text),
                "href": href,
                "href_norm": normalize(
                    href.replace("-", " ")
                    .replace("_", " ")
                    .replace("/", " ")
                ),
                "url": urljoin(course_url, href),
            }
        )

    return links


def find_feature_link(
    links: list[dict],
    keywords: list[str],
) -> str:

    normalized_keywords = [normalize(k) for k in keywords]

    # exact match first
    for link in links:
        for keyword in normalized_keywords:
            if keyword == link["text_norm"]:
                return link["url"]

    # loose match
    for link in links:
        for keyword in normalized_keywords:
            if (
                keyword in link["text_norm"]
                or keyword in link["href_norm"]
            ):
                return link["url"]

    return ""


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N courses.",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    root = get_project_root()

    courses_path = (
        root
        / "data"
        / "processed"
        / "01_fetched_mit_datasets" / "mit_ocw_courses.csv"
    )

    suffix = (
        f"_test_{args.limit}"
        if args.limit
        else ""
    )

    output_per_course = (
        root
        / "data"
        / "processed"
        / "02_mit_exploration" / f"mit_course_navigation_features{suffix}.csv"
    )

    output_counts = (
        root
        / "data"
        / "processed"
        / "02_mit_exploration" / f"mit_navigation_feature_counts{suffix}.csv"
    )

    output_per_course.parent.mkdir(parents=True, exist_ok=True)

    print("Loading courses...")

    courses_df = pd.read_csv(courses_path)

    required_columns = {
        "course_id",
        "course_title",
        "course_url",
    }

    missing = required_columns - set(courses_df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in mit_ocw_courses.csv: {missing}"
        )

    if args.limit:
        courses_df = courses_df.head(args.limit).copy()

    total = len(courses_df)

    print(f"Courses to process: {total}")

    rows = []

    for index, course in courses_df.iterrows():

        if (
            index == 0
            or (len(rows) + 1) % 25 == 0
            or len(rows) + 1 == total
        ):
            print(f"Processed {len(rows)+1}/{total}")

        course_id = safe_value(course.get("course_id"))
        course_title = safe_value(course.get("course_title"))
        course_url = safe_value(course.get("course_url"))

        links = extract_links(course_url)

        row = {
            "course_id": course_id,
            "course_title": course_title,
            "course_url": course_url,
            "links_found_count": len(links),
        }

        # Additional metadata
        for col in [
            "topics",
            "level",
            "description",
            "course_features",
        ]:
            if col in courses_df.columns:
                row[col] = safe_value(course.get(col))

        for feature_name, keywords in TARGET_FEATURES.items():

            feature_col = normalize(
                feature_name
            ).replace(" ", "_")

            feature_url_col = (
                f"{feature_col}_url"
            )

            found_url = find_feature_link(
                links,
                keywords,
            )

            row[feature_col] = (
                1 if found_url else 0
            )

            row[feature_url_col] = found_url

        rows.append(row)

        time.sleep(SLEEP_SECONDS)

    nav_df = pd.DataFrame(rows)

    nav_df.to_csv(
        output_per_course,
        index=False,
        encoding="utf-8-sig",
    )

    count_rows = []

    for feature_name in TARGET_FEATURES:

        feature_col = normalize(
            feature_name
        ).replace(" ", "_")

        count_rows.append(
            {
                "feature_name": feature_name,
                "course_count": int(
                    nav_df[feature_col].sum()
                ),
                "coverage_percent": round(
                    nav_df[feature_col].mean() * 100,
                    2,
                ),
            }
        )

    counts_df = (
        pd.DataFrame(count_rows)
        .sort_values(
            "course_count",
            ascending=False,
        )
    )

    counts_df.to_csv(
        output_counts,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nDone.")
    print(output_per_course)
    print(output_counts)


if __name__ == "__main__":
    main()