from __future__ import annotations

import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup


MAX_COURSES_TO_TRY_PER_FEATURE = 10
MAX_SAMPLE_CHARS = 7000
MAX_DEBUG_CANDIDATES = 10
REQUEST_TIMEOUT = (5, 15)


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize(text: str) -> str:
    text = clean(text).lower()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return clean(text)


def split_features(value: str) -> list[str]:
    if pd.isna(value) or str(value).strip() == "":
        return []

    return [x.strip() for x in str(value).split("|") if x.strip()]


def course_has_feature(course_features: str, feature_name: str) -> bool:
    feature_norm = normalize(feature_name)
    return feature_norm in [normalize(f) for f in split_features(course_features)]


def fetch_soup(url: str) -> BeautifulSoup | None:
    print(f"Fetching: {url}", flush=True)

    try:
        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        return BeautifulSoup(response.text, "html.parser")

    except requests.exceptions.Timeout:
        print(f"TIMEOUT: {url}", flush=True)
        return None

    except requests.exceptions.RequestException as e:
        print(f"REQUEST ERROR: {url} | {e}", flush=True)
        return None


def score_link_for_feature(link_text: str, href: str, title: str, aria: str, feature_name: str) -> float:
    feature_norm = normalize(feature_name)
    feature_tokens = set(feature_norm.split())

    combined = normalize(
        " ".join(
            [
                link_text,
                title,
                aria,
                href.replace("-", " ").replace("_", " ").replace("/", " "),
            ]
        )
    )

    combined_tokens = set(combined.split())

    if not feature_tokens or not combined_tokens:
        return 0.0

    token_overlap = len(feature_tokens & combined_tokens)
    score = token_overlap / len(feature_tokens)

    if feature_norm == normalize(link_text):
        score += 3.0

    if feature_norm in combined:
        score += 2.0

    if feature_norm.replace(" ", "-") in href.lower():
        score += 2.0

    return score


def find_feature_link(course_url: str, feature_name: str) -> tuple[str, str]:
    soup = fetch_soup(course_url)

    if soup is None:
        return "", ""

    candidates = []

    for a in soup.find_all("a", href=True):
        href = str(a.get("href", ""))
        link_text_raw = clean(a.get_text(" "))
        title_raw = clean(a.get("title", ""))
        aria_raw = clean(a.get("aria-label", ""))

        if not href:
            continue

        score = score_link_for_feature(
            link_text=link_text_raw,
            href=href,
            title=title_raw,
            aria=aria_raw,
            feature_name=feature_name,
        )

        if score <= 0:
            continue

        full_url = urljoin(course_url, href)

        candidates.append(
            {
                "score": score,
                "url": full_url,
                "text": link_text_raw,
                "href": href,
                "title": title_raw,
                "aria": aria_raw,
            }
        )

    if not candidates:
        return "", ""

    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)

    best_url = candidates[0]["url"]

    debug = " || ".join(
        [
            f"score={round(c['score'], 3)} | text={c['text']} | href={c['href']} | url={c['url']}"
            for c in candidates[:MAX_DEBUG_CANDIDATES]
        ]
    )

    return best_url, debug


def extract_content_sample(url: str) -> str:
    if not url:
        return ""

    soup = fetch_soup(url)

    if soup is None:
        return ""

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    parts = []

    for tag in soup.find_all(["h1", "h2", "h3", "h4", "li", "p", "td", "th"]):
        text = clean(tag.get_text(" "))
        if len(text) >= 3:
            parts.append(text)

    return "\n".join(parts)[:MAX_SAMPLE_CHARS]


def main() -> None:
    print("Script started", flush=True)

    root = get_project_root()

    features_path = root / "data" / "processed" / "01_fetched_mit_datasets" / "mit_course_features.csv"
    courses_path = root / "data" / "processed" / "01_fetched_mit_datasets" / "mit_ocw_courses.csv"
    output_path = root / "data" / "processed" / "02_mit_exploration" / "mit_course_features_with_samples.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading CSV files...", flush=True)

    features_df = pd.read_csv(features_path)
    courses_df = pd.read_csv(courses_path)

    print(f"Loaded features: {len(features_df)}", flush=True)
    print(f"Loaded courses: {len(courses_df)}", flush=True)

    required_feature_columns = {"feature_id", "feature_name"}
    required_course_columns = {"course_title", "course_url", "course_features"}

    missing_features = required_feature_columns - set(features_df.columns)
    missing_courses = required_course_columns - set(courses_df.columns)

    if missing_features:
        raise ValueError(f"Missing columns in mit_course_features.csv: {missing_features}")

    if missing_courses:
        raise ValueError(f"Missing columns in mit_ocw_courses.csv: {missing_courses}")

    rows = []

    for index, feature_row in features_df.iterrows():
        feature_name = feature_row["feature_name"]

        print(
            f"\n[{index + 1}/{len(features_df)}] Feature: {feature_name}",
            flush=True,
        )

        matching_courses = courses_df[
            courses_df["course_features"].apply(
                lambda value: course_has_feature(value, feature_name)
            )
        ]

        matching_course_count = len(matching_courses)

        sample_course_title = ""
        sample_course_url = ""
        feature_content_url = ""
        feature_sample = ""
        feature_link_candidates = ""
        tried_course_count = 0

        for _, course in matching_courses.head(MAX_COURSES_TO_TRY_PER_FEATURE).iterrows():
            tried_course_count += 1

            candidate_course_title = str(course.get("course_title", ""))
            candidate_course_url = str(course.get("course_url", ""))

            print(
                f"Trying course {tried_course_count}/"
                f"{min(matching_course_count, MAX_COURSES_TO_TRY_PER_FEATURE)}: "
                f"{candidate_course_title}",
                flush=True,
            )

            candidate_feature_url, candidate_debug = find_feature_link(
                candidate_course_url,
                feature_name,
            )

            if candidate_debug and not feature_link_candidates:
                feature_link_candidates = candidate_debug

            if not candidate_feature_url:
                print("No candidate link found.", flush=True)
                time.sleep(0.1)
                continue

            print(f"Best candidate URL: {candidate_feature_url}", flush=True)

            candidate_sample = extract_content_sample(candidate_feature_url)

            if not candidate_sample:
                print("Candidate URL found, but no text extracted.", flush=True)
                time.sleep(0.1)
                continue

            sample_course_title = candidate_course_title
            sample_course_url = candidate_course_url
            feature_content_url = candidate_feature_url
            feature_sample = candidate_sample
            feature_link_candidates = candidate_debug

            print("Sample extracted.", flush=True)
            break

        row = feature_row.to_dict()
        row["matching_course_count"] = matching_course_count
        row["tried_course_count"] = tried_course_count
        row["sample_course_title"] = sample_course_title
        row["sample_course_url"] = sample_course_url
        row["feature_content_url"] = feature_content_url
        row["feature_link_candidates"] = feature_link_candidates
        row["feature_sample"] = feature_sample

        rows.append(row)

        print(
            f"Result: matching={matching_course_count}, tried={tried_course_count}, "
            f"found={bool(feature_content_url)}, sample_chars={len(feature_sample)}",
            flush=True,
        )

        time.sleep(0.1)

    output_df = pd.DataFrame(rows)
    output_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\nDone.", flush=True)
    print(f"Output: {output_path}", flush=True)


if __name__ == "__main__":
    main()
    