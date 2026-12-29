"""Fetch MIT Learn metadata and save raw JSON and processed CSV files."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import certifi
import requests


API_URL = "https://api.learn.mit.edu/api/v1/topics/"

CSV_COLUMNS = [
    "topic_id",
    "topic_name",
    "parent_topic_id",
    "parent_topic_name",
    "root_topic_id",
    "root_topic_name",
    "depth",
    "hierarchy_path_ids",
    "hierarchy_path_names",
    "child_topic_ids",
    "child_topic_names",
    "is_root",
    "is_leaf",
    "icon",
    "channel_url",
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
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 * attempt)

    raise RuntimeError(f"Failed to fetch {url}") from last_error


def normalize_api_url(url: str | None) -> str | None:
    """
    Force MIT Learn pagination URLs to HTTPS if the API ever returns HTTP.

    Returns None when there is no next page.
    """
    if not url:
        return None

    parsed = urlsplit(url)
    if parsed.hostname == "api.learn.mit.edu" and parsed.scheme == "http":
        return urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, parsed.fragment))

    return url


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def fetch_all_topics() -> list[dict[str, Any]]:
    """
    Fetch all MIT Learn topics.

    The endpoint currently returns all topics in one page, but this function
    supports pagination in case MIT changes that later.
    """
    topics: list[dict[str, Any]] = []
    next_url: str | None = API_URL
    page_number = 0

    while next_url:
        page_number += 1
        data = request_json(next_url)

        results = data.get("results", [])
        if not isinstance(results, list):
            raise ValueError("Unexpected API shape: 'results' is not a list.")

        topics.extend(results)

        total_count = data.get("count", "unknown")
        print(f"Fetched topic page {page_number}: total rows so far = {len(topics)} / {total_count}")

        next_url = normalize_api_url(data.get("next"))

    return topics


def build_children_index(topics_by_id: dict[int, dict[str, Any]]) -> dict[int, list[int]]:
    """
    Build a parent -> children index.

    Example:
        {
            698: [699, 702, 710, 711, ...]
        }
    """
    children_by_parent: dict[int, list[int]] = {}

    for topic_id, topic in topics_by_id.items():
        parent_id = topic.get("parent")
        if parent_id is None:
            continue

        try:
            parent_id_int = int(parent_id)
        except (TypeError, ValueError):
            continue

        children_by_parent.setdefault(parent_id_int, []).append(topic_id)

    for parent_id in children_by_parent:
        children_by_parent[parent_id].sort(
            key=lambda child_id: clean_text(topics_by_id[child_id].get("name")).lower()
        )

    return children_by_parent


def get_ancestor_chain(topic_id: int, topics_by_id: dict[int, dict[str, Any]]) -> list[int]:
    """
    Return the hierarchy path from the root topic to the current topic.

    Example:
        Data Science, Analytics & Computer Technology
        -> Machine Learning

    returns:
        [698, 708]
    """
    chain: list[int] = []
    seen: set[int] = set()
    current_id: int | None = topic_id

    while current_id is not None:
        if current_id in seen:
            raise ValueError(f"Cycle detected in topic hierarchy at topic_id={current_id}")

        seen.add(current_id)

        current_topic = topics_by_id.get(current_id)
        if current_topic is None:
            # Parent points to a topic missing from the downloaded data.
            break

        chain.append(current_id)

        parent_id = current_topic.get("parent")
        if parent_id is None:
            current_id = None
        else:
            try:
                current_id = int(parent_id)
            except (TypeError, ValueError):
                current_id = None

    chain.reverse()
    return chain


def transform_topics(topics: list[dict[str, Any]]) -> list[dict[str, str]]:
    """
    Convert raw topic objects into CSV-ready rows with hierarchy fields.
    """
    topics_by_id: dict[int, dict[str, Any]] = {}

    for topic in topics:
        topic_id_raw = topic.get("id")
        if topic_id_raw is None:
            continue

        try:
            topic_id = int(topic_id_raw)
        except (TypeError, ValueError):
            continue

        topics_by_id[topic_id] = topic

    children_by_parent = build_children_index(topics_by_id)

    rows: list[dict[str, str]] = []

    for topic_id in sorted(
        topics_by_id,
        key=lambda current_id: clean_text(topics_by_id[current_id].get("name")).lower(),
    ):
        topic = topics_by_id[topic_id]

        topic_name = clean_text(topic.get("name"))
        parent_id = topic.get("parent")

        parent_topic_id = ""
        parent_topic_name = ""

        if parent_id is not None:
            try:
                parent_id_int = int(parent_id)
                parent_topic_id = str(parent_id_int)
                parent_topic_name = clean_text(topics_by_id.get(parent_id_int, {}).get("name"))
            except (TypeError, ValueError):
                parent_topic_id = clean_text(parent_id)

        chain_ids = get_ancestor_chain(topic_id, topics_by_id)
        chain_names = [clean_text(topics_by_id[item_id].get("name")) for item_id in chain_ids]

        root_topic_id = str(chain_ids[0]) if chain_ids else str(topic_id)
        root_topic_name = chain_names[0] if chain_names else topic_name

        child_ids = children_by_parent.get(topic_id, [])
        child_names = [clean_text(topics_by_id[child_id].get("name")) for child_id in child_ids]

        rows.append(
            {
                "topic_id": str(topic_id),
                "topic_name": topic_name,
                "parent_topic_id": parent_topic_id,
                "parent_topic_name": parent_topic_name,
                "root_topic_id": root_topic_id,
                "root_topic_name": root_topic_name,
                "depth": str(max(len(chain_ids) - 1, 0)),
                "hierarchy_path_ids": " > ".join(str(item_id) for item_id in chain_ids),
                "hierarchy_path_names": " > ".join(chain_names),
                "child_topic_ids": " | ".join(str(child_id) for child_id in child_ids),
                "child_topic_names": " | ".join(child_names),
                "is_root": "1" if not parent_topic_id else "0",
                "is_leaf": "1" if not child_ids else "0",
                "icon": clean_text(topic.get("icon")),
                "channel_url": clean_text(topic.get("channel_url")),
            }
        )

    return rows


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

    parser = argparse.ArgumentParser(description="Export MIT Learn topics to CSV with hierarchy.")
    parser.add_argument(
        "--raw-output",
        default=str(system_root / "data" / "raw" / "mit_learn_topics_raw.json"),
        help="Path where the raw MIT Learn topics JSON will be saved.",
    )
    parser.add_argument(
        "--csv-output",
        default=str(system_root / "data" / "processed" / "01_fetched_mit_datasets" / "mit_learn_topics.csv"),
        help="Path where the topic hierarchy CSV will be saved.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_topics = fetch_all_topics()
    rows = transform_topics(raw_topics)

    write_json(Path(args.raw_output), raw_topics)
    write_csv(Path(args.csv_output), rows)

    root_count = sum(1 for row in rows if row["is_root"] == "1")
    leaf_count = sum(1 for row in rows if row["is_leaf"] == "1")

    print("\nDone.")
    print(f"Raw JSON: {args.raw_output}")
    print(f"CSV:      {args.csv_output}")
    print(f"Rows:     {len(rows)}")
    print(f"Roots:    {root_count}")
    print(f"Leaves:   {leaf_count}")
    print("\nImportant: MIT Learn topics are categories/domains, not validated canonical skills.")


if __name__ == "__main__":
    main()
