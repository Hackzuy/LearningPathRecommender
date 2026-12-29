
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import requests

API_URL = "https://api.learn.mit.edu/api/v1/course_features/"
PAGE_SIZE = 100


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def fetch_all_course_features() -> list[dict[str, Any]]:
    features = []
    url = API_URL
    params = {"page_size": PAGE_SIZE}

    while url:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()

        data = response.json()

        if isinstance(data, dict) and "results" in data:
            features.extend(data["results"])
            url = data.get("next")
            params = None

        elif isinstance(data, list):
            features.extend(data)
            url = None

        else:
            raise ValueError("Unexpected API response format")

        time.sleep(0.2)

    return features


def main() -> None:
    root = get_project_root()

    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed" / "01_fetched_mit_datasets"

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_output = raw_dir / "mit_course_features_raw.json"
    csv_output = processed_dir / "mit_course_features.csv"

    features = fetch_all_course_features()

    raw_output.write_text(
        json.dumps(features, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rows = []

    for feature in features:
        rows.append(
            {
                "feature_id": feature.get("id", ""),
                "feature_name": feature.get("name", ""),
            }
        )

    with csv_output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "feature_id",
                "feature_name",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Done.")
    print(f"Rows written: {len(rows)}")
    print(f"Raw JSON: {raw_output}")
    print(f"CSV: {csv_output}")


if __name__ == "__main__":
    main()