"""Exercise local API routes and ranking without external service calls."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["OPENAI_API_KEY"] = ""
os.environ["TAVILY_API_KEY"] = ""

from fastapi.testclient import TestClient
from api import learning_path_api as api


def main() -> None:
    with TestClient(api.app) as client, TemporaryDirectory() as temporary:
        api.RECOMMENDATION_OUTPUT_DIR = Path(temporary) / "recommendations"
        api.PATH_OUTPUT_DIR = Path(temporary) / "paths"
        for route in ["/health", "/topics", "/topics/711_data_science/concepts?limit=5"]:
            response = client.get(route)
            assert response.status_code == 200, response.text
            print(f"PASS: {route}", flush=True)
        request = {
            "topic_folder": "711_data_science",
            "known_concepts": ["Statistics", "Probability"],
            "top_k": 3,
        }
        response = client.post("/recommend", json=request)
        assert response.status_code == 200, response.text
        assert response.json()["items"], "No recommendations returned"
        print("PASS: local recommendations", flush=True)
        response = client.post("/paths/branched", json={
            **request, "steps": 2, "branch_count": 2,
            "apply_cleanup": False, "include_resources": False,
        })
        assert response.status_code == 200, response.text
        assert response.json()["paths"], "No paths returned"
        assert all(path["cleaned_path"] for path in response.json()["paths"])
        print("PASS: local branched learning paths", flush=True)


if __name__ == "__main__":
    main()
