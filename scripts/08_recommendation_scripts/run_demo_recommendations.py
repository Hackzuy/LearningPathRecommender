from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


DEFAULT_CASES = [
    {
        "case_id": "data_science_stats_probability",
        "topic_name": "Data Science",
        "topic_folder": "",
        "known_concepts": "Statistics | Probability",
        "top_k": 20,
    },
    {
        "case_id": "data_science_regression",
        "topic_name": "Data Science",
        "topic_folder": "",
        "known_concepts": "Regression Analysis",
        "top_k": 20,
    },
    {
        "case_id": "game_design_intro",
        "topic_name": "Game Design",
        "topic_folder": "",
        "known_concepts": "game design",
        "top_k": 20,
    },
    {
        "case_id": "architecture_design",
        "topic_name": "Architecture",
        "topic_folder": "",
        "known_concepts": "Design | Drawing",
        "top_k": 20,
    },
    {
        "case_id": "music_harmony_composition",
        "topic_name": "Music",
        "topic_folder": "",
        "known_concepts": "Harmony | Composition",
        "top_k": 20,
    },
]


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def safe_slug(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", str(value)).strip("_").lower()
    return value or "case"


def write_default_cases_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["case_id", "topic_name", "topic_folder", "known_concepts", "top_k"]

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for case in DEFAULT_CASES:
            writer.writerow(case)


def load_cases_from_csv(path: Path) -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            case = {
                "case_id": (row.get("case_id") or "").strip(),
                "topic_name": (row.get("topic_name") or "").strip(),
                "topic_folder": (row.get("topic_folder") or "").strip(),
                "known_concepts": (row.get("known_concepts") or "").strip(),
                "top_k": int((row.get("top_k") or "20").strip() or 20),
            }

            if not case["known_concepts"]:
                continue

            if not case["case_id"]:
                case["case_id"] = safe_slug(
                    f"{case['topic_name']}_{case['topic_folder']}_{case['known_concepts']}"
                )

            cases.append(case)

    return cases


def run_case(
    *,
    recommender_script: Path,
    output_dir: Path,
    case: dict[str, str],
    score_mode: str,
    min_course_occurrence: int,
    min_position_delta: float,
    max_forward_path: int,
    direct_successor_bonus: float,
    semantic_neighbor_bonus: float,
    prereq_coverage_bonus: float,
    frequent_concept_bonus: float,
    one_course_penalty: float,
) -> dict[str, object]:
    case_id = safe_slug(case["case_id"])
    output_csv = output_dir / f"{case_id}.csv"
    stdout_path = output_dir / f"{case_id}.txt"
    error_path = output_dir / f"{case_id}.error.txt"

    cmd = [
        sys.executable,
        str(recommender_script),
        "--known-concepts",
        str(case["known_concepts"]),
        "--top-k",
        str(case.get("top_k", 20)),
        "--score-mode",
        score_mode,
        "--min-course-occurrence",
        str(min_course_occurrence),
        "--min-position-delta",
        str(min_position_delta),
        "--max-forward-path",
        str(max_forward_path),
        "--direct-successor-bonus",
        str(direct_successor_bonus),
        "--semantic-neighbor-bonus",
        str(semantic_neighbor_bonus),
        "--prereq-coverage-bonus",
        str(prereq_coverage_bonus),
        "--frequent-concept-bonus",
        str(frequent_concept_bonus),
        "--one-course-penalty",
        str(one_course_penalty),
        "--output-csv",
        str(output_csv),
    ]

    if case.get("topic_folder"):
        cmd.extend(["--topic-folder", str(case["topic_folder"])])
    else:
        cmd.extend(["--topic-name", str(case["topic_name"])])

    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )

    stdout_path.write_text(result.stdout, encoding="utf-8")

    status = "ok"

    if result.returncode != 0:
        status = "failed"
        error_path.write_text(result.stderr, encoding="utf-8")

    return {
        "case_id": case_id,
        "status": status,
        "returncode": result.returncode,
        "topic_name": case.get("topic_name", ""),
        "topic_folder": case.get("topic_folder", ""),
        "known_concepts": case.get("known_concepts", ""),
        "top_k": int(case.get("top_k", 20)),
        "output_csv": str(output_csv),
        "stdout_txt": str(stdout_path),
        "error_txt": str(error_path) if result.returncode != 0 else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--recommender-script",
        default="scripts/08_recommendation_scripts/recommend_next_concepts_full_graph.py",
    )
    parser.add_argument(
        "--cases-csv",
        default="data/processed/06_LLM_output/15_recommendation_outputs_full_graph/demo_cases.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/15_recommendation_outputs_full_graph/demo_batch",
    )
    parser.add_argument("--write-default-cases", action="store_true")

    parser.add_argument("--score-mode", choices=["model", "hybrid"], default="hybrid")
    parser.add_argument("--min-course-occurrence", type=int, default=2)
    parser.add_argument("--min-position-delta", type=float, default=-0.20)
    parser.add_argument("--max-forward-path", type=int, default=4)
    parser.add_argument("--direct-successor-bonus", type=float, default=1.5)
    parser.add_argument("--semantic-neighbor-bonus", type=float, default=0.75)
    parser.add_argument("--prereq-coverage-bonus", type=float, default=1.0)
    parser.add_argument("--frequent-concept-bonus", type=float, default=0.10)
    parser.add_argument("--one-course-penalty", type=float, default=0.35)

    args = parser.parse_args()

    recommender_script = resolve_project_path(args.recommender_script)
    cases_csv = resolve_project_path(args.cases_csv)
    output_dir = resolve_project_path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.write_default_cases:
        write_default_cases_csv(cases_csv)
        print(f"Saved editable demo cases CSV: {cases_csv}")
        return

    if not recommender_script.exists():
        raise FileNotFoundError(f"Missing recommender script: {recommender_script}")

    if not cases_csv.exists():
        write_default_cases_csv(cases_csv)
        print("Created default editable cases CSV:")
        print(cases_csv)
        print("Edit it if needed, then rerun this script.")
        return

    cases = load_cases_from_csv(cases_csv)

    if not cases:
        raise ValueError(f"No valid cases found in: {cases_csv}")

    print(f"Loaded {len(cases)} demo cases from: {cases_csv}")
    print(f"Output folder: {output_dir}")
    print()

    summaries = []

    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] {case['case_id']} -> {case['known_concepts']}", flush=True)

        summary = run_case(
            recommender_script=recommender_script,
            output_dir=output_dir,
            case=case,
            score_mode=args.score_mode,
            min_course_occurrence=args.min_course_occurrence,
            min_position_delta=args.min_position_delta,
            max_forward_path=args.max_forward_path,
            direct_successor_bonus=args.direct_successor_bonus,
            semantic_neighbor_bonus=args.semantic_neighbor_bonus,
            prereq_coverage_bonus=args.prereq_coverage_bonus,
            frequent_concept_bonus=args.frequent_concept_bonus,
            one_course_penalty=args.one_course_penalty,
        )

        summaries.append(summary)

        print(f"    status: {summary['status']}")
        print(f"    output: {summary['output_csv']}")

        if summary["status"] != "ok":
            print(f"    error:  {summary['error_txt']}")

    summary_csv = output_dir / "demo_batch_summary.csv"
    summary_json = output_dir / "demo_batch_summary.json"

    fieldnames = [
        "case_id",
        "status",
        "returncode",
        "topic_name",
        "topic_folder",
        "known_concepts",
        "top_k",
        "output_csv",
        "stdout_txt",
        "error_txt",
    ]

    with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)

    summary_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    print()
    print("Saved:")
    print(summary_csv)
    print(summary_json)


if __name__ == "__main__":
    main()
