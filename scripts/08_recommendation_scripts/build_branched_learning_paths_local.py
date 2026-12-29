
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "scripts" / "08_recommendation_scripts"
RECOMMENDER_SCRIPT = SCRIPT_DIR / "recommend_next_concepts_full_graph.py"

DEFAULT_OUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "06_LLM_output"
    / "16_learning_paths_branched_local_whitelist"
)

WHITELIST_DIR = ROOT / "data" / "processed" / "06_LLM_output" / "18_api_outputs" / "concept_whitelists"
GLOBAL_WHITELIST = WHITELIST_DIR / "allowed_concepts_all_topics.csv"


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def safe_slug(value: str) -> str:
    value = clean_text(value)
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return value or "unknown"


def parse_known_concepts(value: str) -> list[str]:
    return [clean_text(x) for x in str(value).split("|") if clean_text(x)]


def concepts_to_cli(concepts: list[str]) -> str:
    return " | ".join([clean_text(x) for x in concepts if clean_text(x)])


def resolve_whitelist_csv(topic_folder: str, explicit_path: str = "") -> Path | None:
    if explicit_path:
        path = Path(explicit_path)
        if path.exists():
            return path

    if topic_folder:
        local = WHITELIST_DIR / f"{safe_slug(topic_folder)}_allowed_concepts.csv"
        if local.exists():
            return local

    if GLOBAL_WHITELIST.exists():
        return GLOBAL_WHITELIST

    return None


def run_recommender(
    *,
    topic_folder: str,
    topic_name: str,
    known_concepts: list[str],
    top_k: int,
    output_csv: Path,
    allowed_concepts_csv: Path | None,
    passthrough_args: list[str],
) -> pd.DataFrame:
    command = [sys.executable, str(RECOMMENDER_SCRIPT)]

    if topic_folder:
        command.extend(["--topic-folder", topic_folder])
    elif topic_name:
        command.extend(["--topic-name", topic_name])
    else:
        raise RuntimeError("topic_folder or topic_name is required")

    command.extend([
        "--known-concepts", concepts_to_cli(known_concepts),
        "--top-k", str(top_k),
        "--output-csv", str(output_csv),
    ])

    if allowed_concepts_csv:
        command.extend(["--allowed-concepts-csv", str(allowed_concepts_csv)])

    command.extend(passthrough_args)

    result = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )

    def safe_print(text, *, stderr=False):
        if not text:
            return
        stream = sys.stderr if stderr else sys.stdout
        safe = str(text).encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        try:
            print(safe, file=stream)
        except UnicodeEncodeError:
            fallback = safe.encode("ascii", errors="replace").decode("ascii")
            print(fallback, file=stream)


    if result.returncode != 0:
        safe_print(result.stdout)
        safe_print(result.stderr, stderr=True)
        raise RuntimeError(f"Recommender failed with code {result.returncode}")

    if not output_csv.exists():
        raise FileNotFoundError(output_csv)

    return pd.read_csv(output_csv).fillna("")


def choose_next_candidate(df: pd.DataFrame, blocked_norms: set[str]) -> dict[str, Any] | None:
    if df.empty or "candidate_concept_name" not in df.columns:
        return None

    for _, row in df.iterrows():
        name = clean_text(row.get("candidate_concept_name", ""))
        if not name:
            continue
        if normalize_text(name) in blocked_norms:
            continue
        return row.to_dict()

    return None


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--topic-folder", type=str, default="")
    parser.add_argument("--topic-name", type=str, default="")
    parser.add_argument("--known-concepts", type=str, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--branch-count", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--allowed-concepts-csv", type=Path, default=None)
    parser.add_argument("--hard-exclude-cross-branch", action="store_true")

    # Ranking args accepted by recommender and passed through.
    parser.add_argument("--score-mode", type=str, default="hybrid")
    parser.add_argument("--candidate-mode", type=str, default="filtered")
    parser.add_argument("--min-course-occurrence", type=str, default="2")
    parser.add_argument("--min-position-delta", type=str, default="-0.20")
    parser.add_argument("--max-forward-path", type=str, default="4")
    parser.add_argument("--max-candidates", type=str, default="1000")
    parser.add_argument("--direct-successor-bonus", type=str, default="1.5")
    parser.add_argument("--semantic-neighbor-bonus", type=str, default="0.75")
    parser.add_argument("--prereq-coverage-bonus", type=str, default="1.0")
    parser.add_argument("--frequent-concept-bonus", type=str, default="0.10")
    parser.add_argument("--one-course-penalty", type=str, default="0.35")

    args = parser.parse_args()

    topic_slug = safe_slug(args.topic_folder or args.topic_name)
    known = parse_known_concepts(args.known_concepts)

    if not known:
        raise RuntimeError("--known-concepts cannot be empty")

    allowed_csv = args.allowed_concepts_csv or resolve_whitelist_csv(args.topic_folder)

    passthrough_args = [
        "--score-mode", args.score_mode,
        "--candidate-mode", args.candidate_mode,
        "--min-course-occurrence", args.min_course_occurrence,
        "--min-position-delta", args.min_position_delta,
        "--max-forward-path", args.max_forward_path,
        "--max-candidates", args.max_candidates,
        "--direct-successor-bonus", args.direct_successor_bonus,
        "--semantic-neighbor-bonus", args.semantic_neighbor_bonus,
        "--prereq-coverage-bonus", args.prereq_coverage_bonus,
        "--frequent-concept-bonus", args.frequent_concept_bonus,
        "--one-course-penalty", args.one_course_penalty,
    ]

    run_dir = args.output_dir / topic_slug
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("WHITELIST BRANCHED PATH BUILDER")
    print("=" * 88)
    print(f"Topic: {args.topic_folder or args.topic_name}")
    print(f"Known concepts: {concepts_to_cli(known)}")
    print(f"Whitelist CSV: {allowed_csv if allowed_csv else ''}")
    print(f"Output dir: {run_dir}")

    seed_csv = run_dir / "seed_recommendations.csv"
    seed_df = run_recommender(
        topic_folder=args.topic_folder,
        topic_name=args.topic_name,
        known_concepts=known,
        top_k=max(args.top_k, args.branch_count * 5),
        output_csv=seed_csv,
        allowed_concepts_csv=allowed_csv,
        passthrough_args=passthrough_args,
    )

    seeds: list[str] = []
    for _, row in seed_df.iterrows():
        candidate = clean_text(row.get("candidate_concept_name", ""))
        if not candidate:
            continue
        norm = normalize_text(candidate)
        if norm in {normalize_text(x) for x in known}:
            continue
        if norm in {normalize_text(x) for x in seeds}:
            continue
        seeds.append(candidate)
        if len(seeds) >= args.branch_count:
            break

    all_cross_branch_norms = set()
    summary_rows = []

    for branch_index, seed in enumerate(seeds, start=1):
        path = list(known) + [seed]
        selected_rows = [
            {
                "step": 0,
                "concept_name": " | ".join(known),
                "selection_type": "known_start",
            },
            {
                "step": 1,
                "concept_name": seed,
                "selection_type": "branch_seed",
            },
        ]

        if args.hard_exclude_cross_branch:
            all_cross_branch_norms.add(normalize_text(seed))

        for step in range(2, args.steps + 1):
            step_csv = run_dir / f"branch_{branch_index}_step_{step}_recommendations.csv"

            blocked = {normalize_text(x) for x in path}
            if args.hard_exclude_cross_branch:
                blocked |= all_cross_branch_norms

            rec_df = run_recommender(
                topic_folder=args.topic_folder,
                topic_name=args.topic_name,
                known_concepts=path,
                top_k=args.top_k,
                output_csv=step_csv,
                allowed_concepts_csv=allowed_csv,
                passthrough_args=passthrough_args,
            )

            selected = choose_next_candidate(rec_df, blocked)
            if selected is None:
                print(f"[STOP] Branch {branch_index} stopped at step {step}; no allowed candidate found.")
                break

            next_concept = clean_text(selected.get("candidate_concept_name", ""))
            path.append(next_concept)

            if args.hard_exclude_cross_branch:
                all_cross_branch_norms.add(normalize_text(next_concept))

            selected_row = dict(selected)
            selected_row["step"] = step
            selected_row["concept_name"] = next_concept
            selected_row["selection_type"] = "iterative_next"
            selected_rows.append(selected_row)

        branch_df = pd.DataFrame(selected_rows)
        branch_csv = run_dir / f"branch_{branch_index}.csv"
        branch_json = run_dir / f"branch_{branch_index}.json"

        branch_df.to_csv(branch_csv, index=False, encoding="utf-8-sig")
        branch_json.write_text(
            json.dumps(
                {
                    "branch_id": branch_index,
                    "seed_concept": seed,
                    "known_concepts": known,
                    "path": path,
                    "path_text": " -> ".join(path),
                    "allowed_concepts_csv": str(allowed_csv) if allowed_csv else "",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        summary_rows.append(
            {
                "branch_id": branch_index,
                "seed_concept": seed,
                "path_length": len(path),
                "final_concept": path[-1] if path else "",
                "path_text": " -> ".join(path),
                "path_csv": str(branch_csv),
                "path_json": str(branch_json),
                "summary_csv": str(run_dir / "branches_summary.csv"),
                "allowed_concepts_csv": str(allowed_csv) if allowed_csv else "",
            }
        )

        print()
        print(f"Branch {branch_index}:")
        print(" -> ".join(path))

    summary = pd.DataFrame(summary_rows)
    summary_csv = run_dir / "branches_summary.csv"
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    build_summary = {
        "topic": args.topic_folder or args.topic_name,
        "known_concepts": known,
        "branch_count_requested": args.branch_count,
        "branch_count_created": len(summary_rows),
        "steps_requested": args.steps,
        "allowed_concepts_csv": str(allowed_csv) if allowed_csv else "",
        "summary_csv": str(summary_csv),
    }
    (run_dir / "path_build_summary.json").write_text(json.dumps(build_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("=" * 88)
    print(f"[WRITE] {summary_csv}")
    print("=" * 88)


if __name__ == "__main__":
    main()
