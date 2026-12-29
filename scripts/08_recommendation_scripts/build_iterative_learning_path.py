from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def clean_text(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_text(value: object) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def safe_slug(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return value or "learning_path"


def parse_known_concepts(value: str) -> list[str]:
    parts = re.split(r"\s*\|\s*|\s*;\s*|\s*,\s*", value)
    return [clean_text(part) for part in parts if clean_text(part)]


def run_recommender(
    *,
    recommender_script: Path,
    topic_name: str,
    topic_folder: str,
    known_concepts: list[str],
    top_k: int,
    output_csv: Path,
    score_mode: str,
    candidate_mode: str,
    min_course_occurrence: int,
    min_position_delta: float,
    max_forward_path: int,
    max_candidates: int,
    direct_successor_bonus: float,
    semantic_neighbor_bonus: float,
    prereq_coverage_bonus: float,
    frequent_concept_bonus: float,
    one_course_penalty: float,
) -> tuple[int, str, str]:
    command = [
        sys.executable,
        str(recommender_script),
        "--known-concepts",
        " | ".join(known_concepts),
        "--top-k",
        str(top_k),
        "--score-mode",
        score_mode,
        "--candidate-mode",
        candidate_mode,
        "--min-course-occurrence",
        str(min_course_occurrence),
        "--min-position-delta",
        str(min_position_delta),
        "--max-forward-path",
        str(max_forward_path),
        "--max-candidates",
        str(max_candidates),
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

    if topic_folder:
        command.extend(["--topic-folder", topic_folder])
    else:
        command.extend(["--topic-name", topic_name])

    result = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )

    return result.returncode, result.stdout, result.stderr


def select_next_candidate(
    recommendations: pd.DataFrame,
    used_concept_names: set[str],
    min_rank_score: float | None,
) -> pd.Series | None:
    if recommendations.empty:
        return None

    ranked = recommendations.copy()

    ranked["_candidate_norm"] = ranked["candidate_concept_name"].map(normalize_text)

    ranked = ranked[~ranked["_candidate_norm"].isin(used_concept_names)].copy()

    if min_rank_score is not None and "rank_score" in ranked.columns:
        ranked["rank_score"] = pd.to_numeric(ranked["rank_score"], errors="coerce")
        ranked = ranked[ranked["rank_score"].ge(min_rank_score)].copy()

    if ranked.empty:
        return None

    return ranked.iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--topic-name", default="")
    parser.add_argument("--topic-folder", default="")
    parser.add_argument("--known-concepts", required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=20)

    parser.add_argument(
        "--recommender-script",
        default="scripts/08_recommendation_scripts/recommend_next_concepts_full_graph.py",
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/16_learning_paths",
    )

    parser.add_argument("--score-mode", choices=["model", "hybrid"], default="hybrid")
    parser.add_argument("--candidate-mode", choices=["filtered", "all"], default="filtered")

    parser.add_argument("--min-course-occurrence", type=int, default=2)
    parser.add_argument("--min-position-delta", type=float, default=-0.20)
    parser.add_argument("--max-forward-path", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=1000)

    parser.add_argument("--direct-successor-bonus", type=float, default=1.5)
    parser.add_argument("--semantic-neighbor-bonus", type=float, default=0.75)
    parser.add_argument("--prereq-coverage-bonus", type=float, default=1.0)
    parser.add_argument("--frequent-concept-bonus", type=float, default=0.10)
    parser.add_argument("--one-course-penalty", type=float, default=0.35)

    parser.add_argument(
        "--min-rank-score",
        type=float,
        default=None,
        help="Optional stop threshold. If the best unused candidate is below this score, path generation stops.",
    )

    args = parser.parse_args()

    recommender_script = resolve_project_path(args.recommender_script)
    output_dir = resolve_project_path(args.output_dir)

    if not recommender_script.exists():
        raise FileNotFoundError(f"Missing recommender script: {recommender_script}")

    output_dir.mkdir(parents=True, exist_ok=True)

    initial_known = parse_known_concepts(args.known_concepts)

    if not initial_known:
        raise ValueError("No valid known concepts were provided.")

    topic_label = args.topic_folder or args.topic_name or "topic"
    run_slug = safe_slug(f"{topic_label}_{'_'.join(initial_known)}_{args.steps}_steps")
    run_dir = output_dir / run_slug
    run_dir.mkdir(parents=True, exist_ok=True)

    known_concepts = list(initial_known)
    used_names = {normalize_text(name) for name in known_concepts}

    path_rows: list[dict[str, object]] = []

    for index, concept_name in enumerate(initial_known):
        path_rows.append(
            {
                "path_position": index,
                "step_type": "initial_known",
                "concept_name": concept_name,
                "rank_score": "",
                "model_score": "",
                "hybrid_score": "",
                "selection_reason": "user_provided_known_concept",
                "source_step": "",
            }
        )

    step_summaries: list[dict[str, object]] = []

    print()
    print("Iterative path building")
    print(f"  topic:          {topic_label}")
    print(f"  initial known:  {' | '.join(initial_known)}")
    print(f"  requested steps:{args.steps}")
    print(f"  output folder:  {run_dir}")
    print()

    for step in range(1, args.steps + 1):
        step_output_csv = run_dir / f"step_{step:02d}_recommendations.csv"
        step_stdout_txt = run_dir / f"step_{step:02d}_recommender_output.txt"
        step_error_txt = run_dir / f"step_{step:02d}_error.txt"

        print(f"[step {step}/{args.steps}] known = {' | '.join(known_concepts)}", flush=True)

        returncode, stdout, stderr = run_recommender(
            recommender_script=recommender_script,
            topic_name=args.topic_name,
            topic_folder=args.topic_folder,
            known_concepts=known_concepts,
            top_k=args.top_k,
            output_csv=step_output_csv,
            score_mode=args.score_mode,
            candidate_mode=args.candidate_mode,
            min_course_occurrence=args.min_course_occurrence,
            min_position_delta=args.min_position_delta,
            max_forward_path=args.max_forward_path,
            max_candidates=args.max_candidates,
            direct_successor_bonus=args.direct_successor_bonus,
            semantic_neighbor_bonus=args.semantic_neighbor_bonus,
            prereq_coverage_bonus=args.prereq_coverage_bonus,
            frequent_concept_bonus=args.frequent_concept_bonus,
            one_course_penalty=args.one_course_penalty,
        )

        step_stdout_txt.write_text(stdout, encoding="utf-8")

        if returncode != 0:
            step_error_txt.write_text(stderr, encoding="utf-8")
            print(f"  failed. See: {step_error_txt}")
            break

        if not step_output_csv.exists():
            print("  recommender finished but did not create output CSV.")
            break

        recommendations = pd.read_csv(step_output_csv)

        selected = select_next_candidate(
            recommendations=recommendations,
            used_concept_names=used_names,
            min_rank_score=args.min_rank_score,
        )

        if selected is None:
            print("  no unused candidate found. Stopping.")
            break

        selected_name = clean_text(selected.get("candidate_concept_name", ""))
        selected_norm = normalize_text(selected_name)

        if not selected_name or selected_norm in used_names:
            print("  selected candidate is empty or already used. Stopping.")
            break

        known_concepts.append(selected_name)
        used_names.add(selected_norm)

        reason_parts = []

        if int(float(selected.get("has_taught_before_edge_from_any_known", 0) or 0)) > 0:
            reason_parts.append("direct_successor")

        if int(float(selected.get("semantic_neighbor_count_to_known", 0) or 0)) > 0:
            reason_parts.append("semantic_neighbor")

        try:
            if float(selected.get("candidate_known_prereq_coverage", 0) or 0) > 0:
                reason_parts.append("prereq_covered")
        except Exception:
            pass

        try:
            if float(selected.get("candidate_course_occurrence_count", 0) or 0) >= args.min_course_occurrence:
                reason_parts.append("frequent_concept")
        except Exception:
            pass

        if not reason_parts:
            reason_parts.append("highest_ranked_candidate")

        path_rows.append(
            {
                "path_position": len(path_rows),
                "step_type": "recommended",
                "concept_name": selected_name,
                "rank_score": selected.get("rank_score", ""),
                "model_score": selected.get("model_score", ""),
                "hybrid_score": selected.get("hybrid_score", ""),
                "selection_reason": " | ".join(reason_parts),
                "source_step": step,
            }
        )

        step_summaries.append(
            {
                "step": step,
                "known_before": " | ".join(known_concepts[:-1]),
                "selected_next_concept": selected_name,
                "rank_score": selected.get("rank_score", ""),
                "model_score": selected.get("model_score", ""),
                "hybrid_score": selected.get("hybrid_score", ""),
                "selection_reason": " | ".join(reason_parts),
                "recommendations_csv": str(step_output_csv),
            }
        )

        print(f"  selected -> {selected_name}")

    path_df = pd.DataFrame(path_rows)
    summary_df = pd.DataFrame(step_summaries)

    path_csv = run_dir / "learning_path.csv"
    path_json = run_dir / "learning_path.json"
    summary_csv = run_dir / "path_build_steps.csv"

    path_df.to_csv(path_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    payload = {
        "topic_name": args.topic_name,
        "topic_folder": args.topic_folder,
        "initial_known_concepts": initial_known,
        "final_path": path_rows,
        "steps": step_summaries,
        "parameters": {
            "score_mode": args.score_mode,
            "candidate_mode": args.candidate_mode,
            "min_course_occurrence": args.min_course_occurrence,
            "min_position_delta": args.min_position_delta,
            "max_forward_path": args.max_forward_path,
            "max_candidates": args.max_candidates,
            "direct_successor_bonus": args.direct_successor_bonus,
            "semantic_neighbor_bonus": args.semantic_neighbor_bonus,
            "prereq_coverage_bonus": args.prereq_coverage_bonus,
            "frequent_concept_bonus": args.frequent_concept_bonus,
            "one_course_penalty": args.one_course_penalty,
            "min_rank_score": args.min_rank_score,
        },
    }

    path_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("Final path:")
    print(path_df[["path_position", "step_type", "concept_name", "selection_reason"]].to_string(index=False))

    print()
    print("Saved:")
    print(path_csv)
    print(summary_csv)
    print(path_json)


if __name__ == "__main__":
    main()
