from __future__ import annotations

import argparse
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
    return value or "branched_learning_paths"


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


def pick_initial_branches(
    recommendations: pd.DataFrame,
    branch_count: int,
    used_concept_names: set[str],
    min_rank_score: float | None,
) -> list[pd.Series]:
    if recommendations.empty:
        return []

    ranked = recommendations.copy()
    ranked["_candidate_norm"] = ranked["candidate_concept_name"].map(normalize_text)
    ranked = ranked[~ranked["_candidate_norm"].isin(used_concept_names)].copy()

    if min_rank_score is not None and "rank_score" in ranked.columns:
        ranked["rank_score"] = pd.to_numeric(ranked["rank_score"], errors="coerce")
        ranked = ranked[ranked["rank_score"].ge(min_rank_score)].copy()

    selected = []
    seen = set()

    for _, row in ranked.iterrows():
        norm = row["_candidate_norm"]
        if not norm or norm in seen:
            continue
        seen.add(norm)
        selected.append(row)
        if len(selected) >= branch_count:
            break

    return selected


def selection_reason(row: pd.Series, min_course_occurrence: int) -> str:
    reasons = []

    try:
        if int(float(row.get("has_taught_before_edge_from_any_known", 0) or 0)) > 0:
            reasons.append("direct_successor")
    except Exception:
        pass

    try:
        if int(float(row.get("semantic_neighbor_count_to_known", 0) or 0)) > 0:
            reasons.append("semantic_neighbor")
    except Exception:
        pass

    try:
        if float(row.get("candidate_known_prereq_coverage", 0) or 0) > 0:
            reasons.append("prereq_covered")
    except Exception:
        pass

    try:
        if float(row.get("candidate_course_occurrence_count", 0) or 0) >= min_course_occurrence:
            reasons.append("frequent_concept")
    except Exception:
        pass

    if not reasons:
        reasons.append("highest_ranked_candidate")

    return " | ".join(reasons)


def build_branch(
    *,
    branch_id: int,
    seed_row: pd.Series,
    initial_known: list[str],
    topic_name: str,
    topic_folder: str,
    recommender_script: Path,
    run_dir: Path,
    steps: int,
    top_k: int,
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
    min_rank_score: float | None,
) -> dict[str, object]:
    branch_dir = run_dir / f"branch_{branch_id:02d}"
    branch_dir.mkdir(parents=True, exist_ok=True)

    known_concepts = list(initial_known)
    used_names = {normalize_text(name) for name in known_concepts}

    path_rows = []
    for index, concept_name in enumerate(initial_known):
        path_rows.append(
            {
                "branch_id": branch_id,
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

    seed_name = clean_text(seed_row.get("candidate_concept_name", ""))
    seed_norm = normalize_text(seed_name)

    known_concepts.append(seed_name)
    used_names.add(seed_norm)

    path_rows.append(
        {
            "branch_id": branch_id,
            "path_position": len(path_rows),
            "step_type": "branch_seed",
            "concept_name": seed_name,
            "rank_score": seed_row.get("rank_score", ""),
            "model_score": seed_row.get("model_score", ""),
            "hybrid_score": seed_row.get("hybrid_score", ""),
            "selection_reason": selection_reason(seed_row, min_course_occurrence),
            "source_step": 1,
        }
    )

    step_summaries = [
        {
            "branch_id": branch_id,
            "step": 1,
            "known_before": " | ".join(initial_known),
            "selected_next_concept": seed_name,
            "rank_score": seed_row.get("rank_score", ""),
            "model_score": seed_row.get("model_score", ""),
            "hybrid_score": seed_row.get("hybrid_score", ""),
            "selection_reason": selection_reason(seed_row, min_course_occurrence),
            "recommendations_csv": str(branch_dir / "step_01_recommendations.csv"),
        }
    ]

    initial_recs_path = branch_dir / "step_01_recommendations.csv"
    pd.DataFrame([seed_row]).to_csv(initial_recs_path, index=False, encoding="utf-8-sig")

    for step in range(2, steps + 1):
        step_output_csv = branch_dir / f"step_{step:02d}_recommendations.csv"
        step_stdout_txt = branch_dir / f"step_{step:02d}_recommender_output.txt"
        step_error_txt = branch_dir / f"step_{step:02d}_error.txt"

        returncode, stdout, stderr = run_recommender(
            recommender_script=recommender_script,
            topic_name=topic_name,
            topic_folder=topic_folder,
            known_concepts=known_concepts,
            top_k=top_k,
            output_csv=step_output_csv,
            score_mode=score_mode,
            candidate_mode=candidate_mode,
            min_course_occurrence=min_course_occurrence,
            min_position_delta=min_position_delta,
            max_forward_path=max_forward_path,
            max_candidates=max_candidates,
            direct_successor_bonus=direct_successor_bonus,
            semantic_neighbor_bonus=semantic_neighbor_bonus,
            prereq_coverage_bonus=prereq_coverage_bonus,
            frequent_concept_bonus=frequent_concept_bonus,
            one_course_penalty=one_course_penalty,
        )

        step_stdout_txt.write_text(stdout, encoding="utf-8")

        if returncode != 0:
            step_error_txt.write_text(stderr, encoding="utf-8")
            break

        if not step_output_csv.exists():
            break

        recommendations = pd.read_csv(step_output_csv)
        selected = select_next_candidate(
            recommendations=recommendations,
            used_concept_names=used_names,
            min_rank_score=min_rank_score,
        )

        if selected is None:
            break

        selected_name = clean_text(selected.get("candidate_concept_name", ""))
        selected_norm = normalize_text(selected_name)

        if not selected_name or selected_norm in used_names:
            break

        known_concepts.append(selected_name)
        used_names.add(selected_norm)

        path_rows.append(
            {
                "branch_id": branch_id,
                "path_position": len(path_rows),
                "step_type": "recommended",
                "concept_name": selected_name,
                "rank_score": selected.get("rank_score", ""),
                "model_score": selected.get("model_score", ""),
                "hybrid_score": selected.get("hybrid_score", ""),
                "selection_reason": selection_reason(selected, min_course_occurrence),
                "source_step": step,
            }
        )

        step_summaries.append(
            {
                "branch_id": branch_id,
                "step": step,
                "known_before": " | ".join(known_concepts[:-1]),
                "selected_next_concept": selected_name,
                "rank_score": selected.get("rank_score", ""),
                "model_score": selected.get("model_score", ""),
                "hybrid_score": selected.get("hybrid_score", ""),
                "selection_reason": selection_reason(selected, min_course_occurrence),
                "recommendations_csv": str(step_output_csv),
            }
        )

    path_df = pd.DataFrame(path_rows)
    summary_df = pd.DataFrame(step_summaries)

    path_csv = branch_dir / "learning_path.csv"
    path_json = branch_dir / "learning_path.json"
    summary_csv = branch_dir / "path_build_steps.csv"

    path_df.to_csv(path_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    payload = {
        "branch_id": branch_id,
        "seed_concept": seed_name,
        "final_path": path_rows,
        "steps": step_summaries,
    }
    path_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "branch_id": branch_id,
        "seed_concept": seed_name,
        "path_csv": str(path_csv),
        "summary_csv": str(summary_csv),
        "path_json": str(path_json),
        "path_length": len(path_rows),
        "final_concept": path_rows[-1]["concept_name"] if path_rows else "",
        "path_text": " -> ".join(path_df["concept_name"].astype(str).tolist()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--topic-name", default="")
    parser.add_argument("--topic-folder", default="")
    parser.add_argument("--known-concepts", required=True)
    parser.add_argument("--steps", type=int, default=5, help="Number of recommended concepts per branch, including the first branch seed.")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--branch-count", type=int, default=3)

    parser.add_argument(
        "--recommender-script",
        default="scripts/08_recommendation_scripts/recommend_next_concepts_full_graph.py",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/16_learning_paths_branched",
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
    parser.add_argument("--min-rank-score", type=float, default=None)

    args = parser.parse_args()

    recommender_script = resolve_project_path(args.recommender_script)
    output_dir = resolve_project_path(args.output_dir)

    if not recommender_script.exists():
        raise FileNotFoundError(f"Missing recommender script: {recommender_script}")

    initial_known = parse_known_concepts(args.known_concepts)
    if not initial_known:
        raise ValueError("No valid known concepts were provided.")

    topic_label = args.topic_folder or args.topic_name or "topic"
    run_slug = safe_slug(f"{topic_label}_{'_'.join(initial_known)}_{args.steps}_steps_{args.branch_count}_branches")
    run_dir = output_dir / run_slug
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_output_csv = run_dir / "initial_recommendations.csv"
    initial_stdout_txt = run_dir / "initial_recommender_output.txt"
    initial_error_txt = run_dir / "initial_error.txt"

    returncode, stdout, stderr = run_recommender(
        recommender_script=recommender_script,
        topic_name=args.topic_name,
        topic_folder=args.topic_folder,
        known_concepts=initial_known,
        top_k=args.top_k,
        output_csv=initial_output_csv,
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

    initial_stdout_txt.write_text(stdout, encoding="utf-8")

    if returncode != 0:
        initial_error_txt.write_text(stderr, encoding="utf-8")
        raise RuntimeError(f"Initial recommender call failed. See: {initial_error_txt}")

    if not initial_output_csv.exists():
        raise FileNotFoundError(f"Initial recommender output was not created: {initial_output_csv}")

    recommendations = pd.read_csv(initial_output_csv)
    seed_candidates = pick_initial_branches(
        recommendations=recommendations,
        branch_count=args.branch_count,
        used_concept_names={normalize_text(name) for name in initial_known},
        min_rank_score=args.min_rank_score,
    )

    if not seed_candidates:
        raise ValueError("No valid first-step branch candidates were found.")

    print()
    print("Branching path builder")
    print(f"  topic:           {topic_label}")
    print(f"  initial known:   {' | '.join(initial_known)}")
    print(f"  steps per path:  {args.steps}")
    print(f"  branch count:    {args.branch_count}")
    print(f"  output folder:   {run_dir}")
    print()

    branch_summaries = []

    for idx, seed_row in enumerate(seed_candidates, start=1):
        seed_name = clean_text(seed_row.get("candidate_concept_name", ""))
        print(f"[branch {idx}/{len(seed_candidates)}] seed -> {seed_name}", flush=True)

        branch_summary = build_branch(
            branch_id=idx,
            seed_row=seed_row,
            initial_known=initial_known,
            topic_name=args.topic_name,
            topic_folder=args.topic_folder,
            recommender_script=recommender_script,
            run_dir=run_dir,
            steps=args.steps,
            top_k=args.top_k,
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
            min_rank_score=args.min_rank_score,
        )

        branch_summaries.append(branch_summary)
        print(f"  final path -> {branch_summary['path_text']}")

    branch_summary_df = pd.DataFrame(branch_summaries)
    branch_summary_csv = run_dir / "branches_summary.csv"
    branch_summary_json = run_dir / "branches_summary.json"

    branch_summary_df.to_csv(branch_summary_csv, index=False, encoding="utf-8-sig")
    branch_summary_json.write_text(
        json.dumps(branch_summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("Saved:")
    print(branch_summary_csv)
    print(branch_summary_json)


if __name__ == "__main__":
    main()
