from __future__ import annotations

import argparse
import json
import re
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


SEMANTIC_SCORE_CANDIDATES = [
    "similarity_score",
    "semantic_similarity",
    "cosine_similarity",
    "score",
    "weight",
]


CANDIDATE_BASE_FEATURE_COLUMNS = [
    "all_degree",
    "taught_before_in_degree",
    "taught_before_out_degree",
    "taught_before_total_degree",
    "semantic_degree",
    "all_pagerank",
    "taught_before_pagerank",
    "semantic_pagerank",
    "is_taught_before_source",
    "is_taught_before_sink",
    "is_taught_before_isolated",
    "is_semantic_isolated",
    "all_component_size",
    "in_all_largest_component",
    "taught_before_component_size",
    "in_taught_before_largest_component",
    "semantic_component_size",
    "in_semantic_largest_component",
    "step_occurrence_count",
    "course_occurrence_count",
    "mean_position_in_course",
    "min_position_in_course",
    "max_position_in_course",
    "mean_normalized_position",
    "min_normalized_position",
    "max_normalized_position",
    "first_step_course_count",
    "last_step_course_count",
]


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def safe_mean(values: list[float]) -> float:
    values = [float(v) for v in values if v is not None]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 8)


def find_semantic_score_column(edges: pd.DataFrame) -> str | None:
    for col in SEMANTIC_SCORE_CANDIDATES:
        if col in edges.columns:
            return col
    return None


def load_used_features(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))

    if "used_features" in payload:
        features = payload["used_features"]
    else:
        features = payload.get("feature_columns", [])

    if not isinstance(features, list) or not features:
        raise ValueError(f"No used features found in: {path}")

    return [str(col) for col in features]


def pick_topic(features: pd.DataFrame, topic_name: str = "", topic_folder: str = "") -> str:
    topic_name = clean_text(topic_name)
    topic_folder = clean_text(topic_folder)

    folders = features["topic_folder"].drop_duplicates().astype(str).tolist()

    if topic_folder:
        matches = [folder for folder in folders if folder.lower() == topic_folder.lower()]
        if matches:
            return matches[0]

        close = get_close_matches(topic_folder, folders, n=10, cutoff=0.4)
        raise ValueError(
            "Topic folder not found. Closest topic folders:\n"
            + "\n".join(f"- {x}" for x in close)
        )

    if not topic_name:
        raise ValueError("Provide --topic-name or --topic-folder.")

    topic_table = (
        features[["topic_folder", "topic_name", "root_topic_name"]]
        .drop_duplicates()
        .copy()
    )

    topic_table["_norm_topic_name"] = topic_table["topic_name"].map(normalize_text)
    query_norm = normalize_text(topic_name)

    exact = topic_table[topic_table["_norm_topic_name"].eq(query_norm)]

    if len(exact) == 1:
        return str(exact.iloc[0]["topic_folder"])

    if len(exact) > 1:
        print("Multiple exact topic matches found. Using first:")
        print(exact[["topic_folder", "topic_name", "root_topic_name"]].to_string(index=False))
        return str(exact.iloc[0]["topic_folder"])

    contains = topic_table[
        topic_table["_norm_topic_name"].str.contains(re.escape(query_norm), na=False)
        | topic_table["topic_name"].astype(str).str.lower().str.contains(topic_name.lower(), na=False)
    ]

    if len(contains) == 1:
        return str(contains.iloc[0]["topic_folder"])

    if len(contains) > 1:
        raise ValueError(
            "Multiple topic matches found. Use --topic-folder with one of these:\n"
            + contains[["topic_folder", "topic_name", "root_topic_name"]]
            .head(20)
            .to_string(index=False)
        )

    topic_names = topic_table["topic_name"].astype(str).drop_duplicates().tolist()
    close_names = get_close_matches(topic_name, topic_names, n=10, cutoff=0.35)

    if close_names:
        close_rows = topic_table[topic_table["topic_name"].isin(close_names)]
        raise ValueError(
            "Topic not found. Closest topic names:\n"
            + close_rows[["topic_folder", "topic_name", "root_topic_name"]]
            .drop_duplicates()
            .to_string(index=False)
        )

    raise ValueError("Topic not found. Use --list-topics to inspect available topic names.")


def load_topic_edges(topic_graphs_dir: Path, topic_folder: str) -> pd.DataFrame:
    path = topic_graphs_dir / topic_folder / "concept_edges_all.csv"

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path, dtype=str).fillna("")


def build_semantic_score_map(edges: pd.DataFrame) -> dict[tuple[str, str], float]:
    if edges.empty:
        return {}

    if "relation_type" not in edges.columns:
        return {}

    if "source_concept_id" not in edges.columns or "target_concept_id" not in edges.columns:
        return {}

    semantic_edges = edges[
        edges["relation_type"].astype(str).str.strip().eq("semantic_similarity")
    ].copy()

    score_col = find_semantic_score_column(semantic_edges)
    score_map: dict[tuple[str, str], float] = {}

    for _, row in semantic_edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))

        if not source or not target or source == target:
            continue

        score = 1.0

        if score_col:
            try:
                score = float(row.get(score_col))
            except Exception:
                score = 1.0

        key = tuple(sorted([source, target]))

        if key not in score_map or score > score_map[key]:
            score_map[key] = score

    return score_map


def build_taught_successor_map(edges: pd.DataFrame) -> dict[str, set[str]]:
    successors: dict[str, set[str]] = {}

    if edges.empty:
        return successors

    if "relation_type" not in edges.columns:
        return successors

    if "source_concept_id" not in edges.columns or "target_concept_id" not in edges.columns:
        return successors

    taught_edges = edges[
        edges["relation_type"].astype(str).str.strip().eq("taught_before")
    ].copy()

    for _, row in taught_edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))

        if not source or not target or source == target:
            continue

        successors.setdefault(source, set()).add(target)

    return successors


def get_semantic_score(source: str, target: str, score_map: dict[tuple[str, str], float]) -> float:
    if not source or not target or source == target:
        return 0.0
    return float(score_map.get(tuple(sorted([source, target])), 0.0))


def feature_value(feature_map: dict[str, dict[str, Any]], concept_id: str, col: str) -> float:
    value = feature_map.get(concept_id, {}).get(col, 0)

    try:
        if pd.isna(value):
            return 0.0
    except Exception:
        pass

    try:
        return float(value)
    except Exception:
        return 0.0


def parse_known_concepts(value: str) -> list[str]:
    parts = re.split(r"\s*\|\s*|\s*;\s*|\s*,\s*", value)
    return [clean_text(part) for part in parts if clean_text(part)]


def match_known_concept(
    query: str,
    topic_features: pd.DataFrame,
) -> tuple[str, str, str]:
    query_norm = normalize_text(query)

    if "concept_name" not in topic_features.columns:
        raise ValueError("concept_graph_features.csv must contain concept_name for name matching.")

    candidates = topic_features[["concept_id", "concept_name", "course_occurrence_count", "all_degree"]].copy()
    candidates["_norm"] = candidates["concept_name"].map(normalize_text)

    exact = candidates[candidates["_norm"].eq(query_norm)].copy()

    if exact.empty:
        contains_mask = (
            candidates["_norm"].str.contains(re.escape(query_norm), na=False)
            | candidates["_norm"].eq(query_norm)
        )

        contains = candidates[contains_mask].copy()
    else:
        contains = exact

    if contains.empty:
        names = candidates["concept_name"].astype(str).drop_duplicates().tolist()
        close = get_close_matches(query, names, n=10, cutoff=0.35)
        close_text = "\n".join(f"- {x}" for x in close)
        raise ValueError(
            f"Known concept not found: {query}\nClosest concept names:\n{close_text}"
        )

    contains["course_occurrence_count"] = pd.to_numeric(
        contains["course_occurrence_count"],
        errors="coerce",
    ).fillna(0)

    contains["all_degree"] = pd.to_numeric(
        contains["all_degree"],
        errors="coerce",
    ).fillna(0)

    contains = contains.sort_values(
        ["course_occurrence_count", "all_degree"],
        ascending=False,
    )

    selected = contains.iloc[0]

    match_type = "exact" if not exact.empty else "partial"

    return (
        str(selected["concept_id"]),
        clean_text(selected["concept_name"]),
        match_type,
    )


def build_inference_rows(
    *,
    topic_features: pd.DataFrame,
    known_ids: list[str],
    used_features: list[str],
    semantic_score_map: dict[tuple[str, str], float],
) -> pd.DataFrame:
    feature_map = topic_features.set_index("concept_id").to_dict(orient="index")

    known_set = set(known_ids)
    candidate_ids = [
        clean_text(x)
        for x in topic_features["concept_id"].astype(str).tolist()
        if clean_text(x) and clean_text(x) not in known_set
    ]

    known_positions = [
        feature_value(feature_map, concept_id, "mean_normalized_position")
        for concept_id in known_ids
    ]

    known_mean_position = safe_mean(known_positions)
    last_known = known_ids[-1]
    last_known_position = feature_value(feature_map, last_known, "mean_normalized_position")

    rows: list[dict[str, Any]] = []

    for candidate_id in candidate_ids:
        candidate_position = feature_value(feature_map, candidate_id, "mean_normalized_position")

        semantic_scores = [
            get_semantic_score(known_id, candidate_id, semantic_score_map)
            for known_id in known_ids
        ]

        positive_scores = [score for score in semantic_scores if score > 0]

        row: dict[str, Any] = {
            "query_group_index_in_topic": 0,
            "prefix_index": max(len(known_ids) - 1, 0),
            "prefix_len": len(known_ids),
            "candidate_pool_size": len(candidate_ids),
            "known_count": len(known_ids),
            "known_unique_count": len(known_set),
            "known_mean_normalized_position": known_mean_position,
            "last_known_mean_normalized_position": round(float(last_known_position), 8),
            "candidate_minus_known_mean_position": round(float(candidate_position - known_mean_position), 8),
            "candidate_minus_last_known_position": round(float(candidate_position - last_known_position), 8),
            "max_semantic_similarity_to_known": round(max(semantic_scores, default=0.0), 8),
            "mean_semantic_similarity_to_known": safe_mean(semantic_scores),
            "mean_positive_semantic_similarity_to_known": safe_mean(positive_scores),
            "semantic_neighbor_count_to_known": int(sum(1 for score in semantic_scores if score > 0)),
            "candidate_concept_id": candidate_id,
            "candidate_concept_name": clean_text(feature_map.get(candidate_id, {}).get("concept_name", "")),
        }

        for col in CANDIDATE_BASE_FEATURE_COLUMNS:
            row[f"candidate_{col}"] = feature_value(feature_map, candidate_id, col)

        for col in used_features:
            if col not in row:
                row[col] = 0.0

        rows.append(row)

    return pd.DataFrame(rows)


def print_topic_list(features: pd.DataFrame) -> None:
    table = (
        features[["topic_folder", "topic_name", "root_topic_name"]]
        .drop_duplicates()
        .sort_values(["root_topic_name", "topic_name"])
    )

    print(table.to_string(index=False))



def add_candidate_filter_columns(
    rows: pd.DataFrame,
    *,
    known_ids: list[str],
    taught_successors: dict[str, set[str]],
    min_course_occurrence: int,
    min_position_delta: float,
    min_semantic_similarity: float,
) -> pd.DataFrame:
    rows = rows.copy()

    known_successors: set[str] = set()
    for concept_id in known_ids:
        known_successors.update(taught_successors.get(concept_id, set()))

    rows["is_direct_taught_successor"] = rows["candidate_concept_id"].astype(str).isin(known_successors).astype(int)

    rows["_course_ok"] = pd.to_numeric(
        rows.get("candidate_course_occurrence_count", 0),
        errors="coerce",
    ).fillna(0).ge(min_course_occurrence)

    rows["_position_ok"] = pd.to_numeric(
        rows.get("candidate_minus_last_known_position", 0),
        errors="coerce",
    ).fillna(0).ge(min_position_delta)

    rows["_semantic_ok"] = (
        pd.to_numeric(rows.get("semantic_neighbor_count_to_known", 0), errors="coerce").fillna(0).gt(0)
        | pd.to_numeric(rows.get("max_semantic_similarity_to_known", 0), errors="coerce").fillna(0).ge(min_semantic_similarity)
    )

    rows["_direct_ok"] = rows["is_direct_taught_successor"].eq(1)

    rows["passes_candidate_filter"] = (
        rows["_position_ok"]
        & (rows["_direct_ok"] | rows["_semantic_ok"] | rows["_course_ok"])
    ).astype(int)

    reasons = []

    for _, row in rows.iterrows():
        current_reasons = []

        if int(row.get("is_direct_taught_successor", 0)) == 1:
            current_reasons.append("direct_taught_successor")

        if bool(row.get("_semantic_ok", False)):
            current_reasons.append("semantic_neighbor")

        if bool(row.get("_course_ok", False)):
            current_reasons.append("frequent_concept")

        if bool(row.get("_position_ok", False)):
            current_reasons.append("not_behind_position")

        if not current_reasons:
            current_reasons.append("weak_candidate")

        reasons.append(" | ".join(current_reasons))

    rows["candidate_filter_reasons"] = reasons

    rows = rows.drop(
        columns=["_course_ok", "_position_ok", "_semantic_ok", "_direct_ok"],
        errors="ignore",
    )

    return rows


def filter_candidate_rows(
    rows: pd.DataFrame,
    *,
    candidate_mode: str,
    max_candidates: int,
) -> pd.DataFrame:
    if candidate_mode == "all":
        filtered = rows.copy()
    else:
        filtered = rows[rows["passes_candidate_filter"].eq(1)].copy()

        if filtered.empty:
            print()
            print("[WARN] Candidate filter returned 0 rows. Falling back to all candidates.")
            filtered = rows.copy()

    if max_candidates > 0 and len(filtered) > max_candidates:
        filtered["_prefilter_score"] = (
            filtered["is_direct_taught_successor"].astype(float) * 5.0
            + pd.to_numeric(filtered["semantic_neighbor_count_to_known"], errors="coerce").fillna(0.0) * 2.0
            + pd.to_numeric(filtered["max_semantic_similarity_to_known"], errors="coerce").fillna(0.0) * 2.0
            + pd.to_numeric(filtered["candidate_course_occurrence_count"], errors="coerce").fillna(0.0)
            + pd.to_numeric(filtered["candidate_taught_before_out_degree"], errors="coerce").fillna(0.0) * 0.2
        )

        filtered = (
            filtered.sort_values("_prefilter_score", ascending=False)
            .head(max_candidates)
            .drop(columns=["_prefilter_score"])
            .copy()
        )

    return filtered

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--topic-name",
        default="",
        help="Leaf topic name, for example: Data Science.",
    )

    parser.add_argument(
        "--topic-folder",
        default="",
        help="Exact topic folder, for example: 676_architecture.",
    )

    parser.add_argument(
        "--known-concepts",
        required=False,
        default="",
        help='Known concepts separated by "|" or ",". Example: "Linear Regression | Logistic Regression"',
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--candidate-mode",
        choices=["filtered", "all"],
        default="filtered",
        help="filtered = remove weak/noisy candidates before ranking; all = rank every concept in the topic.",
    )

    parser.add_argument(
        "--min-course-occurrence",
        type=int,
        default=2,
        help="Keep candidates seen in at least this many courses, unless they are direct successors or semantic neighbors.",
    )

    parser.add_argument(
        "--min-position-delta",
        type=float,
        default=-0.05,
        help="Minimum candidate position minus last-known position. Default allows only slightly-behind or forward concepts.",
    )

    parser.add_argument(
        "--min-semantic-similarity",
        type=float,
        default=0.86,
        help="Semantic edge score threshold used when semantic scores are available.",
    )

    parser.add_argument(
        "--max-candidates",
        type=int,
        default=1000,
        help="Maximum filtered candidates to score. Use 0 for no cap.",
    )

    parser.add_argument(
        "--score-mode",
        choices=["hybrid", "model"],
        default="hybrid",
        help="hybrid = LightGBM score plus practical recommendation bonuses; model = raw LightGBM score only.",
    )

    parser.add_argument(
        "--direct-successor-bonus",
        type=float,
        default=1.25,
        help="Bonus added when the candidate is a direct taught-before successor of a known concept.",
    )

    parser.add_argument(
        "--semantic-neighbor-bonus",
        type=float,
        default=0.75,
        help="Bonus added when the candidate is semantically linked to a known concept.",
    )

    parser.add_argument(
        "--frequent-concept-bonus",
        type=float,
        default=0.35,
        help="Bonus added when the candidate appears in at least --min-course-occurrence courses.",
    )

    parser.add_argument(
        "--one_course_penalty",
        type=float,
        default=0.35,
        help="Penalty subtracted when the candidate appears in only one course and is not direct/semantic.",
    )

    parser.add_argument(
        "--model-path",
        default="data/processed/06_LLM_output/14_lightgbm_ranker_no_leak/lightgbm_next_concept_ranker_no_leak.joblib",
    )

    parser.add_argument(
        "--used-features-json",
        default="data/processed/06_LLM_output/14_lightgbm_ranker_no_leak/used_and_dropped_feature_columns_no_leak.json",
    )

    parser.add_argument(
        "--concept-features-csv",
        default="data/processed/06_LLM_output/11_graph_features/concept_graph_features.csv",
    )

    parser.add_argument(
        "--topic-graphs-dir",
        default="data/processed/06_LLM_output/09_leaf_topic_graphs",
    )

    parser.add_argument(
        "--output-csv",
        default="",
        help="Optional path to save ranked recommendations.",
    )

    parser.add_argument(
        "--list-topics",
        action="store_true",
        help="List available topic folders/names.",
    )

    args = parser.parse_args()

    model_path = resolve_project_path(args.model_path)
    used_features_path = resolve_project_path(args.used_features_json)
    features_path = resolve_project_path(args.concept_features_csv)
    topic_graphs_dir = resolve_project_path(args.topic_graphs_dir)

    if not features_path.exists():
        raise FileNotFoundError(f"Missing concept features CSV: {features_path}")

    concept_features = pd.read_csv(features_path, dtype=str).fillna("")
    concept_features["concept_id"] = concept_features["concept_id"].astype(str).map(clean_text)

    if args.list_topics:
        print_topic_list(concept_features)
        return

    if not model_path.exists():
        raise FileNotFoundError(f"Missing trained model: {model_path}")

    if not used_features_path.exists():
        raise FileNotFoundError(f"Missing used features JSON: {used_features_path}")

    if not args.known_concepts.strip():
        raise ValueError('Provide --known-concepts, for example: --known-concepts "A | B | C"')

    used_features = load_used_features(used_features_path)
    model = joblib.load(model_path)

    topic_folder = pick_topic(
        concept_features,
        topic_name=args.topic_name,
        topic_folder=args.topic_folder,
    )

    topic_features = concept_features[
        concept_features["topic_folder"].astype(str).eq(topic_folder)
    ].copy()

    if topic_features.empty:
        raise ValueError(f"No concept features found for topic folder: {topic_folder}")

    known_queries = parse_known_concepts(args.known_concepts)

    known_matches = []
    known_ids = []

    for query in known_queries:
        concept_id, name, match_type = match_known_concept(query, topic_features)
        known_ids.append(concept_id)
        known_matches.append(
            {
                "input": query,
                "matched_concept_id": concept_id,
                "matched_concept_name": name,
                "match_type": match_type,
            }
        )

    # Remove repeated known concepts while preserving order.
    seen = set()
    known_ids_unique = []

    for concept_id in known_ids:
        if concept_id not in seen:
            known_ids_unique.append(concept_id)
            seen.add(concept_id)

    edges = load_topic_edges(topic_graphs_dir, topic_folder)
    semantic_score_map = build_semantic_score_map(edges)
    taught_successors = build_taught_successor_map(edges)

    inference_rows = build_inference_rows(
        topic_features=topic_features,
        known_ids=known_ids_unique,
        used_features=used_features,
        semantic_score_map=semantic_score_map,
    )

    if inference_rows.empty:
        raise ValueError("No candidate concepts available after excluding known concepts.")

    inference_rows = add_candidate_filter_columns(
        inference_rows,
        known_ids=known_ids_unique,
        taught_successors=taught_successors,
        min_course_occurrence=args.min_course_occurrence,
        min_position_delta=args.min_position_delta,
        min_semantic_similarity=args.min_semantic_similarity,
    )

    total_candidate_count = len(inference_rows)

    inference_rows = filter_candidate_rows(
        inference_rows,
        candidate_mode=args.candidate_mode,
        max_candidates=args.max_candidates,
    )

    filtered_candidate_count = len(inference_rows)

    X = inference_rows[used_features].copy()

    for col in used_features:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

    model_scores = model.predict(X)

    output = inference_rows[
        [
            "candidate_concept_id",
            "candidate_concept_name",
            "candidate_minus_last_known_position",
            "candidate_minus_known_mean_position",
            "max_semantic_similarity_to_known",
            "semantic_neighbor_count_to_known",
            "candidate_course_occurrence_count",
            "candidate_taught_before_out_degree",
            "candidate_taught_before_in_degree",
            "candidate_mean_normalized_position",
            "is_direct_taught_successor",
            "passes_candidate_filter",
            "candidate_filter_reasons",
        ]
    ].copy()

    output["model_score"] = model_scores

    output["direct_successor_bonus"] = (
        pd.to_numeric(output["is_direct_taught_successor"], errors="coerce")
        .fillna(0)
        .astype(float)
        * args.direct_successor_bonus
    )

    output["semantic_neighbor_bonus"] = (
        (
            pd.to_numeric(output["semantic_neighbor_count_to_known"], errors="coerce").fillna(0).gt(0)
            | pd.to_numeric(output["max_semantic_similarity_to_known"], errors="coerce").fillna(0).ge(args.min_semantic_similarity)
        )
        .astype(float)
        * args.semantic_neighbor_bonus
    )

    output["frequent_concept_bonus"] = (
        pd.to_numeric(output["candidate_course_occurrence_count"], errors="coerce")
        .fillna(0)
        .ge(args.min_course_occurrence)
        .astype(float)
        * args.frequent_concept_bonus
    )

    output["one_course_penalty"] = (
        (
            pd.to_numeric(output["candidate_course_occurrence_count"], errors="coerce").fillna(0).le(1)
            & pd.to_numeric(output["is_direct_taught_successor"], errors="coerce").fillna(0).eq(0)
            & pd.to_numeric(output["semantic_neighbor_count_to_known"], errors="coerce").fillna(0).eq(0)
        )
        .astype(float)
        * args.one_course_penalty
    )

    output["hybrid_score"] = (
        output["model_score"]
        + output["direct_successor_bonus"]
        + output["semantic_neighbor_bonus"]
        + output["frequent_concept_bonus"]
        - output["one_course_penalty"]
    )

    if args.score_mode == "hybrid":
        output["rank_score"] = output["hybrid_score"]
    else:
        output["rank_score"] = output["model_score"]

    output = output.sort_values("rank_score", ascending=False).reset_index(drop=True)
    output["rank"] = range(1, len(output) + 1)

    front_cols = [
        "rank",
        "rank_score",
        "model_score",
        "hybrid_score",
        "direct_successor_bonus",
        "semantic_neighbor_bonus",
        "frequent_concept_bonus",
        "one_course_penalty",
        "candidate_concept_id",
        "candidate_concept_name",
    ]
    other_cols = [col for col in output.columns if col not in front_cols]
    output = output[front_cols + other_cols]

    topic_name = clean_text(topic_features["topic_name"].iloc[0])
    root_topic_name = clean_text(topic_features["root_topic_name"].iloc[0])

    print()
    print("Topic:")
    print(f"  folder: {topic_folder}")
    print(f"  name:   {topic_name}")
    print(f"  root:   {root_topic_name}")

    print()
    print("Candidate filtering:")
    print(f"  mode:              {args.candidate_mode}")
    print(f"  total candidates:  {total_candidate_count}")
    print(f"  scored candidates: {filtered_candidate_count}")
    print(f"  min course count:  {args.min_course_occurrence}")
    print(f"  min position delta:{args.min_position_delta}")
    print(f"  max candidates:    {args.max_candidates}")
    print(f"  score mode:        {args.score_mode}")

    print()
    print("Known concept matching:")
    print(pd.DataFrame(known_matches).to_string(index=False))

    print()
    print(f"Top {args.top_k} recommended next concepts:")
    display_cols = [
        "rank",
        "rank_score",
        "model_score",
        "candidate_concept_name",
        "candidate_minus_last_known_position",
        "max_semantic_similarity_to_known",
        "semantic_neighbor_count_to_known",
        "candidate_course_occurrence_count",
        "candidate_taught_before_out_degree",
        "is_direct_taught_successor",
        "direct_successor_bonus",
        "semantic_neighbor_bonus",
        "frequent_concept_bonus",
        "one_course_penalty",
        "candidate_filter_reasons",
    ]
    print(output[display_cols].head(args.top_k).to_string(index=False))

    if args.output_csv:
        output_path = resolve_project_path(args.output_csv)
    else:
        safe_topic = re.sub(r"[^a-zA-Z0-9]+", "_", topic_folder).strip("_")
        output_path = resolve_project_path(
            f"data/processed/06_LLM_output/15_recommendation_outputs/recommendations_{safe_topic}.csv"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")

    print()
    print(f"Saved recommendations: {output_path}")


if __name__ == "__main__":
    main()
