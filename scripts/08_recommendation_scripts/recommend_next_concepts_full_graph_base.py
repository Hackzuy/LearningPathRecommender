from __future__ import annotations

import argparse
import json
import re
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import joblib
import networkx as nx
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


def safe_float(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 8)


def safe_mean(values: list[float]) -> float:
    values = [float(v) for v in values if v is not None]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 8)


def load_feature_columns(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cols = payload.get("feature_columns", [])

    if not isinstance(cols, list) or not cols:
        raise ValueError(f"No feature columns found in: {path}")

    return [str(col) for col in cols]


def find_semantic_score_column(edges: pd.DataFrame) -> str | None:
    for col in SEMANTIC_SCORE_CANDIDATES:
        if col in edges.columns:
            return col
    return None


def parse_known_concepts(value: str) -> list[str]:
    parts = re.split(r"\s*\|\s*|\s*;\s*|\s*,\s*", value)
    return [clean_text(part) for part in parts if clean_text(part)]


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
        raise ValueError(
            "Multiple exact topic matches found. Use --topic-folder:\n"
            + exact[["topic_folder", "topic_name", "root_topic_name"]].to_string(index=False)
        )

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
            .head(30)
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

    raise ValueError("Topic not found. Use --list-topics to inspect available topics.")


def print_topic_list(features: pd.DataFrame) -> None:
    table = (
        features[["topic_folder", "topic_name", "root_topic_name"]]
        .drop_duplicates()
        .sort_values(["root_topic_name", "topic_name"])
    )
    print(table.to_string(index=False))


def match_known_concept(query: str, topic_features: pd.DataFrame) -> tuple[str, str, str]:
    query_norm = normalize_text(query)

    if "concept_name" not in topic_features.columns:
        raise ValueError("concept_graph_features.csv must contain concept_name.")

    candidates = topic_features[
        ["concept_id", "concept_name", "course_occurrence_count", "all_degree"]
    ].copy()

    candidates["_norm"] = candidates["concept_name"].map(normalize_text)

    exact = candidates[candidates["_norm"].eq(query_norm)].copy()

    if exact.empty:
        contains_mask = (
            candidates["_norm"].str.contains(re.escape(query_norm), na=False)
            | candidates["_norm"].eq(query_norm)
        )
        matches = candidates[contains_mask].copy()
    else:
        matches = exact.copy()

    if matches.empty:
        names = candidates["concept_name"].astype(str).drop_duplicates().tolist()
        close = get_close_matches(query, names, n=15, cutoff=0.35)
        close_text = "\n".join(f"- {x}" for x in close)
        raise ValueError(
            f"Known concept not found: {query}\nClosest concept names:\n{close_text}"
        )

    matches["course_occurrence_count"] = pd.to_numeric(
        matches["course_occurrence_count"], errors="coerce"
    ).fillna(0)

    matches["all_degree"] = pd.to_numeric(
        matches["all_degree"], errors="coerce"
    ).fillna(0)

    matches = matches.sort_values(
        ["course_occurrence_count", "all_degree"],
        ascending=False,
    )

    selected = matches.iloc[0]
    match_type = "exact" if not exact.empty else "partial"

    return (
        str(selected["concept_id"]),
        clean_text(selected["concept_name"]),
        match_type,
    )


def load_topic_edges(topic_graphs_dir: Path, topic_folder: str) -> pd.DataFrame:
    path = topic_graphs_dir / topic_folder / "concept_edges_all.csv"

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path, dtype=str).fillna("")


def build_edge_structures(
    edges: pd.DataFrame,
    node_ids: set[str],
) -> dict[str, Any]:
    if "relation_type" not in edges.columns:
        edges["relation_type"] = ""

    if "source_concept_id" not in edges.columns or "target_concept_id" not in edges.columns:
        raise ValueError("concept_edges_all.csv must contain source_concept_id and target_concept_id.")

    source = edges["source_concept_id"].astype(str).map(clean_text)
    target = edges["target_concept_id"].astype(str).map(clean_text)

    valid_edges = edges[
        source.isin(node_ids)
        & target.isin(node_ids)
        & source.ne("")
        & target.ne("")
        & source.ne(target)
    ].copy()

    taught_edges = valid_edges[
        valid_edges["relation_type"].astype(str).str.strip().eq("taught_before")
    ].copy()

    semantic_edges = valid_edges[
        valid_edges["relation_type"].astype(str).str.strip().eq("semantic_similarity")
    ].copy()

    taught_edge_set: set[tuple[str, str]] = set()
    successors: dict[str, set[str]] = {}
    predecessors: dict[str, set[str]] = {}

    taught_directed = nx.DiGraph()
    taught_directed.add_nodes_from(node_ids)

    all_graph = nx.Graph()
    all_graph.add_nodes_from(node_ids)

    for _, row in valid_edges.iterrows():
        s = clean_text(row.get("source_concept_id"))
        t = clean_text(row.get("target_concept_id"))
        if s and t and s != t and s in node_ids and t in node_ids:
            all_graph.add_edge(s, t)

    for _, row in taught_edges.iterrows():
        s = clean_text(row.get("source_concept_id"))
        t = clean_text(row.get("target_concept_id"))

        if not s or not t or s == t:
            continue

        taught_edge_set.add((s, t))
        successors.setdefault(s, set()).add(t)
        predecessors.setdefault(t, set()).add(s)
        taught_directed.add_edge(s, t)

    semantic_score_map: dict[tuple[str, str], float] = {}
    semantic_neighbors: dict[str, set[str]] = {}

    score_col = find_semantic_score_column(semantic_edges)

    for _, row in semantic_edges.iterrows():
        s = clean_text(row.get("source_concept_id"))
        t = clean_text(row.get("target_concept_id"))

        if not s or not t or s == t:
            continue

        score = 1.0

        if score_col:
            try:
                score = float(row.get(score_col))
            except Exception:
                score = 1.0

        key = tuple(sorted([s, t]))

        if key not in semantic_score_map or score > semantic_score_map[key]:
            semantic_score_map[key] = score

        semantic_neighbors.setdefault(s, set()).add(t)
        semantic_neighbors.setdefault(t, set()).add(s)

    return {
        "valid_edges": valid_edges,
        "taught_edges": taught_edges,
        "semantic_edges": semantic_edges,
        "taught_edge_set": taught_edge_set,
        "successors": successors,
        "predecessors": predecessors,
        "semantic_score_map": semantic_score_map,
        "semantic_neighbors": semantic_neighbors,
        "all_graph": all_graph,
        "taught_directed": taught_directed,
        "taught_reverse": taught_directed.reverse(copy=False),
    }


def get_semantic_score(
    source: str,
    target: str,
    score_map: dict[tuple[str, str], float],
) -> float:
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


def shortest_path_value(lengths: dict[str, int], candidate: str) -> int:
    if candidate in lengths:
        return int(lengths[candidate])
    return -1


def build_inference_rows(
    *,
    topic_features: pd.DataFrame,
    known_ids: list[str],
    feature_cols: list[str],
    edge_data: dict[str, Any],
) -> pd.DataFrame:
    feature_map = topic_features.set_index("concept_id").to_dict(orient="index")

    known_set = set(known_ids)
    last_known = known_ids[-1]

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
    last_known_position = feature_value(feature_map, last_known, "mean_normalized_position")

    taught_edge_set = edge_data["taught_edge_set"]
    successors = edge_data["successors"]
    predecessors = edge_data["predecessors"]
    semantic_score_map = edge_data["semantic_score_map"]
    semantic_neighbors = edge_data["semantic_neighbors"]
    all_graph = edge_data["all_graph"]
    taught_directed = edge_data["taught_directed"]
    taught_reverse = edge_data["taught_reverse"]

    try:
        all_lengths_from_known = nx.multi_source_shortest_path_length(
            all_graph,
            list(known_set),
            cutoff=4,
        )
    except Exception:
        all_lengths_from_known = {}

    try:
        taught_lengths_from_last = nx.single_source_shortest_path_length(
            taught_directed,
            last_known,
            cutoff=4,
        )
    except Exception:
        taught_lengths_from_last = {}

    try:
        taught_reverse_lengths_to_last = nx.single_source_shortest_path_length(
            taught_reverse,
            last_known,
            cutoff=4,
        )
    except Exception:
        taught_reverse_lengths_to_last = {}

    rows: list[dict[str, Any]] = []

    for candidate_id in candidate_ids:
        candidate_position = feature_value(feature_map, candidate_id, "mean_normalized_position")

        semantic_scores = [
            get_semantic_score(known_id, candidate_id, semantic_score_map)
            for known_id in known_ids
        ]
        positive_semantic_scores = [score for score in semantic_scores if score > 0]

        known_points_to_candidate = sum(
            1 for known_id in known_set
            if (known_id, candidate_id) in taught_edge_set
        )

        candidate_points_to_known = sum(
            1 for known_id in known_set
            if (candidate_id, known_id) in taught_edge_set
        )

        candidate_predecessors = predecessors.get(candidate_id, set())
        candidate_successors = successors.get(candidate_id, set())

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
            "has_taught_before_edge_from_last_known": int((last_known, candidate_id) in taught_edge_set),
            "has_taught_before_edge_from_any_known": int(known_points_to_candidate > 0),
            "has_taught_before_edge_to_any_known": int(candidate_points_to_known > 0),
            "known_points_to_candidate_count": int(known_points_to_candidate),
            "candidate_points_to_known_count": int(candidate_points_to_known),
            "candidate_known_prereq_coverage": safe_float(
                len(candidate_predecessors & known_set),
                len(candidate_predecessors),
            ),
            "candidate_known_successor_overlap": int(len(candidate_successors & known_set)),
            "max_semantic_similarity_to_known": round(max(semantic_scores, default=0.0), 8),
            "mean_semantic_similarity_to_known": safe_mean(semantic_scores),
            "mean_positive_semantic_similarity_to_known": safe_mean(positive_semantic_scores),
            "semantic_neighbor_count_to_known": int(sum(1 for score in semantic_scores if score > 0)),
            "all_shortest_path_from_any_known": shortest_path_value(all_lengths_from_known, candidate_id),
            "taught_shortest_path_from_last_known": shortest_path_value(taught_lengths_from_last, candidate_id),
            "taught_reverse_shortest_path_to_last_known": shortest_path_value(taught_reverse_lengths_to_last, candidate_id),
            "candidate_concept_id": candidate_id,
            "candidate_concept_name": clean_text(feature_map.get(candidate_id, {}).get("concept_name", "")),
        }

        for col in CANDIDATE_BASE_FEATURE_COLUMNS:
            row[f"candidate_{col}"] = feature_value(feature_map, candidate_id, col)

        for col in feature_cols:
            if col not in row:
                row[col] = 0.0

        # Serving-only helper flags.
        row["is_direct_taught_successor"] = row["has_taught_before_edge_from_any_known"]
        row["is_last_direct_taught_successor"] = row["has_taught_before_edge_from_last_known"]
        row["is_semantic_neighbor"] = int(row["semantic_neighbor_count_to_known"] > 0)

        rows.append(row)

    return pd.DataFrame(rows)


def add_candidate_filter(
    rows: pd.DataFrame,
    *,
    min_course_occurrence: int,
    min_position_delta: float,
    max_forward_path: int,
) -> pd.DataFrame:
    rows = rows.copy()

    course_count = pd.to_numeric(
        rows.get("candidate_course_occurrence_count", 0),
        errors="coerce",
    ).fillna(0)

    position_delta = pd.to_numeric(
        rows.get("candidate_minus_last_known_position", 0),
        errors="coerce",
    ).fillna(0)

    forward_path = pd.to_numeric(
        rows.get("taught_shortest_path_from_last_known", -1),
        errors="coerce",
    ).fillna(-1)

    rows["_direct_ok"] = pd.to_numeric(
        rows.get("has_taught_before_edge_from_any_known", 0),
        errors="coerce",
    ).fillna(0).gt(0)

    rows["_path_ok"] = forward_path.ge(1) & forward_path.le(max_forward_path)

    rows["_semantic_ok"] = pd.to_numeric(
        rows.get("semantic_neighbor_count_to_known", 0),
        errors="coerce",
    ).fillna(0).gt(0)

    rows["_frequency_ok"] = course_count.ge(min_course_occurrence)

    rows["_position_ok"] = position_delta.ge(min_position_delta)

    rows["passes_candidate_filter"] = (
        rows["_position_ok"]
        & (rows["_direct_ok"] | rows["_path_ok"] | rows["_semantic_ok"] | rows["_frequency_ok"])
    ).astype(int)

    reasons = []

    for _, row in rows.iterrows():
        current = []

        if bool(row.get("_direct_ok", False)):
            current.append("direct_taught_successor")

        if bool(row.get("_path_ok", False)):
            current.append("forward_graph_path")

        if bool(row.get("_semantic_ok", False)):
            current.append("semantic_neighbor")

        if bool(row.get("_frequency_ok", False)):
            current.append("frequent_concept")

        if bool(row.get("_position_ok", False)):
            current.append("not_behind_position")

        if not current:
            current.append("weak_candidate")

        reasons.append(" | ".join(current))

    rows["candidate_filter_reasons"] = reasons

    return rows.drop(
        columns=["_direct_ok", "_path_ok", "_semantic_ok", "_frequency_ok", "_position_ok"],
        errors="ignore",
    )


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
            pd.to_numeric(filtered["has_taught_before_edge_from_last_known"], errors="coerce").fillna(0) * 10.0
            + pd.to_numeric(filtered["has_taught_before_edge_from_any_known"], errors="coerce").fillna(0) * 6.0
            + pd.to_numeric(filtered["candidate_known_prereq_coverage"], errors="coerce").fillna(0) * 4.0
            + pd.to_numeric(filtered["semantic_neighbor_count_to_known"], errors="coerce").fillna(0) * 2.0
            + pd.to_numeric(filtered["max_semantic_similarity_to_known"], errors="coerce").fillna(0) * 2.0
            + pd.to_numeric(filtered["candidate_course_occurrence_count"], errors="coerce").fillna(0)
            + pd.to_numeric(filtered["candidate_taught_before_out_degree"], errors="coerce").fillna(0) * 0.2
        )

        filtered = (
            filtered.sort_values("_prefilter_score", ascending=False)
            .head(max_candidates)
            .drop(columns=["_prefilter_score"])
            .copy()
        )

    return filtered


def apply_hybrid_score(
    output: pd.DataFrame,
    *,
    score_mode: str,
    direct_successor_bonus: float,
    semantic_neighbor_bonus: float,
    prereq_coverage_bonus: float,
    frequent_concept_bonus: float,
    one_course_penalty: float,
    min_course_occurrence: int,
) -> pd.DataFrame:
    output = output.copy()

    output["direct_successor_bonus"] = (
        pd.to_numeric(output["has_taught_before_edge_from_any_known"], errors="coerce")
        .fillna(0)
        .astype(float)
        * direct_successor_bonus
    )

    output["semantic_neighbor_bonus"] = (
        pd.to_numeric(output["semantic_neighbor_count_to_known"], errors="coerce")
        .fillna(0)
        .gt(0)
        .astype(float)
        * semantic_neighbor_bonus
    )

    output["prereq_coverage_bonus"] = (
        pd.to_numeric(output["candidate_known_prereq_coverage"], errors="coerce")
        .fillna(0.0)
        * prereq_coverage_bonus
    )

    output["frequent_concept_bonus"] = (
        pd.to_numeric(output["candidate_course_occurrence_count"], errors="coerce")
        .fillna(0)
        .ge(min_course_occurrence)
        .astype(float)
        * frequent_concept_bonus
    )

    output["one_course_penalty"] = (
        (
            pd.to_numeric(output["candidate_course_occurrence_count"], errors="coerce").fillna(0).le(1)
            & pd.to_numeric(output["has_taught_before_edge_from_any_known"], errors="coerce").fillna(0).eq(0)
            & pd.to_numeric(output["semantic_neighbor_count_to_known"], errors="coerce").fillna(0).eq(0)
        )
        .astype(float)
        * one_course_penalty
    )

    output["hybrid_score"] = (
        output["model_score"]
        + output["direct_successor_bonus"]
        + output["semantic_neighbor_bonus"]
        + output["prereq_coverage_bonus"]
        + output["frequent_concept_bonus"]
        - output["one_course_penalty"]
    )

    if score_mode == "hybrid":
        output["rank_score"] = output["hybrid_score"]
    else:
        output["rank_score"] = output["model_score"]

    return output


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--topic-name", default="")
    parser.add_argument("--topic-folder", default="")
    parser.add_argument("--known-concepts", default="")
    parser.add_argument("--top-k", type=int, default=20)

    parser.add_argument(
        "--model-path",
        default="data/processed/06_LLM_output/13_lightgbm_ranker/lightgbm_next_concept_ranker.joblib",
    )

    parser.add_argument(
        "--feature-columns-json",
        default="data/processed/06_LLM_output/12_next_concept_training_data/next_concept_feature_columns.json",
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
    )

    parser.add_argument("--list-topics", action="store_true")

    parser.add_argument(
        "--candidate-mode",
        choices=["filtered", "all"],
        default="filtered",
    )

    parser.add_argument("--min-course-occurrence", type=int, default=2)
    parser.add_argument("--min-position-delta", type=float, default=-0.20)
    parser.add_argument("--max-forward-path", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=1000)

    parser.add_argument(
        "--score-mode",
        choices=["model", "hybrid"],
        default="model",
        help="model = raw full LightGBM score; hybrid = model score plus practical graph bonuses.",
    )

    parser.add_argument("--direct-successor-bonus", type=float, default=1.5)
    parser.add_argument("--semantic-neighbor-bonus", type=float, default=0.75)
    parser.add_argument("--prereq-coverage-bonus", type=float, default=1.0)
    parser.add_argument("--frequent-concept-bonus", type=float, default=0.10)
    parser.add_argument("--one-course-penalty", type=float, default=0.35)

    args = parser.parse_args()

    model_path = resolve_project_path(args.model_path)
    feature_columns_path = resolve_project_path(args.feature_columns_json)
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

    if not feature_columns_path.exists():
        raise FileNotFoundError(f"Missing feature columns JSON: {feature_columns_path}")

    if not clean_text(args.known_concepts):
        raise ValueError('Provide --known-concepts, for example: --known-concepts "Statistics | Probability"')

    feature_cols = load_feature_columns(feature_columns_path)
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

    # Remove duplicate known concepts while preserving order.
    seen = set()
    known_ids_unique = []

    for concept_id in known_ids:
        if concept_id not in seen:
            known_ids_unique.append(concept_id)
            seen.add(concept_id)

    node_ids = set(topic_features["concept_id"].astype(str).map(clean_text))
    node_ids.discard("")

    edges = load_topic_edges(topic_graphs_dir, topic_folder)
    edge_data = build_edge_structures(edges, node_ids)

    inference_rows = build_inference_rows(
        topic_features=topic_features,
        known_ids=known_ids_unique,
        feature_cols=feature_cols,
        edge_data=edge_data,
    )

    if inference_rows.empty:
        raise ValueError("No candidate concepts available after excluding known concepts.")

    inference_rows = add_candidate_filter(
        inference_rows,
        min_course_occurrence=args.min_course_occurrence,
        min_position_delta=args.min_position_delta,
        max_forward_path=args.max_forward_path,
    )

    total_candidate_count = len(inference_rows)

    inference_rows = filter_candidate_rows(
        inference_rows,
        candidate_mode=args.candidate_mode,
        max_candidates=args.max_candidates,
    )

    scored_candidate_count = len(inference_rows)

    X = inference_rows[feature_cols].copy()

    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

    model_scores = model.predict(X)

    selected_cols = [
        "candidate_concept_id",
        "candidate_concept_name",
        "candidate_minus_last_known_position",
        "candidate_minus_known_mean_position",
        "has_taught_before_edge_from_last_known",
        "has_taught_before_edge_from_any_known",
        "known_points_to_candidate_count",
        "candidate_points_to_known_count",
        "candidate_known_prereq_coverage",
        "candidate_known_successor_overlap",
        "all_shortest_path_from_any_known",
        "taught_shortest_path_from_last_known",
        "taught_reverse_shortest_path_to_last_known",
        "max_semantic_similarity_to_known",
        "semantic_neighbor_count_to_known",
        "candidate_course_occurrence_count",
        "candidate_taught_before_in_degree",
        "candidate_taught_before_out_degree",
        "candidate_taught_before_total_degree",
        "candidate_semantic_degree",
        "candidate_mean_normalized_position",
        "passes_candidate_filter",
        "candidate_filter_reasons",
    ]

    output = inference_rows[selected_cols].copy()
    output["model_score"] = model_scores

    output = apply_hybrid_score(
        output,
        score_mode=args.score_mode,
        direct_successor_bonus=args.direct_successor_bonus,
        semantic_neighbor_bonus=args.semantic_neighbor_bonus,
        prereq_coverage_bonus=args.prereq_coverage_bonus,
        frequent_concept_bonus=args.frequent_concept_bonus,
        one_course_penalty=args.one_course_penalty,
        min_course_occurrence=args.min_course_occurrence,
    )

    output = output.sort_values("rank_score", ascending=False).reset_index(drop=True)
    output["rank"] = range(1, len(output) + 1)

    front_cols = [
        "rank",
        "rank_score",
        "model_score",
        "hybrid_score",
        "candidate_concept_id",
        "candidate_concept_name",
    ]

    output = output[front_cols + [col for col in output.columns if col not in front_cols]]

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
    print(f"  scored candidates: {scored_candidate_count}")
    print(f"  min course count:  {args.min_course_occurrence}")
    print(f"  min position delta:{args.min_position_delta}")
    print(f"  max forward path:  {args.max_forward_path}")
    print(f"  max candidates:    {args.max_candidates}")
    print(f"  score mode:        {args.score_mode}")

    print()
    print("Known concept matching:")
    print(pd.DataFrame(known_matches).to_string(index=False))

    display_cols = [
        "rank",
        "rank_score",
        "model_score",
        "candidate_concept_name",
        "has_taught_before_edge_from_last_known",
        "has_taught_before_edge_from_any_known",
        "taught_shortest_path_from_last_known",
        "candidate_known_prereq_coverage",
        "max_semantic_similarity_to_known",
        "semantic_neighbor_count_to_known",
        "candidate_course_occurrence_count",
        "candidate_taught_before_out_degree",
        "candidate_filter_reasons",
    ]

    print()
    print(f"Top {args.top_k} recommended next concepts:")
    print(output[display_cols].head(args.top_k).to_string(index=False))

    if args.output_csv:
        output_path = resolve_project_path(args.output_csv)
    else:
        safe_topic = re.sub(r"[^a-zA-Z0-9]+", "_", topic_folder).strip("_")
        output_path = resolve_project_path(
            f"data/processed/06_LLM_output/15_recommendation_outputs_full_graph/recommendations_{safe_topic}.csv"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")

    print()
    print(f"Saved recommendations: {output_path}")


if __name__ == "__main__":
    main()
