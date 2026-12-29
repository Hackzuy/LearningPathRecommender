from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

STEP_INDEX_CANDIDATES = [
    "step_index", "step_order", "ordered_step_index", "course_step_index",
    "sequence_index", "position", "step_number", "order", "index",
]

NAME_COL_CANDIDATES = ["concept_name", "canonical_concept_name", "name", "label"]
SEMANTIC_SCORE_CANDIDATES = ["similarity_score", "semantic_similarity", "cosine_similarity", "score", "weight"]

CANDIDATE_BASE_FEATURE_COLUMNS = [
    "all_degree", "taught_before_in_degree", "taught_before_out_degree",
    "taught_before_total_degree", "semantic_degree", "all_pagerank",
    "taught_before_pagerank", "semantic_pagerank", "is_taught_before_source",
    "is_taught_before_sink", "is_taught_before_isolated", "is_semantic_isolated",
    "all_component_size", "in_all_largest_component", "taught_before_component_size",
    "in_taught_before_largest_component", "semantic_component_size",
    "in_semantic_largest_component", "step_occurrence_count", "course_occurrence_count",
    "mean_position_in_course", "min_position_in_course", "max_position_in_course",
    "mean_normalized_position", "min_normalized_position", "max_normalized_position",
    "first_step_course_count", "last_step_course_count",
]


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(value)).strip()


def safe_float(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 8)


def safe_mean(values: list[float]) -> float:
    values = [float(v) for v in values if v is not None]
    return round(sum(values) / len(values), 8) if values else 0.0


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def find_name_column(df: pd.DataFrame) -> str | None:
    for col in NAME_COL_CANDIDATES:
        if col in df.columns:
            return col
    return None


def find_step_index_column(steps: pd.DataFrame) -> str | None:
    for col in STEP_INDEX_CANDIDATES:
        if col in steps.columns:
            return col
    return None


def find_semantic_score_column(edges: pd.DataFrame) -> str | None:
    for col in SEMANTIC_SCORE_CANDIDATES:
        if col in edges.columns:
            return col
    return None


def relation_mask(edges: pd.DataFrame, relation_name: str) -> pd.Series:
    if "relation_type" not in edges.columns:
        return pd.Series([False] * len(edges), index=edges.index)
    return edges["relation_type"].fillna("").astype(str).str.strip().eq(relation_name)


def valid_edges_for_nodes(edges: pd.DataFrame, node_ids: set[str]) -> pd.DataFrame:
    source = edges["source_concept_id"].astype(str).map(clean_text)
    target = edges["target_concept_id"].astype(str).map(clean_text)
    return edges[
        source.isin(node_ids)
        & target.isin(node_ids)
        & source.ne("")
        & target.ne("")
        & source.ne(target)
    ].copy()


def prepare_steps(steps: pd.DataFrame) -> pd.DataFrame:
    steps = steps.copy()
    if "course_id" not in steps.columns or "concept_id" not in steps.columns:
        raise ValueError("ordered_steps.csv must contain course_id and concept_id.")

    steps["course_id"] = steps["course_id"].map(clean_text)
    steps["concept_id"] = steps["concept_id"].map(clean_text)
    steps = steps[steps["course_id"].ne("") & steps["concept_id"].ne("")].copy()
    steps["_original_row_order"] = range(len(steps))

    step_index_col = find_step_index_column(steps)
    if step_index_col:
        numeric_step = pd.to_numeric(steps[step_index_col], errors="coerce")
        steps["_step_sort_key"] = numeric_step.fillna(steps["_original_row_order"])
    else:
        steps["_step_sort_key"] = steps["_original_row_order"]

    return steps.sort_values(["course_id", "_step_sort_key", "_original_row_order"]).copy()


def collapse_consecutive_duplicates(sequence: list[str]) -> list[str]:
    collapsed: list[str] = []
    for item in sequence:
        if item and (not collapsed or collapsed[-1] != item):
            collapsed.append(item)
    return collapsed


def build_course_sequences(steps: pd.DataFrame) -> dict[str, list[str]]:
    prepared = prepare_steps(steps)
    course_sequences: dict[str, list[str]] = {}
    for course_id, group in prepared.groupby("course_id", sort=False):
        sequence = collapse_consecutive_duplicates(group["concept_id"].astype(str).map(clean_text).tolist())
        if len(sequence) >= 2:
            course_sequences[course_id] = sequence
    return course_sequences


def build_directed_graph(node_ids: set[str], edges: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(node_ids)
    for _, row in edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))
        if source in node_ids and target in node_ids and source != target:
            graph.add_edge(source, target)
    return graph


def build_undirected_graph(node_ids: set[str], edges: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(node_ids)
    for _, row in edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))
        if source in node_ids and target in node_ids and source != target:
            graph.add_edge(source, target)
    return graph


def build_edge_sets(taught_edges: pd.DataFrame) -> tuple[set[tuple[str, str]], dict[str, set[str]], dict[str, set[str]]]:
    directed_edges: set[tuple[str, str]] = set()
    successors: dict[str, set[str]] = {}
    predecessors: dict[str, set[str]] = {}
    for _, row in taught_edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))
        if source and target and source != target:
            directed_edges.add((source, target))
            successors.setdefault(source, set()).add(target)
            predecessors.setdefault(target, set()).add(source)
    return directed_edges, successors, predecessors


def build_semantic_score_map(semantic_edges: pd.DataFrame) -> tuple[dict[tuple[str, str], float], dict[str, set[str]]]:
    score_col = find_semantic_score_column(semantic_edges)
    score_map: dict[tuple[str, str], float] = {}
    neighbors: dict[str, set[str]] = {}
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
        neighbors.setdefault(source, set()).add(target)
        neighbors.setdefault(target, set()).add(source)
    return score_map, neighbors


def get_semantic_score(source: str, target: str, score_map: dict[tuple[str, str], float]) -> float:
    if not source or not target or source == target:
        return 0.0
    return float(score_map.get(tuple(sorted([source, target])), 0.0))


def shortest_path_length_or_minus_one(lengths: dict[str, int], candidate: str) -> int:
    return int(lengths[candidate]) if candidate in lengths else -1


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


def concept_name(name_map: dict[str, str], concept_id: str) -> str:
    return clean_text(name_map.get(concept_id, ""))


def choose_negative_candidates(
    candidate_pool: set[str],
    known_set: set[str],
    positive: str,
    hard_pool: set[str],
    rng: random.Random,
    max_negatives: int,
) -> list[str]:
    available = list(candidate_pool - known_set - {positive})
    if not available:
        return []

    hard_available = sorted((hard_pool & set(available)) - {positive})
    easy_available = sorted(set(available) - set(hard_available))
    rng.shuffle(hard_available)
    rng.shuffle(easy_available)

    hard_target = max_negatives // 2
    selected = hard_available[:hard_target]
    if len(selected) < max_negatives:
        selected += easy_available[: max_negatives - len(selected)]
    if len(selected) < max_negatives:
        remaining = [x for x in hard_available[hard_target:] if x not in set(selected)]
        selected += remaining[: max_negatives - len(selected)]
    return selected[:max_negatives]


def compute_relative_features(
    candidate: str,
    known_sequence: list[str],
    feature_map: dict[str, dict[str, Any]],
    taught_edge_set: set[tuple[str, str]],
    successors: dict[str, set[str]],
    predecessors: dict[str, set[str]],
    semantic_score_map: dict[tuple[str, str], float],
    all_lengths_from_known: dict[str, int],
    taught_lengths_from_last: dict[str, int],
    taught_reverse_lengths_to_last: dict[str, int],
) -> dict[str, Any]:
    known_set = set(known_sequence)
    last_known = known_sequence[-1]

    semantic_scores = [get_semantic_score(known, candidate, semantic_score_map) for known in known_sequence]
    semantic_positive_scores = [score for score in semantic_scores if score > 0]

    known_positions = [feature_value(feature_map, known, "mean_normalized_position") for known in known_sequence]
    known_mean_position = safe_mean(known_positions)
    last_known_position = feature_value(feature_map, last_known, "mean_normalized_position")
    candidate_position = feature_value(feature_map, candidate, "mean_normalized_position")

    known_points_to_candidate = sum(1 for known in known_set if (known, candidate) in taught_edge_set)
    candidate_points_to_known = sum(1 for known in known_set if (candidate, known) in taught_edge_set)

    candidate_predecessors = predecessors.get(candidate, set())
    candidate_successors = successors.get(candidate, set())

    return {
        "known_count": int(len(known_sequence)),
        "known_unique_count": int(len(known_set)),
        "known_mean_normalized_position": known_mean_position,
        "last_known_mean_normalized_position": round(float(last_known_position), 8),
        "candidate_minus_known_mean_position": round(float(candidate_position - known_mean_position), 8),
        "candidate_minus_last_known_position": round(float(candidate_position - last_known_position), 8),
        "has_taught_before_edge_from_last_known": int((last_known, candidate) in taught_edge_set),
        "has_taught_before_edge_from_any_known": int(known_points_to_candidate > 0),
        "has_taught_before_edge_to_any_known": int(candidate_points_to_known > 0),
        "known_points_to_candidate_count": int(known_points_to_candidate),
        "candidate_points_to_known_count": int(candidate_points_to_known),
        "candidate_known_prereq_coverage": safe_float(len(candidate_predecessors & known_set), len(candidate_predecessors)),
        "candidate_known_successor_overlap": int(len(candidate_successors & known_set)),
        "max_semantic_similarity_to_known": round(max(semantic_scores, default=0.0), 8),
        "mean_semantic_similarity_to_known": safe_mean(semantic_scores),
        "mean_positive_semantic_similarity_to_known": safe_mean(semantic_positive_scores),
        "semantic_neighbor_count_to_known": int(sum(1 for score in semantic_scores if score > 0)),
        "all_shortest_path_from_any_known": shortest_path_length_or_minus_one(all_lengths_from_known, candidate),
        "taught_shortest_path_from_last_known": shortest_path_length_or_minus_one(taught_lengths_from_last, candidate),
        "taught_reverse_shortest_path_to_last_known": shortest_path_length_or_minus_one(taught_reverse_lengths_to_last, candidate),
    }


def build_topic_training_rows(topic_dir: Path, topic_features: pd.DataFrame, max_negatives: int, max_prefixes_per_course: int, rng: random.Random):
    nodes_path = topic_dir / "concept_nodes.csv"
    edges_path = topic_dir / "concept_edges_all.csv"
    steps_path = topic_dir / "ordered_steps.csv"
    summary_path = topic_dir / "topic_graph_summary.json"

    if not nodes_path.exists() or not edges_path.exists() or not steps_path.exists():
        return [], [], {"topic_folder": topic_dir.name, "status": "missing_required_files", "training_queries": 0, "training_rows": 0}

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    edges = pd.read_csv(edges_path, dtype=str).fillna("")
    steps = pd.read_csv(steps_path, dtype=str).fillna("")

    if "concept_id" not in nodes.columns:
        return [], [], {"topic_folder": topic_dir.name, "status": "missing_concept_id_in_nodes", "training_queries": 0, "training_rows": 0}
    if "source_concept_id" not in edges.columns or "target_concept_id" not in edges.columns:
        return [], [], {"topic_folder": topic_dir.name, "status": "missing_edge_columns", "training_queries": 0, "training_rows": 0}
    if "course_id" not in steps.columns or "concept_id" not in steps.columns:
        return [], [], {"topic_folder": topic_dir.name, "status": "missing_course_or_concept_in_steps", "training_queries": 0, "training_rows": 0}

    if "relation_type" not in edges.columns:
        edges["relation_type"] = ""

    topic_summary = read_json(summary_path)
    topic_id = clean_text(topic_summary.get("topic_id"))
    topic_name = clean_text(topic_summary.get("topic_name")) or topic_dir.name
    root_topic_name = clean_text(topic_summary.get("root_topic_name"))

    node_ids = set(nodes["concept_id"].astype(str).map(clean_text))
    node_ids.discard("")

    valid_edges = valid_edges_for_nodes(edges, node_ids)
    taught_edges = valid_edges[relation_mask(valid_edges, "taught_before")].copy()
    semantic_edges = valid_edges[relation_mask(valid_edges, "semantic_similarity")].copy()

    taught_directed = build_directed_graph(node_ids, taught_edges)
    taught_reverse = taught_directed.reverse(copy=False)
    all_graph = build_undirected_graph(node_ids, valid_edges)

    taught_edge_set, successors, predecessors = build_edge_sets(taught_edges)
    semantic_score_map, semantic_neighbors = build_semantic_score_map(semantic_edges)
    course_sequences = build_course_sequences(steps)

    candidate_pool = set(topic_features["concept_id"].astype(str).map(clean_text)) & node_ids
    if not candidate_pool:
        return [], [], {"topic_folder": topic_dir.name, "topic_id": topic_id, "topic_name": topic_name, "status": "empty_candidate_pool", "training_queries": 0, "training_rows": 0}

    name_map: dict[str, str] = {}
    name_col_nodes = find_name_column(nodes)
    if name_col_nodes:
        name_map.update(dict(zip(nodes["concept_id"].astype(str), nodes[name_col_nodes].astype(str))))
    if "concept_name" in topic_features.columns:
        name_map.update(dict(zip(topic_features["concept_id"].astype(str), topic_features["concept_name"].astype(str))))

    feature_map = topic_features.set_index("concept_id").to_dict(orient="index")
    topic_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    local_query_index = 0
    skipped_already_known_positive = 0
    skipped_no_negatives = 0

    for course_id, sequence in course_sequences.items():
        valid_sequence = [concept for concept in sequence if concept in candidate_pool]
        if len(valid_sequence) < 2:
            continue

        prefix_indices = list(range(len(valid_sequence) - 1))
        if max_prefixes_per_course > 0 and len(prefix_indices) > max_prefixes_per_course:
            prefix_indices = prefix_indices[:max_prefixes_per_course]

        for i in prefix_indices:
            known_sequence = valid_sequence[: i + 1]
            positive = valid_sequence[i + 1]
            known_set = set(known_sequence)

            if positive in known_set:
                skipped_already_known_positive += 1
                continue

            hard_pool: set[str] = set()
            for known in known_set:
                hard_pool.update(successors.get(known, set()))
                hard_pool.update(semantic_neighbors.get(known, set()))

            negatives = choose_negative_candidates(candidate_pool, known_set, positive, hard_pool, rng, max_negatives)
            if not negatives:
                skipped_no_negatives += 1
                continue

            local_query_index += 1
            query_id = f"{topic_dir.name}__{course_id}__{i}"
            candidates = [positive] + negatives
            last_known = known_sequence[-1]

            try:
                all_lengths_from_known = nx.multi_source_dijkstra_path_length(all_graph, list(known_set), cutoff=4)
            except Exception:
                all_lengths_from_known = {}
            try:
                taught_lengths_from_last = nx.single_source_shortest_path_length(taught_directed, last_known, cutoff=4)
            except Exception:
                taught_lengths_from_last = {}
            try:
                taught_reverse_lengths_to_last = nx.single_source_shortest_path_length(taught_reverse, last_known, cutoff=4)
            except Exception:
                taught_reverse_lengths_to_last = {}

            known_names = [concept_name(name_map, concept_id) for concept_id in known_sequence]

            for candidate in candidates:
                row = {
                    "query_id": query_id,
                    "query_group_index_in_topic": local_query_index,
                    "topic_folder": topic_dir.name,
                    "topic_id": topic_id,
                    "topic_name": topic_name,
                    "root_topic_name": root_topic_name,
                    "course_id": course_id,
                    "prefix_index": int(i),
                    "prefix_len": int(len(known_sequence)),
                    "known_concept_ids": " | ".join(known_sequence),
                    "known_concept_names": " | ".join(known_names),
                    "last_known_concept_id": last_known,
                    "last_known_concept_name": concept_name(name_map, last_known),
                    "positive_concept_id": positive,
                    "positive_concept_name": concept_name(name_map, positive),
                    "candidate_concept_id": candidate,
                    "candidate_concept_name": concept_name(name_map, candidate),
                    "label": int(candidate == positive),
                    "candidate_pool_size": int(len(candidate_pool)),
                }

                row.update(compute_relative_features(
                    candidate, known_sequence, feature_map, taught_edge_set, successors, predecessors,
                    semantic_score_map, all_lengths_from_known, taught_lengths_from_last, taught_reverse_lengths_to_last,
                ))

                for col in CANDIDATE_BASE_FEATURE_COLUMNS:
                    row[f"candidate_{col}"] = feature_value(feature_map, candidate, col) if col in topic_features.columns else 0.0

                topic_rows.append(row)

            group_rows.append({
                "query_id": query_id,
                "topic_folder": topic_dir.name,
                "topic_id": topic_id,
                "topic_name": topic_name,
                "course_id": course_id,
                "prefix_index": int(i),
                "prefix_len": int(len(known_sequence)),
                "group_size": int(len(candidates)),
                "positive_count": 1,
                "negative_count": int(len(negatives)),
            })

    summary = {
        "topic_folder": topic_dir.name,
        "topic_id": topic_id,
        "topic_name": topic_name,
        "root_topic_name": root_topic_name,
        "status": "ok",
        "course_sequence_count": int(len(course_sequences)),
        "candidate_pool_size": int(len(candidate_pool)),
        "training_queries": int(len(group_rows)),
        "training_rows": int(len(topic_rows)),
        "skipped_already_known_positive": int(skipped_already_known_positive),
        "skipped_no_negatives": int(skipped_no_negatives),
    }
    return topic_rows, group_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic-graphs-dir", default="data/processed/06_LLM_output/09_leaf_topic_graphs")
    parser.add_argument("--concept-features-csv", default="data/processed/06_LLM_output/11_graph_features/concept_graph_features.csv")
    parser.add_argument("--output-dir", default="data/processed/06_LLM_output/12_next_concept_training_data")
    parser.add_argument("--max-negatives", type=int, default=30)
    parser.add_argument("--max-prefixes-per-course", type=int, default=60)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--include-weak", action="store_true")
    args = parser.parse_args()

    topic_graphs_dir = resolve_project_path(args.topic_graphs_dir)
    features_path = resolve_project_path(args.concept_features_csv)
    output_dir = resolve_project_path(args.output_dir)

    if not topic_graphs_dir.exists():
        raise FileNotFoundError(f"Missing topic graphs directory: {topic_graphs_dir}")
    if not features_path.exists():
        raise FileNotFoundError(f"Missing concept features CSV: {features_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.random_seed)

    concept_features = pd.read_csv(features_path, dtype=str).fillna("")
    concept_features["concept_id"] = concept_features["concept_id"].astype(str).map(clean_text)

    if "topic_folder" not in concept_features.columns:
        raise ValueError("concept_graph_features.csv must contain topic_folder.")

    if not args.include_weak and "validation_quality" in concept_features.columns:
        concept_features = concept_features[~concept_features["validation_quality"].astype(str).str.strip().eq("weak")].copy()

    topic_dirs = [path for path in topic_graphs_dir.iterdir() if path.is_dir()]
    all_rows: list[dict[str, Any]] = []
    all_group_rows: list[dict[str, Any]] = []
    topic_summaries: list[dict[str, Any]] = []

    for topic_dir in sorted(topic_dirs):
        topic_features = concept_features[concept_features["topic_folder"].astype(str).eq(topic_dir.name)].copy()
        if topic_features.empty:
            topic_summaries.append({"topic_folder": topic_dir.name, "status": "no_concept_features", "training_queries": 0, "training_rows": 0})
            continue

        topic_rows, group_rows, summary = build_topic_training_rows(topic_dir, topic_features, args.max_negatives, args.max_prefixes_per_course, rng)
        all_rows.extend(topic_rows)
        all_group_rows.extend(group_rows)
        topic_summaries.append(summary)

    dataset = pd.DataFrame(all_rows)
    groups = pd.DataFrame(all_group_rows)
    topic_summary_df = pd.DataFrame(topic_summaries)

    if not dataset.empty:
        dataset = dataset.sort_values(["query_id", "label"], ascending=[True, False]).reset_index(drop=True)
    if not groups.empty:
        groups = groups.sort_values(["query_id"]).reset_index(drop=True)

    dataset_path = output_dir / "next_concept_ranking_dataset.csv"
    groups_path = output_dir / "next_concept_ranking_groups.csv"
    topic_summary_path = output_dir / "next_concept_training_topic_summary.csv"
    feature_columns_path = output_dir / "next_concept_feature_columns.json"
    build_summary_path = output_dir / "next_concept_training_build_summary.json"

    dataset.to_csv(dataset_path, index=False, encoding="utf-8-sig")
    groups.to_csv(groups_path, index=False, encoding="utf-8-sig")
    topic_summary_df.to_csv(topic_summary_path, index=False, encoding="utf-8-sig")

    excluded = {
        "query_id", "topic_folder", "topic_id", "topic_name", "root_topic_name", "course_id",
        "known_concept_ids", "known_concept_names", "last_known_concept_id", "last_known_concept_name",
        "positive_concept_id", "positive_concept_name", "candidate_concept_id", "candidate_concept_name", "label",
    }
    feature_columns = []
    if not dataset.empty:
        for col in dataset.columns:
            if col in excluded:
                continue
            if col.endswith("_name") or col.endswith("_id"):
                continue
            feature_columns.append(col)

    feature_columns_path.write_text(json.dumps({
        "label_column": "label",
        "group_column": "query_id",
        "feature_columns": feature_columns,
    }, indent=2), encoding="utf-8")

    build_summary = {
        "topic_graphs_dir": str(topic_graphs_dir),
        "concept_features_csv": str(features_path),
        "output_dir": str(output_dir),
        "max_negatives": int(args.max_negatives),
        "max_prefixes_per_course": int(args.max_prefixes_per_course),
        "random_seed": int(args.random_seed),
        "include_weak": bool(args.include_weak),
        "topic_graph_count": int(len(topic_dirs)),
        "training_queries": int(len(groups)),
        "training_rows": int(len(dataset)),
        "positive_rows": int(dataset["label"].sum()) if not dataset.empty else 0,
        "negative_rows": int((dataset["label"].eq(0)).sum()) if not dataset.empty else 0,
        "dataset_csv": str(dataset_path),
        "groups_csv": str(groups_path),
        "topic_summary_csv": str(topic_summary_path),
        "feature_columns_json": str(feature_columns_path),
    }
    if not topic_summary_df.empty and "status" in topic_summary_df.columns:
        build_summary["topic_status_counts"] = topic_summary_df["status"].value_counts(dropna=False).to_dict()

    build_summary_path.write_text(json.dumps(build_summary, indent=2), encoding="utf-8")

    print(json.dumps(build_summary, indent=2))
    print()
    if not dataset.empty:
        print("Dataset sample:")
        sample_cols = [
            "query_id", "topic_name", "course_id", "prefix_len", "last_known_concept_name",
            "candidate_concept_name", "label", "has_taught_before_edge_from_last_known",
            "max_semantic_similarity_to_known", "candidate_taught_before_in_degree",
            "candidate_taught_before_out_degree", "candidate_mean_normalized_position",
        ]
        sample_cols = [col for col in sample_cols if col in dataset.columns]
        print(dataset[sample_cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
