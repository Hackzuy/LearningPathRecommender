from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


STEP_INDEX_CANDIDATES = [
    "step_index",
    "step_order",
    "ordered_step_index",
    "course_step_index",
    "sequence_index",
    "position",
]


NAME_COL_CANDIDATES = [
    "concept_name",
    "canonical_concept_name",
    "name",
    "label",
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


def safe_float(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 8)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def find_name_column(nodes: pd.DataFrame) -> str | None:
    for col in NAME_COL_CANDIDATES:
        if col in nodes.columns:
            return col
    return None


def find_step_index_column(steps: pd.DataFrame) -> str | None:
    for col in STEP_INDEX_CANDIDATES:
        if col in steps.columns:
            return col
    return None


def relation_mask(edges: pd.DataFrame, relation_name: str) -> pd.Series:
    if "relation_type" not in edges.columns:
        return pd.Series([False] * len(edges), index=edges.index)

    return edges["relation_type"].fillna("").astype(str).str.strip().eq(relation_name)


def valid_edges_for_nodes(edges: pd.DataFrame, node_ids: set[str]) -> pd.DataFrame:
    source = edges["source_concept_id"].astype(str).map(clean_text)
    target = edges["target_concept_id"].astype(str).map(clean_text)

    valid = edges[
        source.isin(node_ids)
        & target.isin(node_ids)
        & source.ne("")
        & target.ne("")
        & source.ne(target)
    ].copy()

    return valid


def build_directed_graph(node_ids: set[str], edges: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(node_ids)

    for _, row in edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))

        if not source or not target or source == target:
            continue

        if source in node_ids and target in node_ids:
            graph.add_edge(source, target)

    return graph


def build_undirected_graph(node_ids: set[str], edges: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(node_ids)

    for _, row in edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))

        if not source or not target or source == target:
            continue

        if source in node_ids and target in node_ids:
            graph.add_edge(source, target)

    return graph


def safe_pagerank(graph: nx.Graph | nx.DiGraph) -> dict[str, float]:
    if graph.number_of_nodes() == 0:
        return {}

    if graph.number_of_edges() == 0:
        n = graph.number_of_nodes()
        return {node: safe_float(1, n) for node in graph.nodes()}

    try:
        return nx.pagerank(graph, alpha=0.85, max_iter=200)
    except Exception:
        n = graph.number_of_nodes()
        return {node: safe_float(1, n) for node in graph.nodes()}


def component_features(graph: nx.Graph) -> tuple[dict[str, int], dict[str, int], set[str]]:
    if graph.number_of_nodes() == 0:
        return {}, {}, set()

    components = list(nx.connected_components(graph))
    components = sorted(components, key=len, reverse=True)

    component_id_by_node: dict[str, int] = {}
    component_size_by_node: dict[str, int] = {}

    largest_component = set(components[0]) if components else set()

    for idx, component in enumerate(components):
        for node in component:
            component_id_by_node[node] = idx
            component_size_by_node[node] = len(component)

    return component_id_by_node, component_size_by_node, largest_component


def prepare_steps(steps: pd.DataFrame) -> pd.DataFrame:
    steps = steps.copy()

    if "course_id" not in steps.columns:
        steps["course_id"] = ""

    if "concept_id" not in steps.columns:
        raise ValueError("ordered_steps.csv must contain concept_id.")

    steps["course_id"] = steps["course_id"].map(clean_text)
    steps["concept_id"] = steps["concept_id"].map(clean_text)
    steps["_original_row_order"] = range(len(steps))

    step_index_col = find_step_index_column(steps)

    if step_index_col:
        numeric_step = pd.to_numeric(steps[step_index_col], errors="coerce")
        steps["_step_sort_key"] = numeric_step.fillna(steps["_original_row_order"])
    else:
        steps["_step_sort_key"] = steps["_original_row_order"]

    steps = steps.sort_values(["course_id", "_step_sort_key", "_original_row_order"]).copy()

    steps["_position_in_course"] = steps.groupby("course_id").cumcount()
    steps["_course_length"] = steps.groupby("course_id")["concept_id"].transform("count")
    steps["_is_first_in_course"] = steps["_position_in_course"].eq(0).astype(int)
    steps["_is_last_in_course"] = (
        steps["_position_in_course"].eq(steps["_course_length"] - 1)
    ).astype(int)

    steps["_normalized_position"] = steps.apply(
        lambda row: safe_float(row["_position_in_course"], max(row["_course_length"] - 1, 1)),
        axis=1,
    )

    return steps


def aggregate_step_features(steps: pd.DataFrame) -> pd.DataFrame:
    if steps.empty:
        return pd.DataFrame(columns=["concept_id"])

    prepared = prepare_steps(steps)

    grouped = prepared.groupby("concept_id", dropna=False)

    features = grouped.agg(
        step_occurrence_count=("concept_id", "count"),
        course_occurrence_count=("course_id", "nunique"),
        mean_position_in_course=("_position_in_course", "mean"),
        min_position_in_course=("_position_in_course", "min"),
        max_position_in_course=("_position_in_course", "max"),
        mean_normalized_position=("_normalized_position", "mean"),
        min_normalized_position=("_normalized_position", "min"),
        max_normalized_position=("_normalized_position", "max"),
        first_step_course_count=("_is_first_in_course", "sum"),
        last_step_course_count=("_is_last_in_course", "sum"),
    ).reset_index()

    numeric_cols = [
        "mean_position_in_course",
        "min_position_in_course",
        "max_position_in_course",
        "mean_normalized_position",
        "min_normalized_position",
        "max_normalized_position",
    ]

    for col in numeric_cols:
        features[col] = features[col].astype(float).round(8)

    return features


def load_validation_summary(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()

    validation = pd.read_csv(path, dtype=str).fillna("")

    if "topic_folder" not in validation.columns:
        return pd.DataFrame()

    return validation


def validation_row_for_topic(validation: pd.DataFrame, topic_folder: str) -> dict[str, Any]:
    if validation.empty or "topic_folder" not in validation.columns:
        return {}

    matches = validation[validation["topic_folder"].astype(str).eq(topic_folder)]

    if matches.empty:
        return {}

    return matches.iloc[0].to_dict()


def compute_topic_features(
    topic_dir: Path,
    validation_row: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    nodes_path = topic_dir / "concept_nodes.csv"
    edges_path = topic_dir / "concept_edges_all.csv"
    steps_path = topic_dir / "ordered_steps.csv"
    summary_path = topic_dir / "topic_graph_summary.json"

    if not nodes_path.exists() or not edges_path.exists():
        return pd.DataFrame(), {
            "topic_folder": topic_dir.name,
            "status": "missing_files",
        }

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    edges = pd.read_csv(edges_path, dtype=str).fillna("")

    if "concept_id" not in nodes.columns:
        return pd.DataFrame(), {
            "topic_folder": topic_dir.name,
            "status": "invalid_nodes_missing_concept_id",
        }

    if "source_concept_id" not in edges.columns or "target_concept_id" not in edges.columns:
        return pd.DataFrame(), {
            "topic_folder": topic_dir.name,
            "status": "invalid_edges_missing_source_or_target",
        }

    if "relation_type" not in edges.columns:
        edges["relation_type"] = ""

    steps = pd.DataFrame()

    if steps_path.exists():
        steps = pd.read_csv(steps_path, dtype=str).fillna("")

    topic_summary = read_json(summary_path)

    topic_id = clean_text(topic_summary.get("topic_id"))
    topic_name = clean_text(topic_summary.get("topic_name")) or topic_dir.name
    root_topic_id = clean_text(topic_summary.get("root_topic_id"))
    root_topic_name = clean_text(topic_summary.get("root_topic_name"))
    parent_topic_id = clean_text(topic_summary.get("parent_topic_id"))
    parent_topic_name = clean_text(topic_summary.get("parent_topic_name"))
    topic_depth = clean_text(topic_summary.get("topic_depth"))
    topic_source = clean_text(topic_summary.get("topic_source"))

    node_ids = set(nodes["concept_id"].astype(str).map(clean_text))
    node_ids.discard("")

    valid_edges = valid_edges_for_nodes(edges, node_ids)
    taught_edges = valid_edges[relation_mask(valid_edges, "taught_before")].copy()
    semantic_edges = valid_edges[relation_mask(valid_edges, "semantic_similarity")].copy()

    all_graph = build_undirected_graph(node_ids, valid_edges)
    taught_directed = build_directed_graph(node_ids, taught_edges)
    taught_undirected = build_undirected_graph(node_ids, taught_edges)
    semantic_graph = build_undirected_graph(node_ids, semantic_edges)

    all_degree = dict(all_graph.degree())
    taught_in_degree = dict(taught_directed.in_degree())
    taught_out_degree = dict(taught_directed.out_degree())
    taught_total_degree = dict(taught_undirected.degree())
    semantic_degree = dict(semantic_graph.degree())

    all_pagerank = safe_pagerank(all_graph)
    taught_pagerank = safe_pagerank(taught_directed)
    semantic_pagerank = safe_pagerank(semantic_graph)

    all_component_id, all_component_size, all_largest_component = component_features(all_graph)
    taught_component_id, taught_component_size, taught_largest_component = component_features(taught_undirected)
    semantic_component_id, semantic_component_size, semantic_largest_component = component_features(semantic_graph)

    name_col = find_name_column(nodes)

    feature_rows: list[dict[str, Any]] = []

    node_name_map = {}

    if name_col:
        node_name_map = dict(zip(nodes["concept_id"].astype(str), nodes[name_col].astype(str)))

    for concept_id in sorted(node_ids):
        in_d = int(taught_in_degree.get(concept_id, 0))
        out_d = int(taught_out_degree.get(concept_id, 0))
        taught_d = int(taught_total_degree.get(concept_id, 0))
        semantic_d = int(semantic_degree.get(concept_id, 0))
        all_d = int(all_degree.get(concept_id, 0))

        feature_rows.append(
            {
                "topic_folder": topic_dir.name,
                "topic_id": topic_id,
                "topic_name": topic_name,
                "root_topic_id": root_topic_id,
                "root_topic_name": root_topic_name,
                "parent_topic_id": parent_topic_id,
                "parent_topic_name": parent_topic_name,
                "topic_depth": topic_depth,
                "topic_source": topic_source,
                "validation_quality": clean_text(validation_row.get("quality")),
                "validation_flags": clean_text(validation_row.get("flags")),
                "concept_id": concept_id,
                "concept_name": clean_text(node_name_map.get(concept_id, "")),
                "all_degree": all_d,
                "taught_before_in_degree": in_d,
                "taught_before_out_degree": out_d,
                "taught_before_total_degree": taught_d,
                "semantic_degree": semantic_d,
                "all_pagerank": round(float(all_pagerank.get(concept_id, 0.0)), 10),
                "taught_before_pagerank": round(float(taught_pagerank.get(concept_id, 0.0)), 10),
                "semantic_pagerank": round(float(semantic_pagerank.get(concept_id, 0.0)), 10),
                "is_taught_before_source": int(in_d == 0 and out_d > 0),
                "is_taught_before_sink": int(out_d == 0 and in_d > 0),
                "is_taught_before_isolated": int(taught_d == 0),
                "is_semantic_isolated": int(semantic_d == 0),
                "all_component_id": int(all_component_id.get(concept_id, -1)),
                "all_component_size": int(all_component_size.get(concept_id, 0)),
                "in_all_largest_component": int(concept_id in all_largest_component),
                "taught_before_component_id": int(taught_component_id.get(concept_id, -1)),
                "taught_before_component_size": int(taught_component_size.get(concept_id, 0)),
                "in_taught_before_largest_component": int(concept_id in taught_largest_component),
                "semantic_component_id": int(semantic_component_id.get(concept_id, -1)),
                "semantic_component_size": int(semantic_component_size.get(concept_id, 0)),
                "in_semantic_largest_component": int(concept_id in semantic_largest_component),
            }
        )

    features = pd.DataFrame(feature_rows)

    step_features = pd.DataFrame()

    if not steps.empty and "concept_id" in steps.columns:
        step_features = aggregate_step_features(steps)
        features = features.merge(step_features, on="concept_id", how="left")

    fill_numeric_cols = [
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

    for col in fill_numeric_cols:
        if col in features.columns:
            features[col] = pd.to_numeric(features[col], errors="coerce").fillna(0)

    topic_feature_summary = {
        "topic_folder": topic_dir.name,
        "topic_id": topic_id,
        "topic_name": topic_name,
        "root_topic_name": root_topic_name,
        "validation_quality": clean_text(validation_row.get("quality")),
        "validation_flags": clean_text(validation_row.get("flags")),
        "node_count": int(len(features)),
        "valid_edge_count": int(len(valid_edges)),
        "taught_before_edge_count": int(len(taught_edges)),
        "semantic_similarity_edge_count": int(len(semantic_edges)),
        "step_feature_rows": int(len(step_features)),
        "status": "ok",
    }

    return features, topic_feature_summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--topic-graphs-dir",
        default="data/processed/06_LLM_output/09_leaf_topic_graphs",
        help="Folder containing one folder per leaf-topic graph.",
    )

    parser.add_argument(
        "--validation-summary-csv",
        default="data/processed/06_LLM_output/10_graph_validation/leaf_topic_graph_validation_summary.csv",
        help="Optional validation summary CSV to attach quality/flags to features.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/11_graph_features",
        help="Folder where graph feature files will be saved.",
    )

    args = parser.parse_args()

    topic_graphs_dir = resolve_project_path(args.topic_graphs_dir)
    validation_path = resolve_project_path(args.validation_summary_csv)
    output_dir = resolve_project_path(args.output_dir)

    if not topic_graphs_dir.exists():
        raise FileNotFoundError(f"Missing topic graphs directory: {topic_graphs_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    validation = load_validation_summary(validation_path)

    all_feature_frames: list[pd.DataFrame] = []
    topic_summaries: list[dict[str, Any]] = []

    topic_dirs = [path for path in topic_graphs_dir.iterdir() if path.is_dir()]

    for topic_dir in sorted(topic_dirs):
        validation_row = validation_row_for_topic(validation, topic_dir.name)

        features, topic_summary = compute_topic_features(
            topic_dir=topic_dir,
            validation_row=validation_row,
        )

        topic_summaries.append(topic_summary)

        if not features.empty:
            all_feature_frames.append(features)

    if all_feature_frames:
        all_features = pd.concat(all_feature_frames, ignore_index=True)
    else:
        all_features = pd.DataFrame()

    topic_summary_df = pd.DataFrame(topic_summaries)

    features_path = output_dir / "concept_graph_features.csv"
    topic_summary_path = output_dir / "topic_graph_feature_summary.csv"
    build_summary_path = output_dir / "graph_features_build_summary.json"

    all_features.to_csv(features_path, index=False, encoding="utf-8-sig")
    topic_summary_df.to_csv(topic_summary_path, index=False, encoding="utf-8-sig")

    build_summary = {
        "topic_graphs_dir": str(topic_graphs_dir),
        "validation_summary_csv": str(validation_path),
        "output_dir": str(output_dir),
        "topic_graph_count": int(len(topic_dirs)),
        "feature_rows": int(len(all_features)),
        "features_csv": str(features_path),
        "topic_summary_csv": str(topic_summary_path),
    }

    if not topic_summary_df.empty and "validation_quality" in topic_summary_df.columns:
        build_summary["quality_counts"] = topic_summary_df["validation_quality"].value_counts(dropna=False).to_dict()

    build_summary_path.write_text(
        json.dumps(build_summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(build_summary, indent=2))
    print()

    if not all_features.empty:
        print("Feature columns:")
        print("\n".join(all_features.columns.tolist()))
        print()
        print("Sample:")
        sample_cols = [
            "topic_name",
            "concept_name",
            "all_degree",
            "taught_before_in_degree",
            "taught_before_out_degree",
            "semantic_degree",
            "all_pagerank",
            "course_occurrence_count",
            "mean_normalized_position",
        ]
        sample_cols = [col for col in sample_cols if col in all_features.columns]
        print(all_features[sample_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
