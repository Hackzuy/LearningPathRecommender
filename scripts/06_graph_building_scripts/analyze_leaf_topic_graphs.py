from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import networkx as nx


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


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
    return round(float(numerator) / float(denominator), 6)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_name_column(nodes: pd.DataFrame) -> str | None:
    for col in ["concept_name", "canonical_concept_name", "name", "label"]:
        if col in nodes.columns:
            return col
    return None


def relation_mask(edges: pd.DataFrame, relation_name: str) -> pd.Series:
    if "relation_type" not in edges.columns:
        return pd.Series([False] * len(edges), index=edges.index)
    return edges["relation_type"].fillna("").astype(str).str.strip().eq(relation_name)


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


def compute_graph_stats(topic_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    nodes_path = topic_dir / "concept_nodes.csv"
    edges_path = topic_dir / "concept_edges_all.csv"
    steps_path = topic_dir / "ordered_steps.csv"
    summary_path = topic_dir / "topic_graph_summary.json"

    topic_summary = read_json(summary_path)

    base = {
        "topic_dir": str(topic_dir),
        "topic_folder": topic_dir.name,
        "topic_id": clean_text(topic_summary.get("topic_id")),
        "topic_name": clean_text(topic_summary.get("topic_name")) or topic_dir.name,
        "root_topic_id": clean_text(topic_summary.get("root_topic_id")),
        "root_topic_name": clean_text(topic_summary.get("root_topic_name")),
        "parent_topic_id": clean_text(topic_summary.get("parent_topic_id")),
        "parent_topic_name": clean_text(topic_summary.get("parent_topic_name")),
        "topic_source": clean_text(topic_summary.get("topic_source")),
    }

    if not nodes_path.exists() or not edges_path.exists():
        return {
            **base,
            "status": "missing_files",
            "missing_nodes_file": int(not nodes_path.exists()),
            "missing_edges_file": int(not edges_path.exists()),
        }, []

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    edges = pd.read_csv(edges_path, dtype=str).fillna("")

    if "concept_id" not in nodes.columns:
        return {**base, "status": "invalid_nodes_file", "issue": "concept_nodes.csv missing concept_id"}, []

    if "source_concept_id" not in edges.columns or "target_concept_id" not in edges.columns:
        return {**base, "status": "invalid_edges_file", "issue": "concept_edges_all.csv missing source/target"}, []

    if "relation_type" not in edges.columns:
        edges["relation_type"] = ""

    node_ids = set(nodes["concept_id"].astype(str).map(clean_text))
    node_ids.discard("")

    edge_source_ids = edges["source_concept_id"].astype(str).map(clean_text)
    edge_target_ids = edges["target_concept_id"].astype(str).map(clean_text)

    valid_edges = edges[
        edge_source_ids.isin(node_ids)
        & edge_target_ids.isin(node_ids)
        & ~edge_source_ids.eq("")
        & ~edge_target_ids.eq("")
        & ~edge_source_ids.eq(edge_target_ids)
    ].copy()

    invalid_edges = edges.loc[~edges.index.isin(valid_edges.index)].copy()

    taught_edges = valid_edges[relation_mask(valid_edges, "taught_before")].copy()
    semantic_edges = valid_edges[relation_mask(valid_edges, "semantic_similarity")].copy()

    all_graph = build_undirected_graph(node_ids, valid_edges)
    taught_directed = build_directed_graph(node_ids, taught_edges)
    taught_undirected = build_undirected_graph(node_ids, taught_edges)
    semantic_graph = build_undirected_graph(node_ids, semantic_edges)

    components = list(nx.connected_components(all_graph))
    taught_components = list(nx.connected_components(taught_undirected))
    semantic_components = list(nx.connected_components(semantic_graph))

    largest_component_size = max((len(c) for c in components), default=0)
    taught_largest_component_size = max((len(c) for c in taught_components), default=0)
    semantic_largest_component_size = max((len(c) for c in semantic_components), default=0)

    isolated_nodes = list(nx.isolates(all_graph))
    taught_isolated_nodes = list(nx.isolates(taught_undirected))
    semantic_isolated_nodes = list(nx.isolates(semantic_graph))

    taught_in_degrees = dict(taught_directed.in_degree())
    taught_out_degrees = dict(taught_directed.out_degree())
    all_degrees = dict(all_graph.degree())
    semantic_degrees = dict(semantic_graph.degree())

    source_nodes = [
        node for node in node_ids
        if taught_in_degrees.get(node, 0) == 0 and taught_out_degrees.get(node, 0) > 0
    ]
    sink_nodes = [
        node for node in node_ids
        if taught_out_degrees.get(node, 0) == 0 and taught_in_degrees.get(node, 0) > 0
    ]

    taught_has_cycle = 0
    if len(taught_edges) > 0:
        taught_has_cycle = int(not nx.is_directed_acyclic_graph(taught_directed))

    step_count = 0
    course_count = 0

    if steps_path.exists():
        steps = pd.read_csv(steps_path, dtype=str).fillna("")
        step_count = len(steps)
        if "course_id" in steps.columns:
            course_count = int(steps["course_id"].nunique())

    node_count = len(node_ids)
    edge_count = len(valid_edges)
    taught_before_edges = len(taught_edges)
    semantic_similarity_edges = len(semantic_edges)

    duplicate_name_count = 0
    name_col = get_name_column(nodes)

    if name_col:
        clean_names = nodes[name_col].map(lambda x: clean_text(x).lower()).replace("", pd.NA).dropna()
        duplicate_name_count = int(clean_names.duplicated().sum())

    isolated_ratio = safe_float(len(isolated_nodes), node_count)
    largest_component_ratio = safe_float(largest_component_size, node_count)
    taught_largest_component_ratio = safe_float(taught_largest_component_size, node_count)
    semantic_largest_component_ratio = safe_float(semantic_largest_component_size, node_count)

    flags: list[str] = []

    if node_count < 20:
        flags.append("too_few_nodes")
    if taught_before_edges == 0:
        flags.append("no_taught_before_edges")
    if semantic_similarity_edges == 0:
        flags.append("no_semantic_similarity_edges")
    if isolated_ratio > 0.25:
        flags.append("many_isolated_nodes")
    if largest_component_ratio < 0.50 and node_count >= 20:
        flags.append("fragmented_graph")
    if len(invalid_edges) > 0:
        flags.append("invalid_edges")
    if taught_has_cycle:
        flags.append("taught_before_cycles")
    if duplicate_name_count > 0:
        flags.append("duplicate_concept_names")

    quality = "usable"
    if "too_few_nodes" in flags or "no_taught_before_edges" in flags:
        quality = "weak"
    elif "fragmented_graph" in flags or "many_isolated_nodes" in flags or "taught_before_cycles" in flags:
        quality = "review"

    row = {
        **base,
        "status": "ok",
        "quality": quality,
        "flags": " | ".join(flags),
        "course_count": course_count,
        "step_count": step_count,
        "node_count": node_count,
        "edge_count": edge_count,
        "taught_before_edges": taught_before_edges,
        "semantic_similarity_edges": semantic_similarity_edges,
        "invalid_edge_count": int(len(invalid_edges)),
        "duplicate_concept_name_count": duplicate_name_count,
        "connected_components": int(len(components)),
        "largest_component_size": int(largest_component_size),
        "largest_component_ratio": largest_component_ratio,
        "isolated_nodes": int(len(isolated_nodes)),
        "isolated_ratio": isolated_ratio,
        "taught_before_components": int(len(taught_components)),
        "taught_before_largest_component_size": int(taught_largest_component_size),
        "taught_before_largest_component_ratio": taught_largest_component_ratio,
        "taught_before_isolated_nodes": int(len(taught_isolated_nodes)),
        "taught_before_source_nodes": int(len(source_nodes)),
        "taught_before_sink_nodes": int(len(sink_nodes)),
        "taught_before_has_cycle": taught_has_cycle,
        "semantic_components": int(len(semantic_components)),
        "semantic_largest_component_size": int(semantic_largest_component_size),
        "semantic_largest_component_ratio": semantic_largest_component_ratio,
        "semantic_isolated_nodes": int(len(semantic_isolated_nodes)),
    }

    hub_rows: list[dict[str, Any]] = []
    name_map = {}

    if name_col:
        name_map = dict(zip(nodes["concept_id"].astype(str), nodes[name_col].astype(str)))

    for concept_id, all_degree in sorted(all_degrees.items(), key=lambda x: (-x[1], x[0]))[:30]:
        hub_rows.append(
            {
                "topic_id": row["topic_id"],
                "topic_name": row["topic_name"],
                "root_topic_name": row["root_topic_name"],
                "concept_id": concept_id,
                "concept_name": clean_text(name_map.get(concept_id, "")),
                "all_degree": int(all_degree),
                "taught_before_in_degree": int(taught_in_degrees.get(concept_id, 0)),
                "taught_before_out_degree": int(taught_out_degrees.get(concept_id, 0)),
                "semantic_degree": int(semantic_degrees.get(concept_id, 0)),
            }
        )

    return row, hub_rows


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--topic-graphs-dir",
        default="data/processed/06_LLM_output/09_leaf_topic_graphs",
        help="Folder containing one folder per leaf topic graph.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/10_graph_validation",
        help="Folder where validation reports will be saved.",
    )

    args = parser.parse_args()

    topic_graphs_dir = resolve_project_path(args.topic_graphs_dir)
    output_dir = resolve_project_path(args.output_dir)

    if not topic_graphs_dir.exists():
        raise FileNotFoundError(f"Missing topic graphs directory: {topic_graphs_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    topic_dirs = [path for path in topic_graphs_dir.iterdir() if path.is_dir()]

    summary_rows: list[dict[str, Any]] = []
    hub_rows: list[dict[str, Any]] = []

    for topic_dir in sorted(topic_dirs):
        row, hubs = compute_graph_stats(topic_dir)
        summary_rows.append(row)
        hub_rows.extend(hubs)

    summary = pd.DataFrame(summary_rows)

    if not summary.empty:
        sort_cols = [col for col in ["quality", "node_count", "edge_count"] if col in summary.columns]
        ascending = [True, False, False][:len(sort_cols)]
        summary = summary.sort_values(sort_cols, ascending=ascending)

    hubs = pd.DataFrame(hub_rows)

    summary_path = output_dir / "leaf_topic_graph_validation_summary.csv"
    hubs_path = output_dir / "leaf_topic_graph_top_hubs.csv"
    build_summary_path = output_dir / "graph_validation_build_summary.json"

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    hubs.to_csv(hubs_path, index=False, encoding="utf-8-sig")

    build_summary = {
        "topic_graphs_dir": str(topic_graphs_dir),
        "output_dir": str(output_dir),
        "topic_graph_count": int(len(topic_dirs)),
        "summary_csv": str(summary_path),
        "hubs_csv": str(hubs_path),
    }

    if not summary.empty and "quality" in summary.columns:
        build_summary["quality_counts"] = summary["quality"].value_counts(dropna=False).to_dict()

    if not summary.empty and "flags" in summary.columns:
        flag_counts: dict[str, int] = {}
        for flags in summary["flags"].fillna("").astype(str):
            for flag in [x.strip() for x in flags.split("|") if x.strip()]:
                flag_counts[flag] = flag_counts.get(flag, 0) + 1
        build_summary["flag_counts"] = flag_counts

    build_summary_path.write_text(json.dumps(build_summary, indent=2), encoding="utf-8")

    print(json.dumps(build_summary, indent=2))
    print()

    if not summary.empty:
        print("Top usable graphs:")
        usable = summary[summary["quality"].eq("usable")].copy()
        cols = [
            "topic_id",
            "topic_name",
            "root_topic_name",
            "course_count",
            "node_count",
            "edge_count",
            "taught_before_edges",
            "semantic_similarity_edges",
            "largest_component_ratio",
            "isolated_ratio",
        ]
        cols = [col for col in cols if col in usable.columns]

        if not usable.empty:
            print(usable[cols].head(20).to_string(index=False))
        else:
            print("No usable graphs found.")

        print()
        print("Graphs needing review:")
        review = summary[summary["quality"].isin(["review", "weak"])].copy()
        cols = [
            "topic_id",
            "topic_name",
            "root_topic_name",
            "quality",
            "flags",
            "course_count",
            "node_count",
            "edge_count",
            "largest_component_ratio",
            "isolated_ratio",
        ]
        cols = [col for col in cols if col in review.columns]

        if not review.empty:
            print(review[cols].head(30).to_string(index=False))
        else:
            print("No weak/review graphs found.")


if __name__ == "__main__":
    main()
