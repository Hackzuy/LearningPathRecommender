from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import networkx as nx
from pyvis.network import Network


RELATION_CHOICES = ["all", "visible", "taught_before", "semantic_similarity"]


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass

    return re.sub(r"\s+", " ", str(value)).strip()


def find_name_col(nodes: pd.DataFrame) -> str:
    for col in ["concept_name", "canonical_concept_name", "name", "label"]:
        if col in nodes.columns:
            return col

    raise ValueError(f"No concept-name column found. Available columns: {list(nodes.columns)}")


def load_graph(topic_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes_path = topic_dir / "concept_nodes.csv"
    edges_path = topic_dir / "concept_edges_all.csv"

    if not nodes_path.exists():
        raise FileNotFoundError(f"Missing: {nodes_path}")

    if not edges_path.exists():
        raise FileNotFoundError(f"Missing: {edges_path}")

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    edges = pd.read_csv(edges_path, dtype=str).fillna("")

    required_node_cols = {"concept_id"}
    required_edge_cols = {"source_concept_id", "target_concept_id"}

    missing_nodes = required_node_cols - set(nodes.columns)
    missing_edges = required_edge_cols - set(edges.columns)

    if missing_nodes:
        raise ValueError(f"Missing node columns: {missing_nodes}")

    if missing_edges:
        raise ValueError(f"Missing edge columns: {missing_edges}")

    if "relation_type" not in edges.columns:
        edges["relation_type"] = ""

    return nodes, edges


def filter_edges_by_relation(
    edges: pd.DataFrame,
    relation_choice: str,
    visible_edges: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if relation_choice == "visible":
        if visible_edges is None:
            raise ValueError("visible_edges must be passed when relation_choice='visible'.")
        return visible_edges.copy()

    if relation_choice == "all":
        return edges.copy()

    return edges[
        edges["relation_type"].fillna("").astype(str).str.strip().eq(relation_choice)
    ].copy()


def build_networkx(nodes: pd.DataFrame, edges: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()

    for concept_id in nodes["concept_id"].astype(str):
        g.add_node(concept_id)

    for _, row in edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))

        if not source or not target or source == target:
            continue

        g.add_edge(source, target)

    return g


def compute_degree(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict[str, int]:
    g = build_networkx(nodes, edges)
    return dict(g.degree())


def reduce_to_top_nodes(
    nodes: pd.DataFrame,
    visible_edges: pd.DataFrame,
    ranking_edges: pd.DataFrame,
    max_nodes: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(nodes) <= max_nodes:
        return nodes.copy(), visible_edges.copy()

    degree = compute_degree(nodes, ranking_edges)

    ranked = sorted(
        degree.items(),
        key=lambda x: (-x[1], x[0]),
    )

    keep_ids = {node_id for node_id, _ in ranked[:max_nodes]}

    reduced_nodes = nodes[nodes["concept_id"].astype(str).isin(keep_ids)].copy()

    reduced_visible_edges = visible_edges[
        visible_edges["source_concept_id"].astype(str).isin(keep_ids)
        & visible_edges["target_concept_id"].astype(str).isin(keep_ids)
    ].copy()

    return reduced_nodes, reduced_visible_edges


def add_nodes_to_network(
    net: Network,
    nodes: pd.DataFrame,
    visible_edges: pd.DataFrame,
    size_edges: pd.DataFrame,
    name_col: str,
) -> None:
    visible_degree = compute_degree(nodes, visible_edges)
    size_degree = compute_degree(nodes, size_edges)

    for _, row in nodes.iterrows():
        concept_id = clean_text(row.get("concept_id"))
        label = clean_text(row.get(name_col)) or concept_id

        step_count = clean_text(row.get("step_count_after_merge")) or clean_text(row.get("step_count")) or ""
        course_count = clean_text(row.get("course_count_after_merge")) or clean_text(row.get("course_count")) or ""

        node_visible_degree = visible_degree.get(concept_id, 0)
        node_size_degree = size_degree.get(concept_id, 0)

        title_parts = [
            f"<b>{label}</b>",
            f"concept_id: {concept_id}",
            f"visible_degree: {node_visible_degree}",
            f"sizing_degree: {node_size_degree}",
        ]

        if course_count:
            title_parts.append(f"courses: {course_count}")

        if step_count:
            title_parts.append(f"steps: {step_count}")

        size = max(8, min(34, 8 + node_size_degree * 1.5))

        net.add_node(
            concept_id,
            label=label,
            title="<br>".join(title_parts),
            size=size,
        )


def add_edges_to_network(
    net: Network,
    edges: pd.DataFrame,
    taught_before_edge_color: str,
    taught_before_edge_width: float,
    semantic_edge_color: str,
    semantic_edge_width: float,
    semantic_edge_physics: bool,
    taught_before_physics: bool,
) -> None:
    if edges.empty:
        return

    relation_series = edges["relation_type"].fillna("").astype(str).str.strip()

    # Semantic edges are added first. This makes them visually sit behind
    # the stronger taught_before edges when both are displayed.
    semantic_edges = edges[relation_series.eq("semantic_similarity")].copy()
    other_edges = edges[~relation_series.isin(["semantic_similarity", "taught_before"])].copy()
    taught_edges = edges[relation_series.eq("taught_before")].copy()

    ordered_edges = pd.concat(
        [semantic_edges, other_edges, taught_edges],
        ignore_index=True,
    )

    for _, row in ordered_edges.iterrows():
        source = clean_text(row.get("source_concept_id"))
        target = clean_text(row.get("target_concept_id"))

        if not source or not target or source == target:
            continue

        relation = clean_text(row.get("relation_type"))
        score = clean_text(row.get("similarity_score")) or clean_text(row.get("weight"))

        if relation == "taught_before":
            net.add_edge(
                source,
                target,
                arrows="to",
                title="taught_before",
                label="",
                color=taught_before_edge_color,
                width=taught_before_edge_width,
                physics=taught_before_physics,
            )

        elif relation == "semantic_similarity":
            title = "semantic_similarity"

            if score:
                title += f": {score}"

            # Pale, dashed, thin edge. By default physics=False, so semantic edges
            # are background context and do not pull the layout.
            net.add_edge(
                source,
                target,
                title=title,
                dashes=True,
                label="",
                color=semantic_edge_color,
                width=semantic_edge_width,
                physics=semantic_edge_physics,
            )

        else:
            net.add_edge(
                source,
                target,
                title=relation or "edge",
                label="",
                color="#9ca3af",
                width=1,
            )

def read_topic_summary(topic_dir: Path) -> dict[str, Any]:
    path = topic_dir / "topic_graph_summary.json"

    if not path.exists():
        return {}

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--topic-dir",
        required=True,
        help="Topic graph folder containing concept_nodes.csv and concept_edges_all.csv.",
    )

    parser.add_argument(
        "--output-html",
        default=None,
        help="Output HTML path. Default: topic_dir/graph_visualization_edges-...html",
    )

    parser.add_argument(
        "--max-nodes",
        type=int,
        default=500,
        help="Maximum nodes to show. Large graphs are reduced to highest-degree nodes.",
    )

    parser.add_argument(
        "--edges",
        choices=["all", "taught_before", "semantic_similarity"],
        default="all",
        help="Which edge type to draw in the visualization.",
    )

    parser.add_argument(
        "--rank-degree-edges",
        choices=RELATION_CHOICES,
        default="visible",
        help=(
            "Which edges are used to choose the top nodes when max-nodes cuts the graph. "
            "visible = use the same edge set as --edges. "
            "all = taught_before + semantic_similarity. "
            "taught_before = rank by learning-order degree only. "
            "semantic_similarity = rank by semantic-neighborhood degree only."
        ),
    )

    parser.add_argument(
        "--size-degree-edges",
        choices=RELATION_CHOICES,
        default="visible",
        help=(
            "Which edges are used to size nodes visually. "
            "visible = use the same edge set as --edges."
        ),
    )


    parser.add_argument(
        "--semantic-edge-color",
        default="rgba(120,120,120,0.22)",
        help="Color used for semantic similarity edges.",
    )

    parser.add_argument(
        "--semantic-edge-width",
        type=float,
        default=0.6,
        help="Width used for semantic similarity edges.",
    )

    parser.add_argument(
        "--semantic-edge-physics",
        action="store_true",
        help=(
            "If enabled, semantic edges affect the physics layout. "
            "By default they are visual background only."
        ),
    )

    parser.add_argument(
        "--taught-before-edge-color",
        default="#111827",
        help="Color used for taught_before edges.",
    )

    parser.add_argument(
        "--taught-before-edge-width",
        type=float,
        default=2.0,
        help="Width used for taught_before edges.",
    )

    parser.add_argument(
        "--taught-before-physics",
        dest="taught_before_physics",
        action="store_true",
        default=True,
        help=(
            "If enabled, taught_before edges affect the physics layout. "
            "This is enabled by default because taught_before is the main pedagogical relation."
        ),
    )

    parser.add_argument(
        "--no-taught-before-physics",
        dest="taught_before_physics",
        action="store_false",
        help=(
            "Disable physics for taught_before edges. Useful when the layout should be driven mainly by semantic_similarity."
        ),
    )

    parser.add_argument(
        "--height",
        default="850px",
    )

    args = parser.parse_args()

    topic_dir = Path(args.topic_dir)

    if args.output_html:
        output_html = Path(args.output_html)
    else:
        suffix = (
            f"edges-{args.edges}"
            f"_rank-{args.rank_degree_edges}"
            f"_size-{args.size_degree_edges}"
            f"_n{args.max_nodes}"
        )
        output_html = topic_dir / f"graph_visualization_{suffix}.html"

    nodes, all_edges = load_graph(topic_dir)
    name_col = find_name_col(nodes)

    visible_edges = filter_edges_by_relation(
        edges=all_edges,
        relation_choice=args.edges,
    )

    ranking_edges = filter_edges_by_relation(
        edges=all_edges,
        relation_choice=args.rank_degree_edges,
        visible_edges=visible_edges,
    )

    size_edges = filter_edges_by_relation(
        edges=all_edges,
        relation_choice=args.size_degree_edges,
        visible_edges=visible_edges,
    )

    nodes, visible_edges = reduce_to_top_nodes(
        nodes=nodes,
        visible_edges=visible_edges,
        ranking_edges=ranking_edges,
        max_nodes=args.max_nodes,
    )

    kept_ids = set(nodes["concept_id"].astype(str))

    size_edges = size_edges[
        size_edges["source_concept_id"].astype(str).isin(kept_ids)
        & size_edges["target_concept_id"].astype(str).isin(kept_ids)
    ].copy()

    summary = read_topic_summary(topic_dir)

    net = Network(
        height=args.height,
        width="100%",
        directed=False,
        notebook=False,
        bgcolor="#ffffff",
        font_color="#111111",
    )

    net.force_atlas_2based(
        gravity=-60,
        central_gravity=0.01,
        spring_length=140,
        spring_strength=0.05,
        damping=0.5,
    )

    add_nodes_to_network(
        net=net,
        nodes=nodes,
        visible_edges=visible_edges,
        size_edges=size_edges,
        name_col=name_col,
    )

    add_edges_to_network(
        net=net,
        edges=visible_edges,
        taught_before_edge_color=args.taught_before_edge_color,
        taught_before_edge_width=args.taught_before_edge_width,
        semantic_edge_color=args.semantic_edge_color,
        semantic_edge_width=args.semantic_edge_width,
        semantic_edge_physics=bool(args.semantic_edge_physics),
        taught_before_physics=bool(args.taught_before_physics),
    )

    topic_name = summary.get("topic_name", topic_dir.name)

    net.set_options(
        """
        const options = {
          "nodes": {
            "shape": "dot",
            "font": {
              "size": 18,
              "face": "arial"
            }
          },
          "edges": {
            "smooth": {
              "type": "dynamic"
            },
            "font": {
              "size": 10,
              "align": "middle"
            }
          },
          "physics": {
            "enabled": true,
            "stabilization": {
              "iterations": 250
            }
          },
          "interaction": {
            "hover": true,
            "tooltipDelay": 100,
            "navigationButtons": true,
            "keyboard": true
          }
        }
        """
    )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(output_html), notebook=False, open_browser=False)

    print("Saved:", output_html)
    print("Topic:", topic_name)
    print("Nodes shown:", len(nodes))
    print("Edges drawn:", len(visible_edges))
    print("Visible edge filter:", args.edges)
    print("Node ranking degree edges:", args.rank_degree_edges)
    print("Node sizing degree edges:", args.size_degree_edges)
    print("Semantic edge color:", args.semantic_edge_color)
    print("Semantic edge width:", args.semantic_edge_width)
    print("Semantic edge physics:", bool(args.semantic_edge_physics))
    print("Taught-before edge color:", args.taught_before_edge_color)
    print("Taught-before edge width:", args.taught_before_edge_width)
    print("Taught-before edge physics:", bool(args.taught_before_physics))


if __name__ == "__main__":
    main()
