from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


def resolve_project_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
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


def normalize_key(value: Any) -> str:
    text = clean_text(value).lower()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def slugify(value: str) -> str:
    text = clean_text(value).lower()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unknown_topic"


def edge_relation_type(edges: pd.DataFrame) -> pd.Series:
    if "relation_type" not in edges.columns:
        return pd.Series([""] * len(edges), index=edges.index)
    return edges["relation_type"].fillna("").astype(str).str.strip()


def load_topics_catalog(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing topics catalog: {path}")

    topics = pd.read_csv(path, dtype=str).fillna("")

    required = {"topic_id", "topic_name", "root_topic_id", "root_topic_name", "is_root", "is_leaf"}
    missing = required - set(topics.columns)

    if missing:
        raise ValueError(
            f"Topics catalog missing columns: {missing}\n"
            f"Available columns: {list(topics.columns)}"
        )

    for col in [
        "topic_id",
        "topic_name",
        "parent_topic_id",
        "parent_topic_name",
        "root_topic_id",
        "root_topic_name",
        "depth",
        "hierarchy_path_ids",
        "hierarchy_path_names",
        "is_root",
        "is_leaf",
    ]:
        if col not in topics.columns:
            topics[col] = ""

    topics["_topic_key"] = topics["topic_name"].map(normalize_key)
    topics["_is_root_bool"] = topics["is_root"].astype(str).str.strip().isin(["1", "true", "True", "yes", "YES"])
    topics["_is_leaf_bool"] = topics["is_leaf"].astype(str).str.strip().isin(["1", "true", "True", "yes", "YES"])

    return topics


def build_topic_lookup(topics: pd.DataFrame) -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}

    for _, row in topics.iterrows():
        key = clean_text(row.get("_topic_key"))
        if not key:
            continue

        # If duplicate topic names ever exist, keep the first occurrence.
        if key in lookup:
            continue

        lookup[key] = {
            "topic_id": clean_text(row.get("topic_id")),
            "topic_name": clean_text(row.get("topic_name")),
            "parent_topic_id": clean_text(row.get("parent_topic_id")),
            "parent_topic_name": clean_text(row.get("parent_topic_name")),
            "root_topic_id": clean_text(row.get("root_topic_id")),
            "root_topic_name": clean_text(row.get("root_topic_name")),
            "depth": clean_text(row.get("depth")),
            "hierarchy_path_ids": clean_text(row.get("hierarchy_path_ids")),
            "hierarchy_path_names": clean_text(row.get("hierarchy_path_names")),
            "is_root": "1" if bool(row.get("_is_root_bool")) else "0",
            "is_leaf": "1" if bool(row.get("_is_leaf_bool")) else "0",
        }

    return lookup


def split_course_topics(value: Any) -> list[str]:
    text = clean_text(value)
    if not text:
        return []

    return [part.strip() for part in text.split("|") if part.strip()]


def select_leaf_topics_for_course(
    raw_topics_value: Any,
    topic_lookup: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    """
    The MIT course topics column is a flat list of topic labels.

    It is NOT a single ordered path.

    So we do not use parts[0] or parts[-1].
    We map every listed topic name to mit_learn_topics.csv and keep the listed topics
    whose is_leaf = 1.

    If a course has multiple roots, this can return leaf topics under multiple roots.
    """

    raw_topic_names = split_course_topics(raw_topics_value)

    matched: list[dict[str, str]] = []
    unknown_leaf_like: list[dict[str, str]] = []

    for raw_name in raw_topic_names:
        key = normalize_key(raw_name)
        meta = topic_lookup.get(key)

        if meta is None:
            unknown_leaf_like.append(
                {
                    "topic_id": "",
                    "topic_name": clean_text(raw_name),
                    "parent_topic_id": "",
                    "parent_topic_name": "",
                    "root_topic_id": "",
                    "root_topic_name": "",
                    "depth": "",
                    "hierarchy_path_ids": "",
                    "hierarchy_path_names": "",
                    "is_root": "0",
                    "is_leaf": "1",
                    "topic_source": "not_found_in_topic_catalog",
                }
            )
            continue

        if meta["is_leaf"] == "1":
            item = dict(meta)
            item["topic_source"] = "leaf_from_topic_catalog"
            matched.append(item)

    if matched:
        return dedupe_topics(matched)

    # Fallback: if a course only has root topics, keep roots so the course is not lost.
    root_fallback: list[dict[str, str]] = []

    for raw_name in raw_topic_names:
        key = normalize_key(raw_name)
        meta = topic_lookup.get(key)

        if meta and meta["is_root"] == "1":
            item = dict(meta)
            item["topic_source"] = "root_fallback_no_leaf_found"
            root_fallback.append(item)

    if root_fallback:
        return dedupe_topics(root_fallback)

    if unknown_leaf_like:
        return dedupe_topics(unknown_leaf_like)

    return [
        {
            "topic_id": "",
            "topic_name": "Unknown Topic",
            "parent_topic_id": "",
            "parent_topic_name": "",
            "root_topic_id": "",
            "root_topic_name": "",
            "depth": "",
            "hierarchy_path_ids": "",
            "hierarchy_path_names": "",
            "is_root": "0",
            "is_leaf": "0",
            "topic_source": "missing_course_topics",
        }
    ]


def dedupe_topics(items: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []

    for item in items:
        key = (clean_text(item.get("topic_id")), normalize_key(item.get("topic_name")))

        if key in seen:
            continue

        seen.add(key)
        out.append(item)

    return out


def load_steps_with_course_topics(
    steps_path: Path,
    course_topics_path: Path,
    course_topic_column: str,
) -> pd.DataFrame:
    if not steps_path.exists():
        raise FileNotFoundError(f"Missing ordered steps file: {steps_path}")

    if not course_topics_path.exists():
        raise FileNotFoundError(f"Missing course topics file: {course_topics_path}")

    steps = pd.read_csv(steps_path, dtype=str).fillna("")
    courses = pd.read_csv(course_topics_path, dtype=str).fillna("")

    if "course_id" not in steps.columns:
        raise ValueError("Ordered steps must contain course_id.")

    if "concept_id" not in steps.columns:
        raise ValueError("Ordered steps must contain concept_id.")

    if "course_id" not in courses.columns:
        raise ValueError("Course topics CSV must contain course_id.")

    if course_topic_column not in courses.columns:
        raise ValueError(
            f"Course topics CSV does not contain column '{course_topic_column}'.\n"
            f"Available columns: {list(courses.columns)}"
        )

    steps["course_id"] = steps["course_id"].map(clean_text)
    courses["course_id"] = courses["course_id"].map(clean_text)

    course_topics = courses[["course_id", course_topic_column]].copy()
    course_topics[course_topic_column] = course_topics[course_topic_column].map(clean_text)

    course_topics = (
        course_topics.sort_values(course_topic_column, key=lambda s: s.eq("").astype(int))
        .drop_duplicates(subset=["course_id"], keep="first")
    )

    if course_topic_column in steps.columns:
        steps = steps.drop(columns=[course_topic_column])

    merged = steps.merge(course_topics, on="course_id", how="left")
    merged[course_topic_column] = merged[course_topic_column].fillna("").map(clean_text)

    missing = int(merged[course_topic_column].eq("").sum())
    if missing:
        print(f"[WARN] Rows still missing course topics after join: {missing}")

    return merged


def expand_steps_to_leaf_topics(
    steps: pd.DataFrame,
    topic_lookup: dict[str, dict[str, str]],
    course_topic_column: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for _, row in steps.iterrows():
        selected_topics = select_leaf_topics_for_course(
            raw_topics_value=row.get(course_topic_column),
            topic_lookup=topic_lookup,
        )

        for topic in selected_topics:
            item = row.to_dict()

            topic_name = clean_text(topic.get("topic_name")) or "Unknown Topic"
            topic_id = clean_text(topic.get("topic_id"))

            item["_topic_graph_id"] = topic_id
            item["_topic_graph_name"] = topic_name
            item["_parent_topic_id"] = clean_text(topic.get("parent_topic_id"))
            item["_parent_topic_name"] = clean_text(topic.get("parent_topic_name"))
            item["_root_topic_id"] = clean_text(topic.get("root_topic_id"))
            item["_root_topic_name"] = clean_text(topic.get("root_topic_name"))
            item["_topic_depth"] = clean_text(topic.get("depth"))
            item["_hierarchy_path_ids"] = clean_text(topic.get("hierarchy_path_ids"))
            item["_hierarchy_path_names"] = clean_text(topic.get("hierarchy_path_names"))
            item["_topic_source"] = clean_text(topic.get("topic_source"))

            if topic_id:
                item["_topic_graph_slug"] = f"{topic_id}_{slugify(topic_name)}"
            else:
                item["_topic_graph_slug"] = slugify(topic_name)

            rows.append(item)

    return pd.DataFrame(rows)


def filter_edges_for_topic(
    edges: pd.DataFrame,
    topic_steps: pd.DataFrame,
    topic_concept_ids: set[str],
) -> pd.DataFrame:
    relation = edge_relation_type(edges)

    taught = edges[relation.eq("taught_before")].copy()
    semantic = edges[relation.eq("semantic_similarity")].copy()

    if "course_id" in taught.columns and "course_id" in topic_steps.columns:
        topic_course_ids = set(topic_steps["course_id"].dropna().astype(str))

        taught_topic = taught[
            taught["course_id"].astype(str).isin(topic_course_ids)
            & taught["source_concept_id"].astype(str).isin(topic_concept_ids)
            & taught["target_concept_id"].astype(str).isin(topic_concept_ids)
        ].copy()
    else:
        taught_topic = taught[
            taught["source_concept_id"].astype(str).isin(topic_concept_ids)
            & taught["target_concept_id"].astype(str).isin(topic_concept_ids)
        ].copy()

    semantic_topic = semantic[
        semantic["source_concept_id"].astype(str).isin(topic_concept_ids)
        & semantic["target_concept_id"].astype(str).isin(topic_concept_ids)
    ].copy()

    return pd.concat([taught_topic, semantic_topic], ignore_index=True)


def write_topic_graph(
    topic_dir: Path,
    topic_steps: pd.DataFrame,
    topic_nodes: pd.DataFrame,
    topic_edges: pd.DataFrame,
    topic_summary: dict[str, Any],
) -> None:
    topic_dir.mkdir(parents=True, exist_ok=True)

    topic_steps.to_csv(topic_dir / "ordered_steps.csv", index=False, encoding="utf-8-sig")
    topic_nodes.to_csv(topic_dir / "concept_nodes.csv", index=False, encoding="utf-8-sig")
    topic_edges.to_csv(topic_dir / "concept_edges_all.csv", index=False, encoding="utf-8-sig")

    relation = edge_relation_type(topic_edges)

    topic_edges[relation.eq("taught_before")].to_csv(
        topic_dir / "concept_edges_taught_before.csv",
        index=False,
        encoding="utf-8-sig",
    )

    topic_edges[relation.eq("semantic_similarity")].to_csv(
        topic_dir / "concept_edges_semantic_similarity.csv",
        index=False,
        encoding="utf-8-sig",
    )

    (topic_dir / "topic_graph_summary.json").write_text(
        json.dumps(topic_summary, indent=2),
        encoding="utf-8",
    )


def build_topic_summary(
    topic_steps: pd.DataFrame,
    topic_nodes: pd.DataFrame,
    topic_edges: pd.DataFrame,
) -> dict[str, Any]:
    first = topic_steps.iloc[0]
    relation = edge_relation_type(topic_edges)

    return {
        "topic_id": clean_text(first.get("_topic_graph_id")),
        "topic_name": clean_text(first.get("_topic_graph_name")),
        "topic_slug": clean_text(first.get("_topic_graph_slug")),
        "parent_topic_id": clean_text(first.get("_parent_topic_id")),
        "parent_topic_name": clean_text(first.get("_parent_topic_name")),
        "root_topic_id": clean_text(first.get("_root_topic_id")),
        "root_topic_name": clean_text(first.get("_root_topic_name")),
        "topic_depth": clean_text(first.get("_topic_depth")),
        "hierarchy_path_ids": clean_text(first.get("_hierarchy_path_ids")),
        "hierarchy_path_names": clean_text(first.get("_hierarchy_path_names")),
        "topic_source": clean_text(first.get("_topic_source")),
        "course_count": int(topic_steps["course_id"].nunique()) if "course_id" in topic_steps.columns else 0,
        "step_count": int(len(topic_steps)),
        "node_count": int(len(topic_nodes)),
        "edge_count": int(len(topic_edges)),
        "taught_before_edges": int(relation.eq("taught_before").sum()),
        "semantic_similarity_edges": int(relation.eq("semantic_similarity").sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--graph-dir",
        default="data/processed/06_LLM_output/08_safe_merged_graph_with_semantic_edges_t086_k5",
        help="Folder containing concept_nodes.csv and concept_edges_all.csv.",
    )

    parser.add_argument(
        "--ordered-steps-csv",
        default="data/processed/06_LLM_output/07_safe_merged_concept_graph/mit_course_ordered_steps_safe_merged.csv",
    )

    parser.add_argument(
        "--course-topics-csv",
        default="data/processed/01_fetched_mit_datasets/mit_ocw_courses.csv",
        help="Course metadata file containing course_id and topics.",
    )

    parser.add_argument(
        "--topics-catalog-csv",
        default="data/processed/01_fetched_mit_datasets/mit_learn_topics.csv",
        help="Topic catalog containing topic_id, topic_name, root_topic_id, is_leaf.",
    )

    parser.add_argument(
        "--course-topic-column",
        default="topics",
        help="Column in mit_ocw_courses.csv containing pipe-separated topic names.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/09_leaf_topic_graphs",
    )

    args = parser.parse_args()

    graph_dir = resolve_project_path(args.graph_dir)
    ordered_steps_path = resolve_project_path(args.ordered_steps_csv)
    course_topics_path = resolve_project_path(args.course_topics_csv)
    topics_catalog_path = resolve_project_path(args.topics_catalog_csv)
    output_dir = resolve_project_path(args.output_dir)

    assert graph_dir is not None
    assert ordered_steps_path is not None
    assert course_topics_path is not None
    assert topics_catalog_path is not None
    assert output_dir is not None

    nodes_path = graph_dir / "concept_nodes.csv"
    edges_path = graph_dir / "concept_edges_all.csv"

    if not nodes_path.exists():
        raise FileNotFoundError(f"Missing nodes file: {nodes_path}")

    if not edges_path.exists():
        raise FileNotFoundError(f"Missing edges file: {edges_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    edges = pd.read_csv(edges_path, dtype=str).fillna("")

    if "concept_id" not in nodes.columns:
        raise ValueError("concept_nodes.csv must contain concept_id.")

    if "source_concept_id" not in edges.columns or "target_concept_id" not in edges.columns:
        raise ValueError("concept_edges_all.csv must contain source_concept_id and target_concept_id.")

    topics_catalog = load_topics_catalog(topics_catalog_path)
    topic_lookup = build_topic_lookup(topics_catalog)

    steps = load_steps_with_course_topics(
        steps_path=ordered_steps_path,
        course_topics_path=course_topics_path,
        course_topic_column=args.course_topic_column,
    )

    expanded_steps = expand_steps_to_leaf_topics(
        steps=steps,
        topic_lookup=topic_lookup,
        course_topic_column=args.course_topic_column,
    )

    group_cols = [
        "_topic_graph_id",
        "_topic_graph_name",
        "_topic_graph_slug",
    ]

    summary_rows: list[dict[str, Any]] = []

    for _, topic_steps in expanded_steps.groupby(group_cols, sort=True, dropna=False):
        topic_slug = clean_text(topic_steps.iloc[0]["_topic_graph_slug"])
        topic_dir = output_dir / topic_slug

        topic_concept_ids = set(topic_steps["concept_id"].dropna().astype(str))

        topic_edges = filter_edges_for_topic(
            edges=edges,
            topic_steps=topic_steps,
            topic_concept_ids=topic_concept_ids,
        )

        edge_node_ids = set(topic_edges["source_concept_id"].dropna().astype(str)) | set(
            topic_edges["target_concept_id"].dropna().astype(str)
        )

        final_node_ids = topic_concept_ids | edge_node_ids

        topic_nodes = nodes[nodes["concept_id"].astype(str).isin(final_node_ids)].copy()

        topic_summary = build_topic_summary(
            topic_steps=topic_steps,
            topic_nodes=topic_nodes,
            topic_edges=topic_edges,
        )

        write_topic_graph(
            topic_dir=topic_dir,
            topic_steps=topic_steps,
            topic_nodes=topic_nodes,
            topic_edges=topic_edges,
            topic_summary=topic_summary,
        )

        summary_rows.append(topic_summary)

    summary = pd.DataFrame(summary_rows)

    if not summary.empty:
        summary = summary.sort_values(
            ["root_topic_name", "node_count", "edge_count"],
            ascending=[True, False, False],
        )

    summary.to_csv(output_dir / "leaf_topic_graphs_summary.csv", index=False, encoding="utf-8-sig")

    global_summary = {
        "input_graph_dir": str(graph_dir),
        "ordered_steps_csv": str(ordered_steps_path),
        "course_topics_csv": str(course_topics_path),
        "topics_catalog_csv": str(topics_catalog_path),
        "course_topic_column": args.course_topic_column,
        "topic_selection": "leaf topics from mit_learn_topics.csv; no parts[0] or parts[-1] heuristic",
        "topic_graph_count": int(len(summary)),
        "output_dir": str(output_dir),
    }

    (output_dir / "leaf_topic_graphs_build_summary.json").write_text(
        json.dumps(global_summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(global_summary, indent=2))
    print()

    if not summary.empty:
        print(summary.head(40).to_string(index=False))
    else:
        print("No topic graphs were created.")


if __name__ == "__main__":
    main()
