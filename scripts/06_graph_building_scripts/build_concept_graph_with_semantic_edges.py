from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity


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


def stable_id(*parts: str) -> str:
    raw = "||".join(str(part or "") for part in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def build_embedding_text(row: pd.Series) -> str:
    parts = [
        f"Concept name: {clean_text(row.get('concept_name'))}",
        f"Normalized: {clean_text(row.get('concept_normalized'))}",
        f"Type: {clean_text(row.get('concept_type_main'))}",
        f"Example course: {clean_text(row.get('example_course_title'))}",
    ]
    return "\n".join([p for p in parts if p.strip()])


def load_or_create_embeddings(
    nodes: pd.DataFrame,
    embeddings_path: Path,
    model: str,
) -> np.ndarray:
    if embeddings_path.exists():
        data = np.load(embeddings_path, allow_pickle=True)
        ids = data["concept_ids"].tolist()
        embeddings = data["embeddings"]

        if ids == nodes["concept_id"].tolist():
            print(f"Loaded cached embeddings: {embeddings_path}")
            return embeddings

        print("[WARN] Embedding cache exists but concept_id order changed. Recomputing.")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY missing. Check .env")

    from openai import OpenAI

    client = OpenAI(api_key=api_key)

    texts = nodes["_embedding_text"].tolist()
    embeddings: list[list[float]] = []

    batch_size = 100

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        print(f"Embedding {start + 1} -> {start + len(batch)} / {len(texts)}")

        response = client.embeddings.create(
            model=model,
            input=batch,
        )

        batch_embeddings = [item.embedding for item in response.data]
        embeddings.extend(batch_embeddings)

    arr = np.array(embeddings, dtype=np.float32)

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        embeddings_path,
        concept_ids=np.array(nodes["concept_id"].tolist(), dtype=object),
        embeddings=arr,
    )

    print(f"Saved embeddings: {embeddings_path}")
    return arr


def build_semantic_edges(
    nodes: pd.DataFrame,
    embeddings: np.ndarray,
    threshold: float,
    top_k: int,
) -> pd.DataFrame:
    sims = cosine_similarity(embeddings)

    rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    concept_ids = nodes["concept_id"].tolist()
    concept_names = nodes["concept_name"].tolist()

    for i, source_id in enumerate(concept_ids):
        scores = sims[i]

        # highest first, excluding self
        candidates = np.argsort(scores)[::-1]
        kept = 0

        for j in candidates:
            if i == j:
                continue

            score = float(scores[j])
            if score < threshold:
                break

            target_id = concept_ids[j]

            # Store semantic edge once because it is undirected.
            pair = tuple(sorted([source_id, target_id]))
            if pair in seen_pairs:
                continue

            seen_pairs.add(pair)
            kept += 1

            rows.append(
                {
                    "edge_id": "edge_semantic_" + stable_id(pair[0], pair[1], "semantic_similarity"),
                    "source_concept_id": pair[0],
                    "target_concept_id": pair[1],
                    "relation_type": "semantic_similarity",
                    "weight": round(score, 6),
                    "similarity_score": round(score, 6),
                    "evidence_type": "embedding_cosine_similarity",
                    "edge_generation": "semantic_embedding_similarity",
                    "source_concept_name": concept_names[concept_ids.index(pair[0])],
                    "target_concept_name": concept_names[concept_ids.index(pair[1])],
                }
            )

            if kept >= top_k:
                break

    return pd.DataFrame(rows)


def normalize_taught_before_edges(edges: pd.DataFrame) -> pd.DataFrame:
    out = edges.copy()

    if "weight" not in out.columns:
        out["weight"] = 1.0

    if "relation_type" not in out.columns:
        out["relation_type"] = "taught_before"

    out["relation_type"] = out["relation_type"].fillna("taught_before")
    out["edge_generation"] = out.get("edge_generation", "reviewed_order_edges")

    keep_cols = [
        "edge_id",
        "course_id",
        "course_title",
        "source_step_id",
        "target_step_id",
        "source_concept_id",
        "target_concept_id",
        "relation_type",
        "weight",
        "confidence",
        "evidence_type",
        "edge_generation",
    ]

    for col in keep_cols:
        if col not in out.columns:
            out[col] = ""

    return out[keep_cols].copy()


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--nodes-csv",
        default="data/processed/06_LLM_output/04_manual_review_applied/mit_raw_concept_catalog_manual_reviewed.csv",
    )
    parser.add_argument(
        "--taught-before-edges-csv",
        default="data/processed/06_LLM_output/04_manual_review_applied/mit_course_step_edges_manual_reviewed.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/05_graph_with_semantic_edges",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
    )
    parser.add_argument(
        "--embedding-model",
        default="text-embedding-3-small",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.82,
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    load_dotenv(resolve_project_path(args.env_file))

    nodes_path = resolve_project_path(args.nodes_csv)
    taught_edges_path = resolve_project_path(args.taught_before_edges_csv)
    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    taught_edges = pd.read_csv(taught_edges_path, dtype=str).fillna("")

    required_node_cols = {"concept_id", "concept_name", "concept_normalized"}
    missing = required_node_cols - set(nodes.columns)
    if missing:
        raise ValueError(f"Missing node columns: {missing}")

    nodes["_embedding_text"] = nodes.apply(build_embedding_text, axis=1)

    embeddings_path = output_dir / f"concept_embeddings_{args.embedding_model}.npz"

    embeddings = load_or_create_embeddings(
        nodes=nodes,
        embeddings_path=embeddings_path,
        model=args.embedding_model,
    )

    semantic_edges = build_semantic_edges(
        nodes=nodes,
        embeddings=embeddings,
        threshold=args.similarity_threshold,
        top_k=args.top_k,
    )

    taught_edges_norm = normalize_taught_before_edges(taught_edges)

    semantic_edges_for_graph = semantic_edges.copy()

    for col in taught_edges_norm.columns:
        if col not in semantic_edges_for_graph.columns:
            semantic_edges_for_graph[col] = ""

    semantic_edges_for_graph = semantic_edges_for_graph[taught_edges_norm.columns]

    all_edges = pd.concat(
        [taught_edges_norm, semantic_edges_for_graph],
        ignore_index=True,
    )

    nodes_out = nodes.drop(columns=["_embedding_text"], errors="ignore").copy()

    nodes_out.to_csv(output_dir / "concept_nodes.csv", index=False, encoding="utf-8-sig")
    taught_edges_norm.to_csv(output_dir / "concept_edges_taught_before.csv", index=False, encoding="utf-8-sig")
    semantic_edges.to_csv(output_dir / "concept_edges_semantic_similarity.csv", index=False, encoding="utf-8-sig")
    all_edges.to_csv(output_dir / "concept_edges_all.csv", index=False, encoding="utf-8-sig")

    summary = {
        "nodes": int(len(nodes_out)),
        "taught_before_edges": int(len(taught_edges_norm)),
        "semantic_similarity_edges": int(len(semantic_edges)),
        "all_edges": int(len(all_edges)),
        "similarity_threshold": args.similarity_threshold,
        "top_k": args.top_k,
        "embedding_model": args.embedding_model,
        "output_dir": str(output_dir),
    }

    (output_dir / "graph_build_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()