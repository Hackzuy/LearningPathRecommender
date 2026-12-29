from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.neighbors import NearestNeighbors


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


def normalize_name(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9+#. /&-]+", "", text)
    text = re.sub(r"\s+", " ", text).strip(" -/")
    return text


def stable_id(*parts: str) -> str:
    raw = "||".join(str(part or "") for part in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def pick_type_column(nodes: pd.DataFrame) -> str:
    for col in ["concept_type_main", "concept_type", "final_concept_type"]:
        if col in nodes.columns:
            return col
    return ""


def build_name_only_embedding_text(row: pd.Series, type_col: str) -> str:
    parts = [
        f"Concept name: {clean_text(row.get('concept_name'))}",
        f"Normalized: {clean_text(row.get('concept_normalized'))}",
    ]

    if type_col:
        parts.append(f"Type: {clean_text(row.get(type_col))}")

    return "\n".join(parts)


def token_set(text: str) -> set[str]:
    return set(normalize_name(text).split())


def lexical_features(a: str, b: str) -> dict[str, Any]:
    a_norm = normalize_name(a)
    b_norm = normalize_name(b)

    a_tokens = token_set(a_norm)
    b_tokens = token_set(b_norm)

    union = a_tokens | b_tokens
    inter = a_tokens & b_tokens

    jaccard = len(inter) / len(union) if union else 0.0
    seq_ratio = difflib.SequenceMatcher(None, a_norm, b_norm).ratio()

    exact_match = a_norm == b_norm
    token_set_equal = a_tokens == b_tokens and bool(a_tokens)

    one_contains_other = (
        a_norm in b_norm or b_norm in a_norm
    ) and a_norm != b_norm

    token_extra_count = abs(len(a_tokens) - len(b_tokens))

    return {
        "source_normalized_check": a_norm,
        "target_normalized_check": b_norm,
        "token_jaccard": round(jaccard, 6),
        "sequence_ratio": round(seq_ratio, 6),
        "exact_normalized_match": exact_match,
        "token_set_equal": token_set_equal,
        "one_name_contains_other": one_contains_other,
        "token_extra_count": token_extra_count,
    }


def is_auto_merge_safe(
    similarity_score: float,
    source_type: str,
    target_type: str,
    lex: dict[str, Any],
    auto_threshold: float,
) -> bool:
    same_type = clean_text(source_type).lower() == clean_text(target_type).lower()

    if not same_type:
        return False

    if similarity_score < auto_threshold:
        return False

    if lex["exact_normalized_match"]:
        return True

    if lex["token_set_equal"] and lex["token_jaccard"] >= 0.95:
        return True

    if lex["sequence_ratio"] >= 0.94 and lex["token_jaccard"] >= 0.85:
        return True

    return False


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
            print(f"Loaded cached name-only embeddings: {embeddings_path}")
            return embeddings

        print("[WARN] Name-only embedding cache exists but concept_id order changed. Recomputing.")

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

        embeddings.extend([item.embedding for item in response.data])

    arr = np.array(embeddings, dtype=np.float32)

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        embeddings_path,
        concept_ids=np.array(nodes["concept_id"].tolist(), dtype=object),
        embeddings=arr,
    )

    print(f"Saved name-only embeddings: {embeddings_path}")
    return arr


def build_merge_candidates(
    nodes: pd.DataFrame,
    embeddings: np.ndarray,
    type_col: str,
    manual_threshold: float,
    auto_threshold: float,
    neighbors: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nn = NearestNeighbors(
        n_neighbors=min(neighbors + 1, len(nodes)),
        metric="cosine",
        algorithm="brute",
    )

    nn.fit(embeddings)

    distances, indices = nn.kneighbors(embeddings)

    rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    concept_ids = nodes["concept_id"].tolist()

    for i, source_row in nodes.iterrows():
        source_id = source_row["concept_id"]

        for distance, j in zip(distances[i], indices[i]):
            if i == j:
                continue

            similarity_score = 1.0 - float(distance)

            if similarity_score < manual_threshold:
                continue

            target_row = nodes.iloc[int(j)]
            target_id = target_row["concept_id"]

            pair = tuple(sorted([source_id, target_id]))

            if pair in seen_pairs:
                continue

            seen_pairs.add(pair)

            source_name = clean_text(source_row.get("concept_name"))
            target_name = clean_text(target_row.get("concept_name"))

            source_type = clean_text(source_row.get(type_col)) if type_col else ""
            target_type = clean_text(target_row.get(type_col)) if type_col else ""

            lex = lexical_features(source_name, target_name)

            auto_safe = is_auto_merge_safe(
                similarity_score=similarity_score,
                source_type=source_type,
                target_type=target_type,
                lex=lex,
                auto_threshold=auto_threshold,
            )

            rows.append(
                {
                    "candidate_id": "merge_candidate_" + stable_id(pair[0], pair[1], "name_only"),
                    "source_concept_id": source_id,
                    "target_concept_id": target_id,
                    "source_concept_name": source_name,
                    "target_concept_name": target_name,
                    "source_concept_type": source_type,
                    "target_concept_type": target_type,
                    "similarity_score": round(similarity_score, 6),
                    "same_type": source_type.lower() == target_type.lower(),
                    **lex,
                    "merge_decision_suggestion": "auto_merge_candidate" if auto_safe else "manual_review_candidate",
                    "embedding_basis": "name_only",
                }
            )

    candidates = pd.DataFrame(rows)

    if candidates.empty:
        return candidates, candidates.copy()

    candidates = candidates.sort_values(
        ["similarity_score", "sequence_ratio", "token_jaccard"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    auto_candidates = candidates[
        candidates["merge_decision_suggestion"].eq("auto_merge_candidate")
    ].copy()

    return candidates, auto_candidates


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--nodes-csv",
        default="data/processed/06_LLM_output/04_manual_review_applied/mit_raw_concept_catalog_manual_reviewed.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/06_name_only_merge_candidates",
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
        "--manual-threshold",
        type=float,
        default=0.94,
    )
    parser.add_argument(
        "--auto-threshold",
        type=float,
        default=0.98,
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=30,
    )

    args = parser.parse_args()

    load_dotenv(resolve_project_path(args.env_file))

    nodes_path = resolve_project_path(args.nodes_csv)
    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")

    required_cols = {"concept_id", "concept_name", "concept_normalized"}
    missing = required_cols - set(nodes.columns)

    if missing:
        raise ValueError(f"Missing required node columns: {missing}")

    type_col = pick_type_column(nodes)

    nodes["_embedding_text"] = nodes.apply(
        lambda row: build_name_only_embedding_text(row, type_col),
        axis=1,
    )

    embeddings_path = output_dir / f"name_only_concept_embeddings_{args.embedding_model}.npz"

    embeddings = load_or_create_embeddings(
        nodes=nodes,
        embeddings_path=embeddings_path,
        model=args.embedding_model,
    )

    candidates, auto_candidates = build_merge_candidates(
        nodes=nodes,
        embeddings=embeddings,
        type_col=type_col,
        manual_threshold=args.manual_threshold,
        auto_threshold=args.auto_threshold,
        neighbors=args.neighbors,
    )

    candidates_path = output_dir / "merge_candidates_name_only.csv"
    auto_path = output_dir / "auto_merge_candidates_name_only.csv"

    candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    auto_candidates.to_csv(auto_path, index=False, encoding="utf-8-sig")

    summary = {
        "nodes": int(len(nodes)),
        "merge_candidates_manual_review": int(len(candidates)),
        "auto_merge_candidates": int(len(auto_candidates)),
        "manual_threshold": args.manual_threshold,
        "auto_threshold": args.auto_threshold,
        "neighbors": args.neighbors,
        "embedding_model": args.embedding_model,
        "embedding_basis": "concept_name + concept_normalized + concept_type only",
        "type_column_used": type_col,
        "output_dir": str(output_dir),
    }

    summary_path = output_dir / "name_only_merge_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()