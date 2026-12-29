from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


DEFAULT_LEAKAGE_FEATURES = [
    # Direct answer-style order signals from the full taught_before graph.
    "has_taught_before_edge_from_last_known",
    "has_taught_before_edge_from_any_known",
    "has_taught_before_edge_to_any_known",
    "known_points_to_candidate_count",
    "candidate_points_to_known_count",

    # Path-distance features can directly reveal the next concept if the test edge already exists in the full graph.
    "all_shortest_path_from_any_known",
    "taught_shortest_path_from_last_known",
    "taught_reverse_shortest_path_to_last_known",

    # These also use direct predecessor/successor overlap from the full taught_before graph.
    "candidate_known_prereq_coverage",
    "candidate_known_successor_overlap",
]


STRICT_EXTRA_FEATURES = [
    # Optional stricter removal: graph-level taught_before/frequency signals are still computed from the full graph.
    "candidate_taught_before_in_degree",
    "candidate_taught_before_out_degree",
    "candidate_taught_before_total_degree",
    "candidate_taught_before_pagerank",
    "candidate_is_taught_before_source",
    "candidate_is_taught_before_sink",
    "candidate_is_taught_before_isolated",
    "candidate_taught_before_component_size",
    "candidate_in_taught_before_largest_component",
    "candidate_step_occurrence_count",
    "candidate_course_occurrence_count",
    "candidate_first_step_course_count",
    "candidate_last_step_course_count",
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


def load_feature_columns(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cols = payload.get("feature_columns", [])
    if not isinstance(cols, list) or not cols:
        raise ValueError(f"No feature columns found in: {path}")
    return [str(col) for col in cols]


def split_courses(
    course_ids: list[str],
    *,
    train_ratio: float,
    valid_ratio: float,
    random_seed: int,
) -> tuple[set[str], set[str], set[str]]:
    rng = random.Random(random_seed)
    unique_courses = sorted(set(course_ids))
    rng.shuffle(unique_courses)

    n = len(unique_courses)
    if n < 3:
        raise ValueError("Need at least 3 distinct courses for train/valid/test split.")

    train_end = max(1, int(n * train_ratio))
    valid_end = max(train_end + 1, int(n * (train_ratio + valid_ratio)))
    if valid_end >= n:
        valid_end = n - 1

    train_courses = set(unique_courses[:train_end])
    valid_courses = set(unique_courses[train_end:valid_end])
    test_courses = set(unique_courses[valid_end:])
    return train_courses, valid_courses, test_courses


def group_sizes_from_sorted_queries(df: pd.DataFrame) -> list[int]:
    if df.empty:
        return []
    return df.groupby("query_id", sort=False).size().astype(int).tolist()


def prepare_split(
    df: pd.DataFrame,
    *,
    feature_cols: list[str],
    courses: set[str],
) -> tuple[pd.DataFrame, pd.Series, list[int], pd.DataFrame]:
    split = df[df["course_id"].isin(courses)].copy()
    split = split.sort_values(["query_id", "label"], ascending=[True, False]).reset_index(drop=True)

    X = split[feature_cols].copy()
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

    y = pd.to_numeric(split["label"], errors="coerce").fillna(0).astype(int)
    groups = group_sizes_from_sorted_queries(split)

    metadata_cols = [
        "query_id",
        "topic_name",
        "root_topic_name",
        "course_id",
        "prefix_len",
        "last_known_concept_name",
        "candidate_concept_name",
        "positive_concept_name",
        "label",
    ]
    metadata_cols = [col for col in metadata_cols if col in split.columns]
    metadata = split[metadata_cols].copy()
    return X, y, groups, metadata


def rank_metrics(metadata: pd.DataFrame, scores: np.ndarray, *, ks: list[int]) -> dict[str, float]:
    eval_df = metadata.copy()
    eval_df["score"] = scores

    metrics: dict[str, float] = {}
    query_count = 0
    reciprocal_ranks = []
    positive_score_ranks = []
    hit_counts = {k: 0 for k in ks}

    for _, group in eval_df.groupby("query_id", sort=False):
        group = group.sort_values("score", ascending=False).reset_index(drop=True)
        positives = group.index[group["label"].astype(int).eq(1)].tolist()
        if not positives:
            continue

        rank = int(positives[0]) + 1
        query_count += 1
        reciprocal_ranks.append(1.0 / rank)
        positive_score_ranks.append(rank)

        for k in ks:
            if rank <= k:
                hit_counts[k] += 1

    metrics["query_count"] = float(query_count)

    if query_count == 0:
        for k in ks:
            metrics[f"hit_rate@{k}"] = 0.0
            metrics[f"recall@{k}"] = 0.0
            metrics[f"ndcg@{k}"] = 0.0
        metrics["mrr"] = 0.0
        metrics["mean_positive_rank"] = 0.0
        return metrics

    for k in ks:
        hit_rate = hit_counts[k] / query_count
        metrics[f"hit_rate@{k}"] = round(hit_rate, 8)
        metrics[f"recall@{k}"] = round(hit_rate, 8)

        ndcg_values = []
        for rank in positive_score_ranks:
            if rank <= k:
                ndcg_values.append(1.0 / np.log2(rank + 1))
            else:
                ndcg_values.append(0.0)
        metrics[f"ndcg@{k}"] = round(float(np.mean(ndcg_values)), 8)

    metrics["mrr"] = round(float(np.mean(reciprocal_ranks)), 8)
    metrics["mean_positive_rank"] = round(float(np.mean(positive_score_ranks)), 8)
    return metrics


def baseline_scores(df: pd.DataFrame, feature_name: str) -> np.ndarray:
    if feature_name not in df.columns:
        return np.zeros(len(df), dtype=float)
    return pd.to_numeric(df[feature_name], errors="coerce").fillna(0.0).to_numpy(dtype=float)


def save_prediction_sample(metadata: pd.DataFrame, scores: np.ndarray, output_path: Path, *, max_queries: int = 50) -> None:
    sample = metadata.copy()
    sample["score"] = scores
    query_ids = sample["query_id"].drop_duplicates().head(max_queries).tolist()
    sample = sample[sample["query_id"].isin(query_ids)].copy()
    sample = sample.sort_values(["query_id", "score"], ascending=[True, False])
    sample.to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-csv",
        default="data/processed/06_LLM_output/12_next_concept_training_data/next_concept_ranking_dataset.csv",
    )
    parser.add_argument(
        "--feature-columns-json",
        default="data/processed/06_LLM_output/12_next_concept_training_data/next_concept_feature_columns.json",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/14_lightgbm_ranker_no_leak",
    )

    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--valid-ratio", type=float, default=0.10)
    parser.add_argument("--random-seed", type=int, default=42)

    parser.add_argument("--n-estimators", type=int, default=700)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--min-child-samples", type=int, default=30)
    parser.add_argument("--subsample", type=float, default=0.85)
    parser.add_argument("--colsample-bytree", type=float, default=0.85)
    parser.add_argument("--sample-frac", type=float, default=1.0)

    parser.add_argument(
        "--strict",
        action="store_true",
        help="Also remove aggregate taught_before and occurrence features. This is stricter but may underuse graph information.",
    )

    args = parser.parse_args()

    try:
        import lightgbm as lgb
    except Exception as exc:
        raise ImportError("Missing lightgbm. Install it with: pip install lightgbm scikit-learn joblib") from exc

    dataset_path = resolve_project_path(args.dataset_csv)
    feature_columns_path = resolve_project_path(args.feature_columns_json)
    output_dir = resolve_project_path(args.output_dir)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset CSV: {dataset_path}")
    if not feature_columns_path.exists():
        raise FileNotFoundError(f"Missing feature columns JSON: {feature_columns_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    original_feature_cols = load_feature_columns(feature_columns_path)
    leakage_features = list(DEFAULT_LEAKAGE_FEATURES)
    if args.strict:
        leakage_features += STRICT_EXTRA_FEATURES

    leakage_features = sorted(set(leakage_features))
    feature_cols = [col for col in original_feature_cols if col not in set(leakage_features)]
    dropped_features = [col for col in original_feature_cols if col in set(leakage_features)]

    if not feature_cols:
        raise ValueError("No feature columns left after leakage removal.")

    required_cols = [
        "query_id",
        "course_id",
        "label",
        "topic_name",
        "root_topic_name",
        "prefix_len",
        "last_known_concept_name",
        "candidate_concept_name",
        "positive_concept_name",
    ]
    usecols = list(dict.fromkeys(required_cols + feature_cols))

    print("Loading dataset...", flush=True)
    df = pd.read_csv(dataset_path, usecols=lambda col: col in usecols, dtype=str).fillna("")

    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns in dataset: {missing_features[:20]}")

    df["course_id"] = df["course_id"].map(clean_text)
    df["query_id"] = df["query_id"].map(clean_text)
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df = df[df["course_id"].ne("") & df["query_id"].ne("")].copy()

    if args.sample_frac < 1.0:
        rng = random.Random(args.random_seed)
        query_ids = df["query_id"].drop_duplicates().tolist()
        keep_n = max(1, int(len(query_ids) * args.sample_frac))
        keep_queries = set(rng.sample(query_ids, keep_n))
        df = df[df["query_id"].isin(keep_queries)].copy()

    train_courses, valid_courses, test_courses = split_courses(
        df["course_id"].drop_duplicates().tolist(),
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        random_seed=args.random_seed,
    )

    print("Preparing train/valid/test splits...", flush=True)
    X_train, y_train, group_train, meta_train = prepare_split(df, feature_cols=feature_cols, courses=train_courses)
    X_valid, y_valid, group_valid, meta_valid = prepare_split(df, feature_cols=feature_cols, courses=valid_courses)
    X_test, y_test, group_test, meta_test = prepare_split(df, feature_cols=feature_cols, courses=test_courses)

    if not group_train or not group_valid or not group_test:
        raise ValueError("Train/valid/test split produced an empty group list.")

    split_log = {
        "train_rows": int(len(X_train)),
        "valid_rows": int(len(X_valid)),
        "test_rows": int(len(X_test)),
        "train_queries": int(len(group_train)),
        "valid_queries": int(len(group_valid)),
        "test_queries": int(len(group_test)),
        "original_feature_count": int(len(original_feature_cols)),
        "dropped_feature_count": int(len(dropped_features)),
        "used_feature_count": int(len(feature_cols)),
    }
    print(json.dumps(split_log, indent=2), flush=True)

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        random_state=args.random_seed,
        n_jobs=-1,
        importance_type="gain",
    )

    print("Training no-leak LightGBMRanker...", flush=True)
    model.fit(
        X_train,
        y_train,
        group=group_train,
        eval_set=[(X_valid, y_valid)],
        eval_group=[group_valid],
        eval_at=[1, 3, 5, 10],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=25),
        ],
    )

    print("Predicting...", flush=True)
    valid_scores = model.predict(X_valid)
    test_scores = model.predict(X_test)

    ks = [1, 3, 5, 10]
    valid_metrics = rank_metrics(meta_valid, valid_scores, ks=ks)
    test_metrics = rank_metrics(meta_test, test_scores, ks=ks)

    test_feature_frame = pd.concat([X_test.reset_index(drop=True), meta_test.reset_index(drop=True)], axis=1)
    baseline_feature_names = [
        "max_semantic_similarity_to_known",
        "mean_semantic_similarity_to_known",
        "semantic_neighbor_count_to_known",
        "candidate_semantic_pagerank",
        "candidate_all_pagerank",
        "candidate_course_occurrence_count",
        "candidate_taught_before_out_degree",
        "candidate_mean_normalized_position",
    ]

    baseline_results: dict[str, dict[str, float]] = {}
    for feature in baseline_feature_names:
        if feature in test_feature_frame.columns:
            baseline_results[feature] = rank_metrics(meta_test, baseline_scores(test_feature_frame, feature), ks=ks)

    metrics = {
        "valid": valid_metrics,
        "test": test_metrics,
        "test_baselines": baseline_results,
        "removed_leakage_features": dropped_features,
    }

    model_path = output_dir / "lightgbm_next_concept_ranker_no_leak.joblib"
    booster_path = output_dir / "lightgbm_next_concept_ranker_no_leak.txt"
    metrics_path = output_dir / "ranking_metrics_no_leak.json"
    feature_importance_path = output_dir / "feature_importance_no_leak.csv"
    prediction_sample_path = output_dir / "test_prediction_sample_no_leak.csv"
    split_summary_path = output_dir / "train_valid_test_split_summary_no_leak.json"
    used_features_path = output_dir / "used_and_dropped_feature_columns_no_leak.json"

    joblib.dump(model, model_path)
    model.booster_.save_model(str(booster_path))
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance_gain": model.booster_.feature_importance(importance_type="gain"),
            "importance_split": model.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("importance_gain", ascending=False)
    importance.to_csv(feature_importance_path, index=False, encoding="utf-8-sig")

    save_prediction_sample(meta_test, test_scores, prediction_sample_path, max_queries=50)

    used_features_path.write_text(
        json.dumps(
            {
                "original_feature_count": len(original_feature_cols),
                "used_feature_count": len(feature_cols),
                "dropped_feature_count": len(dropped_features),
                "used_features": feature_cols,
                "dropped_features": dropped_features,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    split_summary = {
        "dataset_csv": str(dataset_path),
        "feature_columns_json": str(feature_columns_path),
        "output_dir": str(output_dir),
        "sample_frac": float(args.sample_frac),
        "strict": bool(args.strict),
        "train_ratio": float(args.train_ratio),
        "valid_ratio": float(args.valid_ratio),
        "random_seed": int(args.random_seed),
        "train_course_count": int(len(train_courses)),
        "valid_course_count": int(len(valid_courses)),
        "test_course_count": int(len(test_courses)),
        "train_rows": int(len(X_train)),
        "valid_rows": int(len(X_valid)),
        "test_rows": int(len(X_test)),
        "train_queries": int(len(group_train)),
        "valid_queries": int(len(group_valid)),
        "test_queries": int(len(group_test)),
        "original_feature_count": int(len(original_feature_cols)),
        "dropped_feature_count": int(len(dropped_features)),
        "used_feature_count": int(len(feature_cols)),
        "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
        "model_path": str(model_path),
        "booster_path": str(booster_path),
        "metrics_path": str(metrics_path),
        "feature_importance_path": str(feature_importance_path),
        "prediction_sample_path": str(prediction_sample_path),
        "used_features_path": str(used_features_path),
    }
    split_summary_path.write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    print()
    print("Saved:")
    print(model_path)
    print(metrics_path)
    print(feature_importance_path)
    print(prediction_sample_path)
    print(used_features_path)
    print()
    print("Test metrics:")
    print(json.dumps(test_metrics, indent=2))
    print()
    print("Removed leakage features:")
    print("\n".join(dropped_features))
    print()
    print("Top 20 features:")
    print(importance.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
