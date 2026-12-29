from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

IGNORE_MERGE_WORDS = {
    "part",
    "book",
    "books",
    "continued",
    "continuation",
    "revisited",
}

USELESS_EXACT_NAMES = {
    "course introduction",
    "course overview",
    "course introduction and overview",
    "course overview and introduction",
    "introduction and overview",
    "overview and introduction",
    "course summary",
    "course conclusion",
    "summary and conclusion",
    "conclusion and summary",
    "final wrap up",
    "final wrap-up",
    "wrap up",
    "wrap-up",
    "course wrap up",
    "course wrap-up",
}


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
    text = text.replace("’", "'")
    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = re.sub(r"[-_/]", " ", text)
    text = re.sub(r"\b(\w+)'s\b", r"\1", text)
    text = re.sub(r"[^a-z0-9+#. ]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def stable_id(*parts: str) -> str:
    raw = "||".join(str(part or "") for part in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def title_from_tokens(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+", " ", text).strip()
    return text.title()


def tokenize_with_original(value: Any) -> list[tuple[str, str]]:
    text = clean_text(value)
    raw_tokens = re.findall(r"[A-Za-z0-9+#.]+", text)

    pairs: list[tuple[str, str]] = []
    for token in raw_tokens:
        norm = normalize_name(token)
        if not norm:
            continue
        pairs.append((token, norm))

    return pairs


def filtered_tokens(value: Any) -> list[tuple[str, str]]:
    tokens = tokenize_with_original(value)
    return [
        (original, norm)
        for original, norm in tokens
        if norm not in IGNORE_MERGE_WORDS
    ]


def canonical_name_from_pair(source_name: str, target_name: str) -> str:
    source_tokens = filtered_tokens(source_name)
    target_tokens = filtered_tokens(target_name)

    target_norms = {norm for _, norm in target_tokens}

    shared_tokens: list[str] = []
    seen: set[str] = set()

    for original, norm in source_tokens:
        if norm in target_norms and norm not in seen:
            shared_tokens.append(original)
            seen.add(norm)

    if shared_tokens:
        return title_from_tokens(shared_tokens)

    source_clean = remove_ignore_words_from_name(source_name)
    target_clean = remove_ignore_words_from_name(target_name)

    if len(source_clean) <= len(target_clean):
        return source_clean.title()
    return target_clean.title()


def canonical_name_from_component(names: list[str]) -> str:
    names = [clean_text(name) for name in names if clean_text(name)]

    if not names:
        return "Unnamed Concept"

    if len(names) == 1:
        return remove_ignore_words_from_name(names[0]).title()

    tokenized = [filtered_tokens(name) for name in names]
    common_norms = {norm for _, norm in tokenized[0]}

    for tokens in tokenized[1:]:
        common_norms &= {norm for _, norm in tokens}

    shared_tokens: list[str] = []
    seen: set[str] = set()

    for original, norm in tokenized[0]:
        if norm in common_norms and norm not in seen:
            shared_tokens.append(original)
            seen.add(norm)

    if shared_tokens:
        return title_from_tokens(shared_tokens)

    pair_name = canonical_name_from_pair(names[0], names[1])
    if pair_name:
        return pair_name

    shortest = min(names, key=len)
    return remove_ignore_words_from_name(shortest).title()


def remove_ignore_words_from_name(value: Any) -> str:
    tokens = filtered_tokens(value)
    kept = [original for original, _ in tokens]
    return title_from_tokens(kept)


def is_useless_learning_concept(name: Any) -> bool:
    norm = normalize_name(name)

    if norm in USELESS_EXACT_NAMES:
        return True

    # Removes pure course-structure labels without deleting real concepts like
    # "Introduction to Linear Programming".
    if re.fullmatch(r"(course )?(introduction|overview|summary|conclusion)", norm):
        return True

    if re.fullmatch(r"(course )?(introduction|overview) (and|&) (overview|introduction)", norm):
        return True

    return False


class DSU:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item

        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])

        return self.parent[item]

    def union(self, a: str, b: str) -> None:
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:
            self.parent[root_b] = root_a

    def components(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}

        for item in list(self.parent):
            root = self.find(item)
            groups.setdefault(root, []).append(item)

        return groups


def find_first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    return ""


def infer_order_column(steps: pd.DataFrame) -> str:
    candidates = [
        "step_index",
        "step_order",
        "order_index",
        "step_number",
        "position",
        "_step_index_num",
    ]

    for col in candidates:
        if col in steps.columns:
            return col

    steps["_original_row_order"] = range(len(steps))
    return "_original_row_order"


def collect_useless_concept_ids(candidates: pd.DataFrame) -> set[str]:
    useless = candidates[candidates["tag"].str.lower().eq("useless")].copy()

    useless_ids: set[str] = set()

    for _, row in useless.iterrows():
        source_id = clean_text(row.get("source_concept_id"))
        target_id = clean_text(row.get("target_concept_id"))
        source_name = clean_text(row.get("source_concept_name"))
        target_name = clean_text(row.get("target_concept_name"))

        if is_useless_learning_concept(source_name) and source_id:
            useless_ids.add(source_id)

        if is_useless_learning_concept(target_name) and target_id:
            useless_ids.add(target_id)

    return useless_ids


def build_merge_components(candidates: pd.DataFrame) -> DSU:
    safe = candidates[candidates["tag"].str.lower().eq("safe")].copy()

    dsu = DSU()

    for _, row in safe.iterrows():
        source_id = clean_text(row.get("source_concept_id"))
        target_id = clean_text(row.get("target_concept_id"))

        if not source_id or not target_id:
            continue

        dsu.union(source_id, target_id)

    return dsu


def build_canonical_mapping(
    nodes: pd.DataFrame,
    candidates: pd.DataFrame,
    useless_ids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    name_col = find_first_existing_column(nodes, ["concept_name", "final_concept_name"])
    norm_col = find_first_existing_column(nodes, ["concept_normalized", "normalized_concept_name"])
    type_col = find_first_existing_column(nodes, ["concept_type_main", "concept_type", "final_concept_type"])

    if not name_col:
        raise ValueError("Could not find concept name column in nodes file.")

    if "concept_id" not in nodes.columns:
        raise ValueError("nodes file must contain concept_id.")

    dsu = build_merge_components(candidates)
    components = dsu.components()

    id_to_name = dict(zip(nodes["concept_id"], nodes[name_col]))
    id_to_type = dict(zip(nodes["concept_id"], nodes[type_col])) if type_col else {}

    mapping_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []

    assigned_ids: set[str] = set()

    for _, ids in components.items():
        ids = [concept_id for concept_id in ids if concept_id not in useless_ids]

        if not ids:
            continue

        names = [clean_text(id_to_name.get(concept_id)) for concept_id in ids]
        canonical_name = canonical_name_from_component(names)
        canonical_norm = normalize_name(canonical_name)

        types = [clean_text(id_to_type.get(concept_id)) for concept_id in ids if clean_text(id_to_type.get(concept_id))]
        canonical_type = types[0] if types else ""

        canonical_id = "concept_" + stable_id(canonical_norm, canonical_type)

        component_rows.append(
            {
                "canonical_concept_id": canonical_id,
                "canonical_concept_name": canonical_name,
                "canonical_concept_normalized": canonical_norm,
                "canonical_concept_type": canonical_type,
                "merged_old_concept_ids": " | ".join(ids),
                "merged_old_concept_names": " | ".join(names),
                "n_merged_concepts": len(ids),
            }
        )

        for old_id, old_name in zip(ids, names):
            assigned_ids.add(old_id)

            mapping_rows.append(
                {
                    "old_concept_id": old_id,
                    "old_concept_name": old_name,
                    "canonical_concept_id": canonical_id,
                    "canonical_concept_name": canonical_name,
                    "canonical_concept_normalized": canonical_norm,
                    "canonical_concept_type": canonical_type,
                    "merge_action": "safe_merge",
                }
            )

    for _, row in nodes.iterrows():
        old_id = clean_text(row.get("concept_id"))

        if not old_id or old_id in assigned_ids or old_id in useless_ids:
            continue

        old_name = clean_text(row.get(name_col))
        old_type = clean_text(row.get(type_col)) if type_col else ""
        old_norm = clean_text(row.get(norm_col)) if norm_col else normalize_name(old_name)

        mapping_rows.append(
            {
                "old_concept_id": old_id,
                "old_concept_name": old_name,
                "canonical_concept_id": old_id,
                "canonical_concept_name": old_name,
                "canonical_concept_normalized": old_norm,
                "canonical_concept_type": old_type,
                "merge_action": "kept_original",
            }
        )

    mapping = pd.DataFrame(mapping_rows)
    components_df = pd.DataFrame(component_rows)

    return mapping, components_df


def apply_mapping_to_steps(
    steps: pd.DataFrame,
    mapping: pd.DataFrame,
    useless_ids: set[str],
) -> pd.DataFrame:
    if "concept_id" not in steps.columns:
        raise ValueError("ordered steps file must contain concept_id.")

    steps_out = steps.copy()

    before = len(steps_out)
    steps_out = steps_out[~steps_out["concept_id"].isin(useless_ids)].copy()
    after = len(steps_out)

    print(f"Removed useless step rows: {before - after}")

    map_id = dict(zip(mapping["old_concept_id"], mapping["canonical_concept_id"]))
    map_name = dict(zip(mapping["old_concept_id"], mapping["canonical_concept_name"]))
    map_norm = dict(zip(mapping["old_concept_id"], mapping["canonical_concept_normalized"]))
    map_type = dict(zip(mapping["old_concept_id"], mapping["canonical_concept_type"]))

    steps_out["original_concept_id_before_safe_merge"] = steps_out["concept_id"]
    steps_out["concept_id"] = steps_out["concept_id"].map(map_id).fillna(steps_out["concept_id"])

    if "concept_name" in steps_out.columns:
        steps_out["concept_name"] = steps_out["original_concept_id_before_safe_merge"].map(map_name).fillna(steps_out["concept_name"])

    if "concept_normalized" in steps_out.columns:
        steps_out["concept_normalized"] = steps_out["original_concept_id_before_safe_merge"].map(map_norm).fillna(steps_out["concept_normalized"])

    if "concept_type" in steps_out.columns:
        steps_out["concept_type"] = steps_out["original_concept_id_before_safe_merge"].map(map_type).fillna(steps_out["concept_type"])

    return steps_out


def collapse_consecutive_duplicate_concepts(steps: pd.DataFrame) -> pd.DataFrame:
    if "course_id" not in steps.columns:
        raise ValueError("ordered steps file must contain course_id.")

    order_col = infer_order_column(steps)

    sort_cols = ["course_id", order_col]
    if "step_id" in steps.columns:
        sort_cols.append("step_id")

    ordered = steps.sort_values(sort_cols).copy()

    keep_indices: list[int] = []

    for _, group in ordered.groupby("course_id", sort=False):
        previous_concept_id = None

        for idx, row in group.iterrows():
            current_concept_id = clean_text(row.get("concept_id"))

            if current_concept_id == previous_concept_id:
                continue

            keep_indices.append(idx)
            previous_concept_id = current_concept_id

    collapsed = ordered.loc[keep_indices].copy()

    return collapsed.reset_index(drop=True)


def rebuild_taught_before_edges(steps: pd.DataFrame) -> pd.DataFrame:
    if "course_id" not in steps.columns:
        raise ValueError("ordered steps file must contain course_id.")

    order_col = infer_order_column(steps)

    sort_cols = ["course_id", order_col]
    if "step_id" in steps.columns:
        sort_cols.append("step_id")

    ordered = steps.sort_values(sort_cols).copy()

    rows: list[dict[str, Any]] = []

    for course_id, group in ordered.groupby("course_id", sort=False):
        group = group.reset_index(drop=True)

        for i in range(len(group) - 1):
            source = group.iloc[i]
            target = group.iloc[i + 1]

            source_concept_id = clean_text(source.get("concept_id"))
            target_concept_id = clean_text(target.get("concept_id"))

            if not source_concept_id or not target_concept_id:
                continue

            if source_concept_id == target_concept_id:
                continue

            source_step_id = clean_text(source.get("step_id", f"{course_id}_step_{i}"))
            target_step_id = clean_text(target.get("step_id", f"{course_id}_step_{i + 1}"))

            edge_id = "edge_" + stable_id(
                clean_text(course_id),
                source_step_id,
                target_step_id,
                source_concept_id,
                target_concept_id,
                "taught_before",
            )

            rows.append(
                {
                    "edge_id": edge_id,
                    "course_id": clean_text(course_id),
                    "course_title": clean_text(source.get("course_title")),
                    "source_step_id": source_step_id,
                    "target_step_id": target_step_id,
                    "source_concept_id": source_concept_id,
                    "target_concept_id": target_concept_id,
                    "source_concept_name": clean_text(source.get("concept_name")),
                    "target_concept_name": clean_text(target.get("concept_name")),
                    "relation_type": "taught_before",
                    "weight": 1.0,
                    "edge_generation": "rebuilt_after_safe_merge_and_useless_removal",
                }
            )

    return pd.DataFrame(rows)


def build_merged_nodes(mapping: pd.DataFrame, merged_steps: pd.DataFrame) -> pd.DataFrame:
    used_concepts = set(merged_steps["concept_id"].dropna().astype(str))

    nodes = (
        mapping[["canonical_concept_id", "canonical_concept_name", "canonical_concept_normalized", "canonical_concept_type"]]
        .drop_duplicates()
        .rename(
            columns={
                "canonical_concept_id": "concept_id",
                "canonical_concept_name": "concept_name",
                "canonical_concept_normalized": "concept_normalized",
                "canonical_concept_type": "concept_type",
            }
        )
    )

    nodes = nodes[nodes["concept_id"].isin(used_concepts)].copy()

    step_counts = (
        merged_steps.groupby("concept_id")
        .size()
        .reset_index(name="step_count_after_merge")
    )

    course_counts = (
        merged_steps.groupby("concept_id")["course_id"]
        .nunique()
        .reset_index(name="course_count_after_merge")
    )

    nodes = nodes.merge(step_counts, on="concept_id", how="left")
    nodes = nodes.merge(course_counts, on="concept_id", how="left")

    return nodes.sort_values(["course_count_after_merge", "step_count_after_merge", "concept_name"], ascending=[False, False, True])


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--nodes-csv",
        default="data/processed/06_LLM_output/04_manual_review_applied/mit_raw_concept_catalog_manual_reviewed.csv",
    )
    parser.add_argument(
        "--ordered-steps-csv",
        default="data/processed/06_LLM_output/04_manual_review_applied/mit_course_ordered_steps_manual_reviewed.csv",
    )
    parser.add_argument(
        "--tagged-candidates-csv",
        default="data/processed/06_LLM_output/06_name_only_merge_candidates/merge_candidates_name_only_tagged_safe_risky_useless.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/07_safe_merged_concept_graph",
    )

    args = parser.parse_args()

    nodes_path = resolve_project_path(args.nodes_csv)
    steps_path = resolve_project_path(args.ordered_steps_csv)
    candidates_path = resolve_project_path(args.tagged_candidates_csv)
    output_dir = resolve_project_path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    steps = pd.read_csv(steps_path, dtype=str).fillna("")
    candidates = pd.read_csv(candidates_path, dtype=str).fillna("")

    if "tag" not in candidates.columns:
        raise ValueError("Tagged candidates file must contain a 'tag' column with values safe/risky/useless.")

    candidates["tag"] = candidates["tag"].str.lower().str.strip()

    useless_ids = collect_useless_concept_ids(candidates)

    mapping, components = build_canonical_mapping(
        nodes=nodes,
        candidates=candidates,
        useless_ids=useless_ids,
    )

    merged_steps = apply_mapping_to_steps(
        steps=steps,
        mapping=mapping,
        useless_ids=useless_ids,
    )

    merged_steps = collapse_consecutive_duplicate_concepts(merged_steps)

    merged_edges = rebuild_taught_before_edges(merged_steps)

    merged_nodes = build_merged_nodes(
        mapping=mapping,
        merged_steps=merged_steps,
    )

    useless_removed = nodes[nodes["concept_id"].isin(useless_ids)].copy()

    mapping.to_csv(output_dir / "concept_merge_mapping.csv", index=False, encoding="utf-8-sig")
    components.to_csv(output_dir / "safe_merge_components.csv", index=False, encoding="utf-8-sig")
    useless_removed.to_csv(output_dir / "useless_concepts_removed.csv", index=False, encoding="utf-8-sig")
    merged_nodes.to_csv(output_dir / "concept_nodes_safe_merged.csv", index=False, encoding="utf-8-sig")
    merged_steps.to_csv(output_dir / "mit_course_ordered_steps_safe_merged.csv", index=False, encoding="utf-8-sig")
    merged_edges.to_csv(output_dir / "mit_course_step_edges_safe_merged.csv", index=False, encoding="utf-8-sig")

    summary = {
        "input_nodes": int(len(nodes)),
        "input_ordered_steps": int(len(steps)),
        "safe_candidate_rows": int(candidates["tag"].eq("safe").sum()),
        "risky_candidate_rows_ignored": int(candidates["tag"].eq("risky").sum()),
        "useless_candidate_rows": int(candidates["tag"].eq("useless").sum()),
        "useless_concepts_removed": int(len(useless_ids)),
        "safe_merge_components": int(len(components)),
        "output_nodes": int(len(merged_nodes)),
        "output_ordered_steps": int(len(merged_steps)),
        "output_taught_before_edges": int(len(merged_edges)),
        "ignored_merge_words": sorted(IGNORE_MERGE_WORDS),
        "output_dir": str(output_dir),
    }

    (output_dir / "safe_merge_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()