from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


REQUIRED_STEP_COLUMNS = {
    "step_id",
    "course_id",
    "course_title",
    "step_index",
    "concept_id",
    "concept_name",
    "concept_normalized",
    "concept_type",
    "source_feature",
    "evidence",
    "confidence",
    "extraction_quality",
    "order_basis",
}

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


PROTECTED_PATTERNS = [
    r"\bantigen presentation\b",
    r"\brepresentation(s)?\b",
    r"\bpresent value\b",
    r"\bpresent moment\b",
    r"\bpresently\b",
]

EXCLUDE_RULES: Dict[str, List[str]] = {
    "assessment": [
        r"\b(final|midterm|oral|written)\s+(exam|examination|quiz|test)\b",
        r"\b(exam|quiz|midterm)\b",
        r"\bproblem set(s)?\b|\bpset(s)?\b",
        r"\bhomework\b",
        r"^(assignment|assignments)\b",
        r"\bassignment(s)?\s+(due|submission|draft|review|revision|presentation)\b",
    ],
    "presentation_deliverable": [
        r"\b(final|oral|poster|student|team|group|individual|research|paper|technical paper|case study|project|public|class|client|design|elevator|short|two-minute|progress|roundtable|proposal|idea|prototype|game|museum exhibit|policy memo)\s+presentation(s)?\b",
        r"\bpresentation(s)?\s+of\b",
        r"\bpresentation(s)?\s+and\s+(discussion|feedback|critique|review|reporting|documentation)\b",
        r"\bpresenting\s+(research|client|the project|results|outcomes)\b",
    ],
    "paper_report_deliverable": [
        r"\bfinal\s+(paper|report|essay|portfolio)\b",
        r"\b(term|research|technical|policy|position|short|individual|group)\s+(paper|report|essay)s?\s+(presentation|submission|draft|revision|workshop|preparation)\b",
        r"\b(paper|report|essay)\s+(presentation|submission|draft|revision|workshop|preparation)\b",
    ],
    "project_deliverable": [
        r"\bfinal\s+(design\s+)?project\b",
        r"\b(final\s+)?project\s+(proposal|report|presentation|presentations|review|reviews|critique|critiques|work|submission|deliverable|showcase)\b",
        r"\b(project\s+)?prototype\s+(presentation|demo|demonstration)\b",
    ],
    "course_logistics": [
        r"\bcourse\s+(overview|orientation|wrap[- ]?up|conclusion|summary)\b",
        r"\bwrap[- ]?up\b",
        r"\breview\s+session\b",
        r"\boffice\s+hours\b",
    ],
    "studio_review_deliverable": [
        r"\bfinal\s+review\b",
        r"\b(preliminary|intermediate|midterm|individual|group|project|design|structural)\s+review(s)?\b",
        r"\bpin[- ]?up\b",
        r"\bjury\b",
    ],
}

REVIEW_RULES: Dict[str, List[str]] = {
    "communication_or_writing_skill_review": [
        r"\boral presentation skills\b",
        r"\bpresentation preparation\b",
        r"\btechnical communication\b",
        r"\bwriting research papers\b",
        r"\bgrant proposal writing\b",
        r"\bproposal writing\b",
        r"\bpeer review\b",
    ],
    "project_management_review": [
        r"\bproject management\b",
        r"\bproject delivery\b",
        r"\bproject planning\b",
        r"\bdesign development\b",
    ],
    "general_review_review": [
        r"\breview of\b",
        r"\bintroduction review\b",
        r"\breviewing\b",
    ],
    "possible_presentation_review": [
        r"\bpresentation(s)?\b",
        r"\bpresenting\b",
    ],
}


def stable_id(*parts: str) -> str:
    raw = "||".join(str(part or "") for part in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def clean_space(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def weaker_confidence(left: str, right: str) -> str:
    left = left if left in CONFIDENCE_RANK else "low"
    right = right if right in CONFIDENCE_RANK else "low"
    return left if CONFIDENCE_RANK[left] <= CONFIDENCE_RANK[right] else right


def classify_step(concept_normalized: str, evidence: str) -> Tuple[str, str, str]:
    name = clean_space(concept_normalized).lower()
    evidence_text = clean_space(evidence).lower()

    for pattern in PROTECTED_PATTERNS:
        if re.search(pattern, name):
            return "keep", "protected", pattern

    for reason, patterns in EXCLUDE_RULES.items():
        for pattern in patterns:
            if re.search(pattern, name):
                return "exclude", reason, pattern

    for reason, patterns in REVIEW_RULES.items():
        for pattern in patterns:
            if re.search(pattern, name):
                return "review", reason, pattern

    return "keep", "", ""


def validate_steps_frame(steps: pd.DataFrame) -> None:
    missing = REQUIRED_STEP_COLUMNS - set(steps.columns)
    if missing:
        raise ValueError(f"Missing required step columns: {sorted(missing)}")


def add_cleaning_flags(steps: pd.DataFrame) -> pd.DataFrame:
    flagged = steps.copy()

    classifications = [
        classify_step(row.get("concept_normalized", ""), row.get("evidence", ""))
        for _, row in flagged.iterrows()
    ]

    flags = pd.DataFrame(
        classifications,
        columns=["cleaning_action", "cleaning_reason", "cleaning_rule"],
        index=flagged.index,
    )

    flagged = pd.concat([flagged, flags], axis=1)
    flagged["is_admin_or_deliverable"] = flagged["cleaning_action"].eq("exclude")
    flagged["needs_manual_review"] = flagged["cleaning_action"].eq("review")

    return flagged


def build_clean_steps(flagged_steps: pd.DataFrame, exclude_review: bool) -> pd.DataFrame:
    if exclude_review:
        keep_mask = flagged_steps["cleaning_action"].eq("keep")
    else:
        keep_mask = ~flagged_steps["cleaning_action"].eq("exclude")

    clean_steps = flagged_steps.loc[keep_mask].copy()
    clean_steps["original_step_index"] = clean_steps["step_index"]

    clean_steps = clean_steps.sort_values(["course_id", "step_index", "step_id"])
    clean_steps["clean_step_index"] = clean_steps.groupby("course_id").cumcount() + 1

    return clean_steps


def rebuild_edges_from_clean_steps(clean_steps: pd.DataFrame) -> pd.DataFrame:
    edge_rows = []

    ordered = clean_steps.sort_values(["course_id", "clean_step_index", "step_id"])

    for _, group in ordered.groupby("course_id", sort=False):
        rows = group.to_dict("records")

        for previous, current in zip(rows, rows[1:]):
            edge_rows.append(
                {
                    "edge_id": "edge_clean_" + stable_id(
                        previous["step_id"],
                        current["step_id"],
                    ),
                    "course_id": current["course_id"],
                    "course_title": current["course_title"],
                    "source_step_id": previous["step_id"],
                    "target_step_id": current["step_id"],
                    "source_concept_id": previous["concept_id"],
                    "target_concept_id": current["concept_id"],
                    "relation_type": "taught_before",
                    "evidence_type": current.get("order_basis", ""),
                    "confidence": weaker_confidence(
                        previous.get("confidence", "low"),
                        current.get("confidence", "low"),
                    ),
                    "edge_generation": "rebuilt_after_cleaning",
                }
            )

    return pd.DataFrame(edge_rows)


def rebuild_concept_catalog(clean_steps: pd.DataFrame) -> pd.DataFrame:
    if clean_steps.empty:
        return pd.DataFrame(
            columns=[
                "concept_id",
                "concept_name",
                "concept_normalized",
                "example_course_id",
                "example_course_title",
                "course_count",
                "step_count",
            ]
        )

    grouped = (
        clean_steps
        .groupby("concept_id", dropna=False)
        .agg(
            concept_name=("concept_name", "first"),
            concept_normalized=("concept_normalized", "first"),
            example_course_id=("course_id", "first"),
            example_course_title=("course_title", "first"),
            course_count=("course_id", "nunique"),
            step_count=("step_id", "count"),
        )
        .reset_index()
        .sort_values(["course_count", "step_count", "concept_normalized"], ascending=[False, False, True])
    )

    return grouped


def build_course_cleaning_status(flagged_steps: pd.DataFrame, clean_steps: pd.DataFrame) -> pd.DataFrame:
    original = (
        flagged_steps
        .groupby(["course_id", "course_title"], dropna=False)
        .agg(
            original_step_count=("step_id", "count"),
            excluded_step_count=("cleaning_action", lambda s: int((s == "exclude").sum())),
            review_step_count=("cleaning_action", lambda s: int((s == "review").sum())),
        )
        .reset_index()
    )

    kept = (
        clean_steps
        .groupby("course_id", dropna=False)
        .agg(clean_step_count=("step_id", "count"))
        .reset_index()
    )

    status = original.merge(kept, on="course_id", how="left")
    status["clean_step_count"] = status["clean_step_count"].fillna(0).astype(int)
    status["removed_ratio"] = status["excluded_step_count"] / status["original_step_count"].replace(0, pd.NA)
    status["is_empty_after_cleaning"] = status["clean_step_count"].eq(0)

    return status.sort_values(["excluded_step_count", "review_step_count"], ascending=[False, False])


def build_summary(flagged_steps: pd.DataFrame, clean_steps: pd.DataFrame, clean_edges: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"metric": "original_steps", "value": len(flagged_steps)},
        {"metric": "clean_steps", "value": len(clean_steps)},
        {"metric": "excluded_steps", "value": int(flagged_steps["cleaning_action"].eq("exclude").sum())},
        {"metric": "review_steps", "value": int(flagged_steps["cleaning_action"].eq("review").sum())},
        {"metric": "original_courses", "value": flagged_steps["course_id"].nunique()},
        {"metric": "clean_courses", "value": clean_steps["course_id"].nunique()},
        {"metric": "clean_edges", "value": len(clean_edges)},
        {"metric": "clean_concepts", "value": clean_steps["concept_id"].nunique()},
    ]

    action_counts = flagged_steps["cleaning_action"].value_counts().to_dict()
    for action, count in action_counts.items():
        rows.append({"metric": f"action_{action}", "value": int(count)})

    reason_counts = flagged_steps.loc[
        flagged_steps["cleaning_reason"].astype(str).str.len() > 0,
        "cleaning_reason",
    ].value_counts().to_dict()

    for reason, count in reason_counts.items():
        rows.append({"metric": f"reason_{reason}", "value": int(count)})

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Flag and remove admin/deliverable-like concept steps before graph ranking."
    )
    parser.add_argument("--steps", required=True, help="Path to mit_course_ordered_steps.csv")
    parser.add_argument("--output-dir", required=True, help="Directory for cleaned graph outputs")
    parser.add_argument(
        "--exclude-review",
        action="store_true",
        help="Also remove rows marked for manual review. Default removes only clear admin/deliverable rows.",
    )
    args = parser.parse_args()

    steps_path = Path(args.steps)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not steps_path.exists():
        raise FileNotFoundError(steps_path)

    steps = pd.read_csv(steps_path)
    validate_steps_frame(steps)

    flagged_steps = add_cleaning_flags(steps)
    clean_steps = build_clean_steps(flagged_steps, exclude_review=args.exclude_review)
    clean_edges = rebuild_edges_from_clean_steps(clean_steps)
    clean_concepts = rebuild_concept_catalog(clean_steps)
    cleaning_status = build_course_cleaning_status(flagged_steps, clean_steps)
    summary = build_summary(flagged_steps, clean_steps, clean_edges)

    audit = flagged_steps.loc[
        flagged_steps["cleaning_action"].isin(["exclude", "review"])
    ].copy()

    flagged_steps.to_csv(output_dir / "mit_course_ordered_steps_flagged.csv", index=False)
    clean_steps.to_csv(output_dir / "mit_course_ordered_steps_clean.csv", index=False)
    clean_edges.to_csv(output_dir / "mit_course_step_edges_clean.csv", index=False)
    clean_concepts.to_csv(output_dir / "mit_raw_concept_catalog_clean.csv", index=False)
    audit.to_csv(output_dir / "mit_ordered_step_cleaning_audit.csv", index=False)
    cleaning_status.to_csv(output_dir / "mit_course_cleaning_status.csv", index=False)
    summary.to_csv(output_dir / "mit_ordered_step_cleaning_summary.csv", index=False)

    print(f"Original steps: {len(flagged_steps)}")
    print(f"Clean steps: {len(clean_steps)}")
    print(f"Excluded steps: {int(flagged_steps['cleaning_action'].eq('exclude').sum())}")
    print(f"Review steps: {int(flagged_steps['cleaning_action'].eq('review').sum())}")
    print(f"Clean edges: {len(clean_edges)}")
    print(f"Clean concepts: {clean_steps['concept_id'].nunique()}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
