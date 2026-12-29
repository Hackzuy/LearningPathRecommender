from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = (
    ROOT
    / "data"
    / "processed"
    / "06_LLM_output"
    / "11_graph_features"
    / "concept_graph_features.csv"
)

DEFAULT_OUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "06_LLM_output"
    / "18_api_outputs"
    / "concept_whitelists"
)

DEFAULT_MODEL = "gpt-4o-mini"

NOISE_PATTERNS = [
    r"\bcommunication exercise\b",
    r"\boral presentations?\b",
    r"\bfeedback\b",
    r"\bpresentation\b",
    r"\bproject\b",
    r"\bproposal\b",
    r"\breport\b",
    r"\bcritique\b",
    r"\bworkshop\b",
    r"\bassignment\b",
    r"\bproblem set\b",
    r"\bexam\b",
    r"\bquiz\b",
    r"\blecture\b",
    r"\brecitation\b",
    r"\bsyllabus\b",
    r"\bcourse overview\b",
    r"\badministrative\b",
    r"\bshop\b",
    r"\bintroduction to shop\b",
]


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def safe_slug(value: str) -> str:
    value = clean_text(value)
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return value or "unknown"


def regex_noise_reason(concept: str) -> str:
    norm = normalize_text(concept)

    for pattern in NOISE_PATTERNS:
        if re.search(pattern, norm):
            return "Detected by rule as project/activity/logistic concept."

    return ""


def extract_openai_text(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]

    texts: list[str] = []

    for item in payload.get("output", []) or []:
        for content in item.get("content", []) or []:
            if not isinstance(content, dict):
                continue

            if content.get("type") in {"output_text", "text"}:
                text = content.get("text")
                if isinstance(text, str):
                    texts.append(text)

    return "\n".join(texts).strip()


def build_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "concept_name": {"type": "string"},
                        "decision": {
                            "type": "string",
                            "enum": ["allow", "maybe", "exclude"],
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["concept_name", "decision", "reason"],
                },
            }
        },
        "required": ["items"],
    }


def call_openai_classifier(
    *,
    api_key: str,
    model: str,
    topic_name: str,
    root_topic_name: str,
    concepts: list[str],
    timeout: int = 90,
) -> list[dict[str, str]]:
    system_prompt = """
You classify concept names for a learning-path recommender.

Goal:
Create a whitelist for concepts that can be shown to the learner and used as recommendation outputs.

Decisions:
- allow: real learning concept, skill, method, theory, tool, technique, or domain knowledge.
- maybe: vague but still possibly useful learning concept.
- exclude: project phase, presentation, feedback session, assignment, workshop logistics, admin item, course-specific task, non-learning activity, or noisy label.

Rules:
- Do not invent concepts.
- Do not rename concepts.
- Return every input concept exactly once.
- Keep real academic/technical concepts even if they are broad.
- Exclude things a learner would not naturally say they know as a knowledge concept.
""".strip()

    user_payload = {
        "root_topic_name": root_topic_name,
        "topic_name": topic_name,
        "concepts": concepts,
    }

    body = {
        "model": model,
        "store": False,
        "input": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "concept_whitelist_classification",
                "schema": build_schema(),
                "strict": True,
            }
        },
    }

    response = requests.post(
        "https://api.openai.com/v1/responses",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=timeout,
    )
    response.raise_for_status()

    text = extract_openai_text(response.json())
    parsed = json.loads(text)

    return parsed.get("items", [])


def classify_with_fallback(
    *,
    api_key: str,
    model: str,
    topic_name: str,
    root_topic_name: str,
    concepts: list[str],
    dry_run: bool,
) -> list[dict[str, str]]:
    input_by_norm = {normalize_text(name): name for name in concepts}

    if dry_run:
        rows = []
        for name in concepts:
            reason = regex_noise_reason(name)
            rows.append(
                {
                    "concept_name": name,
                    "decision": "exclude" if reason else "allow",
                    "reason": reason or "Dry-run rule fallback: no obvious noise detected.",
                    "method": "rule_dry_run",
                }
            )
        return rows

    try:
        print(f"[OPENAI] Classifying {len(concepts)} concepts for: {topic_name}", flush=True)

        items = call_openai_classifier(
            api_key=api_key,
            model=model,
            topic_name=topic_name,
            root_topic_name=root_topic_name,
            concepts=concepts,
        )

        rows = []
        seen_norms = set()

        for item in items:
            raw_name = clean_text(item.get("concept_name"))
            norm = normalize_text(raw_name)

            if norm not in input_by_norm:
                continue

            decision = clean_text(item.get("decision")).lower()
            if decision not in {"allow", "maybe", "exclude"}:
                decision = "maybe"

            rows.append(
                {
                    "concept_name": input_by_norm[norm],
                    "decision": decision,
                    "reason": clean_text(item.get("reason")) or "No reason provided.",
                    "method": "openai",
                }
            )
            seen_norms.add(norm)

        # Safety: if OpenAI forgets any item, keep it unless regex says it is obvious noise.
        for norm, original_name in input_by_norm.items():
            if norm in seen_norms:
                continue

            reason = regex_noise_reason(original_name)

            rows.append(
                {
                    "concept_name": original_name,
                    "decision": "exclude" if reason else "allow",
                    "reason": reason or "OpenAI omitted item; kept by safe fallback.",
                    "method": "fallback_missing_item",
                }
            )

        return rows

    except Exception as exc:
        print(f"[OPENAI] Failed. Using rule fallback. Error: {exc}", flush=True)

        rows = []
        for name in concepts:
            reason = regex_noise_reason(name)
            rows.append(
                {
                    "concept_name": name,
                    "decision": "exclude" if reason else "allow",
                    "reason": reason or "OpenAI failed; no obvious noise detected by rule fallback.",
                    "method": "rule_fallback_error",
                }
            )

        return rows


def chunk_list(values: list[str], chunk_size: int) -> list[list[str]]:
    return [values[i : i + chunk_size] for i in range(0, len(values), chunk_size)]


def prepare_topic_concepts(topic_df: pd.DataFrame) -> pd.DataFrame:
    df = topic_df.copy()

    required_cols = ["topic_folder", "topic_name", "root_topic_name", "concept_name"]
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in ["course_occurrence_count", "all_degree", "mean_normalized_position"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    sort_cols = []
    ascending = []

    if "course_occurrence_count" in df.columns:
        sort_cols.append("course_occurrence_count")
        ascending.append(False)

    if "all_degree" in df.columns:
        sort_cols.append("all_degree")
        ascending.append(False)

    if sort_cols:
        df = df.sort_values(sort_cols, ascending=ascending)

    keep_cols = [
        col
        for col in [
            "topic_folder",
            "topic_name",
            "root_topic_name",
            "concept_id",
            "concept_name",
            "course_occurrence_count",
            "all_degree",
            "mean_normalized_position",
        ]
        if col in df.columns
    ]

    df = df[keep_cols].drop_duplicates(subset=["concept_name"]).reset_index(drop=True)
    df["concept_name"] = df["concept_name"].map(clean_text)
    df = df[df["concept_name"].ne("")].reset_index(drop=True)

    return df


def build_topic_whitelist(
    *,
    topic_df: pd.DataFrame,
    out_dir: Path,
    api_key: str,
    model: str,
    batch_size: int,
    dry_run: bool,
    force: bool,
    sleep_seconds: float,
) -> pd.DataFrame:
    topic_folder = clean_text(topic_df["topic_folder"].iloc[0])
    topic_name = clean_text(topic_df["topic_name"].iloc[0])
    root_topic_name = clean_text(topic_df["root_topic_name"].iloc[0])

    out_path = out_dir / f"{safe_slug(topic_folder)}_allowed_concepts.csv"

    if out_path.exists() and not force:
        print(f"[SKIP] Existing whitelist: {out_path}", flush=True)
        return pd.read_csv(out_path)

    prepared = prepare_topic_concepts(topic_df)
    concept_names = prepared["concept_name"].tolist()

    rows = []

    for batch_index, batch in enumerate(chunk_list(concept_names, batch_size), start=1):
        print(
            f"[TOPIC] {topic_folder} | {topic_name} | batch {batch_index} | {len(batch)} concepts",
            flush=True,
        )

        batch_rows = classify_with_fallback(
            api_key=api_key,
            model=model,
            topic_name=topic_name,
            root_topic_name=root_topic_name,
            concepts=batch,
            dry_run=dry_run,
        )

        for row in batch_rows:
            row["topic_folder"] = topic_folder
            row["topic_name"] = topic_name
            row["root_topic_name"] = root_topic_name

        rows.extend(batch_rows)

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    classified = pd.DataFrame(rows)

    result = prepared.merge(
        classified[
            [
                "topic_folder",
                "topic_name",
                "root_topic_name",
                "concept_name",
                "decision",
                "reason",
                "method",
            ]
        ],
        on=["topic_folder", "topic_name", "root_topic_name", "concept_name"],
        how="left",
    )

    result["decision"] = result["decision"].fillna("allow")
    result["reason"] = result["reason"].fillna("Missing classification; kept by default.")
    result["method"] = result["method"].fillna("fallback_missing_merge")
    result["allowed_for_dropdown"] = result["decision"].isin(["allow", "maybe"])
    result["allowed_for_recommendation"] = result["decision"].isin(["allow", "maybe"])

    sort_cols = []
    ascending = []

    for col, asc in [
        ("allowed_for_recommendation", False),
        ("decision", True),
        ("course_occurrence_count", False),
        ("all_degree", False),
    ]:
        if col in result.columns:
            sort_cols.append(col)
            ascending.append(asc)

    if sort_cols:
        result = result.sort_values(
            by=sort_cols,
            ascending=ascending,
        ).reset_index(drop=True)
    else:
        result = result.reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"[WRITE] {out_path}", flush=True)

    return result


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()

    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--topic-folder", type=str, default="")
    parser.add_argument("--all-topics", action="store_true")
    parser.add_argument("--model", type=str, default=os.getenv("OPENAI_CLEANER_MODEL", DEFAULT_MODEL))
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.5)

    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "")

    if not api_key and not args.dry_run:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to .env or run with --dry-run."
        )

    if not args.input_csv.exists():
        raise FileNotFoundError(args.input_csv)

    df = pd.read_csv(args.input_csv)

    required_cols = ["topic_folder", "topic_name", "root_topic_name", "concept_name"]
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.topic_folder:
        topic_folders = [args.topic_folder]
    elif args.all_topics:
        topic_folders = sorted(df["topic_folder"].dropna().astype(str).unique().tolist())
    else:
        raise RuntimeError("Use either --topic-folder <folder> or --all-topics.")

    all_results = []

    for i, topic_folder in enumerate(topic_folders, start=1):
        topic_df = df[df["topic_folder"].astype(str).eq(str(topic_folder))].copy()

        if topic_df.empty:
            print(f"[WARN] Topic not found: {topic_folder}", flush=True)
            continue

        topic_name = clean_text(topic_df["topic_name"].iloc[0])
        print(f"\n[{i}/{len(topic_folders)}] Building whitelist for {topic_folder} | {topic_name}", flush=True)

        result = build_topic_whitelist(
            topic_df=topic_df,
            out_dir=args.out_dir,
            api_key=api_key,
            model=args.model,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            force=args.force,
            sleep_seconds=args.sleep_seconds,
        )

        all_results.append(result)

    if all_results:
        merged = pd.concat(all_results, ignore_index=True)
        merged_out = args.out_dir / "allowed_concepts_all_topics.csv"
        merged.to_csv(merged_out, index=False, encoding="utf-8-sig")

        summary = {
            "input_csv": str(args.input_csv),
            "out_dir": str(args.out_dir),
            "topic_count": len(all_results),
            "row_count": int(len(merged)),
            "decision_counts": merged["decision"].value_counts(dropna=False).to_dict(),
            "method_counts": merged["method"].value_counts(dropna=False).to_dict(),
            "allowed_for_recommendation_count": int(merged["allowed_for_recommendation"].sum()),
        }

        summary_out = args.out_dir / "allowed_concepts_build_summary.json"
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\n[WRITE] {merged_out}", flush=True)
        print(f"[WRITE] {summary_out}", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
