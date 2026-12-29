from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import pandas as pd
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

FEATURE_PRIORITY = [
    "calendar",
    "syllabus",
    "readings",
    "lecture_notes",
    "lecture_slides",
]

ALLOWED_SOURCE_FEATURES = set(FEATURE_PRIORITY) | {"mixed", "unknown"}

ALLOWED_CONCEPT_TYPES = {
    "concept",
    "method",
    "tool",
    "theory",
    "application",
    "project_phase",
}

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}

SOURCE_CONFIDENCE = {
    "calendar": "high",
    "syllabus": "medium",
    "readings": "medium",
    "lecture_notes": "medium",
    "lecture_slides": "medium",
    "mixed": "medium",
    "unknown": "low",
}

ORDER_CONFIDENCE = {
    "calendar": "high",
    "syllabus": "medium",
    "readings": "medium",
    "lecture_notes": "medium",
    "lecture_slides": "medium",
    "mixed": "medium",
    "inferred": "low",
    "unknown": "low",
}

FATAL_ERROR_MARKERS = [
    "insufficient_quota",
    "invalid_api_key",
    "authentication",
    "unauthorized",
    "billing",
]


def utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def weaker_confidence(left: str, right: str) -> str:
    left = left if left in CONFIDENCE_RANK else "low"
    right = right if right in CONFIDENCE_RANK else "low"
    return left if CONFIDENCE_RANK[left] <= CONFIDENCE_RANK[right] else right


def stable_id(*parts: str) -> str:
    raw = "||".join(str(p or "") for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def clean_space(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def limit_words(text: str, max_words: int) -> str:
    words = clean_space(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def normalize_concept_name(value: str) -> str:
    value = clean_space(value).lower()
    value = re.sub(r"[^a-z0-9+#. /&-]+", "", value)
    value = re.sub(r"\s+", " ", value).strip(" -/")
    return value


def normalize_feature_name(value: Any) -> str:
    value = clean_space(value).lower()
    return value if value in ALLOWED_SOURCE_FEATURES else "unknown"


def parse_source_features(value: str) -> Set[str]:
    features = set()
    for part in str(value or "").split("|"):
        feature = clean_space(part).lower()
        if feature in FEATURE_PRIORITY:
            features.add(feature)
    return features


def ordered_unique_features(values: List[str]) -> List[str]:
    seen = set()
    ordered = []
    for value in values:
        feature = clean_space(value).lower()
        if feature in FEATURE_PRIORITY and feature not in seen:
            seen.add(feature)
            ordered.append(feature)
    return ordered


def truncate_feature_text(feature_type: str, text: str, max_words: int) -> str:
    base_limits = {
        "calendar": max_words,
        "syllabus": min(max_words, 1200),
        "readings": min(max_words, 1500),
        "lecture_notes": min(max_words, 1500),
        "lecture_slides": min(max_words, 900),
    }
    return limit_words(text, base_limits.get(feature_type, max_words))


def build_course_package(group: pd.DataFrame, max_total_words: int) -> Dict[str, Any]:
    first = group.iloc[0]

    meta = {
        "course_id": clean_space(first.get("course_id")),
        "course_title": clean_space(first.get("course_title")),
        "course_url": clean_space(first.get("course_url")),
        "root_topics": clean_space(first.get("root_topics")),
        "topics": clean_space(first.get("topics")),
        "level": clean_space(first.get("level")),
        "description": clean_space(first.get("description")),
    }

    sections: List[str] = []
    if meta["description"]:
        sections.append(f"[COURSE DESCRIPTION]\n{limit_words(meta['description'], 350)}")

    ordered_rows = []
    for feature in FEATURE_PRIORITY:
        rows = group[group["feature_type"].fillna("").astype(str).str.lower().eq(feature)]
        for _, row in rows.iterrows():
            ordered_rows.append(row)

    used_words = sum(len(section.split()) for section in sections)
    remaining = max(max_total_words - used_words, 500)
    used_features = []

    for row in ordered_rows:
        feature_type = clean_space(row.get("feature_type")).lower()
        feature_url = clean_space(row.get("feature_url"))
        text = clean_space(row.get("text"))
        if not text:
            continue

        feature_budget = max(200, remaining // max(1, len(ordered_rows)))
        feature_text = truncate_feature_text(feature_type, text, feature_budget)
        used = len(feature_text.split())
        if used == 0:
            continue

        sections.append(
            f"[{feature_type.upper()}]\n"
            f"Feature URL: {feature_url}\n"
            f"{feature_text}"
        )
        used_features.append(feature_type)
        remaining -= used
        if remaining <= 0:
            break

    source_features_used = " | ".join(ordered_unique_features(used_features))
    package_text = "\n\n".join(sections)

    return {
        **meta,
        "package_text": package_text,
        "package_word_count": len(package_text.split()),
        "source_features_used": source_features_used,
    }


def extraction_prompt(course: Dict[str, Any]) -> List[Dict[str, str]]:
    system = """
Extract ordered educational concepts from MIT OpenCourseWare course text.
Return valid JSON only.
Use only the supplied text.
The goal is instructional order, not guaranteed prerequisite order.
Prefer explicit session, calendar, lecture, or course-sequence order when it exists.
When no explicit order exists, preserve the strongest order visible in the syllabus, readings, lecture notes, slides, or text sequence.
Exclude administrative items: grading, exams, homework due dates, policies, logistics, presentations, projects as deliverables.
Keep project phases only when they are taught as reusable learning concepts.
Avoid broad soft skills unless they are central technical methods in the course.
Concept names must be compact noun phrases.
Evidence must be a short quote or phrase copied or closely paraphrased from the supplied text.
Do not rate extraction quality.
Do not rate confidence.
""".strip()

    user = f"""
Course metadata:
- course_id: {course['course_id']}
- course_title: {course['course_title']}
- level: {course['level']}
- root_topics: {course['root_topics']}
- topics: {course['topics']}

Return this JSON shape:
{{
  "course_id": "{course['course_id']}",
  "course_title": "{course['course_title']}",
  "steps": [
    {{
      "concept_name": "compact concept name",
      "concept_type": "concept|method|tool|theory|application|project_phase",
      "source_feature": "calendar|syllabus|readings|lecture_notes|lecture_slides|mixed|unknown",
      "evidence": "short source phrase"
    }}
  ],
  "notes": "short note"
}}

Extraction rules:
- Extract all major ordered teachable concept steps supported by the course text.
- Most courses should produce 5 to 25 steps, but long technical courses may produce more.
- Use fewer than 5 only when the course text is too thin.
- Keep one concept per step.
- Merge repeated concepts.
- Preserve teaching order.
- Return steps=[] only when the text does not contain teachable ordered content.

Course text:
{course['package_text']}
""".strip()

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def call_llm(
    client: Any,
    model: str,
    messages: List[Dict[str, str]],
    max_retries: int,
    temperature: float,
) -> Dict[str, Any]:
    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            return json.loads(content)
        except Exception as exc:
            last_error = exc
            if is_fatal_error(exc):
                raise
            if attempt >= max_retries:
                break
            sleep_seconds = min(2 ** attempt, 30)
            time.sleep(sleep_seconds)

    raise RuntimeError(f"LLM extraction failed after retries: {last_error}")


def is_fatal_error(error: Exception) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in FATAL_ERROR_MARKERS)


def compute_order_basis(steps: List[Dict[str, Any]], actual_features: Set[str]) -> str:
    if not steps:
        return "unknown"

    if "calendar" in actual_features:
        return "calendar"

    valid_step_sources = [
        clean_space(step.get("source_feature")).lower()
        for step in steps
        if clean_space(step.get("source_feature")).lower() in actual_features
    ]

    if valid_step_sources:
        unique_sources = set(valid_step_sources)
        if len(unique_sources) == 1:
            return valid_step_sources[0]
        return "mixed"

    if len(actual_features) == 1:
        return next(iter(actual_features))

    if len(actual_features) > 1:
        return "mixed"

    return "inferred"


def compute_step_confidence(source_feature: str, order_basis: str) -> str:
    source_confidence = SOURCE_CONFIDENCE.get(source_feature, "low")
    order_confidence = ORDER_CONFIDENCE.get(order_basis, "low")
    return weaker_confidence(source_confidence, order_confidence)


def compute_extraction_quality(
    steps: List[Dict[str, Any]],
    order_basis: str,
    package_word_count: int,
) -> str:
    step_count = len(steps)

    if step_count == 0:
        return "insufficient"

    if package_word_count < 150:
        return "weak"

    if step_count < 3:
        return "weak"

    if step_count < 5:
        return "usable"

    if order_basis == "calendar":
        return "strong"

    if order_basis in {"syllabus", "readings", "lecture_notes", "lecture_slides", "mixed"}:
        return "usable"

    return "weak"


def normalize_step_source_feature(
    source_feature: str,
    actual_features: Set[str],
    order_basis: str,
) -> str:
    source_feature = clean_space(source_feature).lower()

    if source_feature in actual_features:
        return source_feature

    if order_basis == "calendar" and "calendar" in actual_features:
        return "calendar"

    if source_feature == "mixed" and len(actual_features) > 1:
        return "mixed"

    if len(actual_features) == 1:
        return next(iter(actual_features))

    if order_basis in actual_features:
        return order_basis

    if order_basis == "mixed" and len(actual_features) > 1:
        return "mixed"

    return "unknown"


def validate_extraction(
    data: Dict[str, Any],
    fallback_course: Dict[str, Any],
    max_steps: Optional[int],
) -> Dict[str, Any]:
    course_id = fallback_course["course_id"]
    course_title = fallback_course["course_title"]

    validated = {
        "course_id": course_id,
        "course_title": course_title,
        "extraction_quality": "weak",
        "order_basis": "unknown",
        "notes": clean_space(data.get("notes")),
        "package_word_count": int(fallback_course.get("package_word_count", 0) or 0),
        "source_features_used": fallback_course.get("source_features_used", ""),
        "steps": [],
    }

    cleaned_steps = []
    seen = set()

    for raw_step in data.get("steps") or []:
        concept_name = clean_space(raw_step.get("concept_name"))
        normalized = normalize_concept_name(concept_name)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)

        concept_type = clean_space(raw_step.get("concept_type")).lower()
        if concept_type not in ALLOWED_CONCEPT_TYPES:
            concept_type = "concept"

        source_feature = normalize_feature_name(raw_step.get("source_feature"))

        cleaned_steps.append(
            {
                "step_index": len(cleaned_steps) + 1,
                "concept_name": concept_name,
                "concept_normalized": normalized,
                "concept_type": concept_type,
                "source_feature": source_feature,
                "evidence": clean_space(raw_step.get("evidence"))[:280],
                "confidence": "low",
            }
        )

    if max_steps is not None and max_steps > 0:
        cleaned_steps = cleaned_steps[:max_steps]

    actual_features = parse_source_features(validated["source_features_used"])
    order_basis = compute_order_basis(cleaned_steps, actual_features)

    for index, step in enumerate(cleaned_steps, start=1):
        step["step_index"] = index
        step["source_feature"] = normalize_step_source_feature(
            source_feature=step.get("source_feature", ""),
            actual_features=actual_features,
            order_basis=order_basis,
        )
        step["confidence"] = compute_step_confidence(
            source_feature=step["source_feature"],
            order_basis=order_basis,
        )

    validated["order_basis"] = order_basis
    validated["extraction_quality"] = compute_extraction_quality(
        steps=cleaned_steps,
        order_basis=order_basis,
        package_word_count=validated["package_word_count"],
    )
    validated["steps"] = cleaned_steps

    return validated


def load_done(cache_path: Path) -> Set[str]:
    done = set()

    if not cache_path.exists():
        return done

    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            course_id = clean_space(item.get("course_id"))
            if course_id:
                done.add(course_id)

    return done


def load_failed(failures_path: Path) -> Set[str]:
    failed = set()

    if not failures_path.exists():
        return failed

    with failures_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            course_id = clean_space(item.get("course_id"))
            if course_id:
                failed.add(course_id)

    return failed


def iter_course_groups(df: pd.DataFrame) -> Iterable[pd.DataFrame]:
    df = df.copy()
    df["feature_type"] = df["feature_type"].fillna("").astype(str).str.lower()
    df["feature_rank"] = df["feature_type"].map(
        {feature: index for index, feature in enumerate(FEATURE_PRIORITY)}
    ).fillna(99)

    sort_columns = ["course_id", "feature_rank"]
    if "feature_url" in df.columns:
        sort_columns.append("feature_url")

    df = df.sort_values(sort_columns)

    for _, group in df.groupby("course_id", sort=False):
        yield group.drop(columns=["feature_rank"], errors="ignore")


def read_raw_records(raw_jsonl: Path) -> List[Dict[str, Any]]:
    records = []

    if not raw_jsonl.exists():
        return records

    with raw_jsonl.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc

    return records


def write_final_outputs(raw_jsonl: Path, output_dir: Path) -> None:
    step_rows: List[Dict[str, Any]] = []
    edge_rows: List[Dict[str, Any]] = []
    concept_rows: Dict[str, Dict[str, Any]] = {}
    status_rows: List[Dict[str, Any]] = []

    records = read_raw_records(raw_jsonl)

    for item in records:
        steps = item.get("steps") or []

        status_rows.append(
            {
                "course_id": item.get("course_id"),
                "course_title": item.get("course_title"),
                "extraction_quality": item.get("extraction_quality"),
                "order_basis": item.get("order_basis"),
                "step_count": len(steps),
                "package_word_count": item.get("package_word_count", 0),
                "source_features_used": item.get("source_features_used", ""),
                "notes": item.get("notes", ""),
            }
        )

        previous = None

        for step in steps:
            concept_id = "concept_" + stable_id(step.get("concept_normalized", ""))
            step_id = "step_" + stable_id(
                item.get("course_id", ""),
                str(step.get("step_index", "")),
                step.get("concept_normalized", ""),
            )

            row = {
                "step_id": step_id,
                "course_id": item.get("course_id"),
                "course_title": item.get("course_title"),
                "step_index": step.get("step_index"),
                "concept_id": concept_id,
                "concept_name": step.get("concept_name"),
                "concept_normalized": step.get("concept_normalized"),
                "concept_type": step.get("concept_type"),
                "source_feature": step.get("source_feature"),
                "evidence": step.get("evidence"),
                "confidence": step.get("confidence"),
                "extraction_quality": item.get("extraction_quality"),
                "order_basis": item.get("order_basis"),
            }
            step_rows.append(row)

            concept_rows.setdefault(
                concept_id,
                {
                    "concept_id": concept_id,
                    "concept_name": step.get("concept_name"),
                    "concept_normalized": step.get("concept_normalized"),
                    "example_course_id": item.get("course_id"),
                    "example_course_title": item.get("course_title"),
                },
            )

            if previous is not None:
                edge_rows.append(
                    {
                        "edge_id": "edge_" + stable_id(previous["step_id"], step_id),
                        "course_id": item.get("course_id"),
                        "course_title": item.get("course_title"),
                        "source_step_id": previous["step_id"],
                        "target_step_id": step_id,
                        "source_concept_id": previous["concept_id"],
                        "target_concept_id": concept_id,
                        "relation_type": "taught_before",
                        "evidence_type": item.get("order_basis"),
                        "confidence": weaker_confidence(
                            previous.get("confidence", "low"),
                            row.get("confidence", "low"),
                        ),
                    }
                )

            previous = row

    pd.DataFrame(status_rows).to_csv(output_dir / "mit_ordered_step_extraction_status.csv", index=False)
    pd.DataFrame(step_rows).to_csv(output_dir / "mit_course_ordered_steps.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(output_dir / "mit_course_step_edges.csv", index=False)
    pd.DataFrame(concept_rows.values()).to_csv(output_dir / "mit_raw_concept_catalog.csv", index=False)


def choose_better_record(existing: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    existing_steps = len(existing.get("steps") or [])
    candidate_steps = len(candidate.get("steps") or [])

    if candidate_steps > existing_steps:
        return candidate

    if candidate_steps < existing_steps:
        return existing

    existing_words = int(existing.get("package_word_count", 0) or 0)
    candidate_words = int(candidate.get("package_word_count", 0) or 0)

    if candidate_words > existing_words:
        return candidate

    return existing


def rewrite_raw_cache_from_input(
    input_path: Path,
    raw_jsonl: Path,
    max_total_words: int,
    max_steps: Optional[int],
) -> None:
    if not raw_jsonl.exists():
        raise FileNotFoundError(f"Raw JSONL not found: {raw_jsonl}")

    df = pd.read_csv(input_path)
    course_packages: Dict[str, Dict[str, Any]] = {}
    title_to_course_ids: Dict[str, List[str]] = {}

    for group in iter_course_groups(df):
        course = build_course_package(group, max_total_words=max_total_words)
        course_id = course["course_id"]
        course_title = course["course_title"]

        if course_id:
            course_packages[course_id] = course

        if course_title:
            title_to_course_ids.setdefault(course_title, []).append(course_id)

    unique_title_packages = {}
    for title, course_ids in title_to_course_ids.items():
        unique_ids = [course_id for course_id in course_ids if course_id in course_packages]
        if len(set(unique_ids)) == 1:
            unique_title_packages[title] = course_packages[unique_ids[0]]

    records = read_raw_records(raw_jsonl)
    rewritten_by_course_id: Dict[str, Dict[str, Any]] = {}
    repaired_by_title = 0
    unrepaired = []

    for record in records:
        record_course_id = clean_space(record.get("course_id"))
        record_course_title = clean_space(record.get("course_title"))

        fallback_course = course_packages.get(record_course_id)

        if fallback_course is None and record_course_title in unique_title_packages:
            fallback_course = unique_title_packages[record_course_title]
            repaired_by_title += 1

        if fallback_course is None:
            fallback_course = {
                "course_id": record_course_id,
                "course_title": record_course_title,
                "package_word_count": int(record.get("package_word_count", 0) or 0),
                "source_features_used": record.get("source_features_used", ""),
            }
            unrepaired.append(
                {
                    "course_id": record_course_id,
                    "course_title": record_course_title,
                }
            )

        rewritten = validate_extraction(
            data=record,
            fallback_course=fallback_course,
            max_steps=max_steps,
        )

        course_id = rewritten["course_id"]
        if course_id in rewritten_by_course_id:
            rewritten_by_course_id[course_id] = choose_better_record(
                existing=rewritten_by_course_id[course_id],
                candidate=rewritten,
            )
        else:
            rewritten_by_course_id[course_id] = rewritten

    rewritten_records = list(rewritten_by_course_id.values())

    backup_path = raw_jsonl.with_suffix(raw_jsonl.suffix + ".bak")
    raw_jsonl.replace(backup_path)

    with raw_jsonl.open("w", encoding="utf-8") as out:
        for record in rewritten_records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Raw cache backup: {backup_path}")
    print(f"Raw cache rewritten: {raw_jsonl}")
    print(f"Records read: {len(records)}")
    print(f"Records written after de-duplication: {len(rewritten_records)}")
    print(f"Records repaired by unique title match: {repaired_by_title}")
    print(f"Unrepaired records: {len(unrepaired)}")

    if unrepaired:
        print("First unrepaired records:")
        for item in unrepaired[:10]:
            print(f"- {item['course_id']} | {item['course_title']}")


def write_failure(failures_path: Path, course: Dict[str, Any], error: Exception) -> None:
    failure = {
        "timestamp_utc": utc_now(),
        "course_id": course.get("course_id", ""),
        "course_title": course.get("course_title", ""),
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": traceback.format_exc(limit=5),
    }

    with failures_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(failure, ensure_ascii=False) + "\n")
        f.flush()


def acquire_lock(lock_path: Path, force: bool) -> None:
    if lock_path.exists() and not force:
        raise RuntimeError(
            f"Lock file exists: {lock_path}. Another extraction may be running. "
            f"Delete it only after confirming no extraction process is active."
        )

    lock_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "timestamp_utc": utc_now(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    def cleanup_lock() -> None:
        try:
            if lock_path.exists():
                lock_path.unlink()
        except OSError:
            pass

    atexit.register(cleanup_lock)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract ordered concept steps from MIT OCW feature-source text."
    )
    parser.add_argument("--input", required=True, help="Path to mit_llm_ready_html_feature_sources.csv")
    parser.add_argument("--output-dir", required=True, help="Directory for extraction outputs")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--limit", type=int, default=None, help="Number of new courses to process in this run")
    parser.add_argument("--target-total", type=int, default=None, help="Stop when the raw cache reaches this many total courses")
    parser.add_argument("--max-total-words", type=int, default=4500)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional hard step cap. Default keeps all extracted steps.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--sleep-between-courses", type=float, default=0.0)
    parser.add_argument("--checkpoint-every", type=int, default=10, help="Rebuild CSV outputs every N new courses. Use 0 to disable.")
    parser.add_argument("--continue-on-error", action="store_true", help="Log non-fatal course errors and continue.")
    parser.add_argument("--retry-failed", action="store_true", help="Do not skip courses recorded in the failure log.")
    parser.add_argument("--overwrite", action="store_true", help="Delete existing raw cache and start from zero")
    parser.add_argument("--rebuild-only", action="store_true", help="Regenerate CSV outputs from the existing raw JSONL without LLM calls")
    parser.add_argument("--rewrite-cache", action="store_true", help="Rewrite existing raw JSONL with current validation rules, then rebuild CSV outputs")
    parser.add_argument("--no-lock", action="store_true", help="Disable the run lock.")
    parser.add_argument("--force-lock", action="store_true", help="Replace an existing lock file.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    raw_jsonl = output_dir / "mit_course_ordered_steps_raw.jsonl"
    failures_path = output_dir / "mit_ordered_step_failures.jsonl"
    lock_path = output_dir / "mit_ordered_steps_extraction.lock"

    if args.rewrite_cache:
        rewrite_raw_cache_from_input(
            input_path=input_path,
            raw_jsonl=raw_jsonl,
            max_total_words=args.max_total_words,
            max_steps=args.max_steps,
        )
        write_final_outputs(raw_jsonl, output_dir)
        print(f"Steps CSV: {output_dir / 'mit_course_ordered_steps.csv'}")
        print(f"Edges CSV: {output_dir / 'mit_course_step_edges.csv'}")
        print(f"Concept catalog CSV: {output_dir / 'mit_raw_concept_catalog.csv'}")
        print(f"Status CSV: {output_dir / 'mit_ordered_step_extraction_status.csv'}")
        return

    if args.rebuild_only:
        write_final_outputs(raw_jsonl, output_dir)
        print(f"Steps CSV: {output_dir / 'mit_course_ordered_steps.csv'}")
        print(f"Edges CSV: {output_dir / 'mit_course_step_edges.csv'}")
        print(f"Concept catalog CSV: {output_dir / 'mit_raw_concept_catalog.csv'}")
        print(f"Status CSV: {output_dir / 'mit_ordered_step_extraction_status.csv'}")
        return

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set")

    if not args.no_lock:
        acquire_lock(lock_path, force=args.force_lock)

    df = pd.read_csv(input_path)
    required = {"course_id", "course_title", "feature_type", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if args.overwrite and raw_jsonl.exists():
        raw_jsonl.unlink()

    done = load_done(raw_jsonl)
    failed = set() if args.retry_failed else load_failed(failures_path)

    if args.target_total is not None and len(done) >= args.target_total:
        print(f"Target total already reached: {len(done)}/{args.target_total}")
        write_final_outputs(raw_jsonl, output_dir)
        return

    try:
        from openai import OpenAI
    except Exception as exc:
        raise ImportError("Install or update the OpenAI package: pip install --upgrade openai") from exc

    client = OpenAI(api_key=api_key)

    processed = 0
    skipped_done = 0
    skipped_failed = 0
    failed_this_run = 0

    with raw_jsonl.open("a", encoding="utf-8") as out:
        for group in iter_course_groups(df):
            course_id = clean_space(group.iloc[0].get("course_id"))

            if not course_id:
                continue

            if course_id in done:
                skipped_done += 1
                continue

            if course_id in failed:
                skipped_failed += 1
                continue

            if args.target_total is not None and len(done) >= args.target_total:
                break

            if args.limit is not None and processed >= args.limit:
                break

            course = build_course_package(group, args.max_total_words)

            try:
                messages = extraction_prompt(course)

                extracted = call_llm(
                    client=client,
                    model=args.model,
                    messages=messages,
                    max_retries=args.max_retries,
                    temperature=args.temperature,
                )

                validated = validate_extraction(
                    data=extracted,
                    fallback_course=course,
                    max_steps=args.max_steps,
                )

                out.write(json.dumps(validated, ensure_ascii=False) + "\n")
                out.flush()

                processed += 1
                done.add(course_id)

                print(
                    f"{processed}: {course_id} | {validated['extraction_quality']} | "
                    f"{validated['order_basis']} | {len(validated.get('steps', []))} steps | "
                    f"total={len(done)}",
                    file=sys.stderr,
                    flush=True,
                )

                if args.checkpoint_every and processed % args.checkpoint_every == 0:
                    write_final_outputs(raw_jsonl, output_dir)
                    print(f"Checkpoint CSV rebuild at {processed} new courses.", file=sys.stderr, flush=True)

                if args.sleep_between_courses > 0:
                    time.sleep(args.sleep_between_courses)

            except Exception as exc:
                write_failure(failures_path, course, exc)
                failed_this_run += 1

                print(
                    f"FAILED: {course_id} | {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

                if is_fatal_error(exc) or not args.continue_on_error:
                    raise

                continue

    write_final_outputs(raw_jsonl, output_dir)

    print(f"Skipped existing courses: {skipped_done}")
    print(f"Skipped failed courses: {skipped_failed}")
    print(f"New courses processed: {processed}")
    print(f"Failures this run: {failed_this_run}")
    print(f"Total cached courses: {len(done)}")
    print(f"Raw JSONL: {raw_jsonl}")
    print(f"Failures JSONL: {failures_path}")
    print(f"Steps CSV: {output_dir / 'mit_course_ordered_steps.csv'}")
    print(f"Edges CSV: {output_dir / 'mit_course_step_edges.csv'}")
    print(f"Concept catalog CSV: {output_dir / 'mit_raw_concept_catalog.csv'}")
    print(f"Status CSV: {output_dir / 'mit_ordered_step_extraction_status.csv'}")


if __name__ == "__main__":
    main()
