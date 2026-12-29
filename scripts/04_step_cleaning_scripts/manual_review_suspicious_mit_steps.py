from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd
from dotenv import load_dotenv

SUSPICIOUS_NAME_RE = re.compile(
    r"\b(project|proposal|presentation|portfolio|draft|assignment|final|report|review|submission|deliverable|demo|prototype|paper|essay|homework|exam|quiz|midterm|office hours|wrap[- ]?up)\b",
    re.I,
)

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_concept_name(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9+#. /&-]+", "", text)
    text = re.sub(r"\s+", " ", text).strip(" -/")
    return text


def stable_id(*parts: str) -> str:
    raw = "||".join(str(part or "") for part in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def concept_id_from_normalized(concept_normalized: str) -> str:
    return "concept_" + stable_id(concept_normalized)


def review_key(concept_normalized: str, concept_type: str) -> str:
    raw = f"{normalize_concept_name(concept_normalized)}||{clean_text(concept_type).lower()}"
    return "review_" + stable_id(raw)


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)

def copy_to_clipboard(text: str) -> bool:
    try:
        if os.name == "nt":
            import subprocess
            subprocess.run(
                "clip",
                input=text,
                text=True,
                check=True,
                encoding="utf-8",
            )
            return True

        try:
            import pyperclip
            pyperclip.copy(text)
            return True
        except Exception:
            return False

    except Exception as exc:
        print(f"[WARN] Could not copy to clipboard: {exc}")
        return False

def split_pipe(value: Any) -> list[str]:
    return [part.strip() for part in clean_text(value).split("|") if part.strip()]


def compact_join(values: Iterable[Any], limit: int = 5) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = clean_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= limit:
            break
    return " | ".join(out)


def find_reasons(row: pd.Series) -> list[str]:
    reasons: list[str] = []

    concept_type = clean_text(row.get("concept_type")).lower()
    confidence = clean_text(row.get("confidence")).lower()
    extraction_quality = clean_text(row.get("extraction_quality")).lower()
    order_basis = clean_text(row.get("order_basis")).lower()
    source_feature = clean_text(row.get("source_feature")).lower()
    concept_normalized = clean_text(row.get("concept_normalized")).lower()
    cleaning_action = clean_text(row.get("cleaning_action")).lower()

    if concept_type == "project_phase":
        reasons.append("concept_type=project_phase")
    if confidence == "low":
        reasons.append("confidence=low")
    if extraction_quality in {"weak", "insufficient"}:
        reasons.append(f"extraction_quality={extraction_quality}")
    if order_basis in {"inferred", "unknown"}:
        reasons.append(f"order_basis={order_basis}")
    if source_feature == "unknown":
        reasons.append("source_feature=unknown")
    if cleaning_action in {"review", "exclude"}:
        reasons.append(f"cleaning_action={cleaning_action}")
    if SUSPICIOUS_NAME_RE.search(concept_normalized):
        reasons.append("suspicious_name_pattern")

    return list(dict.fromkeys([reason for reason in reasons if reason]))


def load_steps(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, dtype=str).fillna("")
    required = {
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
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}. Available columns: {list(df.columns)}")
    return df


def load_decisions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str).fillna("")


DECISION_FIELDNAMES = [
    "review_key",
    "concept_normalized",
    "concept_type",
    "representative_concept_name",
    "original_concept_ids",
    "example_step_ids",
    "affected_step_count",
    "affected_course_count",
    "manual_review_status",
    "final_concept_name",
    "final_concept_normalized",
    "final_concept_id",
    "manual_review_applied",
    "manual_review_reason",
    "review_source",
    "decision_source",
    "review_reasons",
    "step_count",
    "course_count",
    "example_course_titles",
    "example_evidence",
    "tavily_query",
    "tavily_results_json",
    "openai_model",
    "openai_confidence",
    "openai_reason",
    "openai_raw_json",
    "supersedes_decision_row",
    "supersedes_review_key",
    "supersedes_status",
    "supersedes_final_concept_name",
    "reviewed_at",
]


def append_decision(path: Path, row: dict[str, Any]) -> None:
    """Append one review decision while preserving/expanding the CSV audit schema.

    Older decision files may not contain new audit columns. When a new column is
    needed, the file is rewritten once with the expanded header and old rows are
    kept with blank values for the new columns.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(DECISION_FIELDNAMES)
    existing_rows: list[dict[str, Any]] = []
    existing_fields: list[str] = []

    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            existing_rows = list(reader)

        # Preserve unexpected columns if the CSV already contains them.
        for field in existing_fields:
            if field not in fieldnames:
                fieldnames.append(field)

        # Add new standard columns that were missing from an older CSV.
        missing_standard_fields = [field for field in DECISION_FIELDNAMES if field not in existing_fields]
        if missing_standard_fields:
            with path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for old_row in existing_rows:
                    writer.writerow({key: old_row.get(key, "") for key in fieldnames})

    exists_after_schema_update = path.exists() and path.stat().st_size > 0

    with path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists_after_schema_update:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def build_suspicious_concept_table(steps: pd.DataFrame) -> pd.DataFrame:
    df = steps.copy()
    df["_review_reasons_list"] = df.apply(find_reasons, axis=1)
    df["_is_suspicious"] = df["_review_reasons_list"].map(bool)
    suspicious = df[df["_is_suspicious"]].copy()

    if suspicious.empty:
        return pd.DataFrame()

    suspicious["review_key"] = suspicious.apply(
        lambda row: review_key(row["concept_normalized"], row["concept_type"]),
        axis=1,
    )
    suspicious["review_reasons"] = suspicious["_review_reasons_list"].map(lambda x: " | ".join(x))

    grouped = (
        suspicious.groupby(["review_key", "concept_normalized", "concept_type"], dropna=False)
        .agg(
            representative_concept_name=("concept_name", "first"),
            original_concept_ids=("concept_id", lambda s: compact_join(s, limit=20)),
            example_step_ids=("step_id", lambda s: compact_join(s, limit=10)),
            step_count=("step_id", "count"),
            course_count=("course_id", "nunique"),
            example_course_titles=("course_title", lambda s: compact_join(s, limit=5)),
            example_evidence=("evidence", lambda s: compact_join(s, limit=5)),
            confidence_values=("confidence", lambda s: compact_join(s, limit=8)),
            extraction_quality_values=("extraction_quality", lambda s: compact_join(s, limit=8)),
            source_feature_values=("source_feature", lambda s: compact_join(s, limit=8)),
            order_basis_values=("order_basis", lambda s: compact_join(s, limit=8)),
            review_reasons=("review_reasons", lambda s: compact_join(" | ".join(s).split(" | "), limit=20)),
        )
        .reset_index()
    )

    grouped["priority_score"] = grouped.apply(priority_score, axis=1)
    grouped = grouped.sort_values(
        ["priority_score", "course_count", "step_count", "concept_normalized"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    return grouped


def priority_score(row: pd.Series) -> float:
    reasons = set(split_pipe(row.get("review_reasons")))
    score = 0.0
    if "cleaning_action=exclude" in reasons:
        score += 10
    if "concept_type=project_phase" in reasons:
        score += 7
    if "confidence=low" in reasons:
        score += 5
    if "extraction_quality=weak" in reasons or "extraction_quality=insufficient" in reasons:
        score += 5
    if "suspicious_name_pattern" in reasons:
        score += 4
    if "source_feature=unknown" in reasons:
        score += 3
    if any(reason.startswith("order_basis=") for reason in reasons):
        score += 2
    score += min(float(row.get("step_count", 0) or 0), 20) / 20
    return score


def load_tavily_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = row.get("cache_key")
            if key:
                cache[key] = row
    return cache


def append_tavily_cache(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_tavily_query(row: pd.Series) -> str:
    concept = clean_text(row.get("representative_concept_name")) or clean_text(row.get("concept_normalized"))
    concept_type = clean_text(row.get("concept_type"))
    examples = split_pipe(row.get("example_course_titles"))
    course_hint = examples[0] if examples else "MIT course"
    return f'"{concept}" learning concept course {concept_type} "{course_hint}"'


def search_tavily(query: str, max_results: int, cache_path: Path, enabled: bool) -> list[dict[str, Any]]:
    if not enabled:
        return []

    cache_key = stable_id(query, str(max_results))
    cache = load_tavily_cache(cache_path)
    if cache_key in cache:
        return cache[cache_key].get("results", [])

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        print("[WARN] TAVILY_API_KEY is missing. Check your .env file.")
        return []

    try:
        from tavily import TavilyClient
    except Exception as exc:
        print(f"[WARN] tavily package not available: {exc}")
        return []

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
            include_answer=False,
            include_raw_content=False,
        )
        results = response.get("results", []) if isinstance(response, dict) else []
    except Exception as exc:
        print(f"[WARN] Tavily search failed: {exc}")
        results = []

    append_tavily_cache(
        cache_path,
        {
            "cache_key": cache_key,
            "query": query,
            "max_results": max_results,
            "results": results,
            "created_at": utc_now(),
        },
    )
    return results


def print_candidate(
    index: int,
    total: int,
    row: pd.Series,
    results: list[dict[str, Any]],
    query: str,
    copy_clipboard: bool = False,
) -> None:
    lines = []
    line = "=" * 90

    lines.append("")
    lines.append(line)
    lines.append(f"[{index}/{total}] REVIEW KEY: {row['review_key']}")
    lines.append(line)
    lines.append(f"Concept name:       {row.get('representative_concept_name', '')}")
    lines.append(f"Normalized:         {row.get('concept_normalized', '')}")
    lines.append(f"Concept type:       {row.get('concept_type', '')}")
    if row.get("original_concept_ids", ""):
        lines.append(f"Original IDs:       {row.get('original_concept_ids', '')}")
    if row.get("example_step_ids", ""):
        lines.append(f"Example step IDs:   {row.get('example_step_ids', '')}")
    lines.append(f"Step count:         {row.get('step_count', '')}")
    lines.append(f"Course count:       {row.get('course_count', '')}")
    lines.append(f"Confidence values:  {row.get('confidence_values', '')}")
    lines.append(f"Quality values:     {row.get('extraction_quality_values', '')}")
    lines.append(f"Source features:    {row.get('source_feature_values', '')}")
    lines.append(f"Order basis:        {row.get('order_basis_values', '')}")
    lines.append(f"Review reasons:     {row.get('review_reasons', '')}")

    lines.append("")
    lines.append("Example courses:")
    for title in split_pipe(row.get("example_course_titles")):
        lines.append(f"  - {title}")

    lines.append("")
    lines.append("Example evidence:")
    for ev in split_pipe(row.get("example_evidence"))[:5]:
        lines.append(f"  - {ev}")

    lines.append("")
    lines.append("Tavily query:")
    lines.append(f"  {query}")

    if results:
        lines.append("")
        lines.append("Tavily results:")
        for i, result in enumerate(results, start=1):
            title = clean_text(result.get("title"))
            url = clean_text(result.get("url"))
            content = clean_text(result.get("content"))[:350]
            lines.append(f"  {i}. {title}")
            lines.append(f"     {url}")
            if content:
                lines.append(f"     {content}")
    else:
        lines.append("")
        lines.append("Tavily results: none / skipped / API missing")

    block = "\n".join(lines)
    print(block)

    if copy_clipboard:
        copied = copy_to_clipboard(block)
        if copied:
            print("[INFO] Current review block copied to clipboard.")


def ask_decision(row: pd.Series) -> dict[str, str] | None:
    original_name = clean_text(row.get("representative_concept_name"))
    original_norm = normalize_concept_name(row.get("concept_normalized"))
    original_id = concept_id_from_normalized(original_norm)

    while True:
        print("\nDecision:")
        print("  [a] accept original concept")
        print("  [r] rename concept")
        print("  [x] reject concept")
        print("  [s] skip for now")
        print("  [q] quit")
        choice = input("Choose: ").strip().lower()

        if choice == "q":
            return None

        if choice == "a":
            reason = input("Reason/comment (optional): ").strip()
            return {
                "manual_review_status": "accepted",
                "final_concept_name": original_name,
                "final_concept_normalized": original_norm,
                "final_concept_id": original_id,
                "manual_review_applied": "true",
                "manual_review_reason": reason,
            }

        if choice == "r":
            new_name = input("New concept name: ").strip()
            if not new_name:
                print("Rename needs a non-empty name. Use [x] to reject or [s] to skip.")
                continue
            new_norm = normalize_concept_name(new_name)
            reason = input("Reason/comment (optional): ").strip()
            return {
                "manual_review_status": "renamed",
                "final_concept_name": new_name,
                "final_concept_normalized": new_norm,
                "final_concept_id": concept_id_from_normalized(new_norm),
                "manual_review_applied": "true",
                "manual_review_reason": reason,
            }

        if choice == "x":
            reason = input("Reason/comment (optional): ").strip()
            return {
                "manual_review_status": "rejected",
                "final_concept_name": "",
                "final_concept_normalized": "",
                "final_concept_id": "",
                "manual_review_applied": "true",
                "manual_review_reason": reason,
            }

        if choice == "s":
            reason = input("Reason/comment (optional): ").strip()
            return {
                "manual_review_status": "skipped",
                "final_concept_name": original_name,
                "final_concept_normalized": original_norm,
                "final_concept_id": original_id,
                "manual_review_applied": "false",
                "manual_review_reason": reason,
            }

        print("Invalid choice.")



DOMAIN_STRICT_REVIEW_RULES = """
You are reviewing extracted MIT course concepts for a learning-path concept graph.

Your task is NOT to clean text mechanically.
Your task is to decide whether the extracted item represents a reusable, teachable, domain-specific concept.

CRITICAL RULE:
Do not judge from the concept name alone.
You must inspect:
1. concept name
2. concept type
3. example course titles
4. example evidence from MIT course content
5. source feature
6. order basis
7. review reasons
8. Tavily search results, if provided

Evidence priority:
- MIT course title and MIT evidence are the primary evidence.
- Tavily results are secondary evidence.
- Use Tavily only to confirm whether a phrase is a real reusable domain concept, method, theory, tool, or technique.
- Do NOT let Tavily override weak MIT evidence.
- If Tavily shows that a phrase is an established domain method AND the MIT course/evidence supports it, rename to that clean concept.
- If Tavily is missing, empty, irrelevant, or only shows generic project/course pages, ignore it.

Decision labels:
- accepted: keep the original concept as-is.
- renamed: keep the real reusable domain concept but remove noisy wording.
- rejected: remove the item because it is not useful for a learning path.
- skipped: use only when the evidence is too ambiguous.

Reject if the item is only:
- assignment logistics
- project deliverable
- final presentation
- draft/proposal/submission wording
- course administration
- generic writing task
- generic feedback/review session
- generic preparation activity
- portfolio/demo/report/exam/quiz wording
- a one-off course artifact rather than a reusable concept

However, DO NOT reject automatically just because the name contains:
project, proposal, presentation, review, design, draft, report, assignment.

If a domain-specific concept is hidden inside the noisy phrase, rename it.

Examples:
- "Developing a joint fact finding proposal for Cape Wind"
  -> renamed to "Joint Fact Finding Approach"
  because the MIT course is about joint fact finding and Tavily may confirm it as a reusable policy/conflict-resolution method.

- "Critical Design Review (CDR)"
  -> renamed to "Critical Design Review"
  because it is a reusable engineering/design review method.

- "Design contest and project iteration"
  -> renamed to "Design Iteration"
  if the MIT evidence shows design methodology, not only a contest deliverable.

- "design presentation preparation"
  -> rejected
  because preparing a presentation is generic unless MIT evidence clearly teaches a domain method.

- "critical essay on Woolf’s use of literary texts"
  -> rejected
  because it is a specific essay assignment, not a reusable literary concept.

Use renamed only when the renamed concept is clearly supported by MIT course title/evidence.
Use Tavily only as confirmation, not as the main source.
Do not invent a clean concept that is not supported.

Return strict JSON:
{
  "manual_review_status": "accepted|renamed|rejected|skipped",
  "final_concept_name": "...",
  "manual_review_reason": "..."
}
"""


def candidate_payload_for_openai(row: pd.Series, tavily_results: list[dict[str, Any]], tavily_query: str = "") -> dict[str, Any]:
    return {
        "concept_name": clean_text(row.get("representative_concept_name")),
        "concept_normalized": clean_text(row.get("concept_normalized")),
        "concept_type": clean_text(row.get("concept_type")),
        "original_concept_ids": split_pipe(row.get("original_concept_ids")),
        "example_step_ids": split_pipe(row.get("example_step_ids")),
        "step_count": clean_text(row.get("step_count")),
        "course_count": clean_text(row.get("course_count")),
        "confidence_values": clean_text(row.get("confidence_values")),
        "extraction_quality_values": clean_text(row.get("extraction_quality_values")),
        "source_feature_values": clean_text(row.get("source_feature_values")),
        "order_basis_values": clean_text(row.get("order_basis_values")),
        "review_reasons": split_pipe(row.get("review_reasons")),
        "example_course_titles": split_pipe(row.get("example_course_titles"))[:5],
        "example_evidence": split_pipe(row.get("example_evidence"))[:5],
        "tavily_query": clean_text(tavily_query),
        "tavily_results": [
            {
                "title": clean_text(result.get("title")),
                "url": clean_text(result.get("url")),
                "content": clean_text(result.get("content"))[:500],
            }
            for result in tavily_results[:5]
        ],
    }


def normalize_openai_decision(raw: dict[str, Any], row: pd.Series) -> dict[str, str]:
    original_name = clean_text(row.get("representative_concept_name"))
    original_norm = normalize_concept_name(row.get("concept_normalized"))
    original_id = concept_id_from_normalized(original_norm)

    status_raw = clean_text(
        raw.get("decision")
        or raw.get("manual_review_status")
        or raw.get("status")
    ).lower()

    aliases = {
        "accept": "accepted",
        "accepted": "accepted",
        "keep": "accepted",
        "kept": "accepted",
        "rename": "renamed",
        "renamed": "renamed",
        "reject": "rejected",
        "rejected": "rejected",
        "remove": "rejected",
        "removed": "rejected",
        "skip": "skipped",
        "skipped": "skipped",
        "review": "skipped",
        "review_required": "skipped",
        "needs_review": "skipped",
        "uncertain": "skipped",
    }
    status = aliases.get(status_raw, "skipped")

    proposed_name = clean_text(
        raw.get("final_concept_name")
        or raw.get("proposed_concept_name")
        or raw.get("new_concept_name")
        or raw.get("canonical_name")
    )
    reason = clean_text(raw.get("reason") or raw.get("manual_review_reason") or raw.get("explanation"))
    confidence = clean_text(raw.get("confidence") or raw.get("confidence_level") or "")

    if status == "accepted":
        return {
            "manual_review_status": "accepted",
            "final_concept_name": original_name,
            "final_concept_normalized": original_norm,
            "final_concept_id": original_id,
            "manual_review_applied": "true",
            "manual_review_reason": reason,
            "openai_confidence": confidence,
            "openai_reason": reason,
        }

    if status == "renamed":
        if not proposed_name:
            status = "skipped"
        else:
            new_norm = normalize_concept_name(proposed_name)
            return {
                "manual_review_status": "renamed",
                "final_concept_name": proposed_name,
                "final_concept_normalized": new_norm,
                "final_concept_id": concept_id_from_normalized(new_norm),
                "manual_review_applied": "true",
                "manual_review_reason": reason,
                "openai_confidence": confidence,
                "openai_reason": reason,
            }

    if status == "rejected":
        return {
            "manual_review_status": "rejected",
            "final_concept_name": "",
            "final_concept_normalized": "",
            "final_concept_id": "",
            "manual_review_applied": "true",
            "manual_review_reason": reason,
            "openai_confidence": confidence,
            "openai_reason": reason,
        }

    return {
        "manual_review_status": "skipped",
        "final_concept_name": original_name,
        "final_concept_normalized": original_norm,
        "final_concept_id": original_id,
        "manual_review_applied": "false",
        "manual_review_reason": reason or "OpenAI returned uncertain/invalid decision.",
        "openai_confidence": confidence,
        "openai_reason": reason,
    }


def call_openai_review(payload: dict[str, Any], model: str) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Check your .env file.")

    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError(f"openai package not available: {exc}") from exc

    client = OpenAI(api_key=api_key)

    user_prompt = {
        "instruction": "Classify this candidate concept. Return JSON with keys: decision, final_concept_name, confidence, reason.",
        "valid_decisions": ["accepted", "renamed", "rejected", "skipped"],
        "candidate": payload,
        "output_schema": {
            "decision": "accepted | renamed | rejected | skipped",
            "final_concept_name": "string; required only for renamed, otherwise empty or original",
            "confidence": "high | medium | low",
            "reason": "short reason",
        },
    }

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": DOMAIN_STRICT_REVIEW_RULES},
            {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False)},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"OpenAI returned invalid JSON: {content[:500]}") from exc


def run_openai_review(args: argparse.Namespace) -> None:
    env_path = resolve_project_path(args.env_file)
    load_dotenv(env_path)

    steps = load_steps(resolve_project_path(args.steps_csv))
    candidates = build_suspicious_concept_table(steps)

    if candidates.empty:
        print("No suspicious concepts found.")
        return

    decisions_path = resolve_project_path(args.decisions_csv)
    decisions = load_decisions(decisions_path)
    reviewed_keys = set()

    if not decisions.empty and not args.redo:
        reviewed_keys = set(decisions["review_key"].astype(str))

    candidates = candidates[~candidates["review_key"].isin(reviewed_keys)].copy()

    if args.limit > 0:
        candidates = candidates.head(args.limit).copy()

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Env file: {env_path}")
    print(f"OPENAI_API_KEY loaded: {bool(os.getenv('OPENAI_API_KEY', '').strip())}")
    print(f"Suspicious concepts remaining for OpenAI review: {len(candidates)}")
    print(f"Decisions file: {decisions_path}")
    print(f"OpenAI model: {args.openai_model}")

    for idx, (_, row) in enumerate(candidates.iterrows(), start=1):
        query = make_tavily_query(row)
        tavily_results = search_tavily(
            query=query,
            max_results=args.max_results,
            cache_path=resolve_project_path(args.tavily_cache_jsonl),
            enabled=not args.no_search,
        )

        print_candidate(idx, len(candidates), row, tavily_results, query)

        payload = candidate_payload_for_openai(row, tavily_results, tavily_query=query)

        try:
            raw = call_openai_review(payload, args.openai_model)
            decision = normalize_openai_decision(raw, row)
        except Exception as exc:
            print(f"[WARN] OpenAI review failed for {row['review_key']}: {exc}")
            raw = {"error": str(exc)}
            decision = {
                "manual_review_status": "skipped",
                "final_concept_name": clean_text(row.get("representative_concept_name")),
                "final_concept_normalized": normalize_concept_name(row.get("concept_normalized")),
                "final_concept_id": concept_id_from_normalized(normalize_concept_name(row.get("concept_normalized"))),
                "manual_review_applied": "false",
                "manual_review_reason": f"OpenAI failure: {exc}",
                "openai_confidence": "",
                "openai_reason": f"OpenAI failure: {exc}",
            }

        output_row = {
            "review_key": row["review_key"],
            "concept_normalized": row["concept_normalized"],
            "concept_type": row["concept_type"],
            "representative_concept_name": row["representative_concept_name"],
            "original_concept_ids": row.get("original_concept_ids", ""),
            "example_step_ids": row.get("example_step_ids", ""),
            "affected_step_count": row.get("step_count", ""),
            "affected_course_count": row.get("course_count", ""),
            **decision,
            "review_source": "openai_auto",
            "decision_source": "openai_auto",
            "review_reasons": row["review_reasons"],
            "step_count": row["step_count"],
            "course_count": row["course_count"],
            "example_course_titles": row["example_course_titles"],
            "example_evidence": row["example_evidence"],
            "tavily_query": query,
            "tavily_results_json": json_dumps(tavily_results),
            "openai_model": args.openai_model,
            "openai_raw_json": json_dumps(raw),
            "reviewed_at": utc_now(),
        }
        append_decision(decisions_path, output_row)
        print(
            f"Saved OpenAI decision: {decision['manual_review_status']}"
            f" | final={decision['final_concept_name']!r}"
            f" | confidence={decision.get('openai_confidence', '')}"
        )

        if args.openai_sleep > 0:
            import time
            time.sleep(args.openai_sleep)


def run_review(args: argparse.Namespace) -> None:
    env_path = resolve_project_path(args.env_file)
    env_loaded = load_dotenv(env_path)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Env file: {env_path}")
    print(f"Env file exists: {env_path.exists()}")
    print(f"Env loaded: {env_loaded}")
    print(f"TAVILY_API_KEY loaded: {bool(os.getenv('TAVILY_API_KEY', '').strip())}")

    steps = load_steps(resolve_project_path(args.steps_csv))
    candidates = build_suspicious_concept_table(steps)

    if candidates.empty:
        print("No suspicious concepts found.")
        return

    decisions_path = resolve_project_path(args.decisions_csv)
    decisions = load_decisions(decisions_path)
    reviewed_keys = set()
    if not decisions.empty and not args.redo:
        reviewed_keys = set(decisions["review_key"].astype(str))

    candidates = candidates[~candidates["review_key"].isin(reviewed_keys)].copy()

    if args.limit > 0:
        candidates = candidates.head(args.limit).copy()

    print(f"Suspicious concepts remaining: {len(candidates)}")
    print(f"Decisions file: {decisions_path}")

    for idx, (_, row) in enumerate(candidates.iterrows(), start=1):
        query = make_tavily_query(row)
        results = search_tavily(
            query=query,
            max_results=args.max_results,
            cache_path=resolve_project_path(args.tavily_cache_jsonl),
            enabled=not args.no_search,
        )
        print_candidate(idx, len(candidates), row, results, query, copy_clipboard=args.copy_to_clipboard)

        decision = ask_decision(row)
        if decision is None:
            print("Stopped by user.")
            break

        output_row = {
            "review_key": row["review_key"],
            "concept_normalized": row["concept_normalized"],
            "concept_type": row["concept_type"],
            "representative_concept_name": row["representative_concept_name"],
            "original_concept_ids": row.get("original_concept_ids", ""),
            "example_step_ids": row.get("example_step_ids", ""),
            "affected_step_count": row.get("step_count", ""),
            "affected_course_count": row.get("course_count", ""),
            **decision,
            "review_source": "manual_cli",
            "decision_source": "manual_cli",
            "review_reasons": row["review_reasons"],
            "step_count": row["step_count"],
            "course_count": row["course_count"],
            "example_course_titles": row["example_course_titles"],
            "example_evidence": row["example_evidence"],
            "tavily_query": query,
            "tavily_results_json": json_dumps(results),
            "reviewed_at": utc_now(),
        }
        append_decision(decisions_path, output_row)
        print(f"Saved decision: {decision['manual_review_status']}")


def build_existing_id_map(steps: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for _, row in steps.iterrows():
        norm = normalize_concept_name(row.get("concept_normalized"))
        cid = clean_text(row.get("concept_id"))
        if norm and cid and norm not in mapping:
            mapping[norm] = cid
    return mapping


def rebuild_edges_from_steps(steps: pd.DataFrame) -> pd.DataFrame:
    edge_rows: list[dict[str, Any]] = []
    ordered = steps.sort_values(["course_id", "clean_step_index", "step_id"])

    for _, group in ordered.groupby("course_id", sort=False):
        rows = group.to_dict("records")
        for previous, current in zip(rows, rows[1:]):
            edge_rows.append(
                {
                    "edge_id": "edge_manual_" + stable_id(previous["step_id"], current["step_id"]),
                    "course_id": current["course_id"],
                    "course_title": current["course_title"],
                    "source_step_id": previous["step_id"],
                    "target_step_id": current["step_id"],
                    "source_concept_id": previous["concept_id"],
                    "target_concept_id": current["concept_id"],
                    "relation_type": "taught_before",
                    "evidence_type": current.get("order_basis", ""),
                    "confidence": weaker_confidence(previous.get("confidence", "low"), current.get("confidence", "low")),
                    "edge_generation": "rebuilt_after_manual_review",
                }
            )
    return pd.DataFrame(edge_rows)


def weaker_confidence(left: Any, right: Any) -> str:
    left = clean_text(left).lower()
    right = clean_text(right).lower()
    left = left if left in CONFIDENCE_RANK else "low"
    right = right if right in CONFIDENCE_RANK else "low"
    return left if CONFIDENCE_RANK[left] <= CONFIDENCE_RANK[right] else right


def rebuild_catalog(steps: pd.DataFrame) -> pd.DataFrame:
    if steps.empty:
        return pd.DataFrame()
    return (
        steps.groupby("concept_id", dropna=False)
        .agg(
            concept_name=("concept_name", "first"),
            concept_normalized=("concept_normalized", "first"),
            concept_type_main=("concept_type", lambda s: s.fillna("concept").astype(str).mode().iloc[0] if not s.empty else "concept"),
            example_course_id=("course_id", "first"),
            example_course_title=("course_title", "first"),
            course_count=("course_id", "nunique"),
            step_count=("step_id", "count"),
            manual_review_status_values=("manual_review_status", lambda s: compact_join(s, limit=8)),
        )
        .reset_index()
        .sort_values(["course_count", "step_count", "concept_normalized"], ascending=[False, False, True])
    )




def latest_decisions_with_decision_rows(decisions: pd.DataFrame) -> pd.DataFrame:
    """Return latest active decision per review_key, preserving decision row numbers.

    decision_row matches the row number seen in Excel/CSV viewers:
    header = row 1, first data row = row 2.
    """
    if decisions.empty:
        return pd.DataFrame()
    out = decisions.copy()
    out["decision_row"] = out.index + 2
    return out.drop_duplicates("review_key", keep="last").copy()


def run_list_reviews(args: argparse.Namespace) -> None:
    """List saved latest decisions with stable decision row numbers for correction."""
    decisions_path = resolve_project_path(args.decisions_csv)
    decisions = load_decisions(decisions_path)

    if decisions.empty:
        print(f"No decisions found: {decisions_path}")
        return

    latest = latest_decisions_with_decision_rows(decisions)

    if args.status:
        wanted_status = clean_text(args.status).lower()
        latest = latest[latest["manual_review_status"].astype(str).str.lower().eq(wanted_status)].copy()

    if args.contains:
        needle = clean_text(args.contains).lower()
        cols = [
            "representative_concept_name",
            "concept_normalized",
            "final_concept_name",
            "final_concept_normalized",
            "manual_review_reason",
            "example_course_titles",
            "example_evidence",
        ]
        mask = False
        for col in cols:
            if col in latest.columns:
                col_mask = latest[col].astype(str).str.lower().str.contains(needle, regex=False, na=False)
                mask = col_mask if isinstance(mask, bool) else (mask | col_mask)
        latest = latest[mask].copy()

    latest = latest.sort_values("decision_row")

    if args.tail > 0:
        latest = latest.tail(args.tail).copy()

    show_cols = [
        "decision_row",
        "review_key",
        "representative_concept_name",
        "manual_review_status",
        "final_concept_name",
        "final_concept_normalized",
        "reviewed_at",
    ]
    show_cols = [col for col in show_cols if col in latest.columns]

    print(f"Decisions file: {decisions_path}")
    print(f"Rows shown: {len(latest)}")
    if latest.empty:
        return
    print(latest[show_cols].to_string(index=False, max_colwidth=70))


def parse_decision_rows(value: str) -> list[int]:
    rows: list[int] = []
    for part in clean_text(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
            if end < start:
                start, end = end, start
            rows.extend(range(start, end + 1))
        else:
            rows.append(int(part))
    return list(dict.fromkeys(rows))


def review_keys_from_decision_rows(decisions: pd.DataFrame, decision_rows: list[int]) -> list[str]:
    if decisions.empty:
        return []
    df = decisions.copy()
    df["decision_row"] = df.index + 2
    matches = df[df["decision_row"].isin(decision_rows)].copy()
    return [clean_text(x) for x in matches["review_key"].tolist() if clean_text(x)]


def select_redo_matches(args: argparse.Namespace, candidates: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """Select candidates to redo using exact row/review-key targeting first.

    Preferred targeting:
    - --decision-row 123
    - --decision-rows "123,130,144-146"
    - --review-key review_xxx

    --concept-contains is only a fallback search helper.
    """
    matches = candidates.copy()

    wanted_keys: list[str] = []

    if getattr(args, "decision_row", 0):
        wanted_keys.extend(review_keys_from_decision_rows(decisions, [int(args.decision_row)]))

    if getattr(args, "decision_rows", ""):
        wanted_keys.extend(review_keys_from_decision_rows(decisions, parse_decision_rows(args.decision_rows)))

    if args.review_key:
        wanted_keys.append(clean_text(args.review_key))

    wanted_keys = list(dict.fromkeys([key for key in wanted_keys if key]))
    if wanted_keys:
        return matches[matches["review_key"].astype(str).isin(wanted_keys)].copy()

    if args.concept_contains:
        needle = clean_text(args.concept_contains).lower()
        mask = (
            matches["representative_concept_name"].astype(str).str.lower().str.contains(needle, regex=False, na=False)
            | matches["concept_normalized"].astype(str).str.lower().str.contains(needle, regex=False, na=False)
            | matches["example_course_titles"].astype(str).str.lower().str.contains(needle, regex=False, na=False)
            | matches["example_evidence"].astype(str).str.lower().str.contains(needle, regex=False, na=False)
        )
        return matches[mask].copy()

    raise ValueError(
        "Use --decision-row, --decision-rows, --review-key, or --concept-contains. "
        "Recommended: run --mode list-reviews --tail 20, then redo using --decision-row. This is a row in the review decisions CSV, not a step row."
    )


def redo_candidate(args: argparse.Namespace, row: pd.Series, latest_decisions: pd.DataFrame, decisions_path: Path) -> bool:
    """Display one candidate, ask for a corrected manual decision, then append it."""
    current = latest_decisions[latest_decisions["review_key"].astype(str).eq(str(row["review_key"]))]
    if not current.empty:
        cur = current.iloc[-1]
        print("\nCurrent/latest saved decision:")
        print(f"  decision_row:     {cur.get('decision_row', '')}")
        print(f"  status:      {cur.get('manual_review_status', '')}")
        print(f"  final name:  {cur.get('final_concept_name', '')}")
        print(f"  final norm:  {cur.get('final_concept_normalized', '')}")
        print(f"  reason:      {cur.get('manual_review_reason', '')}")
        print(f"  reviewed_at: {cur.get('reviewed_at', '')}")
    else:
        print("\nNo existing decision found for this review_key. This will create one.")

    query = make_tavily_query(row)
    results = search_tavily(
        query=query,
        max_results=args.max_results,
        cache_path=resolve_project_path(args.tavily_cache_jsonl),
        enabled=not args.no_search,
    )

    print_candidate(
        1,
        1,
        row,
        results,
        query,
        copy_clipboard=args.copy_to_clipboard,
    )

    decision = ask_decision(row)
    if decision is None:
        print("Stopped by user. No new decision saved for this item.")
        return False

    supersedes_decision_row = ""
    supersedes_status = ""
    supersedes_final_concept_name = ""
    if not current.empty:
        cur = current.iloc[-1]
        supersedes_decision_row = clean_text(cur.get("decision_row"))
        supersedes_status = clean_text(cur.get("manual_review_status"))
        supersedes_final_concept_name = clean_text(cur.get("final_concept_name"))

    output_row = {
        "review_key": row["review_key"],
        "concept_normalized": row["concept_normalized"],
        "concept_type": row["concept_type"],
        "representative_concept_name": row["representative_concept_name"],
        "original_concept_ids": row.get("original_concept_ids", ""),
        "example_step_ids": row.get("example_step_ids", ""),
        "affected_step_count": row.get("step_count", ""),
        "affected_course_count": row.get("course_count", ""),
        **decision,
        "review_source": "manual_redo",
        "decision_source": "manual_redo",
        "review_reasons": row["review_reasons"],
        "step_count": row["step_count"],
        "course_count": row["course_count"],
        "example_course_titles": row["example_course_titles"],
        "example_evidence": row["example_evidence"],
        "tavily_query": query,
        "tavily_results_json": json_dumps(results),
        "supersedes_decision_row": supersedes_decision_row,
        "supersedes_review_key": row["review_key"],
        "supersedes_status": supersedes_status,
        "supersedes_final_concept_name": supersedes_final_concept_name,
        "reviewed_at": utc_now(),
    }
    append_decision(decisions_path, output_row)

    print("\nSaved corrected decision.")
    print(f"review_key: {row['review_key']}")
    print(f"status:     {decision['manual_review_status']}")
    print(f"final:      {decision.get('final_concept_name', '')}")
    print("This correction becomes the latest decision for this review_key during apply.")
    return True


def run_redo_one(args: argparse.Namespace) -> None:
    """Redo exactly one saved review decision."""
    env_path = resolve_project_path(args.env_file)
    env_loaded = load_dotenv(env_path)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Env file: {env_path}")
    print(f"Env file exists: {env_path.exists()}")
    print(f"Env loaded: {env_loaded}")
    print(f"TAVILY_API_KEY loaded: {bool(os.getenv('TAVILY_API_KEY', '').strip())}")

    steps = load_steps(resolve_project_path(args.steps_csv))
    candidates = build_suspicious_concept_table(steps)
    decisions_path = resolve_project_path(args.decisions_csv)
    decisions = load_decisions(decisions_path)
    latest_decisions = latest_decisions_with_decision_rows(decisions)

    matches = select_redo_matches(args, candidates, decisions)

    if matches.empty:
        print("No matching suspicious concept found.")
        print("Use --mode list-reviews --tail 50 to get exact decision_row numbers, then use --decision-row.")
        return

    if len(matches) > 1:
        print(f"Multiple matches found: {len(matches)}")
        print("redo-one needs exactly one target. Use --decision-row or --review-key.")
        preview = matches[["review_key", "representative_concept_name", "concept_normalized", "concept_type", "step_count", "course_count"]].head(50)
        if not latest_decisions.empty:
            preview = preview.merge(
                latest_decisions[["decision_row", "review_key", "manual_review_status", "final_concept_name", "final_concept_normalized"]],
                on="review_key",
                how="left",
            )
        print(preview.to_string(index=False, max_colwidth=70))
        return

    redo_candidate(args, matches.iloc[0], latest_decisions, decisions_path)


def run_redo_many(args: argparse.Namespace) -> None:
    """Redo a list of saved decisions interactively."""
    env_path = resolve_project_path(args.env_file)
    env_loaded = load_dotenv(env_path)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Env file: {env_path}")
    print(f"Env file exists: {env_path.exists()}")
    print(f"Env loaded: {env_loaded}")
    print(f"TAVILY_API_KEY loaded: {bool(os.getenv('TAVILY_API_KEY', '').strip())}")

    steps = load_steps(resolve_project_path(args.steps_csv))
    candidates = build_suspicious_concept_table(steps)
    decisions_path = resolve_project_path(args.decisions_csv)
    decisions = load_decisions(decisions_path)
    latest_decisions = latest_decisions_with_decision_rows(decisions)

    matches = select_redo_matches(args, candidates, decisions)

    if matches.empty:
        print("No matching suspicious concepts found.")
        return

    matches = matches.sort_values(["concept_normalized", "concept_type"]).copy()
    print(f"Redo targets: {len(matches)}")

    saved = 0
    for idx, (_, row) in enumerate(matches.iterrows(), start=1):
        print("\n" + "#" * 90)
        print(f"REDO MANY ITEM {idx}/{len(matches)}")
        print("#" * 90)
        ok = redo_candidate(args, row, latest_decisions, decisions_path)
        if ok:
            saved += 1
            # Refresh latest decisions so a later duplicate key preview is correct.
            decisions = load_decisions(decisions_path)
            latest_decisions = latest_decisions_with_decision_rows(decisions)

    print(f"\nSaved corrected decisions: {saved}/{len(matches)}")

def apply_decisions(args: argparse.Namespace) -> None:
    steps = load_steps(resolve_project_path(args.steps_csv)).copy()
    decisions_path = resolve_project_path(args.decisions_csv)
    decisions = load_decisions(decisions_path)

    if decisions.empty:
        raise ValueError(f"No decisions found: {decisions_path}")

    # Keep the latest decision per review_key.
    decisions = decisions.drop_duplicates("review_key", keep="last")
    decision_lookup = {row["review_key"]: row for _, row in decisions.iterrows()}

    steps["original_concept_id"] = steps["concept_id"]
    steps["original_concept_name"] = steps["concept_name"]
    steps["original_concept_normalized"] = steps["concept_normalized"]

    steps["manual_review_key"] = steps.apply(
        lambda row: review_key(row["concept_normalized"], row["concept_type"]),
        axis=1,
    )
    steps["manual_review_status"] = "unreviewed"
    steps["manual_review_applied"] = "false"
    steps["manual_review_reason"] = ""
    steps["manual_rejected"] = False

    existing_id_map = build_existing_id_map(steps)

    for idx, row in steps.iterrows():
        key = row["manual_review_key"]
        decision = decision_lookup.get(key)
        if decision is None:
            continue

        status = clean_text(decision.get("manual_review_status")).lower()
        final_name = clean_text(decision.get("final_concept_name"))
        final_norm = normalize_concept_name(decision.get("final_concept_normalized") or final_name)

        steps.at[idx, "manual_review_status"] = status
        steps.at[idx, "manual_review_applied"] = clean_text(decision.get("manual_review_applied")) or ("true" if status in {"accepted", "renamed", "rejected"} else "false")
        steps.at[idx, "manual_review_reason"] = clean_text(decision.get("manual_review_reason"))

        if status == "rejected":
            steps.at[idx, "manual_rejected"] = True
            continue

        if status in {"accepted", "skipped"}:
            # Keep original values.
            continue

        if status == "renamed":
            if not final_name or not final_norm:
                steps.at[idx, "manual_rejected"] = True
                steps.at[idx, "manual_review_status"] = "rejected_due_to_empty_rename"
                continue
            final_id = existing_id_map.get(final_norm) or concept_id_from_normalized(final_norm)
            existing_id_map.setdefault(final_norm, final_id)
            steps.at[idx, "concept_name"] = final_name
            steps.at[idx, "concept_normalized"] = final_norm
            steps.at[idx, "concept_id"] = final_id

    kept = steps[~steps["manual_rejected"]].copy()
    kept = kept.sort_values(["course_id", "step_index", "step_id"])
    kept["original_step_index"] = kept["step_index"]
    kept["clean_step_index"] = kept.groupby("course_id").cumcount() + 1

    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    steps.to_csv(output_dir / "mit_course_ordered_steps_manual_review_all.csv", index=False, encoding="utf-8-sig")
    kept.to_csv(output_dir / "mit_course_ordered_steps_manual_reviewed.csv", index=False, encoding="utf-8-sig")

    edges = rebuild_edges_from_steps(kept)
    edges.to_csv(output_dir / "mit_course_step_edges_manual_reviewed.csv", index=False, encoding="utf-8-sig")

    catalog = rebuild_catalog(kept)
    catalog.to_csv(output_dir / "mit_raw_concept_catalog_manual_reviewed.csv", index=False, encoding="utf-8-sig")

    summary = {
        "input_steps": int(len(steps)),
        "kept_steps": int(len(kept)),
        "rejected_steps": int(steps["manual_rejected"].sum()),
        "renamed_steps": int((steps["manual_review_status"] == "renamed").sum()),
        "accepted_steps": int((steps["manual_review_status"] == "accepted").sum()),
        "skipped_steps": int((steps["manual_review_status"] == "skipped").sum()),
        "unreviewed_steps": int((steps["manual_review_status"] == "unreviewed").sum()),
        "output_dir": str(output_dir),
        "created_at": utc_now(),
    }
    (output_dir / "manual_review_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.DataFrame([{"metric": k, "value": v} for k, v in summary.items()]).to_csv(
        output_dir / "manual_review_apply_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Human-in-the-loop review for suspicious MIT ordered concept steps using Tavily evidence."
    )
    
    parser.add_argument("--mode", choices=["review", "openai-review", "list-reviews", "redo-one", "redo-many", "apply"], default="review")

    parser.add_argument(
        "--steps-csv",
        default="data/processed/06_LLM_output/01_mit_ordered_steps/mit_course_ordered_steps.csv",
    )

    parser.add_argument(
        "--decisions-csv",
        default="data/processed/06_LLM_output/03_manual_review/manual_concept_review_decisions.csv",
    )

    parser.add_argument(
        "--tavily-cache-jsonl",
        default="data/processed/06_LLM_output/03_manual_review/tavily_search_cache.jsonl",
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed/06_LLM_output/04_manual_review_applied",
    )

    parser.add_argument(
        "--env-file",
        default=".env",
    )

    parser.add_argument("--max-results", type=int, default=5)

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum concepts to review in this run. 0 means no limit.",
    )

    parser.add_argument(
        "--no-search",
        action="store_true",
        help="Disable Tavily search and only use local evidence.",
    )

    parser.add_argument(
        "--redo",
        action="store_true",
        help="Review concepts even if they already have decisions.",
    )

    parser.add_argument(
        "--copy-to-clipboard",
        action="store_true",
        help="Copy each displayed review block to the clipboard.",
    )

    parser.add_argument(
        "--review-key",
        default="",
        help="Exact review_key to redo when using --mode redo-one.",
    )

    parser.add_argument(
        "--concept-contains",
        default="",
        help="Fallback substring search for redo/list filtering. Prefer --decision-row from --mode list-reviews.",
    )

    parser.add_argument(
        "--contains",
        default="",
        help="Filter --mode list-reviews by text contained in concept/final name/reason/evidence.",
    )

    parser.add_argument(
        "--status",
        default="",
        help="Filter --mode list-reviews by manual_review_status, e.g. rejected, renamed, accepted, skipped.",
    )

    parser.add_argument(
        "--tail",
        type=int,
        default=50,
        help="Show only the last N latest decisions in --mode list-reviews. 0 means show all.",
    )

    parser.add_argument(
        "--decision-row",
        type=int,
        default=0,
        help="Redo the decision at this exact decision_row number. Use decision_row values from --mode list-reviews.",
    )

    parser.add_argument(
        "--decision-rows",
        default="",
        help="Redo multiple decision_row numbers, e.g. '73,81,90-92'. Use with --mode redo-many.",
    )

    
    parser.add_argument(
        "--openai-model",
        default="gpt-4.1-mini",
        help="OpenAI model used by --mode openai-review.",
    )

    parser.add_argument(
        "--openai-sleep",
        type=float,
        default=0.0,
        help="Seconds to sleep between OpenAI calls.",
    )

    args = parser.parse_args()

    if args.mode == "review":
        run_review(args)
    elif args.mode == "openai-review":
        run_openai_review(args)
    elif args.mode == "list-reviews":
        run_list_reviews(args)
    elif args.mode == "redo-one":
        run_redo_one(args)
    elif args.mode == "redo-many":
        run_redo_many(args)
    else:
        apply_decisions(args)


if __name__ == "__main__":
    main()
