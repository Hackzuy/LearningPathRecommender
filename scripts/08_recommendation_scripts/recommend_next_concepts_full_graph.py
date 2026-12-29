
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "scripts" / "08_recommendation_scripts"
BASE_SCRIPT = SCRIPT_DIR / "recommend_next_concepts_full_graph_base.py"

WHITELIST_DIR = ROOT / "data" / "processed" / "06_LLM_output" / "18_api_outputs" / "concept_whitelists"
GLOBAL_WHITELIST = WHITELIST_DIR / "allowed_concepts_all_topics.csv"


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


def find_arg_value(argv: list[str], name: str, default: str = "") -> str:
    if name not in argv:
        return default
    index = argv.index(name)
    if index + 1 >= len(argv):
        return default
    return argv[index + 1]


def remove_arg_pair(argv: list[str], name: str) -> list[str]:
    result = []
    skip = False
    for index, value in enumerate(argv):
        if skip:
            skip = False
            continue
        if value == name:
            skip = True
            continue
        result.append(value)
    return result


def replace_arg_value(argv: list[str], name: str, value: str) -> list[str]:
    result = []
    replaced = False
    skip = False
    for token in argv:
        if skip:
            result.append(value)
            skip = False
            replaced = True
            continue
        if token == name:
            result.append(token)
            skip = True
            continue
        result.append(token)
    if not replaced:
        result.extend([name, value])
    return result


def resolve_whitelist_csv(topic_folder: str, topic_name: str, explicit_path: str = "") -> Path | None:
    if explicit_path:
        path = Path(explicit_path)
        if path.exists():
            return path

    if topic_folder:
        local = WHITELIST_DIR / f"{safe_slug(topic_folder)}_allowed_concepts.csv"
        if local.exists():
            return local

    if GLOBAL_WHITELIST.exists():
        return GLOBAL_WHITELIST

    return None


def load_allowed_names(path: Path, topic_folder: str = "", topic_name: str = "") -> set[str]:
    df = pd.read_csv(path).fillna("")

    if topic_folder and "topic_folder" in df.columns:
        topic_df = df[df["topic_folder"].astype(str).eq(str(topic_folder))].copy()
        if not topic_df.empty:
            df = topic_df

    if topic_name and "topic_name" in df.columns and (not topic_folder):
        topic_df = df[df["topic_name"].astype(str).str.lower().str.strip().eq(topic_name.lower().strip())].copy()
        if not topic_df.empty:
            df = topic_df

    if "allowed_for_recommendation" in df.columns:
        mask = df["allowed_for_recommendation"].astype(str).str.lower().isin(["true", "1", "yes"])
    elif "decision" in df.columns:
        mask = df["decision"].astype(str).str.lower().isin(["allow", "maybe"])
    else:
        mask = pd.Series([True] * len(df), index=df.index)

    allowed = df[mask].copy()
    return {
        normalize_text(name)
        for name in allowed["concept_name"].astype(str).tolist()
        if normalize_text(name)
    }


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--allowed-concepts-csv", type=str, default="")
    parser.add_argument("--whitelist-overgenerate-factor", type=int, default=8)
    parser.add_argument("--disable-whitelist", action="store_true")
    known, unknown = parser.parse_known_args()

    original_argv = sys.argv[1:]

    original_argv = remove_arg_pair(original_argv, "--allowed-concepts-csv")
    original_argv = remove_arg_pair(original_argv, "--whitelist-overgenerate-factor")
    original_argv = [x for x in original_argv if x != "--disable-whitelist"]

    topic_folder = find_arg_value(original_argv, "--topic-folder", "")
    topic_name = find_arg_value(original_argv, "--topic-name", "")
    output_csv = find_arg_value(original_argv, "--output-csv", "")
    requested_top_k = int(find_arg_value(original_argv, "--top-k", "20") or "20")

    if not BASE_SCRIPT.exists():
        raise FileNotFoundError(
            f"Base recommender not found: {BASE_SCRIPT}. "
            "Restore the base scoring script from the project source."
        )

    if not output_csv:
        out_dir = ROOT / "data" / "processed" / "06_LLM_output" / "18_api_outputs" / "recommendations"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_csv = str(out_dir / "recommendations_whitelist.csv")
        original_argv.extend(["--output-csv", output_csv])

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    expanded_top_k = max(requested_top_k * max(known.whitelist_overgenerate_factor, 1), requested_top_k + 50)
    temp_csv = output_path.with_name(output_path.stem + "_raw_before_whitelist.csv")

    base_argv = replace_arg_value(original_argv, "--top-k", str(expanded_top_k))
    base_argv = replace_arg_value(base_argv, "--output-csv", str(temp_csv))

    command = [sys.executable, str(BASE_SCRIPT), *base_argv]
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )

    def safe_print(text, *, stderr=False):
        if not text:
            return
        stream = sys.stderr if stderr else sys.stdout
        safe = str(text).encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        try:
            print(safe, end="", file=stream)
        except UnicodeEncodeError:
            fallback = safe.encode("ascii", errors="replace").decode("ascii")
            print(fallback, end="", file=stream)


    if result.stdout:
        safe_print(result.stdout)

    if result.stderr:
        safe_print(result.stderr, stderr=True)

    if result.returncode != 0:
        raise SystemExit(result.returncode)

    if not temp_csv.exists():
        raise FileNotFoundError(f"Base recommender did not create: {temp_csv}")

    df = pd.read_csv(temp_csv)

    whitelist_path = resolve_whitelist_csv(topic_folder, topic_name, known.allowed_concepts_csv)

    whitelist_used = False
    raw_count = len(df)

    if (not known.disable_whitelist) and whitelist_path and "candidate_concept_name" in df.columns:
        allowed_names = load_allowed_names(whitelist_path, topic_folder=topic_folder, topic_name=topic_name)
        if allowed_names:
            df = df[df["candidate_concept_name"].astype(str).map(normalize_text).isin(allowed_names)].copy()
            whitelist_used = True

    df = df.head(requested_top_k).reset_index(drop=True)

    if "rank" in df.columns:
        df["rank"] = range(1, len(df) + 1)

    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print()
    print("=" * 88)
    print("WHITELIST FILTER")
    print("=" * 88)
    print(f"Whitelist used: {whitelist_used}")
    print(f"Whitelist path: {whitelist_path if whitelist_path else ''}")
    print(f"Raw candidates from base recommender: {raw_count}")
    print(f"Returned candidates after whitelist: {len(df)}")
    print(f"Output CSV: {output_path}")

    if len(df) > 0 and "candidate_concept_name" in df.columns:
        print()
        print("Top filtered recommendations:")
        for _, row in df.iterrows():
            rank = row.get("rank", "")
            name = row.get("candidate_concept_name", "")
            score = row.get("rank_score", row.get("hybrid_score", row.get("model_score", "")))
            print(f"{rank}. {name} | score={score}")


if __name__ == "__main__":
    main()
