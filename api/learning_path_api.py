
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

API_PATH = Path(__file__).resolve()
PROJECT_ROOT = API_PATH.parents[1]
load_dotenv(PROJECT_ROOT / ".env")

RECOMMENDER_SCRIPT = PROJECT_ROOT / "scripts" / "08_recommendation_scripts" / "recommend_next_concepts_full_graph.py"
PATH_BUILDER_SCRIPT = PROJECT_ROOT / "scripts" / "08_recommendation_scripts" / "build_branched_learning_paths_local.py"
CONCEPT_FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "06_LLM_output" / "11_graph_features" / "concept_graph_features.csv"
API_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "06_LLM_output" / "18_api_outputs"
RECOMMENDATION_OUTPUT_DIR = API_OUTPUT_DIR / "recommendations"
PATH_OUTPUT_DIR = API_OUTPUT_DIR / "branched_paths"
WHITELIST_DIR = API_OUTPUT_DIR / "concept_whitelists"
GLOBAL_WHITELIST_CSV = WHITELIST_DIR / "allowed_concepts_all_topics.csv"

OPENAI_MODEL = os.getenv("OPENAI_CLEANER_MODEL", "gpt-4o-mini")
OPENAI_RESOURCE_MODEL = os.getenv("OPENAI_RESOURCE_MODEL", OPENAI_MODEL)
TAVILY_MAX_RESULTS_PER_CONCEPT = int(os.getenv("TAVILY_MAX_RESULTS_PER_CONCEPT", "3"))
TAVILY_SEARCH_DEPTH = os.getenv("TAVILY_SEARCH_DEPTH", "basic")
ENFORCE_WHITELIST = os.getenv("ENFORCE_CONCEPT_WHITELIST", "true").lower() in {"1", "true", "yes"}
OPENAI_RESOURCE_QUERY_PLANNER = os.getenv("OPENAI_RESOURCE_QUERY_PLANNER", "true").lower() in {"1", "true", "yes"}
OPENAI_TAVILY_RESULT_MONITOR = os.getenv("OPENAI_TAVILY_RESULT_MONITOR", "true").lower() in {"1", "true", "yes"}

NOISE_PATTERNS = [r"\bcommunication exercise\b", r"\boral presentations?\b", r"\bfeedback\b", r"\bpresentation\b", r"\bproject\b", r"\bproposal\b", r"\breport\b", r"\bcritique\b", r"\bworkshop\b", r"\bassignment\b", r"\bproblem set\b", r"\bexam\b", r"\bquiz\b", r"\blecture\b", r"\brecitation\b", r"\bsyllabus\b", r"\bcourse overview\b", r"\badministrative\b", r"\bshop\b", r"\bintroduction to shop\b"]

app = FastAPI(title="API Recommandation de Parcours d'Apprentissage", version="1.5.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class RankingParameters(BaseModel):
    score_mode: Literal["model", "hybrid"] = "hybrid"
    candidate_mode: Literal["filtered", "all"] = "filtered"
    min_course_occurrence: int = 2
    min_position_delta: float = -0.20
    max_forward_path: int = 4
    max_candidates: int = 1000
    direct_successor_bonus: float = 1.5
    semantic_neighbor_bonus: float = 0.75
    prereq_coverage_bonus: float = 1.0
    frequent_concept_bonus: float = 0.10
    one_course_penalty: float = 0.35

class RecommendationRequest(BaseModel):
    topic_folder: str = ""
    topic_name: str = ""
    known_concepts: list[str] = Field(default_factory=list)
    top_k: int = 20
    ranking: RankingParameters = Field(default_factory=RankingParameters)

class PathRequest(BaseModel):
    topic_folder: str = ""
    topic_name: str = ""
    known_concepts: list[str] = Field(default_factory=list)
    steps: int = 5
    branch_count: int = 3
    top_k: int = 20
    hard_exclude_cross_branch: bool = False
    apply_cleanup: bool = True
    include_resources: bool = True
    resources_per_concept: int = 3
    ranking: RankingParameters = Field(default_factory=RankingParameters)

def clean_text(value: Any) -> str:
    if value is None: return ""
    return re.sub(r"\s+", " ", str(value)).strip()

def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def safe_slug(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", clean_text(value)).strip("_").lower()
    return value or "unknown"

def dataframe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.where(pd.notnull(df), None).to_json(orient="records"))

def concepts_to_cli(concepts: list[str]) -> str:
    return " | ".join([clean_text(c) for c in concepts if clean_text(c)])

def split_path_text(path_text: str) -> list[str]:
    return [clean_text(x) for x in str(path_text).split("->") if clean_text(x)]

def regex_is_noise(concept: str) -> bool:
    norm = normalize_text(concept)
    return any(re.search(pattern, norm) for pattern in NOISE_PATTERNS)

def regex_clean_path(concepts: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    kept, removed = [], []
    for concept in concepts:
        if regex_is_noise(concept): removed.append({"concept": concept, "reason": "Concept d'activité/projet/logistique.", "method": "rule"})
        else: kept.append(concept)
    return kept, removed

def extract_openai_text(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str): return payload["output_text"]
    texts = []
    for item in payload.get("output", []) or []:
        for content in item.get("content", []) or []:
            if isinstance(content, dict) and content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str): texts.append(content["text"])
    return "\n".join(texts).strip()

def openai_json_call(*, schema: dict[str, Any], schema_name: str, system: str, payload: dict[str, Any], model: str | None = None, timeout: int = 60) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key: raise RuntimeError("OPENAI_API_KEY missing")
    body = {"model": model or OPENAI_MODEL, "store": False, "input": [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], "text": {"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": True}}}
    response = requests.post("https://api.openai.com/v1/responses", headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, json=body, timeout=timeout)
    response.raise_for_status()
    return json.loads(extract_openai_text(response.json()))

def whitelist_path_for_topic(topic_folder: str) -> Path:
    return WHITELIST_DIR / f"{safe_slug(topic_folder)}_allowed_concepts.csv"

@lru_cache(maxsize=128)
def load_topic_whitelist(topic_folder: str) -> tuple[set[str], dict[str, dict[str, Any]], dict[str, Any]]:
    topic_folder = clean_text(topic_folder)
    local_path = whitelist_path_for_topic(topic_folder)
    source_path = local_path if local_path.exists() else (GLOBAL_WHITELIST_CSV if GLOBAL_WHITELIST_CSV.exists() else None)
    if source_path is None: return set(), {}, {"available": False, "source": "", "message": "Aucun fichier whitelist trouvé."}
    df = pd.read_csv(source_path).fillna("")
    if "topic_folder" in df.columns: df = df[df["topic_folder"].astype(str).eq(str(topic_folder))].copy()
    if df.empty: return set(), {}, {"available": False, "source": str(source_path), "message": f"Whitelist trouvée mais aucune ligne pour {topic_folder}."}
    if "allowed_for_recommendation" in df.columns: mask = df["allowed_for_recommendation"].astype(str).str.lower().isin(["true", "1", "yes"])
    elif "decision" in df.columns: mask = df["decision"].astype(str).str.lower().isin(["allow", "maybe"])
    else: mask = pd.Series([True] * len(df), index=df.index)
    allowed_df = df[mask].copy()
    allowed_norms = {normalize_text(name) for name in allowed_df.get("concept_name", pd.Series(dtype=str)).astype(str).tolist() if normalize_text(name)}
    meta_by_norm = {}
    for _, row in df.iterrows():
        name = clean_text(row.get("concept_name", "")); norm = normalize_text(name)
        if norm: meta_by_norm[norm] = {"concept_name": name, "decision": clean_text(row.get("decision", "")), "reason": clean_text(row.get("reason", "")), "method": clean_text(row.get("method", "")), "allowed_for_recommendation": norm in allowed_norms, "allowed_for_dropdown": norm in allowed_norms}
    return allowed_norms, meta_by_norm, {"available": True, "source": str(source_path), "topic_folder": topic_folder, "input_count": int(len(df)), "allowed_count": int(len(allowed_norms)), "excluded_count": int(len(df) - len(allowed_df)), "enforced": bool(ENFORCE_WHITELIST)}

def apply_whitelist_to_concepts(items: list[dict[str, Any]], topic_folder: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    allowed_norms, meta_by_norm, meta = load_topic_whitelist(topic_folder)
    if not ENFORCE_WHITELIST or not allowed_norms:
        filtered = [item for item in items if not regex_is_noise(clean_text(item.get("concept_name", "")))]
        return filtered, {**meta, "used_for_dropdown": False, "fallback_rule_filter_used": True, "raw_count": len(items), "shown_count": len(filtered)}
    filtered = []
    for item in items:
        name = clean_text(item.get("concept_name", "")); norm = normalize_text(name)
        if norm in allowed_norms:
            item = dict(item); item["whitelist_decision"] = meta_by_norm.get(norm, {}).get("decision", ""); item["whitelist_reason"] = meta_by_norm.get(norm, {}).get("reason", "")
            filtered.append(item)
    return filtered, {**meta, "used_for_dropdown": True, "fallback_rule_filter_used": False, "raw_count": len(items), "shown_count": len(filtered)}

def filter_recommendation_rows(df: pd.DataFrame, topic_folder: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    allowed_norms, _, meta = load_topic_whitelist(topic_folder)
    if not ENFORCE_WHITELIST or not allowed_norms or "candidate_concept_name" not in df.columns: return df, {**meta, "used_for_recommendations": False, "raw_recommendation_count": int(len(df)), "filtered_recommendation_count": int(len(df))}
    raw_count = len(df); filtered = df[df["candidate_concept_name"].astype(str).map(normalize_text).isin(allowed_norms)].copy().reset_index(drop=True)
    if "rank" in filtered.columns: filtered["rank"] = range(1, len(filtered) + 1)
    return filtered, {**meta, "used_for_recommendations": True, "raw_recommendation_count": int(raw_count), "filtered_recommendation_count": int(len(filtered)), "removed_recommendation_count": int(raw_count - len(filtered))}

def filter_path_by_whitelist(path: list[str], topic_folder: str) -> tuple[list[str], list[dict[str, str]], dict[str, Any]]:
    allowed_norms, meta_by_norm, meta = load_topic_whitelist(topic_folder)
    if not ENFORCE_WHITELIST or not allowed_norms: return path, [], {**meta, "used_for_path": False, "raw_path_count": len(path), "filtered_path_count": len(path)}
    kept, removed = [], []
    for concept in path:
        norm = normalize_text(concept)
        if norm in allowed_norms: kept.append(concept)
        else:
            info = meta_by_norm.get(norm, {})
            removed.append({"concept": concept, "reason": info.get("reason") or "Exclu par la whitelist du topic.", "method": "whitelist"})
    return kept, removed, {**meta, "used_for_path": True, "raw_path_count": len(path), "filtered_path_count": len(kept), "removed_path_count": len(removed)}

def openai_clean_path(concepts: list[str]) -> tuple[list[str], list[dict[str, str]], str]:
    if not os.getenv("OPENAI_API_KEY"):
        kept, removed = regex_clean_path(concepts); return kept, removed, "rule_fallback_no_openai_key"
    schema = {"type":"object","additionalProperties":False,"properties":{"path_theme":{"type":"string"},"cleaned_path":{"type":"array","items":{"type":"string"}},"removed_concepts":{"type":"array","items":{"type":"object","additionalProperties":False,"properties":{"concept":{"type":"string"},"reason":{"type":"string"}},"required":["concept","reason"]}}},"required":["path_theme","cleaned_path","removed_concepts"]}
    system = "Tu nettoies un parcours d'apprentissage généré par un graphe. Supprime uniquement les éléments qui ne sont pas de vrais concepts d'apprentissage. N'invente rien. N'ajoute rien. Garde l'ordre original."
    try:
        print("[OPENAI] Nettoyage du parcours appelé", flush=True)
        parsed = openai_json_call(schema=schema, schema_name="clean_learning_path", system=system, payload={"path": concepts}, model=OPENAI_MODEL, timeout=60)
        cleaned = [clean_text(x) for x in parsed.get("cleaned_path", []) if clean_text(x)]
        original_set = {normalize_text(x) for x in concepts}; cleaned = [x for x in cleaned if normalize_text(x) in original_set]
        removed = [{"concept": clean_text(i.get("concept")), "reason": clean_text(i.get("reason")), "method": "openai"} for i in parsed.get("removed_concepts", []) or []]
        if not cleaned:
            kept, rule_removed = regex_clean_path(concepts); return kept, rule_removed, "rule_fallback_empty_openai_result"
        return cleaned, removed, "openai"
    except Exception as exc:
        print(f"[OPENAI] Nettoyage échoué, fallback règle: {exc}", flush=True)
        kept, removed = regex_clean_path(concepts); return kept, removed, "rule_fallback_openai_error"

def fallback_resource_plan(topic_name: str, concept: str, known_concepts: list[str]) -> dict[str, Any]:
    query = f'course tutorial lecture notes exercises "{concept}" {topic_name} {" ".join(known_concepts[:5])}'.strip()
    return {"concept": concept, "learning_intent": f"Trouver une ressource pédagogique pour apprendre {concept}.", "search_query": query[:380], "preferred_resource_types": ["course", "tutorial", "lecture notes", "exercises"], "avoid": ["ads", "unrelated pages", "research-only papers"], "method": "fallback"}

def openai_build_resource_query(topic_name: str, concept: str, known_concepts: list[str], path: list[str], previous_concept: str = "", next_concept: str = "") -> dict[str, Any]:
    if not os.getenv("OPENAI_API_KEY") or not OPENAI_RESOURCE_QUERY_PLANNER: return fallback_resource_plan(topic_name, concept, known_concepts)
    schema = {"type":"object","additionalProperties":False,"properties":{"concept":{"type":"string"},"learning_intent":{"type":"string"},"search_query":{"type":"string"},"preferred_resource_types":{"type":"array","items":{"type":"string"}},"avoid":{"type":"array","items":{"type":"string"}}},"required":["concept","learning_intent","search_query","preferred_resource_types","avoid"]}
    system = "Tu es un planificateur de recherche de ressources pédagogiques. Crée une requête Tavily courte et précise pour trouver des cours, tutoriels, notes de cours ou exercices. Utilise le contexte du parcours et les concepts déjà connus."
    payload = {"topic_name": topic_name, "target_concept": concept, "known_concepts": known_concepts, "full_learning_path": path, "previous_concept": previous_concept, "next_concept": next_concept, "language_preference": "English or French resources are acceptable; prioritize high-quality educational resources."}
    try:
        print(f"[OPENAI] Planification recherche Tavily: {concept}", flush=True)
        parsed = openai_json_call(schema=schema, schema_name="resource_search_query_plan", system=system, payload=payload, model=OPENAI_RESOURCE_MODEL, timeout=45)
        parsed["search_query"] = clean_text(parsed.get("search_query", ""))[:380]; parsed["method"] = "openai_query_planner"
        return parsed if parsed["search_query"] else fallback_resource_plan(topic_name, concept, known_concepts)
    except Exception as exc:
        print(f"[OPENAI] Planification recherche échouée: {exc}", flush=True)
        return fallback_resource_plan(topic_name, concept, known_concepts)

def tavily_search_with_query(query: str, max_results: int) -> list[dict[str, Any]]:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key: return []
    body = {"query": query[:380], "search_depth": TAVILY_SEARCH_DEPTH, "topic": "general", "max_results": max(1, min(int(max_results), 5)), "include_answer": False, "include_raw_content": False, "include_usage": True}
    try:
        print(f"[TAVILY] Recherche: {query[:120]}", flush=True)
        response = requests.post("https://api.tavily.com/search", headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, json=body, timeout=45)
        response.raise_for_status()
        return [{"title": clean_text(i.get("title")), "url": clean_text(i.get("url")), "content": clean_text(i.get("content")), "score": i.get("score")} for i in response.json().get("results", []) or []]
    except requests.HTTPError as exc:
        print(f"[TAVILY] Échec: {exc.response.status_code}", flush=True); print(exc.response.text[:1500], flush=True); return []
    except Exception as exc:
        print(f"[TAVILY] Échec: {exc}", flush=True); return []

def openai_monitor_tavily_results(concept: str, query_plan: dict[str, Any], results: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if not os.getenv("OPENAI_API_KEY") or not OPENAI_TAVILY_RESULT_MONITOR or not results: return results, [], "disabled_or_empty"
    schema = {"type":"object","additionalProperties":False,"properties":{"kept_urls":{"type":"array","items":{"type":"string"}},"removed_results":{"type":"array","items":{"type":"object","additionalProperties":False,"properties":{"url":{"type":"string"},"reason":{"type":"string"}},"required":["url","reason"]}}},"required":["kept_urls","removed_results"]}
    system = "Tu filtres des résultats Tavily pour une application de recommandation d'apprentissage. Garde uniquement les ressources pédagogiques utiles pour apprendre le concept ciblé. Écarte les pages hors sujet, trop commerciales, trop avancées sans support pédagogique, ou non éducatives."
    compact = [{"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")[:500]} for r in results]
    try:
        print(f"[OPENAI] Monitoring résultats Tavily: {concept}", flush=True)
        parsed = openai_json_call(schema=schema, schema_name="monitor_tavily_results", system=system, payload={"concept": concept, "query_plan": query_plan, "results": compact}, model=OPENAI_RESOURCE_MODEL, timeout=45)
        kept_urls = {clean_text(x) for x in parsed.get("kept_urls", []) if clean_text(x)}
        if not kept_urls: return results, [], "openai_monitor_no_filter"
        kept = [r for r in results if r.get("url") in kept_urls]
        removed = [{"url": clean_text(x.get("url")), "reason": clean_text(x.get("reason")), "method": "openai_monitor"} for x in parsed.get("removed_results", []) or []]
        return kept or results, removed, "openai_monitor"
    except Exception as exc:
        print(f"[OPENAI] Monitoring Tavily échoué: {exc}", flush=True)
        return results, [], "openai_monitor_error_fallback"

def tavily_resources_by_concept(topic_name: str, cleaned_path: list[str], known_concepts: list[str], max_results_per_concept: int) -> list[dict[str, Any]]:
    resources = []
    for index, concept in enumerate(cleaned_path, start=1):
        previous_concept = cleaned_path[index - 2] if index > 1 else ""
        next_concept = cleaned_path[index] if index < len(cleaned_path) else ""
        query_plan = openai_build_resource_query(topic_name, concept, known_concepts, cleaned_path, previous_concept, next_concept)
        raw_results = tavily_search_with_query(query_plan.get("search_query", ""), max_results_per_concept)
        monitored_results, removed_results, monitoring_method = openai_monitor_tavily_results(concept, query_plan, raw_results)
        resources.append({"path_position": index, "concept": concept, "query_type": "openai_planned_per_concept", "query_plan": query_plan, "results": monitored_results, "raw_results_count": len(raw_results), "removed_results": removed_results, "monitoring_method": monitoring_method})
    return resources

def required_files_status() -> dict[str, bool]:
    return {"concept_features_csv": CONCEPT_FEATURES_CSV.exists(), "recommender_script": RECOMMENDER_SCRIPT.exists(), "path_builder_script": PATH_BUILDER_SCRIPT.exists(), "full_model_folder": (PROJECT_ROOT / "data" / "processed" / "06_LLM_output" / "13_lightgbm_ranker").exists(), "whitelist_dir": WHITELIST_DIR.exists(), "global_whitelist_csv": GLOBAL_WHITELIST_CSV.exists(), "openai_api_key": bool(os.getenv("OPENAI_API_KEY")), "tavily_api_key": bool(os.getenv("TAVILY_API_KEY")), "enforce_concept_whitelist": bool(ENFORCE_WHITELIST), "openai_resource_query_planner": bool(OPENAI_RESOURCE_QUERY_PLANNER), "openai_tavily_result_monitor": bool(OPENAI_TAVILY_RESULT_MONITOR)}

def assert_required_files() -> None:
    status = required_files_status(); missing = [k for k in ["concept_features_csv", "recommender_script", "path_builder_script"] if not status[k]]
    if missing: raise HTTPException(status_code=500, detail={"missing": missing, "project_root": str(PROJECT_ROOT)})

@lru_cache(maxsize=1)
def load_concept_features() -> pd.DataFrame:
    assert_required_files(); df = pd.read_csv(CONCEPT_FEATURES_CSV, dtype=str).fillna("")
    for col in ["course_occurrence_count", "all_degree"]:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df

def run_command(command: list[str]) -> tuple[int, str, str]:
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), text=True, capture_output=True, encoding="utf-8", errors="replace")
    return result.returncode, result.stdout, result.stderr

def ranking_args(params: RankingParameters) -> list[str]:
    return ["--score-mode", params.score_mode, "--candidate-mode", params.candidate_mode, "--min-course-occurrence", str(params.min_course_occurrence), "--min-position-delta", str(params.min_position_delta), "--max-forward-path", str(params.max_forward_path), "--max-candidates", str(params.max_candidates), "--direct-successor-bonus", str(params.direct_successor_bonus), "--semantic-neighbor-bonus", str(params.semantic_neighbor_bonus), "--prereq-coverage-bonus", str(params.prereq_coverage_bonus), "--frequent-concept-bonus", str(params.frequent_concept_bonus), "--one-course-penalty", str(params.one_course_penalty)]

def topic_args(topic_folder: str, topic_name: str) -> list[str]:
    if clean_text(topic_folder): return ["--topic-folder", clean_text(topic_folder)]
    if clean_text(topic_name): return ["--topic-name", clean_text(topic_name)]
    raise HTTPException(status_code=400, detail="Provide topic_folder or topic_name.")

def get_latest_file(root: Path, filename: str, before: set[Path] | None = None) -> Path | None:
    before = before or set(); candidates = [p for p in root.rglob(filename) if p not in before] or list(root.rglob(filename))
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None

@app.get("/health")
def health() -> dict[str, Any]: return {"status": "ok", "project_root": str(PROJECT_ROOT), "files": required_files_status()}

@app.get("/topics")
def topics() -> dict[str, Any]:
    df = load_concept_features(); concept_col = "concept_id" if "concept_id" in df.columns else "concept_name"
    topic_rows = df.groupby(["topic_folder", "topic_name", "root_topic_name"], dropna=False).agg(concept_count=(concept_col, "nunique")).reset_index().sort_values(["root_topic_name", "topic_name", "topic_folder"])
    topic_rows["concept_count"] = pd.to_numeric(topic_rows["concept_count"], errors="coerce").fillna(0).astype(int)
    return {"count": int(len(topic_rows)), "items": dataframe_records(topic_rows)}

@app.get("/topics/{topic_folder}/concepts")
def topic_concepts(topic_folder: str, limit: int = 500, use_whitelist: bool = True) -> dict[str, Any]:
    df = load_concept_features(); subset = df[df["topic_folder"].astype(str).eq(str(topic_folder))].copy()
    if subset.empty: raise HTTPException(status_code=404, detail=f"Topic folder not found: {topic_folder}")
    sort_cols = [c for c in ["course_occurrence_count", "all_degree"] if c in subset.columns]
    if sort_cols: subset = subset.sort_values(sort_cols, ascending=False)
    cols = [c for c in ["concept_id", "concept_name", "course_occurrence_count", "all_degree", "mean_normalized_position"] if c in subset.columns]
    items_df = subset[cols].drop_duplicates(subset=["concept_name"] if "concept_name" in cols else None).head(int(limit))
    raw_items = dataframe_records(items_df)
    items, meta = apply_whitelist_to_concepts(raw_items, topic_folder) if use_whitelist else (raw_items, {"used_for_dropdown": False, "raw_count": len(raw_items), "shown_count": len(raw_items)})
    return {"topic_folder": topic_folder, "count": int(len(items)), "filter_meta": meta, "items": items}

@app.get("/topics/{topic_folder}/whitelist")
def topic_whitelist(topic_folder: str) -> dict[str, Any]:
    allowed_norms, meta_by_norm, meta = load_topic_whitelist(topic_folder)
    return {"topic_folder": topic_folder, "meta": meta, "allowed_count": len(allowed_norms), "items": list(meta_by_norm.values())}

@app.post("/recommend")
def recommend(request: RecommendationRequest) -> dict[str, Any]:
    assert_required_files(); known_text = concepts_to_cli(request.known_concepts)
    if not known_text: raise HTTPException(status_code=400, detail="known_concepts cannot be empty.")
    RECOMMENDATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = RECOMMENDATION_OUTPUT_DIR / f"{safe_slug(request.topic_folder or request.topic_name)}_{safe_slug(known_text)}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    command = [sys.executable, str(RECOMMENDER_SCRIPT), *topic_args(request.topic_folder, request.topic_name), "--known-concepts", known_text, "--top-k", str(request.top_k * 3), *ranking_args(request.ranking), "--output-csv", str(output_csv)]
    code, stdout, stderr = run_command(command)
    if code != 0: raise HTTPException(status_code=500, detail={"message": "Recommendation failed", "stderr": stderr, "stdout": stdout})
    if not output_csv.exists(): raise HTTPException(status_code=500, detail={"message": "Recommendation output CSV not created", "stdout": stdout})
    raw_df = pd.read_csv(output_csv); filtered_df, whitelist_meta = filter_recommendation_rows(raw_df, request.topic_folder)
    filtered_df = filtered_df.head(request.top_k).reset_index(drop=True)
    if "rank" in filtered_df.columns: filtered_df["rank"] = range(1, len(filtered_df) + 1)
    filtered_output_csv = output_csv.with_name(output_csv.stem + "_whitelist_filtered.csv"); filtered_df.to_csv(filtered_output_csv, index=False, encoding="utf-8-sig")
    return {"status": "ok", "output_csv": str(filtered_output_csv), "raw_output_csv": str(output_csv), "whitelist_meta": whitelist_meta, "count": int(len(filtered_df)), "items": dataframe_records(filtered_df), "stdout": stdout}

@app.post("/paths/branched")
def branched_paths(request: PathRequest) -> dict[str, Any]:
    assert_required_files(); known_text = concepts_to_cli(request.known_concepts)
    if not known_text: raise HTTPException(status_code=400, detail="known_concepts cannot be empty.")
    PATH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True); before = set(PATH_OUTPUT_DIR.rglob("branches_summary.csv"))
    command = [sys.executable, str(PATH_BUILDER_SCRIPT), *topic_args(request.topic_folder, request.topic_name), "--known-concepts", known_text, "--steps", str(request.steps), "--branch-count", str(request.branch_count), "--top-k", str(request.top_k), *ranking_args(request.ranking), "--output-dir", str(PATH_OUTPUT_DIR)]
    if request.hard_exclude_cross_branch: command.append("--hard-exclude-cross-branch")
    code, stdout, stderr = run_command(command)
    if code != 0: raise HTTPException(status_code=500, detail={"message": "Path generation failed", "stderr": stderr, "stdout": stdout})
    summary_csv = get_latest_file(PATH_OUTPUT_DIR, "branches_summary.csv", before)
    if not summary_csv: raise HTTPException(status_code=500, detail={"message": "branches_summary.csv not found", "stdout": stdout})
    summary = pd.read_csv(summary_csv); paths = []; topic_label = clean_text(request.topic_name) or clean_text(request.topic_folder)
    for _, row in summary.iterrows():
        raw_path = split_path_text(row.get("path_text", "")); whitelist_path, whitelist_removed, whitelist_meta = filter_path_by_whitelist(raw_path, request.topic_folder)
        if request.apply_cleanup: cleaned_path, cleanup_removed, cleanup_method = openai_clean_path(whitelist_path)
        else: cleaned_path, cleanup_removed, cleanup_method = whitelist_path, [], "disabled"
        concept_resources = tavily_resources_by_concept(topic_label, cleaned_path, request.known_concepts, request.resources_per_concept or TAVILY_MAX_RESULTS_PER_CONCEPT) if request.include_resources else []
        paths.append({"branch_id": int(row.get("branch_id")) if pd.notna(row.get("branch_id")) else None, "seed_concept": clean_text(row.get("seed_concept")), "raw_path": raw_path, "whitelist_filtered_path": whitelist_path, "cleaned_path": cleaned_path, "removed_concepts": whitelist_removed + cleanup_removed, "cleanup_method": cleanup_method, "whitelist_meta": whitelist_meta, "concept_resources": concept_resources, "path_csv": clean_text(row.get("path_csv")), "summary_csv": clean_text(row.get("summary_csv")), "path_json": clean_text(row.get("path_json")), "path_length": int(row.get("path_length")) if pd.notna(row.get("path_length")) else None, "final_concept": cleaned_path[-1] if cleaned_path else ""})
    return {"status": "ok", "summary_csv": str(summary_csv), "count": len(paths), "paths": paths, "stdout": stdout}
