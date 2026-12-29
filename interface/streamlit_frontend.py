
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
API_URL = os.environ.get("LEARNING_PATH_API_URL", "http://127.0.0.1:8000").rstrip("/")

def api_get(path: str, timeout: int = 120) -> dict[str, Any]:
    response = requests.get(f"{API_URL}{path}", timeout=timeout)
    response.raise_for_status(); return response.json()

def api_post(path: str, payload: dict[str, Any], timeout: int = 1600) -> dict[str, Any]:
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    if response.status_code >= 400:
        try: detail = response.json()
        except Exception: detail = response.text
        raise RuntimeError(detail)
    return response.json()

@st.cache_data(show_spinner=False)
def load_topics(api_url_marker: str) -> list[dict[str, Any]]: return api_get("/topics")["items"]

@st.cache_data(show_spinner=False)
def load_concepts(api_url_marker: str, topic_folder: str) -> dict[str, Any]: return api_get(f"/topics/{topic_folder}/concepts?limit=500&use_whitelist=true")

def ranking_payload(**kwargs: Any) -> dict[str, Any]:
    return {"score_mode": kwargs["score_mode"], "candidate_mode": kwargs["candidate_mode"], "min_course_occurrence": int(kwargs["min_course_occurrence"]), "min_position_delta": float(kwargs["min_position_delta"]), "max_forward_path": int(kwargs["max_forward_path"]), "max_candidates": int(kwargs["max_candidates"]), "direct_successor_bonus": float(kwargs["direct_successor_bonus"]), "semantic_neighbor_bonus": float(kwargs["semantic_neighbor_bonus"]), "prereq_coverage_bonus": float(kwargs["prereq_coverage_bonus"]), "frequent_concept_bonus": float(kwargs["frequent_concept_bonus"]), "one_course_penalty": float(kwargs["one_course_penalty"])}

def display_recommendations(result: dict[str, Any]) -> None:
    items = result.get("items", [])
    if not items:
        st.warning("Aucune recommandation retournée après filtrage par whitelist.")
        return
    meta = result.get("whitelist_meta", {})
    st.caption(f"Filtrage whitelist : {meta.get('filtered_recommendation_count', len(items))} gardées sur {meta.get('raw_recommendation_count', len(items))} recommandations brutes")
    df = pd.DataFrame(items)
    cols = ["rank", "candidate_concept_name", "rank_score", "model_score", "hybrid_score", "has_taught_before_edge_from_last_known", "has_taught_before_edge_from_any_known", "taught_shortest_path_from_last_known", "candidate_known_prereq_coverage", "max_semantic_similarity_to_known", "candidate_course_occurrence_count", "candidate_filter_reasons"]
    st.dataframe(df[[c for c in cols if c in df.columns]], use_container_width=True, hide_index=True)

def display_concept_resources(concept_resources: list[dict[str, Any]]) -> None:
    if not concept_resources:
        st.info("Aucune ressource retournée."); return
    for item in concept_resources:
        concept = item.get("concept", ""); position = item.get("path_position", ""); results = item.get("results", []) or []; query_plan = item.get("query_plan", {}) or {}; removed_results = item.get("removed_results", []) or []
        with st.expander(f"{position}. {concept}", expanded=False):
            st.markdown("**Intention de recherche**"); st.caption(query_plan.get("learning_intent", ""))
            if not results: st.info("Aucune ressource trouvée pour ce concept.")
            else:
                st.markdown("**Ressources gardées**")
                for i, result in enumerate(results, start=1):
                    title = result.get("title") or result.get("url") or f"Ressource {i}"; url = result.get("url", ""); content = result.get("content", ""); score = result.get("score", "")
                    if url: st.markdown(f"**{i}. [{title}]({url})**")
                    else: st.markdown(f"**{i}. {title}**")
                    if content: st.caption(content)
                    if score != "": st.caption(f"Score Tavily : {score}")

def display_paths(paths: list[dict[str, Any]]) -> None:
    if not paths: st.warning("Aucun parcours retourné."); return
    for path in paths:
        branch_id = path.get("branch_id", ""); seed = path.get("seed_concept", "")
        st.markdown(f"### Parcours {branch_id} : {seed}")
        raw_path = path.get("raw_path") or []; whitelist_path = path.get("whitelist_filtered_path") or []; cleaned_path = path.get("cleaned_path") or []; removed = path.get("removed_concepts") or []; concept_resources = path.get("concept_resources") or []
        st.write(" -> ".join(cleaned_path))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Longueur brute", len(raw_path)); c2.metric("Après whitelist", len(whitelist_path)); c3.metric("Longueur finale", len(cleaned_path)); c4.metric("Supprimés", len(removed))
        with st.expander("Ressources en ligne recommandées par concept", expanded=True): display_concept_resources(concept_resources)

def remove_known_concept(concept: str):
    st.session_state["known_concepts"] = [
        c for c in st.session_state.get("known_concepts", [])
        if c != concept
    ]


def clear_known_concepts():
    st.session_state["known_concepts"] = []

def inject_custom_css():
    st.markdown(
        """
        <style>
        /* Selected concepts inside sidebar multiselect */
        section[data-testid="stSidebar"] span[data-baseweb="tag"] {
            background-color: rgba(9, 171, 59, 0.25) !important;
            color: white !important;
            border: none !important;
            border-radius: 999px !important;
            font-weight: 500 !important;
        }

        /* X icon inside selected concept chips */
        section[data-testid="stSidebar"] span[data-baseweb="tag"] svg {
            fill: #3DD56D !important;
        }

        /* Multiselect input border */
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            border-color: rgba(124, 58, 237, 0.25) !important;
            border-radius: 0.75rem !important;
        }

        /* Main-page clear known concepts button only */
        div.st-key-clear_known_button button {
            background-color: rgba(255, 135, 0, 0.25) !important;
            color: #FF8700 !important;
            border: none !important;
            box-shadow: none !important;
            border-radius: 0.70rem !important;
            font-weight: 600 !important;
        }

        div.st-key-clear_known_button button:hover {
            background-color: rgba(255, 135, 0, 0.35) !important;
            color: #FF8700 !important;
            border: none !important;
            box-shadow: none !important;
        }

        div.st-key-clear_known_button button:focus,
        div.st-key-clear_known_button button:active {
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def main() -> None:
    st.set_page_config(page_title="Recommandation de parcours", page_icon="🎓", layout="wide")
    inject_custom_css()
    st.title("Système de recommandation de parcours d'apprentissage")
    st.caption("Graphe de concepts, ranking LightGBM, filtrage LLM, monitoring Tavily et ressources par concept")
    with st.sidebar:
        st.header("Backend")
        try:
            health = api_get("/health"); st.success("Backend connecté"); files = health.get("files", {})
        except Exception as exc:
            st.error("Backend inaccessible."); st.error("Une erreur est survenue pendant le calcul. Vérifie le terminal backend pour les détails."); st.stop()
    topics = load_topics(API_URL); topic_options = [f"{x['topic_name']} - {x['root_topic_name']} [{x['topic_folder']}]" for x in topics]
    with st.sidebar:
        st.header("Entrée apprenant")
        selected_display = st.selectbox("Domaine / topic", topic_options); selected_topic = topics[topic_options.index(selected_display)]; topic_folder = selected_topic["topic_folder"]
        with st.spinner("Chargement des concepts autorisés..."): concept_payload = load_concepts(API_URL, topic_folder)
        concepts = concept_payload["items"]; concept_names = [x["concept_name"] for x in concepts]; meta = concept_payload.get("filter_meta", {})
        st.caption(f"Concepts affichés : {meta.get('shown_count', len(concept_names))} / {meta.get('raw_count', len(concept_names))}")
        if not meta.get("available", False): st.warning("Whitelist indisponible pour ce topic. Filtrage par règles utilisé.")
        known_concepts = st.multiselect("Concepts déjà connus", options=concept_names, key="known_concepts")
        st.divider(); top_k = st.slider("Top K", 5, 50, 20, 5); steps = st.slider("Nombre d'étapes du parcours", 2, 10, 5); branch_count = st.slider("Nombre de parcours alternatifs", 1, 5, 3)
        st.divider(); st.header("Ressources"); include_resources = st.checkbox("Chercher des ressources en ligne", value=True); resources_per_concept = st.slider("Ressources par concept", 1, 5, 3)
        st.divider(); st.header("Paramètres de ranking")
        score_mode = st.selectbox("Mode de score", ["hybrid", "model"]); candidate_mode = st.selectbox("Mode candidats", ["filtered", "all"]); min_course_occurrence = st.number_input("Occurrence minimale dans les cours", min_value=1, max_value=20, value=2); min_position_delta = st.number_input("Delta minimal de position", value=-0.20, step=0.05, format="%.2f"); max_forward_path = st.number_input("Distance avant maximale", min_value=1, max_value=10, value=4); max_candidates = st.number_input("Nombre max de candidats", min_value=100, max_value=10000, value=1000, step=100)
        with st.expander("Poids du score hybride"):
            direct_successor_bonus = st.number_input("Bonus successeur direct", value=1.5, step=0.25); semantic_neighbor_bonus = st.number_input("Bonus voisin sémantique", value=0.75, step=0.25); prereq_coverage_bonus = st.number_input("Bonus couverture prérequis", value=1.0, step=0.25); frequent_concept_bonus = st.number_input("Bonus concept fréquent", value=0.10, step=0.05); one_course_penalty = st.number_input("Pénalité concept isolé", value=0.35, step=0.05)
        hard_exclude_cross_branch = st.checkbox("Éviter les concepts déjà utilisés dans d'autres parcours", value=False); apply_cleanup = st.checkbox("Nettoyer les concepts faibles / activités", value=True)
    st.markdown("## Requête actuelle"); c1, c2, c3 = st.columns(3); c1.metric("Topic", selected_topic["topic_name"]); c2.metric("Concepts connus", len(known_concepts)); # c3.metric("Backend", API_URL)
    if not known_concepts: st.warning("Sélectionne au moins un concept connu."); st.stop()
    
    st.markdown("### Concepts connus sélectionnés")

    if not known_concepts:
        st.info("Aucun concept sélectionné.")
    else:
        st.markdown(
            """
            <style>
            .concept-pill-container {
                display: flex;
                flex-wrap: wrap;
                gap: 0.45rem;
                margin-top: 0.35rem;
                margin-bottom: 0.75rem;
            }

            .concept-pill {
                display: inline-flex;
                align-items: center;
                padding: 0.45rem 0.70rem;
                border-radius: 999px;
                border: 1px solid rgba(128,128,128,0.35);
                background: rgba(128,128,128,0.08);
                font-size: 0.92rem;
                line-height: 1.1;
                white-space: nowrap;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        pills_html = '<div class="concept-pill-container">'
        for concept in known_concepts:
            pills_html += f'<div class="concept-pill">{concept}</div>'
        pills_html += "</div>"

        st.markdown(pills_html, unsafe_allow_html=True)

        with st.container(key="clear_known_button"):
            st.button(
                "Effacer tous",
                on_click=clear_known_concepts,
            )           

    ranking = ranking_payload(score_mode=score_mode, candidate_mode=candidate_mode, min_course_occurrence=min_course_occurrence, min_position_delta=min_position_delta, max_forward_path=max_forward_path, max_candidates=max_candidates, direct_successor_bonus=direct_successor_bonus, semantic_neighbor_bonus=semantic_neighbor_bonus, prereq_coverage_bonus=prereq_coverage_bonus, frequent_concept_bonus=frequent_concept_bonus, one_course_penalty=one_course_penalty)
    tab1, tab2 = st.tabs(["Concepts suivants", "Parcours + ressources"])
    with tab1:
        if st.button("Recommander les concepts suivants", type="primary"):
            payload = {"topic_folder": topic_folder, "known_concepts": known_concepts, "top_k": int(top_k), "ranking": ranking}
            with st.spinner("Appel du backend..."):
                try: result = api_post("/recommend", payload); st.session_state["last_recommendations"] = result; st.success("Recommandations générées")
                except Exception as exc: st.error("Échec de la recommandation"); st.code(str(exc))
        result = st.session_state.get("last_recommendations")
        if result: 
            display_recommendations(result)
    with tab2:
        if st.button("Générer les parcours et les ressources", type="primary"):
            payload = {"topic_folder": topic_folder, "known_concepts": known_concepts, "steps": int(steps), "branch_count": int(branch_count), "top_k": int(top_k), "hard_exclude_cross_branch": bool(hard_exclude_cross_branch), "apply_cleanup": bool(apply_cleanup), "include_resources": bool(include_resources), "resources_per_concept": int(resources_per_concept), "ranking": ranking}
            with st.spinner("Génération des parcours et recherche de ressources..."):
                try: result = api_post("/paths/branched", payload, timeout=1600); st.session_state["last_paths"] = result; st.success("Parcours et ressources générés")
                except Exception as exc: st.error("Échec génération parcours/ressources"); st.code(str(exc))
        result = st.session_state.get("last_paths")
        if result: 
            display_paths(result.get("paths", []))
if __name__ == "__main__": main()
