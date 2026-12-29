# Data processing pipeline

The supplied datasets and trained model allow the application to run immediately after dependency installation. This guide describes how the project prepares those assets for readers exploring or reproducing the processing.

Run scripts from the project root. Each numbered script directory corresponds to a stage. Use a script's `--help` to inspect its input, output and model options before rerunning it. Processing commands may overwrite their selected outputs; use a separate output location when comparing a new run with the supplied results.

## Stages and data locations

Script locations below are relative to `scripts/`. Processed-data locations are relative to `data/processed/`.

| Stage | Script directory | Data |
| --- | --- | --- |
| Course acquisition | `01_fetch_scripts/` | `data/raw/` exports and `01_fetched_mit_datasets/` tables |
| Exploration | `02_mit_dataset_exploration_scripts/` | `02_mit_exploration/` |
| Content and concept extraction | `03_extraction_scripts/` | `04_html_extraction/` and `06_LLM_output/01_mit_ordered_steps/` |
| Step cleaning and review | `04_step_cleaning_scripts/` | Cleaned sequences and manual review records under `06_LLM_output/` |
| Apply review decisions | `05_audit_scripts/` | `06_LLM_output/04_manual_review_applied/` |
| Graphs and ranking data | `06_graph_building_scripts/` | Merged graphs, per-topic graphs, features and ranking examples under `06_LLM_output/` |
| Model training | `07_training_scripts/` | `06_LLM_output/13_lightgbm_ranker/` and `14_lightgbm_ranker_no_leak/` |
| Recommendation | `08_recommendation_scripts/` | Recommendations, whitelists and learning paths |

The notebooks cover exploration, extraction validation in `03_mit_validation/`, and final text preparation in `05_clean_for_LLM/`. Run them in numeric order with `notebooks/` as the kernel working directory. HTML and PDF content are examined during extraction and validation; the final LLM-ready cleaning notebook selects cleaned HTML text.

Acquisition and external model operations require internet access. Concept extraction, embeddings and some review operations also require configured service credentials and may incur provider charges. Rerunning model-assisted stages may produce different outputs from the supplied data.

## Assets used by the application

All paths below are relative to `data/processed/06_LLM_output/`:

- `11_graph_features/concept_graph_features.csv`: topic-specific concept features.
- `12_next_concept_training_data/next_concept_feature_columns.json`: model input-column names.
- `13_lightgbm_ranker/lightgbm_next_concept_ranker.joblib`: full-feature model used by default.
- `09_leaf_topic_graphs/<topic_folder>/concept_edges_all.csv`: edges for each topic graph.
- `18_api_outputs/concept_whitelists/`: topic whitelists and fallback whitelist data.

The full-graph recommender delegates scoring to `recommend_next_concepts_full_graph_base.py` and then applies whitelist filtering. The local path builder extends recommendations into branches. The `_base.py` modules form part of the implementation.

The reduced-feature model in `14_lightgbm_ranker_no_leak/` is a complementary evaluation variant. Removing direct graph-order features alone does not establish an entirely leakage-free evaluation; graph construction and dataset splitting also determine which information is available.

## API routes

| Route | Purpose |
| --- | --- |
| `GET /health` | Service status and required-asset availability |
| `GET /topics` | Topics available in the supplied features |
| `GET /topics/{topic_folder}/concepts` | Selectable concepts |
| `GET /topics/{topic_folder}/whitelist` | Topic whitelist details |
| `POST /recommend` | Ranked next-concept recommendations |
| `POST /paths/branched` | Branched paths with optional cleanup and resources |

With the default browser-mode API running, interactive request documentation is available at http://127.0.0.1:8000/docs. Result locations depend on launch mode and are documented in [configuration](configuration.md).

Third-party JavaScript and CSS in `lib/` support exported graph visualizations. Their supplied notices accompany the assets.
