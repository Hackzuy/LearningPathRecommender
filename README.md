# Learning Path Recommender

This project generates learning paths from MIT OpenCourseWare course content. It uses concept graphs and a trained LightGBM model, served through FastAPI and a Streamlit interface. Users select a topic and known concepts, then request recommendations or branched learning paths.

The trained model and runtime data are supplied separately in the [v1.0.0 release](https://github.com/Hackzuy/LearningPathRecommender/releases/tag/v1.0.0). Download and extract the runtime archive as described below to run local recommendations without retraining. Resource search and model-assisted cleanup are optional online features.

## Authorship and provenance

**Author:** Safiya El Hassar  
**Programme:** Master Artificial Intelligence and Cybersecurity - S4  
**Institution:** Ibn Tofail University - Faculty of Sciences 
**Project:** Learning Path Recommender  
**Submission date:** 2026-09-19

The original software developed for this project includes the application architecture, data-processing pipeline, concept-graph construction, recommendation and learning-path logic, API, interface integration, configuration, tests, and project-specific documentation. These original contributions are submitted by Safiya El Hassar, subject to any applicable university agreements.

The project also contains third-party material:

- MIT OpenCourseWare course data and extracted educational content remain subject to the licence and attribution requirements applicable to each source.
- External Python packages, JavaScript libraries, fonts, and other included assets remain subject to their own licences.
- Trained models and generated datasets are included to support reproducibility of this submission.

OpenAI and other external services are used in the processing stages identified in the project pipeline and configuration documentation. The submitted implementation and results were reviewed and tested by the author, who is responsible for the project-specific code and its reported behavior.

Private credentials and personal configuration files are excluded from this submission. 

## Requirements

- Python 3.11 or 3.12 for running from source.
- Internet access for the initial dependency installation.
- Microsoft Edge WebView2 Runtime for the Windows desktop window. The browser interface does not require WebView2.
- The source checkout with the runtime archive extracted into its root; see [Download runtime data](#download-runtime-data).

## Included folder structure

The tree below describes the complete research project layout. A Git clone or GitHub source archive contains the source files and seven small tracked data files. Larger datasets and trained models are distributed as release assets. The runtime archive supplies only the data needed by the application; the research archives contain the additional processing and training artifacts. Keep the numbered data directories in place when extracting archives. The outer project folder may be renamed or moved.

```text
LearningPathRecommender_PFE/
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- api/
|   |-- __init__.py
|   `-- learning_path_api.py
|-- interface/
|   |-- __init__.py
|   `-- streamlit_frontend.py
|-- desktop/
|   `-- LearningPath.spec
|-- docs/
|   |-- configuration.md
|   |-- desktop.md
|   `-- pipeline.md
|-- tools/
|   |-- run_full_app.ps1
|   |-- run_backend.ps1
|   |-- run_frontend.ps1
|   |-- build_desktop.ps1
|   |-- launcher_desktop.py
|   |-- desktop_app.py
|   |-- validate_project.py
|   `-- smoke_test.py
|-- scripts/
|   |-- 01_fetch_scripts/
|   |-- 02_mit_dataset_exploration_scripts/
|   |-- 03_extraction_scripts/
|   |-- 04_step_cleaning_scripts/
|   |-- 05_audit_scripts/
|   |-- 06_graph_building_scripts/
|   |-- 07_training_scripts/
|   `-- 08_recommendation_scripts/
|-- notebooks/
|   |-- 01_mit_course_features_exploration.ipynb
|   |-- 02_mit_features_count.ipynb
|   |-- 03_mit_topic_distribution_analysis.ipynb
|   |-- 04_mit_data_extraction_validation.ipynb
|   `-- 05_Clean_MIT_Dataset_LLM_Ready_No_PDF.ipynb
|-- lib/
`-- data/
    |-- raw/
    `-- processed/
        |-- 01_fetched_mit_datasets/
        |-- 02_mit_exploration/
        |-- 03_mit_validation/
        |-- 04_html_extraction/
        |-- 05_clean_for_LLM/
        `-- 06_LLM_output/
            |-- 01_mit_ordered_steps/
            |-- 02_old_mit_ordered_steps_cleaned/
            |-- 03_manual_review/
            |-- 04_manual_review_applied/
            |-- 05_graph_with_semantic_edges/
            |-- 06_name_only_merge_candidates/
            |-- 07_safe_merged_concept_graph/
            |-- 08_safe_merged_graph_with_semantic_edges_t086_k5/
            |-- 09_leaf_topic_graphs/
            |-- 10_graph_validation/
            |-- 11_graph_features/
            |-- 12_next_concept_training_data/
            |-- 13_lightgbm_ranker/
            |-- 14_lightgbm_ranker_no_leak/
            |-- 15_recommendation_outputs/
            |-- 15_recommendation_outputs_full_graph/
            |-- 16_learning_paths/
            |-- 16_learning_paths_branched/
            |-- 16_learning_paths_branched_local/
            `-- 18_api_outputs/
```

The application reads these assets under `data/processed/06_LLM_output/`:

| Asset | Relative path |
| --- | --- |
| Concept features | `11_graph_features/concept_graph_features.csv` |
| Model feature names | `12_next_concept_training_data/next_concept_feature_columns.json` |
| Trained model | `13_lightgbm_ranker/lightgbm_next_concept_ranker.joblib` |
| Topic graph edges | `09_leaf_topic_graphs/<topic_folder>/concept_edges_all.csv` for each supplied topic |
| Concept whitelists | All supplied files in `18_api_outputs/concept_whitelists/` |

The other datasets document extraction, processing, training and evaluation. Recommendation scripts ending in `_base.py` provide implementations used by other scripts and are required source files.

## Download runtime data

A Git clone or GitHub-generated source ZIP does not include the trained model and complete runtime data.

Download [runtime-data-v1.0.0.zip](https://github.com/Hackzuy/LearningPathRecommender/releases/download/v1.0.0/runtime-data-v1.0.0.zip) from the [v1.0.0 release](https://github.com/Hackzuy/LearningPathRecommender/releases/tag/v1.0.0) and extract it into the project root, next to `README.md`, `api/`, and `requirements.txt`. Preserve the archive's `data/` directory structure.

The runtime archive contains 172 files: the trained model, feature schema, graph features, topic graph edges, and concept whitelists. Earlier research archives are not required to run the application.

On Windows, open PowerShell in the source checkout's root and run the following commands. They download the archive into a temporary directory, verify its SHA-256 checksum, and extract it into the current project directory.

```powershell
if (-not (Test-Path -LiteralPath '.\api\learning_path_api.py')) {
    throw 'Open PowerShell in the source checkout root before continuing.'
}

$ReleaseBase = 'https://github.com/Hackzuy/LearningPathRecommender/releases/download/v1.0.0'
$DownloadDirectory = Join-Path $env:TEMP 'LearningPathRecommender-v1.0.0'

New-Item -ItemType Directory -Path $DownloadDirectory -Force | Out-Null

$ArchivePath = Join-Path $DownloadDirectory 'runtime-data-v1.0.0.zip'
$ChecksumPath = Join-Path $DownloadDirectory 'runtime-data-v1.0.0-SHA256SUMS.txt'

Invoke-WebRequest -UseBasicParsing -Uri "$ReleaseBase/runtime-data-v1.0.0.zip" -OutFile $ArchivePath -ErrorAction Stop
Invoke-WebRequest -UseBasicParsing -Uri "$ReleaseBase/runtime-data-v1.0.0-SHA256SUMS.txt" -OutFile $ChecksumPath -ErrorAction Stop

$ChecksumLines = @(
    Get-Content -LiteralPath $ChecksumPath -ErrorAction Stop |
        Where-Object {
            $_ -match '^[0-9a-fA-F]{64}\s+\*?runtime-data-v1\.0\.0\.zip$'
        }
)

if ($ChecksumLines.Count -ne 1) {
    throw 'Could not find exactly one checksum for the runtime archive.'
}

$ExpectedHash = ($ChecksumLines[0] -split '\s+')[0]
$ActualHash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256 -ErrorAction Stop).Hash

if ($ActualHash -ne $ExpectedHash) {
    throw 'Runtime archive checksum verification failed.'
}

& "$env:SystemRoot\System32\tar.exe" -xf $ArchivePath -C .

if ($LASTEXITCODE -ne 0) {
    throw 'Runtime archive extraction failed.'
}
```

Continue with the installation instructions below after extraction.

For processing and training research, the [releases page](https://github.com/Hackzuy/LearningPathRecommender/releases) provides incremental research archives for `v0.1.0` through `v0.7.0`. Extract the relevant archives and their preceding stages into the project root. Each archive includes a separate file manifest and checksum file.

Restored datasets and generated data outputs are ignored by Git. The seven data files already committed to the repository remain tracked.

## Install on Windows

Open PowerShell in the project folder containing this README. Run all commands below from that folder.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

The Python version should be 3.11 or 3.12. The commands create a local environment and an initially blank configuration for API keys. Existing configuration is preserved. `requirements.txt` covers the application, notebooks, data pipeline, validation and Windows packaging; its version ranges are not an exact training-environment lockfile.

The following direct Python commands do not require environment activation or permission to execute PowerShell scripts.

## Run in a browser

```powershell
.\.venv\Scripts\python.exe tools/launcher_desktop.py
```

This starts the API and Streamlit, waits for readiness, and opens the browser. Despite its filename, `launcher_desktop.py` is the browser launcher. Keep PowerShell open; press Ctrl+C there to stop the services.

- Interface: http://127.0.0.1:8501
- API documentation: http://127.0.0.1:8000/docs
- API health: http://127.0.0.1:8000/health

Close an earlier instance before starting another one on the same ports.

## Run in a Windows desktop window

```powershell
.\.venv\Scripts\python.exe tools/desktop_app.py
```

This opens the interface in its own window and chooses available local ports. Closing the window stops its services. This mode requires WebView2 and uses settings and outputs in `%LOCALAPPDATA%\LearningPath`. See [desktop instructions](docs/desktop.md) for details and the optional executable build.

## PowerShell launcher alternatives

After installation, activate the environment in the current PowerShell window and start both services:

```powershell
.\.venv\Scripts\Activate.ps1
.\tools\run_full_app.ps1
```

To run the API and interface separately, open two PowerShell windows in the project folder. In the first:

```powershell
.\.venv\Scripts\Activate.ps1
.\tools\run_backend.ps1
```

In the second:

```powershell
.\.venv\Scripts\Activate.ps1
.\tools\run_frontend.ps1
```

The backend-only script enables automatic reload for development. Stop both
terminals with Ctrl+C. If PowerShell blocks script execution, either use
the direct Python browser or desktop command above, or use the temporary
execution-policy exception described below. A permanent execution-policy
change is not required.

### If PowerShell blocks a launcher

If PowerShell displays “running scripts is disabled on this system,” run
the launcher with a temporary execution-policy exception:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\run_full_app.ps1"
```

This exception applies only to the new PowerShell process. It does not permanently change the computer’s execution policy.

For separate services, use:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\run_backend.ps1"
```
and

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\run_frontend.ps1"
```

in two different PowerShell windows, both opened in the project folder.

## Use the application

Select a topic and one or more known concepts. Request next-concept recommendations or choose the number of steps and branches for a learning path. Local ranking and path generation use the supplied model and data.

Leave the API keys blank for local use. Online cleanup and resource search require the corresponding keys and internet access; see [configuration](docs/configuration.md). For a fully local path-generation check, disable cleanup and resource search in the interface.

Browser-mode results are written to `data/processed/06_LLM_output/18_api_outputs/recommendations/` and `branched_paths/`. Desktop-mode results are written to `%LOCALAPPDATA%\LearningPath\outputs`.

## Verify the installation

```powershell
.\.venv\Scripts\python.exe tools/validate_project.py
.\.venv\Scripts\python.exe tools/smoke_test.py
```

The validator checks Python and notebook syntax, declared dependencies, configuration coverage and required assets. The smoke test checks API routes, recommendations and branched paths with external keys disabled and results stored in a temporary directory. Neither command retrains models.

## Explore or reproduce the processing

```powershell
.\.venv\Scripts\python.exe -m jupyterlab notebooks
```

Run notebook kernels with `notebooks/` as their working directory. See the [pipeline guide](docs/pipeline.md) for processing stages. The supplied trained model is sufficient to run the application; rerunning acquisition or model-assisted processing requires additional online services.
