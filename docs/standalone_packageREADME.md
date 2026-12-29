# Learning Path Recommender - Windows application

Learning Path recommends concepts to study next and generates alternative learning paths from MIT OpenCourseWare course content. The application includes its trained ranking model and the data needed for local recommendations. Its interface is in French.

**Author:** Safiya El Hassar  
**Programme:** Master Artificial Intelligence and Cybersecurity - S4  
**Institution:** Ibn Tofail University - Faculty of Sciences

## Requirements and first launch

- A Windows computer compatible with the supplied executable.
- [Microsoft Edge WebView2 Evergreen Runtime](https://developer.microsoft.com/en-us/microsoft-edge/webview2/). Install it if the desktop window cannot open because the runtime is missing.
- Permission to run the executable and write settings and results to the current user's local application folder.

Python, a virtual environment and a separate dataset installation are not required. Internet access is needed for optional online features and for downloading WebView2 if it is missing. Local recommendations and path generation work without API keys.

1. Extract the entire ZIP to a local folder before launching it.
2. Open the extracted `LearningPath` folder.
3. Double-click `LearningPath.exe` and wait until the interface displays **Backend connecté**.

```text
LearningPath/
|-- LearningPath.exe
|-- README.md
`-- _internal/          Keep this folder and all its contents.
```

Keep `_internal` beside `LearningPath.exe`; it contains the runtime, application components, model and graph data. The whole `LearningPath` folder can be moved or renamed. No path on the author's computer is required.

The application starts its services on available local ports automatically. Close the window or select **Application > Exit** to stop the application and its services.

## Generate recommendations and paths

1. Select **Domaine / topic** in the sidebar.
2. Select at least one concept under **Concepts déjà connus**.
3. For local use, uncheck **Chercher des ressources en ligne** and **Nettoyer les concepts faibles / activités**. Both options are initially selected.
4. Open **Concepts suivants** and click **Recommander les concepts suivants** to rank the next concepts to study.
5. To generate paths, set **Nombre d'étapes du parcours** and **Nombre de parcours alternatifs**, open **Parcours + ressources**, then click **Générer les parcours et les ressources**.

**Top K** controls the requested recommendation count. The remaining ranking settings can be left at their defaults for an initial run. Filtering and the available concepts may reduce the number of recommendations or the final path length.

## Settings, logs and saved results

Select **Application > Settings and output folder**, or paste `%LOCALAPPDATA%\LearningPath` into the File Explorer address bar.

```text
%LOCALAPPDATA%\LearningPath/
|-- .env
|-- logs/
`-- outputs/
    |-- recommendations/
    `-- branched_paths/
```

The application creates the settings file and logs automatically. Output directories appear when recommendations or paths are generated. Settings and results belong to the current Windows user and stay in this location if the application folder is moved.

- `recommendations/` contains the recommendation CSV files, including versions filtered by the concept whitelist.
- `branched_paths/` contains run folders with path CSV and JSON files and summaries from local path generation.
- `logs/` contains startup and service logs, including `backend.log` and `frontend.log`.

Optional cleanup and online resource results are displayed in the interface. They are not saved into the local path files listed above. Closing the application clears its current interface session; generated files remain on disk.

## Optional online features

Open `.env` in the settings folder with a text editor. Enter a key only for the service being used, save the file and restart the application.

| Setting | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Enables model-assisted path cleanup and, when resource search is enabled, query planning and search-result filtering. |
| `TAVILY_API_KEY` | Enables web resource search for path concepts. |
| `OPENAI_CLEANER_MODEL` | Selects the model used for path cleanup. |
| `OPENAI_RESOURCE_MODEL` | Selects the model used for resource-query planning and result filtering. |
| `OPENAI_RESOURCE_QUERY_PLANNER` | Set to `true` or `false` to enable or disable model-assisted query planning. |
| `OPENAI_TAVILY_RESULT_MONITOR` | Set to `true` or `false` to enable or disable model-assisted filtering of search results. |
| `ENFORCE_CONCEPT_WHITELIST` | Enables whitelist filtering when set to `true`. |
| `TAVILY_SEARCH_DEPTH` | Controls the resource-search depth; the supplied value is `basic`. |
| `TAVILY_MAX_RESULTS_PER_CONCEPT` | Default result limit when a request does not specify one. The interface uses its **Ressources par concept** control. |

Leave keys blank for local use. Without an OpenAI key, requested cleanup uses local rules. Tavily search can work without an OpenAI key; model-assisted query planning and result filtering require that key. `OPENAI_MODEL` in the settings template belongs to the source project's extraction pipeline. The desktop launcher sets `LEARNING_PATH_API_URL` automatically.

Enable the corresponding checkboxes in the sidebar when using online features. These features send relevant concepts, search queries or search results to the configured providers and may incur charges on the associated accounts. Keep API keys private.

## Troubleshooting

| Problem | Action |
| --- | --- |
| Missing WebView2 or the native window cannot open | Install the WebView2 Evergreen Runtime linked above, then restart the application. |
| Missing runtime, model or data files | Extract the complete ZIP again and keep `_internal` beside the executable. |
| Startup fails or **Backend inaccessible** appears | Close the application, reopen it and check `%LOCALAPPDATA%\LearningPath\logs`. |
| No concepts or recommendations are returned | Try another topic or known concept selection. Filtering may leave no eligible candidates. |
| Online resources are missing | Check **Chercher des ressources en ligne**, the Tavily key, internet access and `backend.log`. |
| Settings changes have no effect | Edit the current user's profile `.env`, then fully close and reopen the application. Existing Windows environment variables take precedence over the file. |

### If Windows blocks the executable

The executable is unsigned, so Windows may display a publisher warning or block it under the computer's application-control policy.

If Windows blocks the executable in a normal shell, it can be launched from an elevated PowerShell window if the current Windows configuration allows it. Open PowerShell as administrator in the extracted `LearningPath` folder and run:

```powershell
Start-Process -FilePath '.\LearningPath.exe'
```

This launches the application with administrator privileges. Whether it resolves the block depends on the Windows security configuration. If a policy still blocks it, contact the computer's administrator; see [Microsoft's application-control documentation](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/appcontrol).

### Check the package without opening its window

Open PowerShell in the extracted `LearningPath` folder and run:

```powershell
$report = Join-Path $env:LOCALAPPDATA ('LearningPath\diagnostics\desktop-test-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json')
$desktopCheck = Start-Process -FilePath '.\LearningPath.exe' -ArgumentList "--self-test `"$report`"" -WindowStyle Hidden -Wait -PassThru
Get-Content -LiteralPath $report
```

A successful report contains `"status": "passed"`, `"frontend": "passed"` and `"ranking": "passed"`. The check disables external API keys and tests services, the frontend response, local recommendations and paths using temporary results. It does not test the native WebView2 window or online services. Its report and diagnostic logs remain in `%LOCALAPPDATA%\LearningPath\diagnostics`.

## Project and third-party material

This package provides the application for use and evaluation. The complete source code, processing pipeline and training datasets are supplied in the separate source submission.

MIT OpenCourseWare content and third-party libraries remain subject to their respective licences and attribution requirements. Included model and graph assets support the submitted application's recommendations.
