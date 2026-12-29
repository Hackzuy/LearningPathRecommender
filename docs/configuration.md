# Application configuration

## Choose the configuration file for the launch mode

| Launch mode | Configuration file | Results |
| --- | --- | --- |
| Browser launcher or separate API and interface | `.env` in the project root | `data/processed/06_LLM_output/18_api_outputs/` |
| Windows desktop window, from source or executable | `%LOCALAPPDATA%\LearningPath\.env` | `%LOCALAPPDATA%\LearningPath\outputs/` |

For browser mode, create the project configuration once from `.env.example`, as shown in the README. The desktop launcher creates its profile configuration automatically on first use. Open **Application > Settings and output folder** in the desktop window to find it.

Existing process environment variables take precedence over loaded files. The desktop loads the profile configuration first; the API also loads the project `.env` if present, filling settings not already defined. The desktop profile should contain the settings for desktop use. Restart services or the desktop window after changing values.

## Local operation and optional services

Blank API keys are sufficient for local recommendations and path generation using the supplied model and data. Disable cleanup and resource search to request a fully local path. Without an OpenAI key, requested cleanup falls back to local rules; unavailable resource search produces no search results.

To enable online features, enter the appropriate service keys in the configuration file for the selected launch mode. Data acquisition, embedding generation, concept extraction and web resource lookup require internet access. Calls to external providers may incur charges on the account associated with the key.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Authentication for concept extraction, embeddings, cleanup and resource processing |
| `TAVILY_API_KEY` | Authentication for resource search and concept review |
| `OPENAI_MODEL` | Default model for ordered concept extraction |
| `OPENAI_CLEANER_MODEL` | Default model for API cleanup and whitelist generation |
| `OPENAI_RESOURCE_MODEL` | Model for resource-query planning and result checks |
| `OPENAI_RESOURCE_QUERY_PLANNER` | Enable model-assisted resource-query planning |
| `OPENAI_TAVILY_RESULT_MONITOR` | Enable model-assisted filtering of search results |
| `ENFORCE_CONCEPT_WHITELIST` | Enable whitelist filtering in the API |
| `TAVILY_MAX_RESULTS_PER_CONCEPT` | Default maximum resource results per concept |
| `TAVILY_SEARCH_DEPTH` | Search depth; template value `basic` |
| `LEARNING_PATH_API_URL` | Backend URL read by the interface; default `http://127.0.0.1:8000` |

The desktop launcher sets `LEARNING_PATH_API_URL` automatically for its selected port. The browser frontend loads the root `.env`; a value already set in its process environment takes precedence. For a different backend address, edit the root `.env` or set the value in the frontend's PowerShell session before starting it:

```powershell
$env:LEARNING_PATH_API_URL = 'http://127.0.0.1:8000'
```

Changing this value changes where the interface connects; it does not start or reconfigure an API server.

## Processing-script options

Embedding and review models can also be selected through script arguments such as `--embedding-model` and `--model`. Run the relevant script with `--help` to see its supported arguments. Scripts that expose `--env-file` use the root configuration by default.
