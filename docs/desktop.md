# Windows desktop application

## Launch from source

After completing installation in the project README, run this command from the project root:

```powershell
.\.venv\Scripts\python.exe tools/desktop_app.py
```

The interface opens in its own window. The launcher starts the API and Streamlit on available local ports. Closing the window stops its services and ranking workers.

The native window requires Microsoft Edge WebView2 Runtime. If unavailable, install the [Microsoft Evergreen Runtime](https://developer.microsoft.com/en-us/microsoft-edge/webview2/) and restart. The browser launch option in the project README is also available.

## Launch a prebuilt executable

If a Windows package is provided separately, extract its complete `LearningPath` folder and open `LearningPath.exe`. Python installation is not required for this package.

```text
LearningPath/
|-- LearningPath.exe
|-- README.md
`-- _internal/          All bundled contents are required.
```

Keep `_internal` beside the executable. It holds the runtime, interface, model and graph data. The executable is unsigned, so Windows may display a publisher warning.

## Settings and results

Open **Application > Settings and output folder**. Desktop settings, logs and generated results are stored under `%LOCALAPPDATA%\LearningPath` for the current Windows user:

```text
LearningPath/
|-- .env
|-- logs/
`-- outputs/
    |-- recommendations/
    `-- branched_paths/
```

The launcher creates the profile and initial settings automatically; output directories appear as features are used. To enable optional cleanup and resource search, enter the appropriate keys in this profile's `.env` and restart the window. Local ranking and path generation use the supplied model and datasets. See [configuration](configuration.md) for setting descriptions.

## Build an executable from source

With dependencies installed, run from the project root in PowerShell:

```powershell
.\tools\build_desktop.ps1
```

The script uses `.venv\Scripts\python.exe`; environment activation is not needed for the build script. It generates `dist/LearningPath/` and `dist/LearningPath-Windows.zip`. These are build outputs and are not included in the source folder initially.

The build bundles inference assets: concept features, model feature names, the trained ranker, topic edges and whitelists. Training datasets, notebooks and private configuration are not part of the executable package.

### If PowerShell blocks the build script

If you see “running scripts is disabled on this system,” run the following command from the project root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\build_desktop.ps1"
```

This applies only to that PowerShell process and does not permanently change the system’s execution policy. Organization-managed policies may still prevent execution.

The build requires the `.venv` environment and dependencies installed according to the README.

### To check a completed package without opening its window:

```powershell
$desktopCheck = Start-Process -FilePath .\dist\LearningPath\LearningPath.exe -ArgumentList '--self-test', 'build\desktop-test.json' -WindowStyle Hidden -Wait -PassThru
Get-Content -LiteralPath build\desktop-test.json
```
If Windows blocks the executable in a normal PowerShell window, run it from an elevated PowerShell window. Whether this is sufficient depends on the computer’s Windows security configuration.

The check disables external API keys, verifies services and the frontend, and tests local recommendations and paths in temporary output directories. Packaging uses PyInstaller and pywebview through `desktop/LearningPath.spec` and `tools/desktop_app.py`.
