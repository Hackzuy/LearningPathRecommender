$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
python -m uvicorn api.learning_path_api:app --host 127.0.0.1 --port 8000 --reload
