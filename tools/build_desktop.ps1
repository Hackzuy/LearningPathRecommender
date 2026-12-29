$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    throw 'Create the project virtual environment and install requirements.txt first.'
}
& $Python -m PyInstaller --noconfirm desktop/LearningPath.spec
if ($LASTEXITCODE -ne 0) { throw 'Desktop build failed.' }
Copy-Item -LiteralPath docs/standalone_packageREADME.md -Destination dist/LearningPath/README.md
& $Python -c "import shutil; shutil.make_archive('dist/LearningPath-Windows', 'zip', 'dist', 'LearningPath')"
if ($LASTEXITCODE -ne 0) { throw 'Desktop ZIP creation failed.' }
Write-Output 'Desktop package: dist/LearningPath/LearningPath.exe'
Write-Output 'Submission archive: dist/LearningPath-Windows.zip'
