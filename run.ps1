# Convert omniASR LLM-1B to ONNX (Windows PowerShell)
# Run: .\run.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
}

& .\venv\Scripts\Activate.ps1

$omnilingualPath = "venv\Lib\site-packages\omnilingual_asr"
if (-not (Test-Path $omnilingualPath)) {
    Write-Host "Installing dependencies..."
    pip install -r requirements.txt
}

Write-Host ""
Write-Host "Starting conversion (download ~8.5GB, conversion ~5-10 min)..."
Write-Host "Output will be in ./output/"
Write-Host ""

python convert_omniASR_LLM1B_to_onnx.py --output ./output --no-verify --copy-tokenizer
