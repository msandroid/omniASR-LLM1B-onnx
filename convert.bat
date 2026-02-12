@echo off
REM Convert omniASR LLM-1B to ONNX (Windows)
REM Run from this directory after: pip install -r requirements.txt

if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate.bat

if not exist "venv\Lib\site-packages\omnilingual_asr" (
    echo Installing dependencies...
    pip install -r requirements.txt
)

echo.
echo Starting conversion (download ~8.5GB, conversion ~5-10 min)...
echo Output will be in ./output/
echo.

python convert_omniASR_LLM1B_to_onnx.py --output ./output --no-verify --copy-tokenizer

pause
