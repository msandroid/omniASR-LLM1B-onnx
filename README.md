# omniASR LLM-1B ONNX Converter

Convert [facebook/omniASR-LLM-1B](https://huggingface.co/facebook/omniASR-LLM-1B) encoder to ONNX format for cross-platform inference.

Designed for **Windows** (macOS/Linux also supported).

## Requirements

- Python 3.9+
- ~15GB disk space (model download ~8.5GB + output ~2GB)
- ~16GB RAM recommended
- Windows 10/11, or macOS, or Linux

## Quick Start (Windows)

### Option 1: Batch file (double-click or cmd)

```batch
convert.bat
```

### Option 2: PowerShell

```powershell
.\run.ps1
```

### Option 3: Manual

```batch
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python convert_omniASR_LLM1B_to_onnx.py --output ./output --no-verify --copy-tokenizer
```

## Output

- `output/omniASR_LLM_1B_encoder.onnx` (~2GB)
- `output/omniASR_tokenizer.model` (if `--copy-tokenizer` used)

## Command-line options

| Option | Default | Description |
|--------|---------|-------------|
| `--output`, `-o` | `./output` | Output directory |
| `--no-verify` | - | Skip ONNX verification (faster) |
| `--copy-tokenizer` | - | Copy tokenizer to output |
| `--clear-cache` | - | Clear fairseq2 tmp files before run |
| `--opset-version` | 14 | ONNX opset version |
| `--sample-length` | 16000 | Sample length for export (1 sec at 16kHz) |

## Troubleshooting

### ModelCheckpointError or checkpoint loading fails

```batch
python convert_omniASR_LLM1B_to_onnx.py --output ./output --clear-cache
```

Or manually delete `%USERPROFILE%\.cache\fairseq2\assets\*\tmp*`

### Out of memory

Close other applications. LLM-1B needs ~12-16GB RAM during conversion.

### Download incomplete or timeout

Retry. The script will resume from fairseq2 cache if partially downloaded.

## Converted models on Hugging Face

Pre-converted encoder and tokenizer:

- https://huggingface.co/aoiandroid/omniASR-onnx

Files: `omniASR_LLM_300M_encoder.onnx`, `omniASR_tokenizer.model` (LLM-1B encoder can be converted with this repo)

## Repository

https://github.com/msandroid/omniASR-LLM1B-onnx

## License

omniASR is by Meta. See [facebook/omniASR-LLM-1B](https://huggingface.co/facebook/omniASR-LLM-1B) for model license.
