#!/usr/bin/env python3
"""
Convert facebook/omniASR-LLM-1B encoder to ONNX format.

Designed for Windows. Uses omnilingual-asr (fairseq2) to load the model
and export the encoder portion to ONNX for inference.

Usage (Windows):
    python convert_omniASR_LLM1B_to_onnx.py --output ./output
    python convert_omniASR_LLM1B_to_onnx.py --output ./output --no-verify

Requirements:
    - Python 3.9+
    - ~15GB disk space for model download + conversion
    - ~16GB RAM recommended for LLM-1B
"""

import argparse
import os
import sys
from pathlib import Path

try:
    import torch
except ImportError:
    print("Error: PyTorch not installed. pip install torch", file=sys.stderr)
    sys.exit(1)

try:
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    from omnilingual_asr.models.wav2vec2_llama.model import Wav2Vec2LlamaModel
    from omnilingual_asr.models.wav2vec2_llama.syntax import Modality, ModalityInput
except ImportError as e:
    print(f"Error: omnilingual-asr not found: {e}", file=sys.stderr)
    print("pip install omnilingual-asr", file=sys.stderr)
    sys.exit(1)

try:
    import onnx
    import onnxruntime as ort
except ImportError as e:
    print(f"Error: onnx/onnxruntime not found: {e}", file=sys.stderr)
    print("pip install onnx onnxruntime", file=sys.stderr)
    sys.exit(1)

MODEL_CARD = "omniASR_LLM_1B"
HF_REPO = "facebook/omniASR-LLM-1B"


class LLMEncoderONNXWrapper(torch.nn.Module):
    """Wrapper for LLM encoder: audio -> encoder hidden states."""

    def __init__(self, model: Wav2Vec2LlamaModel):
        super().__init__()
        self.model = model

    def forward(self, audio: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        batch_size = audio.shape[0]
        seq_lens_list = seq_lens.cpu().tolist()
        if len(seq_lens_list) != batch_size:
            seq_lens_list = [int(audio.shape[1])] * batch_size

        modality_input = ModalityInput(
            modality=Modality.AUDIO,
            seqs=audio,
            seq_lens=seq_lens_list,
            loss=False,
            embedded=False,
        )
        embedded = self.model.embed_inputs([modality_input], dtype=audio.dtype)[0]
        return embedded.seqs


def load_model(device: str = "cpu", dtype: torch.dtype = torch.float32):
    """Load LLM-1B via ASRInferencePipeline."""
    print(f"Loading {MODEL_CARD} (~8.5GB download, first run may take 15-20 min)...")
    pipeline = ASRInferencePipeline(model_card=MODEL_CARD, device=device, dtype=dtype)
    if not isinstance(pipeline.model, Wav2Vec2LlamaModel):
        raise TypeError(f"Expected Wav2Vec2LlamaModel, got {type(pipeline.model)}")
    return pipeline.model


def export_to_onnx(output_path: Path, opset_version: int = 14, sample_len: int = 16000) -> bool:
    """Export LLM encoder to ONNX."""
    model = load_model()
    model.eval()

    wrapper = LLMEncoderONNXWrapper(model)
    wrapper.eval()

    audio = torch.randn(1, sample_len, dtype=torch.float32) * 0.1
    seq_lens = torch.full((1,), sample_len, dtype=torch.int64)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Exporting to ONNX: {output_path}")
    torch.onnx.export(
        wrapper,
        (audio, seq_lens),
        str(output_path),
        input_names=["audio", "seq_lens"],
        output_names=["encoder_hidden_states"],
        dynamic_axes={
            "audio": {0: "batch", 1: "sequence"},
            "seq_lens": {0: "batch"},
            "encoder_hidden_states": {0: "batch", 1: "time"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )
    print(f"Exported: {output_path}")
    return True


def verify_onnx(onnx_path: Path, sample_len: int = 16000) -> bool:
    """Verify ONNX output matches PyTorch."""
    import numpy as np

    print("Verifying ONNX vs PyTorch...")
    audio_np = np.random.randn(1, sample_len).astype(np.float32) * 0.1
    seq_lens_np = np.array([sample_len], dtype=np.int64)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in session.get_inputs()]
    input_feed = {"audio": audio_np}
    if "seq_lens" in input_names:
        input_feed["seq_lens"] = seq_lens_np
    onnx_out = session.run(None, input_feed)[0]

    model = load_model()
    wrapper = LLMEncoderONNXWrapper(model)
    wrapper.eval()
    with torch.no_grad():
        pt_out = wrapper(
            torch.from_numpy(audio_np),
            torch.from_numpy(seq_lens_np),
        ).numpy()

    diff = np.abs(onnx_out - pt_out)
    max_diff = float(np.max(diff))
    print(f"  Max diff: {max_diff:.6f}")
    if max_diff < 1e-2:
        print("  Verification passed.")
        return True
    print("  Warning: Significant numerical difference.")
    return False


def copy_tokenizer(output_dir: Path) -> bool:
    """Copy tokenizer from HuggingFace."""
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(
            repo_id=HF_REPO,
            filename="omniASR_tokenizer.model",
            local_dir=str(output_dir),
        )
        print("Copied tokenizer to output directory.")
        return True
    except ImportError:
        print("Warning: huggingface_hub not installed, skipping tokenizer.")
        return False
    except Exception as e:
        print(f"Warning: Could not copy tokenizer: {e}")
        return False


def clear_cache_if_needed():
    """Clear fairseq2 cache tmp files (fixes checkpoint loading errors)."""
    cache_base = Path.home() / ".cache" / "fairseq2" / "assets"
    if not cache_base.exists():
        return
    for p in cache_base.rglob("tmp*"):
        try:
            p.unlink()
            print(f"Cleared cache tmp file: {p}")
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description="Convert omniASR LLM-1B encoder to ONNX")
    parser.add_argument("--output", "-o", type=str, default="./output",
                        help="Output directory (default: ./output)")
    parser.add_argument("--opset-version", type=int, default=14, help="ONNX opset (default: 14)")
    parser.add_argument("--sample-length", type=int, default=16000,
                        help="Sample length for export (default: 16000 = 1 sec)")
    parser.add_argument("--no-verify", action="store_true", help="Skip verification")
    parser.add_argument("--copy-tokenizer", action="store_true", help="Copy tokenizer to output")
    parser.add_argument("--clear-cache", action="store_true",
                        help="Clear fairseq2 tmp files before run")
    args = parser.parse_args()

    if args.clear_cache:
        clear_cache_if_needed()

    output_dir = Path(args.output)
    output_path = output_dir / "omniASR_LLM_1B_encoder.onnx"

    try:
        if not export_to_onnx(output_path, args.opset_version, args.sample_length):
            return 1

        if not args.no_verify:
            verify_onnx(output_path, args.sample_length)

        if args.copy_tokenizer:
            copy_tokenizer(output_dir)

        print("Done.")
        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
