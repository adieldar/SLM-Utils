"""
Export microsoft/harrier-oss-v1-270m to ONNX format.

This script downloads the Harrier embedding model from HuggingFace,
exports it to ONNX format with dynamic axes, validates the export,
and copies tokenizer files to the output directory.

Usage:
    python export_harrier_onnx.py --output-dir ./harrier-onnx
    python export_harrier_onnx.py --output-dir ./harrier-onnx --optimize
    python export_harrier_onnx.py --output-dir ./harrier-onnx --validate-only
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


MODEL_ID = "microsoft/harrier-oss-v1-270m"
OPSET_VERSION = 17
# Kusto Python sandbox onnxruntime caps at IR version 9. PyTorch >= 2.2
# emits IR 10 by default, which fails to load there. Downgrade to 9 after
# every export / quantization step (metadata-only edit).
TARGET_IR_VERSION = 9
# Files to copy alongside the ONNX model for self-contained inference
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
]


class HarrierWrapper(nn.Module):
    """Thin wrapper that returns only last_hidden_state from the base model."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state


def load_pytorch_model(model_id: str, cache_dir: str | None = None):
    """Download and load the model in FP32 (casting from BF16 weights)."""
    from transformers import AutoModel, AutoTokenizer

    print(f"Loading tokenizer from {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)

    print(f"Loading model from {model_id} (casting BF16 -> FP32) ...")
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        cache_dir=cache_dir,
    )
    model.eval()

    # Gemma3Text may default to SDPA which uses ops that are hard to export.
    # Switch to eager attention for a clean ONNX graph.
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "eager"
    # Some transformers versions expose this via a different path
    if hasattr(model, "_set_default_torch_dtype"):
        pass  # already float32

    return model, tokenizer


def export_to_onnx(
    model,
    tokenizer,
    output_dir: Path,
    opset: int = OPSET_VERSION,
    seq_len: int = 32,
):
    """Export the wrapped model to ONNX with dynamic batch & sequence axes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"

    wrapper = HarrierWrapper(model)
    wrapper.eval()

    # Create dummy inputs
    dummy_texts = ["This is a test sentence for ONNX export."]
    encoded = tokenizer(
        dummy_texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )
    dummy_input_ids = encoded["input_ids"]
    dummy_attention_mask = encoded["attention_mask"]

    print(f"Exporting to ONNX (opset {opset}) ...")
    print(f"  Dummy input shape: {dummy_input_ids.shape}")

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_input_ids, dummy_attention_mask),
            str(onnx_path),
            opset_version=opset,
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "last_hidden_state": {0: "batch_size", 1: "seq_len"},
            },
        )

    file_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"  Exported: {onnx_path}  ({file_size_mb:.1f} MB)")
    _downgrade_ir_version(onnx_path)
    return onnx_path


def copy_tokenizer_files(tokenizer, output_dir: Path):
    """Save tokenizer files to the output directory."""
    print("Saving tokenizer files ...")
    tokenizer.save_pretrained(str(output_dir))
    print(f"  Tokenizer files saved to {output_dir}")


def validate_onnx(
    model,
    tokenizer,
    onnx_path: Path,
    atol: float = 1e-4,
):
    """Compare PyTorch and ONNX outputs for correctness."""
    import onnxruntime as ort

    print("\nValidating ONNX export ...")

    wrapper = HarrierWrapper(model)
    wrapper.eval()

    test_texts = [
        "Instruct: Given a web search query, retrieve relevant passages\nQuery: how much protein should a female eat",
        "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day.",
    ]

    encoded = tokenizer(
        test_texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    # PyTorch reference
    with torch.no_grad():
        pt_output = wrapper(input_ids, attention_mask).numpy()

    # ONNX inference
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    onnx_inputs = {
        "input_ids": input_ids.numpy().astype(np.int64),
        "attention_mask": attention_mask.numpy().astype(np.int64),
    }
    onnx_output = session.run(None, onnx_inputs)[0]

    print(f"  PyTorch output shape:  {pt_output.shape}")
    print(f"  ONNX output shape:     {onnx_output.shape}")

    max_diff = np.max(np.abs(pt_output - onnx_output))
    mean_diff = np.mean(np.abs(pt_output - onnx_output))
    print(f"  Max absolute diff:     {max_diff:.6e}")
    print(f"  Mean absolute diff:    {mean_diff:.6e}")

    if np.allclose(pt_output, onnx_output, atol=atol):
        print(f"  PASS  (atol={atol})")
    else:
        print(f"  FAIL  — differences exceed atol={atol}")
        sys.exit(1)

    # Also validate end-to-end embeddings (last-token pooling + L2 norm)
    print("\n  Validating end-to-end embeddings (last-token pool + L2 norm) ...")
    seq_lengths = attention_mask.numpy().sum(axis=1) - 1
    batch_size = pt_output.shape[0]

    pt_emb = pt_output[np.arange(batch_size), seq_lengths]
    pt_emb = pt_emb / np.clip(np.linalg.norm(pt_emb, axis=1, keepdims=True), 1e-9, None)

    onnx_emb = onnx_output[np.arange(batch_size), seq_lengths]
    onnx_emb = onnx_emb / np.clip(np.linalg.norm(onnx_emb, axis=1, keepdims=True), 1e-9, None)

    cosine_sim = np.sum(pt_emb * onnx_emb, axis=1)
    print(f"  Cosine similarity:     {cosine_sim}")
    assert np.all(cosine_sim > 0.999), f"Cosine similarity too low: {cosine_sim}"
    print(f"  PASS  (cosine > 0.999)")

    # Print ONNX model input/output info
    print("\n  ONNX model inputs:")
    for inp in session.get_inputs():
        print(f"    {inp.name}: {inp.shape} ({inp.type})")
    print("  ONNX model outputs:")
    for out in session.get_outputs():
        print(f"    {out.name}: {out.shape} ({out.type})")


def optimize_onnx(onnx_path: Path, output_dir: Path):
    """Run ONNX Runtime transformer-specific graph optimizations."""
    import onnxruntime as ort

    optimized_path = output_dir / "model_optimized.onnx"
    print(f"\nOptimizing ONNX model ...")

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.optimized_model_filepath = str(optimized_path)

    # Creating the session triggers optimization and saves the optimized model
    ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    if optimized_path.exists():
        orig_size = onnx_path.stat().st_size / (1024 * 1024)
        opt_size = optimized_path.stat().st_size / (1024 * 1024)
        print(f"  Original:  {orig_size:.1f} MB")
        print(f"  Optimized: {opt_size:.1f} MB")
        print(f"  Saved to:  {optimized_path}")
    else:
        print("  Warning: optimized model file was not created.")


def _downgrade_ir_version(onnx_path: Path, target: int = TARGET_IR_VERSION) -> None:
    """Lower the IR version of an ONNX file in place (metadata-only edit).

    Required for compatibility with environments whose onnxruntime build does
    not yet support newer IR versions (e.g. the Kusto Python sandbox, capped
    at IR 9). Safe as long as the model uses an opset that the target IR
    supports (IR 9 supports opset <= 20).
    """
    import onnx

    model = onnx.load(str(onnx_path))
    if model.ir_version <= target:
        return
    print(f"  Downgrading IR version: {model.ir_version} -> {target}  ({onnx_path.name})")
    model.ir_version = target
    # Preserve external-data layout if present (fp16 / fp32 with .data sidecar).
    # NOTE: onnx.save with save_as_external_data appends to an existing .data
    # file — delete it first so we get a clean rewrite.
    data_path = onnx_path.with_suffix(onnx_path.suffix + ".data")
    if data_path.exists():
        data_path.unlink()
        onnx.save(
            model,
            str(onnx_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_path.name,
        )
    else:
        onnx.save(model, str(onnx_path))


def _file_size_mb(path: Path) -> float:
    """Total size of an ONNX file including its external .data file if present."""
    total = path.stat().st_size
    data_path = path.with_suffix(path.suffix + ".data")
    if data_path.exists():
        total += data_path.stat().st_size
    return total / (1024 * 1024)


def quantize_fp16(onnx_path: Path, output_dir: Path) -> Path:
    """Convert the model weights from FP32 to FP16."""
    import warnings
    import onnx
    from onnxconverter_common import float16

    fp16_path = output_dir / "model_fp16.onnx"
    print(f"\nConverting to FP16 ...")

    model = onnx.load(str(onnx_path))
    # Keep integer inputs (input_ids, attention_mask) but convert float output to FP16.
    # Callers cast the output to FP32 for pooling/normalization.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # suppress per-value truncation spam
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=False,
            disable_shape_infer=False,
            op_block_list=["Cast"],  # skip Cast nodes (PyTorch-emitted _to_copy ops)
        )
    onnx.save(
        model_fp16,
        str(fp16_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=fp16_path.name + ".data",
    )

    orig_size = _file_size_mb(onnx_path)
    fp16_size = _file_size_mb(fp16_path)
    print(f"  Original (FP32): {orig_size:.1f} MB")
    print(f"  FP16:            {fp16_size:.1f} MB  ({fp16_size / orig_size * 100:.1f}% of original)")
    print(f"  Saved to:        {fp16_path}")
    _downgrade_ir_version(fp16_path)
    return fp16_path


def quantize_int8(onnx_path: Path, output_dir: Path) -> Path:
    """Apply dynamic INT8 quantization to the model."""
    from onnxruntime.quantization import quantize_dynamic, QuantType

    int8_path = output_dir / "model_int8.onnx"
    print(f"\nApplying dynamic INT8 quantization ...")

    # QInt8 weights; activations are computed dynamically at runtime
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
    )

    orig_size = _file_size_mb(onnx_path)
    int8_size = _file_size_mb(int8_path)
    print(f"  Original (FP32): {orig_size:.1f} MB")
    print(f"  INT8:            {int8_size:.1f} MB  ({int8_size / orig_size * 100:.1f}% of original)")
    print(f"  Saved to:        {int8_path}")
    _downgrade_ir_version(int8_path)
    return int8_path


def validate_quantized(
    model,
    tokenizer,
    quantized_path: Path,
    precision_label: str,
    min_cosine: float = 0.98,
):
    """Sanity-check a quantized ONNX model against PyTorch reference."""
    import onnxruntime as ort

    print(f"\nValidating {precision_label} model ...")

    wrapper = HarrierWrapper(model)
    wrapper.eval()

    test_texts = [
        "Instruct: Given a web search query, retrieve relevant passages\nQuery: how much protein should a female eat",
        "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day.",
    ]
    encoded = tokenizer(test_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    with torch.no_grad():
        pt_hidden = wrapper(input_ids, attention_mask).numpy()

    session = ort.InferenceSession(str(quantized_path), providers=["CPUExecutionProvider"])
    onnx_hidden = session.run(None, {
        "input_ids": input_ids.numpy().astype(np.int64),
        "attention_mask": attention_mask.numpy().astype(np.int64),
    })[0]
    # FP16 models output float16 — cast to float32 for pooling/normalization
    onnx_hidden = onnx_hidden.astype(np.float32)

    seq_lengths = attention_mask.numpy().sum(axis=1).astype(int) - 1
    batch_size = pt_hidden.shape[0]

    pt_emb = pt_hidden[np.arange(batch_size), seq_lengths]
    pt_emb = pt_emb / np.clip(np.linalg.norm(pt_emb, axis=1, keepdims=True), 1e-9, None)

    onnx_emb = onnx_hidden[np.arange(batch_size), seq_lengths]
    onnx_emb = onnx_emb / np.clip(np.linalg.norm(onnx_emb, axis=1, keepdims=True), 1e-9, None)

    cosine = np.sum(pt_emb * onnx_emb, axis=1)
    print(f"  Cosine similarity vs FP32 PyTorch: {cosine}")
    if np.all(cosine >= min_cosine):
        print(f"  PASS  (cosine >= {min_cosine})")
    else:
        print(f"  WARNING: cosine below {min_cosine} \u2014 quality may be degraded.")


def main():
    parser = argparse.ArgumentParser(
        description="Export microsoft/harrier-oss-v1-270m to ONNX"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./harrier-onnx",
        help="Directory to save the ONNX model and tokenizer files",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="HuggingFace cache directory for downloading the model",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Also produce an ORT-optimized model (model_optimized.onnx)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip export; only validate an existing ONNX model in output-dir",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=OPSET_VERSION,
        help=f"ONNX opset version (default: {OPSET_VERSION})",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        choices=["fp16", "int8"],
        default=None,
        help="Produce a quantized model: 'fp16' (~50% size) or 'int8' (~25% size)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # Load PyTorch model (needed for both export and validation)
    model, tokenizer = load_pytorch_model(MODEL_ID, cache_dir=args.cache_dir)

    if args.validate_only:
        onnx_path = output_dir / "model.onnx"
        if not onnx_path.exists():
            print(f"Error: {onnx_path} not found. Run export first.")
            sys.exit(1)
        validate_onnx(model, tokenizer, onnx_path)
    else:
        # Export
        onnx_path = export_to_onnx(model, tokenizer, output_dir, opset=args.opset)

        # Copy tokenizer files
        copy_tokenizer_files(tokenizer, output_dir)

        # Validate
        validate_onnx(model, tokenizer, onnx_path)

        # Optimize (optional)
        if args.optimize:
            optimize_onnx(onnx_path, output_dir)

    # Quantize (optional) — runs in both export and validate-only modes
    if args.quantize:
        onnx_path = output_dir / "model.onnx"
        if not onnx_path.exists():
            print(f"Error: {onnx_path} not found; cannot quantize.")
            sys.exit(1)
        if args.quantize == "fp16":
            fp16_path = quantize_fp16(onnx_path, output_dir)
            validate_quantized(model, tokenizer, fp16_path, "FP16", min_cosine=0.95)
        elif args.quantize == "int8":
            int8_path = quantize_int8(onnx_path, output_dir)
            validate_quantized(model, tokenizer, int8_path, "INT8", min_cosine=0.95)

    print("\nDone.")


if __name__ == "__main__":
    main()
