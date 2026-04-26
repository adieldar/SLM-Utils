"""
End-to-end tests for the Harrier ONNX export and embedding engine.

Run after exporting the model:
    python export_harrier_onnx.py --output-dir ./harrier-onnx
    python test_harrier_onnx.py --model-dir ./harrier-onnx

Tests:
    1. ONNX model loads and produces correct output shape
    2. Last-token pooling matches PyTorch reference embeddings (cosine >= 0.99)
    3. Batch encoding consistency (single vs batched)
    4. L2 normalization correctness
    5. Instruction prefix changes embeddings
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def test_onnx_loads(model_dir: str):
    """Test that the ONNX model loads and runs inference."""
    import onnxruntime as ort

    model_path = Path(model_dir) / "model.onnx"
    assert model_path.exists(), f"model.onnx not found in {model_dir}"

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    # Check inputs
    input_names = [inp.name for inp in session.get_inputs()]
    assert "input_ids" in input_names, f"Expected 'input_ids' in inputs, got {input_names}"
    assert "attention_mask" in input_names, f"Expected 'attention_mask' in inputs, got {input_names}"

    # Check outputs
    output_names = [out.name for out in session.get_outputs()]
    assert "last_hidden_state" in output_names, f"Expected 'last_hidden_state' in outputs, got {output_names}"

    # Run dummy inference
    batch_size, seq_len = 2, 16
    dummy_inputs = {
        "input_ids": np.ones((batch_size, seq_len), dtype=np.int64),
        "attention_mask": np.ones((batch_size, seq_len), dtype=np.int64),
    }
    outputs = session.run(None, dummy_inputs)
    hidden = outputs[0]

    assert hidden.shape[0] == batch_size, f"Batch dim mismatch: {hidden.shape}"
    assert hidden.shape[1] == seq_len, f"Seq dim mismatch: {hidden.shape}"
    assert hidden.shape[2] == 640, f"Hidden dim should be 640, got {hidden.shape[2]}"

    print("  PASS: ONNX model loads and produces shape", hidden.shape)
    return session


def test_pytorch_vs_onnx(model_dir: str):
    """Compare ONNX embeddings against PyTorch reference (cosine >= 0.99)."""
    import torch
    import onnxruntime as ort
    from transformers import AutoModel, AutoTokenizer

    model_id = "microsoft/harrier-oss-v1-270m"

    print("  Loading PyTorch model for reference ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()

    texts = [
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: how much protein should a female eat",
        "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day.",
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: summit define",
        "Definition of summit for English Language Learners.",
    ]

    encoded = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    # PyTorch
    with torch.no_grad():
        pt_hidden = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.numpy()

    # Last-token pool + L2 norm
    seq_lengths = attention_mask.numpy().sum(axis=1).astype(int) - 1
    batch_size = pt_hidden.shape[0]
    pt_emb = pt_hidden[np.arange(batch_size), seq_lengths]
    pt_emb = pt_emb / np.clip(np.linalg.norm(pt_emb, axis=1, keepdims=True), 1e-9, None)

    # ONNX
    onnx_path = Path(model_dir) / "model.onnx"
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_hidden = session.run(None, {
        "input_ids": input_ids.numpy().astype(np.int64),
        "attention_mask": attention_mask.numpy().astype(np.int64),
    })[0]
    onnx_emb = onnx_hidden[np.arange(batch_size), seq_lengths]
    onnx_emb = onnx_emb / np.clip(np.linalg.norm(onnx_emb, axis=1, keepdims=True), 1e-9, None)

    cosine_sim = np.sum(pt_emb * onnx_emb, axis=1)
    print(f"  Cosine similarities: {cosine_sim}")
    assert np.all(cosine_sim >= 0.99), f"Cosine similarity below 0.99: {cosine_sim}"
    print("  PASS: ONNX matches PyTorch (cosine >= 0.99)")


def test_batch_consistency(model_dir: str):
    """Ensure single-text and batched encoding produce the same embeddings."""
    # Add parent to path for imports
    sys.path.insert(0, str(Path(__file__).parent))
    from harrier_embedding_engine import HarrierEmbeddingEngine

    engine = HarrierEmbeddingEngine(cache_dir=model_dir, use_gpu=False)

    text = "Machine learning is a subset of artificial intelligence."

    # Single encoding
    emb_single = engine.encode(text, normalize=True)

    # Batch encoding (same text repeated in a batch with other texts)
    batch = [
        "Python is a programming language.",
        text,
        "Deep learning uses neural networks.",
    ]
    emb_batch = engine.encode(batch, normalize=True)

    # The embedding for `text` should be the same whether encoded alone or in a batch
    diff = np.max(np.abs(emb_single[0] - emb_batch[1]))
    print(f"  Max diff (single vs batch): {diff:.6e}")
    assert diff < 1e-5, f"Batch inconsistency: max diff = {diff}"
    print("  PASS: Batch consistency (diff < 1e-5)")


def test_normalization(model_dir: str):
    """Verify L2 normalization produces unit vectors."""
    sys.path.insert(0, str(Path(__file__).parent))
    from harrier_embedding_engine import HarrierEmbeddingEngine

    engine = HarrierEmbeddingEngine(cache_dir=model_dir, use_gpu=False)

    texts = ["Hello world", "Testing normalization", "Another sentence"]
    embeddings = engine.encode(texts, normalize=True)

    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Norms not 1.0: {norms}"
    print(f"  PASS: All embeddings are unit vectors (norms: {norms})")

    assert embeddings.shape == (3, 640), f"Shape mismatch: {embeddings.shape}"
    print(f"  PASS: Embedding shape correct: {embeddings.shape}")


def test_instruction_prefix(model_dir: str):
    """Verify that instruction prefix changes the embedding."""
    sys.path.insert(0, str(Path(__file__).parent))
    from harrier_embedding_engine import HarrierEmbeddingEngine

    engine = HarrierEmbeddingEngine(cache_dir=model_dir, use_gpu=False)

    text = "how much protein should a female eat"

    # Without instruction (document-style)
    emb_plain = engine.encode_documents(text)

    # With instruction (query-style)
    emb_query = engine.encode_queries(text)

    cosine = float(np.dot(emb_plain[0], emb_query[0]))
    print(f"  Cosine(plain, query): {cosine:.4f}")
    # They should be related but not identical
    assert cosine < 0.999, f"Instruction prefix had no effect (cosine={cosine})"
    assert cosine > 0.3, f"Embeddings too different (cosine={cosine}), something may be wrong"
    print(f"  PASS: Instruction prefix changes embedding (cosine={cosine:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Test Harrier ONNX export")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./harrier-onnx",
        help="Directory containing the exported ONNX model",
    )
    parser.add_argument(
        "--skip-pytorch",
        action="store_true",
        help="Skip the PyTorch vs ONNX comparison test (requires full model download)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("HARRIER ONNX EXPORT TESTS")
    print("=" * 60)

    tests = [
        ("ONNX model loads", lambda: test_onnx_loads(args.model_dir)),
        ("Batch consistency", lambda: test_batch_consistency(args.model_dir)),
        ("L2 normalization", lambda: test_normalization(args.model_dir)),
        ("Instruction prefix effect", lambda: test_instruction_prefix(args.model_dir)),
    ]

    if not args.skip_pytorch:
        tests.insert(1, ("PyTorch vs ONNX", lambda: test_pytorch_vs_onnx(args.model_dir)))

    passed = 0
    failed = 0

    for name, test_fn in tests:
        print(f"\n[Test] {name}")
        print("-" * 60)
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
            failed += 1

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)

    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
