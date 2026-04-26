# Harrier ONNX Export

Export [microsoft/harrier-oss-v1-270m](https://huggingface.co/microsoft/harrier-oss-v1-270m) to ONNX format for efficient CPU/GPU inference with ONNX Runtime.

Harrier is a 270M-parameter multilingual text embedding model based on a decoder-only architecture (Gemma3Text) with last-token pooling. It achieves state-of-the-art results on the Multilingual MTEB v2 benchmark.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Export to ONNX

```bash
# Basic export (downloads model from HuggingFace, exports, and validates)
python export_harrier_onnx.py --output-dir ./harrier-onnx

# With ORT graph optimization
python export_harrier_onnx.py --output-dir ./harrier-onnx --optimize

# With quantization (FP16 or INT8)
python export_harrier_onnx.py --output-dir ./harrier-onnx --quantize fp16
python export_harrier_onnx.py --output-dir ./harrier-onnx --quantize int8

# Validate an existing export
python export_harrier_onnx.py --output-dir ./harrier-onnx --validate-only

# Add quantization to an existing export (no re-export)
python export_harrier_onnx.py --output-dir ./harrier-onnx --quantize int8 --validate-only
```

This produces:
```
harrier-onnx/
├── model.onnx                  # ONNX graph (~3 MB)
├── model.onnx.data             # FP32 weights (~1 GB, external data)
├── model_fp16.onnx             # (optional) FP16 graph
├── model_fp16.onnx.data        # (optional) FP16 weights (~514 MB)
├── model_int8.onnx             # (optional) INT8 dynamic-quantized (~258 MB)
├── model_optimized.onnx        # (optional) ORT-optimized model
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
└── config.json
```

**Quantization quality (measured on the model card examples):**

| Precision | Size | % of FP32 | Cosine vs FP32 PyTorch |
|-----------|------|-----------|------------------------|
| FP32 | ~1025 MB | 100% | 1.000 |
| FP16 | ~514 MB | 50% | 0.96–0.97 |
| INT8 (dynamic) | ~258 MB | 25% | ~0.986 |

> Note: INT8 dynamic quantization preserves quality slightly better than FP16 here because it only affects weight matrices, whereas FP16 also clamps the attention mask fill value.

### 3. Run tests

```bash
# Full test suite (requires PyTorch + model download)
python test_harrier_onnx.py --model-dir ./harrier-onnx

# Skip PyTorch comparison (only needs ONNX Runtime)
python test_harrier_onnx.py --model-dir ./harrier-onnx --skip-pytorch
```

## Using the Embedding Engine

`HarrierEmbeddingEngine` is compatible with the `BaseEmbeddingEngine` pattern from [slm-embed](../). Copy the exported model files to your `model_cache/harrier-v1-270m/` directory.

```python
from harrier_embedding_engine import HarrierEmbeddingEngine

engine = HarrierEmbeddingEngine(cache_dir="./harrier-onnx", use_gpu=False)

# Encode queries (with instruction prefix)
query_emb = engine.encode_queries(["how much protein should a female eat"])

# Encode documents (no prefix)
doc_emb = engine.encode_documents([
    "The CDC recommends 46 grams of protein per day for women ages 19-70."
])

# Compute similarity
scores = (query_emb @ doc_emb.T) * 100
print(scores)
```

### Custom task instructions

```python
# Use a custom task description
emb = engine.encode_queries(
    ["What is Python?"],
    task="Given a programming question, retrieve relevant documentation"
)
```

## Integration with slm-embed

To add Harrier to the existing embedding factory:

```python
# In embedding_factory.py — add to MODEL_CONFIGS:
"harrier-v1-270m": {
    "full_name": "Harrier OSS v1 270M",
    "repository": "microsoft/harrier-oss-v1-270m",
    "embedding_dim": 640,
    "max_context_length": 32768,
    "model_size": "~1GB (ONNX FP32)",
    "description": "Multilingual decoder-only embeddings with instruction support"
}

# In create_embedding_engine():
elif model_name == "harrier-v1-270m":
    from harrier_embedding_engine import HarrierEmbeddingEngine
    return HarrierEmbeddingEngine(cache_dir=cache_dir, use_gpu=use_gpu)
```

## Key Differences from E5/Jina

| Aspect | E5/Jina | Harrier |
|--------|---------|---------|
| Architecture | Encoder (BERT) | Decoder (Gemma3Text) |
| Pooling | Mean pooling | Last-token pooling |
| `token_type_ids` | Required | Not used |
| Query format | `"query: {text}"` | `"Instruct: {task}\nQuery: {text}"` |
| Max context | 512–8192 | 32,768 |
| Embedding dim | 384–512 | 640 |
