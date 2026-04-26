"""
Harrier-oss-v1-270m embedding engine using ONNX Runtime.

Compatible with the BaseEmbeddingEngine pattern from slm-embed.
Uses last-token pooling (decoder-only architecture) instead of mean pooling.
Supports instruction-formatted queries per the Harrier model spec.
"""
import numpy as np
from pathlib import Path
from typing import Union, List, Optional
import sys

# Allow importing BaseEmbeddingEngine from a sibling/external directory.
# When integrated into slm-embed, this block can be removed.
_SLMEMBED_DIR = None
for _candidate in [
    Path(__file__).parent,                                   # same directory
    Path(__file__).resolve().parent.parent / "slm-embed",    # sibling folder
    Path(r"C:\Repos\Azure-Kusto-Analytics\SLM\slm-embed"),   # known location
]:
    if (_candidate / "base_embedding_engine.py").exists():
        _SLMEMBED_DIR = _candidate
        break

if _SLMEMBED_DIR is not None and str(_SLMEMBED_DIR) not in sys.path:
    sys.path.insert(0, str(_SLMEMBED_DIR))

from base_embedding_engine import BaseEmbeddingEngine

# Configuration: Set to True to use transformers, False to use tokenizers (for sandbox)
USE_TRANSFORMERS = False

# Default task description used when encoding queries
DEFAULT_TASK = "Given a web search query, retrieve relevant passages that answer the query"


class HarrierEmbeddingEngine(BaseEmbeddingEngine):
    """
    Embedding engine for microsoft/harrier-oss-v1-270m (ONNX).

    Key differences from encoder-based models (E5, Jina):
    - Decoder-only architecture (Gemma3Text)
    - Last-token pooling (not mean pooling)
    - Instruction-formatted queries: "Instruct: {task}\\nQuery: {text}"
    - No token_type_ids (only input_ids + attention_mask)
    - 640-dimensional embeddings, up to 32768 tokens
    """

    def __init__(self, cache_dir: str = "./model_cache", use_gpu: bool = False):
        super().__init__(cache_dir, use_gpu)

        self.repo_id = "microsoft/harrier-oss-v1-270m"
        self.model_name = "harrier-v1-270m"
        self.embedding_dim = 640
        self.max_length = 32768

        print("Loading tokenizer...")
        self.tokenizer = self._load_tokenizer()

        print("Loading ONNX model...")
        self.session = self._load_onnx_model(use_gpu)

        print(f"✓ Harrier embedding engine initialized")
        print(f"  - Embedding dimension: {self.embedding_dim}")
        print(f"  - Max context length: {self.max_length} tokens")
        print(f"  - Device: {'GPU' if use_gpu else 'CPU'}")

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------

    def _load_tokenizer(self):
        global USE_TRANSFORMERS

        if USE_TRANSFORMERS:
            try:
                from transformers import AutoTokenizer

                print("Using transformers.AutoTokenizer")
                tokenizer = AutoTokenizer.from_pretrained(
                    self.repo_id,
                    cache_dir=str(self.cache_dir),
                    local_files_only=True,
                )
                return tokenizer
            except ImportError:
                print("Warning: transformers not available, falling back to tokenizers")
                USE_TRANSFORMERS = False

        # Lightweight tokenizers library
        try:
            from tokenizers import Tokenizer

            print("Using tokenizers.Tokenizer")

            tokenizer_path = self.cache_dir / self.model_name / "tokenizer.json"

            # Fallback: cache_dir itself may contain the files directly
            if not tokenizer_path.exists():
                tokenizer_path = self.cache_dir / "tokenizer.json"

            if not tokenizer_path.exists():
                repo_name = self.repo_id.replace("/", "--")
                snapshots_dir = self.cache_dir / f"models--{repo_name}" / "snapshots"
                if snapshots_dir.exists():
                    snapshot_dirs = list(snapshots_dir.iterdir())
                    if snapshot_dirs:
                        tokenizer_path = snapshot_dirs[0] / "tokenizer.json"

            if tokenizer_path.exists():
                tokenizer = Tokenizer.from_file(str(tokenizer_path))
                return tokenizer
            else:
                raise FileNotFoundError(
                    f"Tokenizer not found in {self.cache_dir}. "
                    f"Run the export script first to produce tokenizer files."
                )

        except ImportError as e:
            raise ImportError(
                "Neither transformers nor tokenizers library is available. "
                "Please install one of them."
            ) from e

    # ------------------------------------------------------------------
    # ONNX model loading (override to add direct-directory fallback)
    # ------------------------------------------------------------------

    def _load_onnx_model(self, use_gpu):
        import onnxruntime as ort

        # Check standard path first, then cache_dir directly
        model_path = self.cache_dir / self.model_name / "model.onnx"
        if not model_path.exists():
            model_path = self.cache_dir / "model.onnx"
        if not model_path.exists():
            # Fall back to base class logic (HF cache structure, etc.)
            return super()._load_onnx_model(use_gpu)

        print(f"Loading ONNX model from: {model_path}")
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        return ort.InferenceSession(
            str(model_path), sess_options=sess_options, providers=providers
        )

    # ------------------------------------------------------------------
    # Text preprocessing
    # ------------------------------------------------------------------

    def _preprocess_texts(
        self,
        texts: List[str],
        task: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        """
        Format texts with optional instruction prefix.

        For queries, wraps each text as:
            "Instruct: {task}\\nQuery: {text}"

        For documents/passages, returns texts unchanged.

        Args:
            texts: Input texts.
            task: Task instruction string. If provided, each text is wrapped.
                  Use ``task=DEFAULT_TASK`` for web search retrieval.
        """
        if task is None:
            return texts
        return [f"Instruct: {task}\nQuery: {text}" for text in texts]

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def encode_queries(
        self,
        queries: Union[str, List[str]],
        task: str = DEFAULT_TASK,
        batch_size: int = 32,
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode queries with instruction prefix."""
        return self.encode(
            queries,
            batch_size=batch_size,
            normalize=normalize,
            show_progress=show_progress,
            task=task,
        )

    def encode_documents(
        self,
        documents: Union[str, List[str]],
        batch_size: int = 32,
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode documents/passages (no instruction prefix)."""
        return self.encode(
            documents,
            batch_size=batch_size,
            normalize=normalize,
            show_progress=show_progress,
        )

    # ------------------------------------------------------------------
    # Pooling
    # ------------------------------------------------------------------

    @staticmethod
    def _last_token_pooling(
        last_hidden_state: np.ndarray,
        attention_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Extract the embedding of the last non-padding token per sequence.

        Args:
            last_hidden_state: (batch_size, seq_len, hidden_dim)
            attention_mask:    (batch_size, seq_len)

        Returns:
            Embeddings of shape (batch_size, hidden_dim)
        """
        seq_lengths = attention_mask.sum(axis=1).astype(int) - 1
        batch_size = last_hidden_state.shape[0]
        return last_hidden_state[np.arange(batch_size), seq_lengths]

    # ------------------------------------------------------------------
    # Batch encoding (core inference)
    # ------------------------------------------------------------------

    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        tokenizer_type = type(self.tokenizer).__name__

        if "Tokenizer" in tokenizer_type and "PreTrained" not in tokenizer_type:
            # tokenizers library (lightweight)
            encoded_batch = self.tokenizer.encode_batch(texts)

            max_len = max(len(enc.ids) for enc in encoded_batch)
            max_len = min(max_len, self.max_length)

            input_ids = []
            attention_mask = []

            for enc in encoded_batch:
                ids = enc.ids[:max_len]
                mask = enc.attention_mask[:max_len]

                padding_len = max_len - len(ids)
                ids = ids + [0] * padding_len
                mask = mask + [0] * padding_len

                input_ids.append(ids)
                attention_mask.append(mask)

            input_ids = np.array(input_ids, dtype=np.int64)
            attention_mask = np.array(attention_mask, dtype=np.int64)

        else:
            # transformers library
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            input_ids = encoded["input_ids"].astype(np.int64)
            attention_mask = encoded["attention_mask"].astype(np.int64)

        # Harrier only needs input_ids + attention_mask (no token_type_ids)
        onnx_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        outputs = self.session.run(None, onnx_inputs)
        last_hidden_state = outputs[0]  # (batch_size, seq_len, hidden_dim)

        # Last-token pooling (decoder-only model)
        embeddings = self._last_token_pooling(last_hidden_state, attention_mask)

        return embeddings


def main():
    """Example usage of the Harrier embedding engine."""
    # Model + tokenizer files are produced by export_harrier_onnx.py into
    # the sibling "harrier-onnx" directory. Use a script-relative path so
    # this runs regardless of the current working directory.
    model_dir = Path(__file__).parent / "harrier-onnx"
    engine = HarrierEmbeddingEngine(cache_dir=str(model_dir))

    print("\n" + "=" * 60)
    print("HARRIER EMBEDDING ENGINE - EXAMPLE USAGE")
    print("=" * 60)

    # Semantic search example
    print("\n[1] Semantic Search Example")
    print("-" * 60)

    queries = [
        "how much protein should a female eat",
        "summit define",
    ]
    documents = [
        "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day.",
        "Definition of summit for English Language Learners. : 1  the highest point of a mountain.",
    ]

    print(f"Queries: {len(queries)}")
    print(f"Documents: {len(documents)}")

    query_emb = engine.encode_queries(queries)
    doc_emb = engine.encode_documents(documents)

    scores = (query_emb @ doc_emb.T) * 100
    print(f"\nScores (query x document):")
    for i, q in enumerate(queries):
        for j, d in enumerate(documents):
            print(f"  Q{i+1} x D{j+1}: {scores[i, j]:.2f}  ({q[:40]}... vs {d[:40]}...)")

    # Model info
    print("\n[2] Model Information")
    print("-" * 60)
    info = engine.get_model_info()
    for key, value in info.items():
        print(f"  - {key}: {value}")


if __name__ == "__main__":
    main()
