"""Step 11: Generate one normalized vector per source chunk."""
import hashlib
import json
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import PROCESSED_DIR, VECTOR_DB_DIR

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSION = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def load_model():
    return SentenceTransformer(MODEL_NAME, device="cpu", trust_remote_code=False)


def token_lengths(model, texts):
    return [len(model.tokenizer(t, add_special_tokens=True,
                                truncation=False)["input_ids"]) for t in texts]


def encode_texts(texts, *, query=False, show_progress=False):
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Expected non-empty text inputs")
    model = load_model()
    inputs = [QUERY_PREFIX + t if query else t for t in texts]
    lengths = token_lengths(model, inputs)
    limit = model.max_seq_length
    if any(n > limit for n in lengths):
        raise ValueError(f"Input exceeds model token limit ({limit}); maximum={max(lengths)}. No vectors generated for this batch.")
    vectors = np.asarray(model.encode(inputs, batch_size=16,
                                      normalize_embeddings=True,
                                      convert_to_numpy=True,
                                      show_progress_bar=show_progress), dtype=np.float32)
    validate_vectors(vectors, len(texts))
    return vectors


def validate_vectors(vectors, count):
    if vectors.shape != (count, DIMENSION):
        raise ValueError(f"Unexpected embedding shape: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embedding values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Embeddings are not unit normalized")


def generate_embeddings():
    source = PROCESSED_DIR / "chunks.json"
    raw = source.read_bytes()
    data = json.loads(raw)
    chunks = data["chunks"]
    ids = [c["id"] for c in chunks]
    if not chunks or len(ids) != len(set(ids)) or len(chunks) != data["total_chunks"]:
        raise ValueError("Invalid chunk inventory")
    texts = [c["embedding_text"] for c in chunks]
    model = load_model()
    lengths = token_lengths(model, texts)
    limit = model.max_seq_length
    oversized = [(i, n) for i, n in zip(ids, lengths) if n > limit]
    print("Model:", MODEL_NAME)
    print("Total Chunks:", len(chunks))
    print("Model Token Limit:", limit)
    print("Maximum Input Tokens:", max(lengths))
    print("Oversized Chunks:", len(oversized))
    if oversized:
        raise ValueError(f"Token overflow: {oversized}. Fix chunking before encoding.")
    vectors = encode_texts(texts, show_progress=True)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    vector_path = VECTOR_DB_DIR / "embeddings.npy"
    np.save(vector_path, vectors, allow_pickle=False)
    manifest = {
        "model_name": MODEL_NAME,
        "dimension": DIMENSION,
        "count": len(ids),
        "dtype": "float32",
        "normalized": True,
        "query_prefix": QUERY_PREFIX,
        "max_seq_length": limit,
        "max_input_tokens": max(lengths),
        "chunk_ids": ids,
        "chunks_sha256": hashlib.sha256(raw).hexdigest(),
        "embeddings_sha256": hashlib.sha256(vector_path.read_bytes()).hexdigest(),
    }
    manifest_path = VECTOR_DB_DIR / "embedding_metadata.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Embedding Shape:", vectors.shape)
    print("Embedding Data Type:", vectors.dtype)
    print("Normalization: PASS")
    print("Finite Values: PASS")
    print("Vectors:", vector_path)
    print("Metadata:", manifest_path)
    print("Embedding Generation Completed Successfully!")


if __name__ == "__main__":
    generate_embeddings()
