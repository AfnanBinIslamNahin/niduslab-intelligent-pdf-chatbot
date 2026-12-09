"""Step 12: Build and verify an exact cosine-similarity FAISS index."""
import hashlib
import json

import faiss
import numpy as np

from app.config import PROCESSED_DIR, VECTOR_DB_DIR


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs():
    chunks_path = PROCESSED_DIR / "chunks.json"
    vectors_path = VECTOR_DB_DIR / "embeddings.npy"
    metadata_path = VECTOR_DB_DIR / "embedding_metadata.json"
    manifest = json.loads(metadata_path.read_text(encoding="utf-8"))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))["chunks"]
    ids = [chunk["id"] for chunk in chunks]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate chunk IDs")
    if manifest["chunks_sha256"] != sha256(chunks_path):
        raise ValueError("Chunks changed; rerun Step 11")
    if manifest["embeddings_sha256"] != sha256(vectors_path):
        raise ValueError("Embedding file changed; rerun Step 11")
    if manifest["chunk_ids"] != ids or manifest["count"] != len(ids):
        raise ValueError("Chunk-to-vector mapping mismatch")
    vectors = np.load(vectors_path, allow_pickle=False)
    if vectors.dtype != np.float32 or vectors.shape != (len(ids), manifest["dimension"]):
        raise ValueError("Invalid vector shape or dtype")
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite vectors")
    if not manifest["normalized"] or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Expected normalized vectors")
    return chunks, np.ascontiguousarray(vectors), manifest


def validate_index(index, vectors):
    n, d = vectors.shape
    if index.ntotal != n or index.d != d or index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Index inventory or metric mismatch")
    # Reconstruct every stored row to verify insertion order.
    restored = index.reconstruct_n(0, n)
    if not np.array_equal(restored, vectors):
        raise ValueError("Stored vector or row order mismatch")
    k = min(5, n)
    scores, rows = index.search(vectors, k)
    if np.any(rows < 0) or np.any(rows >= n):
        raise ValueError("Invalid search result IDs")
    if not np.allclose(scores[:, 0], 1, atol=1e-5):
        raise ValueError("Self-search similarity mismatch")
    # Compare scores to brute-force cosine scores, allowing tied IDs.
    expected = np.sort(vectors @ vectors.T, axis=1)[:, -k:][:, ::-1]
    if not np.allclose(scores, expected, atol=1e-5):
        raise ValueError("FAISS and brute-force scores disagree")
    actual = np.einsum("nd,nkd->nk", vectors, vectors[rows])
    if not np.allclose(scores, actual, atol=1e-5):
        raise ValueError("Returned IDs do not match scores")
    return n


def build_index():
    chunks, vectors, manifest = load_inputs()
    n, d = vectors.shape
    index = faiss.IndexFlatIP(d)
    index.add(vectors)
    validate_index(index, vectors)
    index_path = VECTOR_DB_DIR / "index.faiss"
    faiss.write_index(index, str(index_path))
    reloaded = faiss.read_index(str(index_path))
    validate_index(reloaded, vectors)
    output = {
        "index_type": "IndexFlatIP",
        "metric": "cosine_similarity",
        "count": n,
        "dimension": d,
        "normalized": True,
        "model_name": manifest["model_name"],
        "query_prefix": manifest["query_prefix"],
        "chunk_ids": [c["id"] for c in chunks],
        "chunks_sha256": manifest["chunks_sha256"],
        "embeddings_sha256": manifest["embeddings_sha256"],
        "index_sha256": sha256(index_path),
    }
    metadata_path = VECTOR_DB_DIR / "index_metadata.json"
    metadata_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("FAISS Index: IndexFlatIP")
    print("Similarity: cosine (normalized inner product)")
    print("Total Indexed Vectors:", reloaded.ntotal)
    print("Vector Dimension:", reloaded.d)
    print("Source Mapping: PASS")
    print("Vector Reconstruction: PASS")
    print("Self-search and Brute-force Comparison: PASS")
    print("Save and Reload: PASS")
    print("Index:", index_path)
    print("Metadata:", metadata_path)
    print("FAISS Index Creation Completed Successfully!")


if __name__ == "__main__":
    build_index()
