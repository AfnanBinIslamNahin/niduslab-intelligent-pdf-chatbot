"""Step 13: Hybrid retrieval with isolated FAISS search worker."""
import hashlib
import json
import re
import os
import subprocess
import sys
from functools import lru_cache

import numpy as np

RRF_K = 20
DENSE_WEIGHT = 0.65
LEXICAL_WEIGHT = 0.35
LABEL_PATTERN = re.compile(r'\b(?:table|figure)\s+(?:\d+|a)\.\d+\.\d+\b', re.I)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fuse_ranks(dense_rows, lexical_scores, chunks, question):
    """Weighted reciprocal rank fusion. Scores are rankings, not confidence."""
    fused = np.zeros(len(chunks), dtype=np.float64)
    for rank, row in enumerate(dense_rows, 1):
        fused[int(row)] += DENSE_WEIGHT / (RRF_K + rank)
    lexical_rows = np.argsort(-lexical_scores, kind='stable')
    positive = [int(i) for i in lexical_rows if lexical_scores[i] > 0]
    for rank, row in enumerate(positive, 1):
        fused[row] += LEXICAL_WEIGHT / (RRF_K + rank)
    # Prioritize a source only if the user explicitly names its label.
    # This is general metadata matching, not question-to-answer hardcoding.
    labels = {' '.join(m.group().lower().split()) for m in LABEL_PATTERN.finditer(question)}
    for i, chunk in enumerate(chunks):
        label = ' '.join(chunk.get('label', '').lower().split())
        if label and label in labels:
            fused[i] += 1.0
    return np.argsort(-fused, kind='stable'), fused


# Keep FAISS and PyTorch in separate processes: their native OpenMP
# runtimes can conflict on macOS. Only local index files are read.
_FAISS_WORKER = r"""
import json
import sys
import faiss
import numpy as np

request = json.load(sys.stdin)
faiss.omp_set_num_threads(1)
index = faiss.read_index(request['index_path'])
if (index.ntotal != request['count'] or index.d != request['dimension']
        or index.metric_type != faiss.METRIC_INNER_PRODUCT):
    raise ValueError('FAISS index inventory or metric mismatch')
query = np.ascontiguousarray(request['query'], dtype=np.float32)
if query.shape != (1, index.d) or not np.isfinite(query).all():
    raise ValueError('Invalid query embedding')
scores, rows = index.search(query, index.ntotal)
print(json.dumps({'scores': scores[0].tolist(), 'rows': rows[0].tolist()}, allow_nan=False))
"""


def search_faiss(index_path, query, count, dimension):
    request = {'index_path': str(index_path), 'query': query.tolist(),
               'count': count, 'dimension': dimension}
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '1'
    try:
        proc = subprocess.run(
            [sys.executable, '-X', 'faulthandler', '-c', _FAISS_WORKER],
            input=json.dumps(request), text=True, capture_output=True,
            timeout=30, env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('FAISS search worker timed out') from exc
    if proc.returncode != 0:
        raise RuntimeError(f'FAISS search worker failed (exit {proc.returncode}): {proc.stderr[-2000:]}')
    result = json.loads(proc.stdout)
    scores = np.asarray(result['scores'], dtype=np.float32)
    rows = np.asarray(result['rows'], dtype=np.int64)
    if scores.shape != (count,) or rows.shape != (count,) or not np.isfinite(scores).all():
        raise ValueError('Invalid FAISS search result')
    return scores, rows


class HybridRetriever:
    def __init__(self):
        from app.config import PROCESSED_DIR, VECTOR_DB_DIR
        from scripts.generate_embeddings import MODEL_NAME, QUERY_PREFIX, DIMENSION
        from sklearn.feature_extraction.text import TfidfVectorizer

        chunks_path = PROCESSED_DIR / 'chunks.json'
        index_path = VECTOR_DB_DIR / 'index.faiss'
        manifest = json.loads((VECTOR_DB_DIR / 'index_metadata.json').read_text(encoding='utf-8'))
        self.chunks = json.loads(chunks_path.read_text(encoding='utf-8'))['chunks']
        ids = [c['id'] for c in self.chunks]
        if not ids or len(set(ids)) != len(ids) or ids != manifest['chunk_ids']:
            raise ValueError('Invalid chunk mapping; rerun Steps 11 and 12')
        if manifest['chunks_sha256'] != sha256(chunks_path) or manifest['index_sha256'] != sha256(index_path):
            raise ValueError('Index or chunks changed; rebuild embeddings and index')
        if (manifest['model_name'] != MODEL_NAME or manifest['query_prefix'] != QUERY_PREFIX
                or manifest['dimension'] != DIMENSION or not manifest['normalized']):
            raise ValueError('Embedding configuration mismatch')
        # The FAISS worker validates the index when it searches.
        self.index_path = index_path
        self.dimension = DIMENSION
        if manifest['count'] != len(ids):
            raise ValueError('FAISS index inventory mismatch')
        self.lexical = TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                                       token_pattern=r'(?u)\b\w+\b', sublinear_tf=True)
        self.lexical_matrix = self.lexical.fit_transform([c['embedding_text'] for c in self.chunks])

    def search(self, question, top_k=6):
        from scripts.generate_embeddings import encode_texts
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Question must not be empty')
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError('top_k must be a positive integer')
        question = question.strip()
        query = np.ascontiguousarray(encode_texts([question], query=True), dtype=np.float32)
        # Exact search is inexpensive for this 203-chunk dataset.
        scores, dense_rows = search_faiss(
            self.index_path, query, len(self.chunks), self.dimension
        )
        if sorted(dense_rows.tolist()) != list(range(len(self.chunks))):
            raise ValueError('Invalid FAISS search IDs')
        dense_scores = np.empty(len(self.chunks), dtype=np.float32)
        dense_scores[dense_rows] = scores
        lexical_scores = (self.lexical_matrix @ self.lexical.transform([question]).T).toarray().ravel()
        order, fused = fuse_ranks(dense_rows, lexical_scores, self.chunks, question)
        results = []
        for i in order[:min(top_k, len(self.chunks))]:
            i = int(i)
            result = dict(self.chunks[i])  # retains source text and structured fields
            result.update(rank=len(results) + 1, dense_score=float(dense_scores[i]),
                          lexical_score=float(lexical_scores[i]), hybrid_score=float(fused[i]))
            results.append(result)
        return results


@lru_cache(maxsize=1)
def get_retriever():
    return HybridRetriever()


def retrieve(question, top_k=6):
    return get_retriever().search(question, top_k=top_k)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question')
    parser.add_argument('--top-k', type=int, default=6)
    args = parser.parse_args()
    for hit in retrieve(args.question, args.top_k):
        print(f"\n#{hit['rank']} | {hit['kind']} | PDF page {hit['page']} | {hit['label'] or '-'}")
        print('Section:', hit['section'])
        print(f"Dense: {hit['dense_score']:.4f} | Lexical: {hit['lexical_score']:.4f} | RRF: {hit['hybrid_score']:.4f}")
        print(hit['text'])


if __name__ == '__main__':
    main()
