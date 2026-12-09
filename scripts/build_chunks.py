"""Build section-aware retrieval chunks from Step 09 metadata."""
import json
import re
from collections import Counter, defaultdict

from app.config import PROCESSED_DIR

MAX_WORDS = 120
OVERLAP_WORDS = 25
MIN_BOUNDARY_WORDS = 85
STRUCTURED_KINDS = {"table", "figure", "formula", "worked_example"}


def prose_windows(text):
    """Return overlapping text spans without changing source characters."""
    words = list(re.finditer(r"\S+", text))
    start = 0
    while start < len(words):
        end = min(start + MAX_WORDS, len(words))
        if end < len(words):
            # Prefer a paragraph or sentence boundary near the window end.
            candidates = []
            for i in range(start + MIN_BOUNDARY_WORDS, end + 1):
                gap = text[words[i - 1].end():words[i].start()]
                last = words[i - 1].group()
                if re.search(r"\n\s*\n", gap) or last.endswith((".", "?", "!")):
                    candidates.append(i)
            if candidates:
                end = candidates[-1]
        left = 0 if start == 0 else words[start].start()
        right = len(text) if end == len(words) else words[end - 1].end()
        yield left, right, start, end
        if end == len(words):
            break
        start = end - OVERLAP_WORDS


def chunk_records(records):
    chunks = []
    seen = set()
    for record in records:
        parent_id = record["id"]
        if parent_id in seen:
            raise ValueError(f"Duplicate record: {parent_id}")
        seen.add(parent_id)
        if not record["indexable"]:
            continue
        text = record["text"]
        if not text.strip():
            raise ValueError(f"Empty record: {parent_id}")
        kind = record["kind"]
        if kind == "prose":
            windows = list(prose_windows(text))
        elif kind in STRUCTURED_KINDS:
            windows = [(0, len(text), 0, len(text.split()))]
        else:
            raise ValueError(f"Unknown content kind: {kind}")

        for i, (left, right, start, end) in enumerate(windows, 1):
            chunk_text = text[left:right]
            # Preserve citation fields and structured evidence from Step 09.
            chunk = dict(record)
            chunk.update({
                "id": f"{parent_id}_c{i:03d}",
                "parent_id": parent_id,
                "chunk_index": i,
                "parent_chunk_count": len(windows),
                "text": chunk_text,
                "word_count": end - start,
                "char_start": left,
                "char_end": right,
                "word_start": start,
                "word_end": end,
                "embedding_text": (
                    f"Section: {record['section']}\n"
                    + (f"{record['label']}\n" if record.get("label") else "")
                    + chunk_text
                ),
            })
            # The coordinates remain at the parent-record level.
            if "source_bboxes" in chunk:
                chunk["bbox_scope"] = "parent_record"
            chunks.append(chunk)
    validate_chunks(records, chunks)
    return chunks


def validate_chunks(records, chunks):
    parents = {r["id"]: r for r in records if r["indexable"]}
    grouped = defaultdict(list)
    ids = set()
    for chunk in chunks:
        if chunk["id"] in ids:
            raise ValueError("Duplicate chunk ID")
        ids.add(chunk["id"])
        parent = parents[chunk["parent_id"]]
        for field in ("page", "section", "label", "type", "kind", "source_pdf"):
            if chunk[field] != parent[field]:
                raise ValueError(f"Source metadata changed: {chunk['id']}")
        if not chunk["text"].strip() or not chunk["embedding_text"].strip():
            raise ValueError("Empty chunk")
        if chunk["text"] != parent["text"][chunk["char_start"]:chunk["char_end"]]:
            raise ValueError("Source text changed")
        grouped[chunk["parent_id"]].append(chunk)
    if set(grouped) != set(parents):
        raise ValueError("Missing indexable parent")
    for parent_id, group in grouped.items():
        parent = parents[parent_id]
        group.sort(key=lambda c: c["chunk_index"])
        if parent["kind"] != "prose":
            if len(group) != 1 or group[0]["text"] != parent["text"]:
                raise ValueError("Structured record was split")
            continue
        words = parent["text"].split()
        covered = set()
        for i, c in enumerate(group):
            if c["word_count"] > MAX_WORDS:
                raise ValueError("Oversized prose chunk")
            if c["text"].split() != words[c["word_start"]:c["word_end"]]:
                raise ValueError("Prose word span changed")
            if i and group[i - 1]["word_end"] - c["word_start"] != OVERLAP_WORDS:
                raise ValueError("Incorrect chunk overlap")
            covered.update(range(c["word_start"], c["word_end"]))
        if covered != set(range(len(words))):
            raise ValueError("Prose words missing")


def build_chunks():
    source = PROCESSED_DIR / "unified_metadata.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    records = data["records"]
    chunks = chunk_records(records)
    counts = dict(Counter(c["kind"] for c in chunks))
    result = {
        "pdf_name": data["pdf_name"],
        "total_records": len(records),
        "indexable_records": sum(r["indexable"] for r in records),
        "total_chunks": len(chunks),
        "counts": counts,
        "chunking": {"max_prose_words": MAX_WORDS, "overlap_words": OVERLAP_WORDS,
                     "structured_records": "preserved_whole"},
        "chunks": chunks,
    }
    output = PROCESSED_DIR / "chunks.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 60)
    print("NIDUSLAB - INTELLIGENT CHUNKING")
    print("=" * 60)
    print("Input Records:", len(records))
    print("Indexable Records:", result["indexable_records"])
    print("Excluded Records:", len(records) - result["indexable_records"])
    for kind, count in counts.items():
        print(f"{kind}: {count}")
    print("Total Chunks:", len(chunks))
    print("Longest Chunk (words):", max(c["word_count"] for c in chunks))
    print("Chunk Validation: PASS")
    print("Output:", output)


if __name__ == "__main__":
    build_chunks()
