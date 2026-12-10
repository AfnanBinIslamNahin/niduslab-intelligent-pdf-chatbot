# System Architecture

## 1. Overview

The application follows a retrieval-augmented generation architecture designed for a single reference textbook.

It has two major pipelines:

- Offline document preparation and indexing
- Online question retrieval, reasoning and answer generation

## 2. Offline Document Processing

```mermaid
flowchart TD
    A[48-page Reference PDF] --> B[PDF Analysis]
    B --> C[Text Extraction]
    B --> D[Structured Table Extraction]
    B --> E[Figure Rendering]
    B --> F[Formula and Example Extraction]
    E --> G[Saved Figure Descriptions]
    C --> H[Unified Metadata]
    D --> H
    F --> H
    G --> H
    H --> I[Content-aware Chunking]
    I --> J[Embedding Generation]
    J --> K[FAISS Index and Metadata]
```

### Text extraction

PyMuPDF extracts textual content and page-level blocks. Section metadata connects each record to its original location.

### Table extraction

The table extractor preserves row and column relationships using document-specific layout boundaries. Tables are represented as structured records and searchable Markdown.

### Figure extraction

The textbook contains vector drawings rather than ordinary embedded images.

Figure regions are rendered as images. Saved AI-assisted descriptions, captions and extracted labels make visual information searchable without requiring a vision model at runtime.

### Formula extraction

Formula records contain mathematical expressions, source evidence and metadata.

Worked examples are retained as complete records so that their numerical inputs and explanations remain associated.

### Chunking

Prose is divided into manageable section-aware chunks.

Tables, figure descriptions, formulas and worked examples are treated as structured content units to preserve their meaning.

The indexed document contains 203 chunks.

### Embeddings

The BAAI/bge-small-en-v1.5 model converts searchable content into normalized 384-dimensional vectors.

The embedding configuration and chunk mapping are retained in index metadata.

### Vector storage

FAISS IndexFlatIP performs exact inner-product search over normalized vectors.

With normalized embeddings, inner-product similarity corresponds to cosine similarity.

## 3. Online Question Answering

```mermaid
flowchart TD
    A[Browser or API Client] --> B[FastAPI POST /ask]
    B --> C[Request Validation]
    C --> D[Query Embedding]
    D --> E[FAISS Dense Retrieval]
    C --> F[TF-IDF Lexical Retrieval]
    E --> G[Weighted Reciprocal Rank Fusion]
    F --> G
    G --> H[Top 6 Evidence Chunks]
    H --> I{Dense Retrieval Gate}
    I -->|Rejected| J[Refusal]
    I -->|Accepted| K[Gemini Generation]
    K --> L{Response Status}
    L -->|Insufficient| J
    L -->|Answered| M[Evidence ID Validation]
    M --> N[Second-pass Verification]
    N -->|Unsupported| J
    N -->|Supported| O[Answer with Citations]
    L -->|Calculation Required| P[Validated Calculation Plan]
    P --> Q[Python Calculator]
    Q --> O
    O --> R[JSON Response]
    J --> R
    R --> S[Web Interface]
```

## 4. Hybrid Retrieval

The system combines two retrieval signals:

- Dense semantic similarity using FAISS.
- Lexical similarity using TF-IDF.

Weighted reciprocal rank fusion combines their rankings.

| Parameter | Value |
|---|---:|
| Dense weight | 0.65 |
| Lexical weight | 0.35 |
| RRF constant | 20 |
| Default top-k | 6 |

The RRF score is a ranking signal, not a probability.

Explicitly requested table or figure labels can receive a metadata-based ranking boost.

FAISS searches run in an isolated subprocess to reduce native-library runtime conflicts observed during macOS development.

## 5. Retrieval Rejection Gate

The deployed gate examines the dense similarity of the highest hybrid-ranked chunk.

Current cutoff:

0.6825714111328125

Questions below this cutoff are refused before calling Gemini.

Lexical scores continue to contribute to hybrid ranking, but lexical thresholding is no longer required for gate acceptance.

The cutoff was selected using calibration data with a maximum calibration false positive rate of 10%.

The threshold is not a calibrated confidence probability.

## 6. Answer Generation and Verification

Gemini receives the question and retrieved evidence chunks.

Structured model responses identify one of three statuses:

- answered
- insufficient
- calculation_required

Evidence identifiers are validated against the retrieved chunks.

For ordinary factual answers, a second model call verifies that material claims are supported by the cited evidence.

Unsupported or uncertain answers fail closed and return a refusal.

This verification is an additional safeguard, not a guarantee of factual correctness.

## 7. Calculation Engine

The calculation pathway uses structured operation names, numerical arguments and source identifiers.

Python validates the plan and executes supported mathematical operations.

Examples include:

- House-price prediction
- Sigmoid
- Gradient descent
- Bayes theorem
- Classification metrics
- Dot products
- Expected value and variance
- Regression error metrics

Unsupported operations, invalid arguments or missing inputs are handled without executing arbitrary model-generated code.

### Classification metrics operations

The calculator supports full classification metrics
using TP, FP, FN and TN.

The classification_prf operation calculates precision,
recall and F1-score using TP, FP and FN without
requiring or inventing a TN value.

## 8. API Contract

POST /ask accepts a JSON object containing a question.

The response contains:

- answer: string
- sources: array

Each source includes:

- section
- page
- type
- label

Page numbers refer to physical PDF pages.

The application preserves the required API contract while exposing the optional browser interface at /ui.

## 9. Frontend

The browser interface uses HTML, CSS and JavaScript.

It sends requests to POST /ask and displays responses, evidence metadata and refusal messages.

The interface supports suggested questions, a loading state, temporary conversation history and clearing the conversation.

No separate frontend server is required.

## 10. Security and Reliability

- API credentials are loaded from environment variables.
- The actual .env file is excluded from Git.
- User input and response structures are validated.
- Unknown evidence identifiers are rejected.
- Index and chunk metadata are checked for consistency.
- Unsupported evidence is refused.
- The calculator uses predefined operations rather than arbitrary code execution.

## 11. Architectural Limitations

This is a single-document assessment implementation.

Document-specific extraction boundaries and saved figure descriptions do not generalize automatically to unrelated PDFs.

The retrieval gate and LLM verifier can make mistakes.

The health endpoint checks application availability but does not independently verify every external dependency.

The browser displays conversation history, but the backend does not implement conversational memory.
