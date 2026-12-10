# NidusLab Intelligent PDF Chatbot

An evidence-grounded PDF question-answering system developed for the NidusLab AI Software Engineer Intern assessment.

The application uses Retrieval-Augmented Generation (RAG) to answer questions from the reference textbook, `Machine_Learning_Essentials.pdf`, with page-level source citations.

## Project Objective

The objective is to build a chatbot that can retrieve and understand multiple forms of PDF content instead of relying only on ordinary text extraction or the general knowledge of a language model.

The system supports text, structured tables, visual figure descriptions, mathematical formulas, and worked examples.

## Key Features

- PDF text extraction with page and section metadata
- Structured table extraction preserving rows and columns
- Figure extraction and searchable visual descriptions
- Formula and worked-example extraction
- Section-aware document chunking
- Semantic retrieval using sentence embeddings
- FAISS vector indexing
- TF-IDF lexical retrieval
- Weighted reciprocal rank fusion
- Calibrated retrieval rejection gate
- Gemini-based answer generation
- Second-pass evidence verification
- Deterministic Python calculation engine
- Page-level citations
- Out-of-book question rejection
- FastAPI REST API
- Responsive web chat interface

## Reference Document

The application is designed specifically for Machine Learning Essentials.

| Content | Count |
|---|---:|
| PDF pages | 48 |
| Chapters | 9 |
| Tables | 15 |
| Figures | 18 |
| Extracted formula records | 18 |
| Extracted worked examples | 10 |
| Indexed chunks | 203 |

The supplied textbook is required to reproduce the extraction and indexing pipeline.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11.9 |
| Backend | FastAPI |
| API server | Uvicorn |
| PDF processing | PyMuPDF, pdfplumber |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Embedding dimension | 384 |
| Vector index | FAISS IndexFlatIP |
| Lexical retrieval | TF-IDF |
| Hybrid ranking | Weighted RRF |
| Language model | Gemini 3.5 Flash Lite |
| Calculation engine | Python |
| Frontend | HTML, CSS, JavaScript |
| Automated testing | unittest |

## System Architecture

```mermaid
flowchart TD
    A[Reference PDF] --> B[Content Extraction]
    B --> C[Text]
    B --> D[Tables]
    B --> E[Figure Descriptions]
    B --> F[Formulas and Worked Examples]
    C --> G[Unified Metadata]
    D --> G
    E --> G
    F --> G
    G --> H[Document Chunks]
    H --> I[Embedding Generation]
    I --> J[FAISS Index]
    H --> K[TF-IDF Retrieval]
    Q[User Question] --> L[Hybrid Retrieval]
    J --> L
    K --> L
    L --> M{Retrieval Gate}
    M -->|Rejected| N[Refusal with Empty Sources]
    M -->|Accepted| O[Gemini Answer Generation]
    O --> P{Answer Type}
    P -->|Calculation| R[Python Calculation Engine]
    P -->|Ordinary Answer| S[Evidence Verification]
    P -->|Insufficient Evidence| N
    S -->|Supported| T[Answer and Citations]
    S -->|Unsupported or Uncertain| N
    R --> T
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for implementation details.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AfnanBinIslamNahin/niduslab-intelligent-pdf-chatbot.git
cd niduslab-intelligent-pdf-chatbot
```

### 2. Create a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it using:

```powershell
.venv\Scripts\activate
```

The original development environment was macOS with Python 3.11.9.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and configure:

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=gemini-3.5-flash-lite
PDF_PATH=data/raw/Machine_Learning_Essentials.pdf
APP_HOST=127.0.0.1
APP_PORT=8000
```

A valid Gemini API key and access to the configured model are required.

Never commit the actual `.env` file or API key.

### 5. Add the reference PDF

Place the supplied textbook at:

```text
data/raw/Machine_Learning_Essentials.pdf
```

The reference PDF and generated indexing artifacts are excluded from Git.

### 6. Build the document processing pipeline

Run the following commands in order:

```bash
python -m scripts.analyze_pdf
python -m scripts.extract_text
python -m scripts.extract_tables
python -m scripts.extract_figures
python -m scripts.describe_figures
python -m scripts.extract_formulas
python -m scripts.build_metadata
python -m scripts.build_chunks
python -m scripts.generate_embeddings
python -m scripts.build_faiss_index
```

The embedding model may require an internet connection during its first download.

### 7. Start the application

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Application URLs

| Interface | URL |
|---|---|
| Root API | http://127.0.0.1:8000/ |
| Web chatbot | http://127.0.0.1:8000/ui |
| Swagger documentation | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/health |

## API Usage

### POST /ask

Request:

```json
{
  "question": "Which algorithms are slow to scale to big data?"
}
```

Example response:

```json
{
  "answer": "The algorithms that are slow to scale to big data are k-nearest neighbours and kernel SVM.",
  "sources": [
    {
      "section": "A.1 Algorithm Selection Guide",
      "page": 47,
      "type": "table",
      "label": "Table A.1.1"
    }
  ]
}
```

Using curl:

```bash
curl -X POST http://127.0.0.1:8000/ask \
-H "Content-Type: application/json" \
-d '{"question":"Which algorithms are slow to scale to big data?"}'
```

Source pages refer to the physical PDF page numbers, not the printed textbook page numbers.

## Mathematical Reasoning

The language model identifies the relevant formula and numerical inputs. Supported calculations are then executed using the Python calculation engine.

For example:

Question: Calculate the price of a 90 square metre house that is 10 years old.

Calculation:

```text
Price = 40 + 2.1 * 90 - 1.5 * 10
      = 214 thousand dollars

Predicted price = $214,000
```

Source: PDF page 16, Section 3.2.

## Hallucination Prevention

The system uses multiple safeguards:

1. Retrieval of relevant textbook evidence.
2. A calibrated dense similarity rejection gate.
3. Instructions restricting Gemini to retrieved evidence.
4. Validation of evidence identifiers.
5. Second-pass verification of ordinary factual answers.
6. Refusal when supporting evidence is insufficient.
7. Formula-specific validation for numerical calculations.

The current dense retrieval threshold is 0.6825714111328125.

This threshold is a similarity cutoff, not an answer confidence probability.

## Out-of-Book Questions

When sufficient supporting information is unavailable, the chatbot returns:

```json
{
  "answer": "I could not find enough information in the reference book to answer this question.",
  "sources": []
}
```

## Error Handling

| Condition | HTTP status |
|---|---:|
| Successful request or evidence-based refusal | 200 |
| Invalid or empty question | 422 |
| LLM service failure | 502 |
| Missing resource or connection failure | 503 |
| TimeoutError | 504 |
| Unexpected internal error | 500 |

The health endpoint indicates application availability; it is not a comprehensive dependency readiness check.

## Evaluation Results

### Automated tests

61 of 61 automated tests passed.

### Retrieval benchmark

The benchmark contains 30 queries, including 20 answerable and 10 unanswerable queries.

| Metric | Result |
|---|---:|
| Top-1 source hit rate | 80.00% |
| Recall@3 | 100.00% |
| Recall@6 | 100.00% |
| MRR@3 | 90.00% |
| NDCG@3 | 92.62% |
| Retrieval gate accuracy | 100.00% |
| Retrieval gate F1-score | 100.00% |

The results measure retrieval and answerability classification on a small development benchmark. They do not establish 100% final-answer accuracy.

See [TEST_REPORT.md](TEST_REPORT.md) for evaluation details and observed failures.

### End-to-end evaluation

| Metric | Result |
|---|---:|
| Baseline answer accuracy | 95% (19/20) |
| Post-fix answer accuracy | 100% (20/20) |
| Automated tests | 61/61 |
| Valid API responses | 20/20 |
| Outside-book rejection | 4/4 |
| Average post-fix response time | 13.152 seconds |

The baseline calculation failure was corrected using a
three-input classification metrics operation.

The same 20-question evaluation was repeated successfully.
This is a post-fix regression result, not an estimate
of accuracy on unseen questions.

Both evaluations are preserved in TEST_REPORT.md.

## Run Tests

```bash
python -m unittest discover -v
python -m scripts.calibrate_retrieval
python -m scripts.evaluate_retrieval_benchmark
```

## Project Structure

```text
niduslab-intelligent-pdf-chatbot/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── retriever.py
│   ├── answer_generator.py
│   ├── retrieval_gate.py
│   └── calculator.py
├── scripts/
├── tests/
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── data/
│   ├── raw/
│   ├── extracted/
│   ├── figures/
│   ├── tables/
│   └── processed/
├── vector_db/
├── requirements.txt
├── .env.example
├── README.md
├── ARCHITECTURE.md
├── TEST_REPORT.md
└── AI_USAGE.md
```

## Design Decisions

- Tables are stored as structured records rather than flattened text.
- Vector figures are rendered from PDF regions and represented by saved, AI-assisted visual descriptions.
- Formulas and worked examples retain their own metadata and content boundaries.
- Semantic and lexical retrieval are combined to improve source discovery.
- Numerical calculations are performed using supported Python operations rather than trusting LLM arithmetic.
- A simple browser interface is used without adding a separate frontend framework.

## Known Limitations

- The extraction layouts and figure descriptions are specific to the supplied textbook.
- Arbitrary PDF uploads and multi-document retrieval are not implemented.
- Figure descriptions may omit subtle visual information.
- The calculator supports a defined set of operations rather than arbitrary mathematical reasoning.
- Retrieval thresholds may reject valid questions or accept irrelevant evidence.
- Evidence verification reduces but cannot eliminate hallucinations.
- Gemini availability, rate limits and internet access affect runtime behaviour.
- The evaluation datasets are small and manually constructed.
- Browser conversation history is temporary; each API question is processed independently.

## AI Usage

AI-assisted development was used and is disclosed in [AI_USAGE.md](AI_USAGE.md).

## Assessment

NidusLab AI Software Engineer Intern Assessment, December 2026.
