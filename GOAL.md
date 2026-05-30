You already have the key ingredient: an [OpenRouter API key](https://openrouter.ai?utm_source=chatgpt.com).
So let’s build a **real RAG system** end-to-end in phases, with increasing sophistication.

The goal:

> Upload a PDF → chunk it → embed it → store vectors → retrieve relevant chunks → send context to an LLM → answer questions.

We’ll intentionally avoid overengineering initially.

---

# High-Level Architecture

```text
                ┌──────────────┐
                │   PDF File   │
                └──────┬───────┘
                       │
                       ▼
             ┌──────────────────┐
             │ Text Extraction  │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Text Chunking    │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Embedding Model  │
             └────────┬─────────┘
                      │ vectors
                      ▼
             ┌──────────────────┐
             │ Vector Database  │
             └────────┬─────────┘
                      │ similarity search
                      ▼
             ┌──────────────────┐
             │ Retrieved Chunks │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ LLM (OpenRouter) │
             └────────┬─────────┘
                      ▼
                 Final Answer
```

---

# The Stack (Simple + Modern)

## Backend

* Python
* FastAPI

## PDF Parsing

* `pymupdf` (best balance)

  * faster + cleaner than PyPDF2

## Embeddings

Start with:

* `sentence-transformers`
* model:

  * `all-MiniLM-L6-v2`

This runs locally.

Later:

* OpenAI embeddings
* Voyage AI
* Jina
* BGE-large

---

## Vector DB

Start with:

* `FAISS`

Later:

* Chroma
* Qdrant
* Weaviate
* pgvector

---

## LLM

Use OpenRouter.

Good starter models:

* `openai/gpt-4.1-mini`
* `anthropic/claude-3.5-sonnet`
* `deepseek/deepseek-chat`

---

# PHASE PLAN

---

# Phase 1 — Minimal Local RAG

Goal:

> One PDF + ask questions in terminal.

No UI yet.

This is where you grok the fundamentals.

---

# What You Will Build

```bash
python app.py
```

Then:

```text
Ask: what is the main idea of chapter 2?
```

And it answers using the PDF.

---

# Concepts You’ll Learn

## 1. PDF extraction

PDF → raw text

## 2. Chunking

Why LLMs cannot consume entire books.

## 3. Embeddings

Text → vectors

## 4. Similarity search

Question vector compared against document vectors.

## 5. Prompt augmentation

Inject retrieved context into prompt.

This is the heart of RAG.

---

# Recommended Folder Structure

```text
rag-pdf-chat/
│
├── app.py
├── ingest.py
├── query.py
├── requirements.txt
│
├── data/
│   └── sample.pdf
│
├── storage/
│   ├── chunks.pkl
│   └── faiss.index
│
└── utils/
    ├── pdf_loader.py
    ├── chunker.py
    ├── embeddings.py
    ├── vector_store.py
    └── llm.py
```

---

# Phase 1 Implementation Order

---

# Step 1 — PDF Extraction

Install:

```bash
pip install pymupdf
```

Code:

```python
import fitz

doc = fitz.open("sample.pdf")

text = ""

for page in doc:
    text += page.get_text()

print(text[:1000])
```

Goal:

* verify extraction works

---

# Step 2 — Chunking

Why chunk?

Because:

* embeddings work better on smaller text
* retrieval becomes precise
* token limits exist

---

## Simple Chunking Strategy

Start naive:

* chunk size: 500 chars
* overlap: 100 chars

Example:

```python
def chunk_text(text, size=500, overlap=100):
    chunks = []

    start = 0

    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap

    return chunks
```

---

# Step 3 — Embeddings

Install:

```bash
pip install sentence-transformers
```

Code:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(chunks)
```

Now each chunk becomes a vector.

Example:

```text
"The cat sat on mat"
↓
[0.023, -0.992, ...]
```

This is semantic meaning compressed into numbers.

---

# Step 4 — FAISS Vector Search

Install:

```bash
pip install faiss-cpu
```

Code:

```python
import faiss
import numpy as np

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings, dtype=np.float32))
```

Now your chunks are searchable.

---

# Step 5 — Query Pipeline

User asks:

```text
"What does the author say about scaling laws?"
```

Pipeline:

---

## A. Embed Question

```python
query_vector = model.encode([question])
```

---

## B. Similarity Search

```python
distances, indices = index.search(query_vector, k=5)
```

---

## C. Retrieve Relevant Chunks

```python
retrieved_chunks = [chunks[i] for i in indices[0]]
```

---

# Step 6 — LLM Call (OpenRouter)

Install:

```bash
pip install openai
```

OpenRouter is OpenAI-compatible.

Code:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="YOUR_OPENROUTER_KEY"
)

completion = client.chat.completions.create(
    model="openai/gpt-4.1-mini",
    messages=[
        {
            "role": "system",
            "content": "Answer ONLY from provided context."
        },
        {
            "role": "user",
            "content": f"""
Context:
{context}

Question:
{question}
"""
        }
    ]
)

print(completion.choices[0].message.content)
```

---

# Step 7 — Glue Everything Together

Final flow:

```text
PDF
 → chunks
 → embeddings
 → FAISS

Question
 → embedding
 → nearest chunks
 → inject into prompt
 → LLM answer
```

That is RAG.

---

# Phase 2 — Proper Ingestion Pipeline

After Phase 1 works.

---

# Additions

## Better Chunking

Use:

* sentence boundaries
* recursive chunking
* semantic chunking

Libraries:

* LangChain text splitters
* LlamaIndex parsers

---

## Metadata

Store:

```python
{
  "page": 12,
  "source": "paper.pdf",
  "chunk_id": 42
}
```

This enables citations.

---

## Persistent Storage

Save/load:

* embeddings
* chunks
* metadata
* FAISS index

---

## Multi-PDF Support

```text
docs/
 ├── ml.pdf
 ├── physics.pdf
 └── notes.pdf
```

---

# Phase 3 — Production-Grade Retrieval

This is where real RAG begins.

---

# Learn These Concepts

## Dense Retrieval

Current approach.

Semantic vectors.

---

## Sparse Retrieval (BM25)

Keyword retrieval.

Very important.

---

## Hybrid Search

Combine:

* vector similarity
* keyword search

Production systems almost always do this.

---

## Reranking

Huge concept.

Flow:

```text
Retrieve top 20
↓
Rerank to top 5
↓
Send to LLM
```

This dramatically improves accuracy.

Models:

* BGE reranker
* Cohere rerank
* Jina reranker

---

# Phase 4 — Better UX

Build UI.

Options:

## Streamlit (fastest)

```bash
streamlit run app.py
```

## Next.js + FastAPI

More realistic production stack.

---

# Phase 5 — Advanced RAG

After fundamentals are solid.

---

# Learn

## Context compression

## Parent-child retrieval

## Multi-query retrieval

## HyDE retrieval

## Agentic RAG

## Graph RAG

## Recursive retrieval

## Knowledge graphs

## Long-context models

---

# Recommended Build Timeline

---

## Week 1

Build:

* PDF extraction
* chunking
* embeddings
* FAISS retrieval

No UI.

---

## Week 2

Add:

* OpenRouter integration
* citations
* persistence
* multiple PDFs

---

## Week 3

Add:

* hybrid search
* reranking
* evaluation

---

## Week 4

Build:

* UI
* upload flow
* chat history
* streaming responses

---

# Strong Recommendation

Do NOT start with:

* LangChain
* LlamaIndex
* fancy frameworks

Initially.

You’ll hide the important concepts behind abstractions.

Build manually first.

Then frameworks will suddenly make sense.

---

# Suggested First Milestone

Your exact first milestone should be:

```text
Input:
- One PDF

Question:
- "What is this document about?"

Output:
- Correct grounded answer
```

If you achieve this manually:

* you understand RAG fundamentals better than most people using frameworks.

---

# Suggested GitHub Project Name

Since you wanted something clean/professional:

* `papermind`
* `retrieval-engine`
* `contextforge`
* `rag-core`
* `vectorvault`
* `docquery`
* `grounded-gpt`
* `semantic-retriever`
* `pdf-rag-lab`
* `knowledge-retrieval-engine`

Best fit for learning + resume:

# `rag-core`

Simple and serious.
