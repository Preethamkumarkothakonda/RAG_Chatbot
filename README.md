# AI Customer Support Copilot (Agentic RAG System)

## Overview

AI Customer Support Copilot is an Agentic Retrieval-Augmented Generation (RAG) system designed to provide reliable, document-grounded customer support responses using semantic search, vector databases, LangChain, LangGraph, and Gemini 2.5 Flash.

The system processes enterprise documents, retrieves the most relevant information using vector similarity search, validates retrieval quality, and generates grounded responses while minimizing hallucinations through retrieval-aware prompting and workflow orchestration.

---

## Key Features

* Multi-PDF Knowledge Base
* PDF Text Extraction
* Intelligent Chunking
* Semantic Search
* Vector Embeddings
* ChromaDB Vector Storage
* Source-Aware Retrieval
* Gemini 2.5 Flash Integration
* LangChain Retrievers
* LCEL Runnable Chains
* LangGraph Workflow Orchestration
* Hallucination Reduction Mechanisms
* Modular Agent Architecture

---

## Architecture

```text
                           User Query
                                │
                                ▼
                     LangGraph Workflow
                                │
                ┌───────────────┴───────────────┐
                │                               │
                ▼                               ▼
         Retrieve Context             Validate Context
                │                               │
                └───────────────┬───────────────┘
                                ▼
                      Generate Response
                                │
                                ▼
                       Gemini 2.5 Flash
                                │
                                ▼
                         Final Answer
```

---

## System Workflow

```text
PDF Documents
      │
      ▼
Document Loader
      │
      ▼
Text Chunking
      │
      ▼
Embedding Generation
      │
      ▼
ChromaDB Vector Store
      │
      ▼
Retriever
      │
      ▼
Relevant Chunks
      │
      ▼
Prompt Construction
      │
      ▼
Gemini 2.5 Flash
      │
      ▼
Grounded Response
```

---

## Tech Stack

### AI & LLM

* Gemini 2.5 Flash
* LangChain
* LangGraph

### Retrieval

* ChromaDB
* Sentence Transformers
* Semantic Search
* Vector Similarity Search

### Document Processing

* PyPDF

### Backend

* Python
* FastAPI (Planned)

### Future Integrations

* WhatsApp Business API
* CRM Integration
* Call Analytics
* Lead Scoring Engine

---

## Project Structure

```text
backend/
│
├── data/
│   ├── refundrules.pdf
│   ├── faq.pdf
│   ├── pricing.pdf
│   └── product_catalog.pdf
│
├── rag/
│   ├── pdf_loader.py
│   ├── load_all_pdfs.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── prompts.py
│   ├── chain.py
│   └── graph.py
│
├── chroma_db/
│
├── index_all_documents.py
├── chat_rag.py
└── .env
```

---

## How It Works

### 1. Document Ingestion

PDF documents are uploaded and converted into raw text.

```text
PDF
↓
Text Extraction
```

---

### 2. Chunking

Documents are split into overlapping chunks for better retrieval quality.

```text
Document
↓
Chunk 1
Chunk 2
Chunk 3
...
```

---

### 3. Embedding Generation

Each chunk is transformed into a dense vector representation.

```text
Chunk
↓
Embedding Vector
```

---

### 4. Vector Storage

Embeddings and metadata are stored in ChromaDB.

```text
Embedding
↓
ChromaDB
```

---

### 5. Semantic Retrieval

User queries are embedded and matched against stored vectors.

```text
Question
↓
Embedding
↓
Similarity Search
↓
Top Relevant Chunks
```

---

### 6. Context Validation

Retrieved context is evaluated before generation.

```text
Retrieved Context
↓
Relevance Check
↓
Valid Context
```

---

### 7. Response Generation

Gemini generates answers only from retrieved evidence.

```text
Context
+
Question
↓
Gemini 2.5 Flash
↓
Answer
```

---

## Hallucination Reduction Strategy

The system incorporates multiple safeguards:

### Retrieval Grounding

Responses are generated only from retrieved context.

### Similarity Filtering

Low-relevance retrievals are filtered before generation.

### Context Validation

LangGraph validation nodes verify retrieval quality.

### Deterministic Generation

Low-temperature generation improves consistency.

### Source Attribution

Responses can be traced back to originating documents.

---

## Example Query

### User

```text
What are the refund rules for e-tickets?
```

### Retrieved Sources

```text
refundrules.pdf
```

### Response

```text
For normal users, e-tickets cannot be cancelled after chart preparation.
Users are required to submit an online TDR request as per the refund rules.
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/ai-customer-support-copilot.git

cd ai-customer-support-copilot
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

Linux / Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file.

```env
GEMINI_API_KEY=YOUR_API_KEY
```

---

## Index Documents

```bash
python index_all_documents.py
```

---

## Run Application

```bash
python chat_rag.py
```

---

## Current Capabilities

* Multi-PDF Retrieval
* Semantic Search
* Vector Database Integration
* Source Attribution
* Context-Aware Responses
* Hallucination Reduction
* LangChain Components
* Agentic Workflow Design

---

## Roadmap

### Phase 1 — Completed

* PDF Ingestion
* Chunking
* Embeddings
* ChromaDB
* Semantic Search
* Multi-PDF Support
* Gemini Integration

### Phase 2 — In Progress

* LangChain Retrievers
* LCEL Runnable Chains
* Prompt Optimization
* Context Validation

### Phase 3 — Planned

* LangGraph State Machine
* Multi-Step Reasoning
* Workflow Orchestration
* Evaluation Pipeline

### Phase 4 — Planned

* Support Agent
* Sales Agent
* FAQ Agent
* Escalation Agent

### Phase 5 — Planned

* WhatsApp Customer Support Agent
* CRM Integration
* Lead Qualification
* Call Recording Analysis
* Sales Intelligence Dashboard

---

## Skills Demonstrated

* Retrieval-Augmented Generation (RAG)
* Agentic AI Systems
* LangChain
* LangGraph
* Vector Databases
* Semantic Search
* Prompt Engineering
* LLM Application Development
* Hallucination Mitigation
* AI Workflow Design
* Information Retrieval
* Python Development

---

## Author

**Preetham Kumar Kothakonda**

B.Tech, Electronics & Instrumentation Engineering
National Institute of Technology Rourkela

Interests:
Applied AI • Agentic AI • Generative AI • Retrieval Systems • AI Engineering
