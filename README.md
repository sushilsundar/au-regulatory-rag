# AU Regulatory Q&A — Advanced RAG Capstone

A Retrieval-Augmented Generation system that answers questions about Australian financial regulation, grounded in official ASIC, APRA, and RBA documents with citations to the source page.

**Status:** In progress 

## Why this exists

Plain LLMs hallucinate, can't cite sources, and have a training cutoff. For compliance and regulatory questions, that's unacceptable. This system retrieves authoritative passages from public AU regulator PDFs and grounds the LLM's answer in them, with links back to the source.

## Stack

- **Embeddings:** `BAAI/bge-small-en-v1.5` (local, free)
- **Retrieval:** Hybrid — BM25 + dense vectors, fused via Reciprocal Rank Fusion
- **Reranker:** `BAAI/bge-reranker-base` cross-encoder
- **Vector store:** ChromaDB (local)
- **LLM:** Gemini Flash (free tier)
- **Evaluation:** RAGAS
- **UI:** Streamlit

## Project structure

au-regulatory-rag/
├── data/raw/        # ASIC/APRA/RBA PDFs 
├── src/             # Python source code
├── notebooks/       # Exploratory notebooks
├── tests/           # Unit tests
├── reports/         # Evaluation results
├── requirements.txt # Python dependencies
└── README.md

## Author

Sushil Sundar