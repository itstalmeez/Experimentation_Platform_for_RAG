# RAGScope — Interactive RAG Learning & Debugging Studio

A portfolio-oriented educational RAG interface for students. This starter includes a polished interactive frontend in Demo Mode and a FastAPI backend for real document ingestion, chunking, embeddings, vector/BM25/hybrid retrieval, and grounded answers.

## Requirements
- Node.js 18+ and npm
- Python 3.10–3.12 recommended
- Internet for first download of the sentence-transformer model
- Optional OpenAI-compatible LLM API key (otherwise an extractive evidence response is used)

## Run the frontend (quick interface preview)
```bash
cd frontend
npm install
npm run dev
```
Open the localhost URL Vite prints. The interface works in Demo Mode without the backend.

## Run the backend (real RAG)
In a second terminal:
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Then click **Connect backend** in the frontend. API docs: http://127.0.0.1:8000/docs

**Linux path warning:** Extract to `~/RAGScope`, not inside a directory containing `&` or other shell-special characters. This avoids broken virtual-environment launcher paths.

## Optional LLM
Edit `backend/.env`:
```env
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your_key
LLM_MODEL=gpt-4o-mini
```
Never place API keys in frontend code or commit `.env`.

## Features
- Dashboard and knowledge-source workspace
- Upload PDF, TXT and Markdown to backend
- Chunking Lab with adjustable chunk size/overlap and preview
- Embedding concept explorer (illustrative similarity in demo mode)
- Vector, BM25 and hybrid retrieval in backend
- RAG workbench with retrieved evidence and answer
- Pipeline visualizer and failure-diagnosis checklist
- Experiment configuration and evaluation metric explanations

## Important limitations
This is an educational MVP, not a production multi-tenant service. Demo-mode scores and sample documents are illustrative. Backend documents are stored locally; no authentication, cloud storage, or rate limiting is included. Vector similarity and BM25 scores are not directly comparable. Evaluation metrics require a labelled benchmark; the Experiments page currently explains metrics and captures configuration rather than claiming measured benchmark results. Uploaded documents are untrusted data and must never override system instructions.

## Suggested next upgrades
Cross-encoder reranking, labelled benchmark dataset, Precision@K/Recall@K/MRR computation, faithfulness evaluation, experiment persistence, streaming responses, authentication and deployment hardening.
