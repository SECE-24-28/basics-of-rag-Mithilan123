# Resume RAG Assistant

A Retrieval-Augmented Generation (RAG) system that lets you upload a resume PDF and ask questions about it using a simple web interface.

## Architecture

```
PDF Upload
  ↓
PDF Extraction (pdfplumber + pymupdf fallback)
  ↓
Text Chunking (chunk size: 500, overlap: 100)
  ↓
Embeddings (HuggingFace all-MiniLM-L6-v2, CPU)
  ↓
Vector Database (FAISS)
  ↓
Hybrid Search (FAISS semantic + BM25 keyword)
  ↓
LLM (Groq - llama3-8b-8192)
  ↓
Answer
```

## Project Structure

```
rag 2/
├── app.py              # Flask backend + RAG pipeline
├── sample.py           # Terminal-based version
├── templates/
│   └── index.html      # Frontend UI
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install flask pdfplumber pymupdf sentence-transformers faiss-cpu groq rank-bm25 python-dotenv torch
```

### 2. Configure API key

Add to your `.env` file in the `internship/` root:

```
GROQ_API_KEY=your-groq-api-key-here
```

Get your free Groq API key from [https://console.groq.com](https://console.groq.com)

## Usage

### Web Interface

```bash
python app.py
```

Open [http://127.0.0.1:5001](http://127.0.0.1:5001) in your browser.

1. Upload a resume PDF using the upload button
2. Wait for the status bar to confirm indexing
3. Ask questions about the resume in the chat

### Terminal Version

```bash
python sample.py
```

Enter the path to your PDF when prompted, then ask questions.

## Features

- **Dual PDF extraction** — pdfplumber with pymupdf as fallback
- **Hybrid search** — combines FAISS semantic search and BM25 keyword search for better retrieval
- **Persistent index** — FAISS index is saved after first upload, reloaded on restart
- **CPU only** — runs without a GPU
- **Fast inference** — Groq's optimized LLM API

## Notes

- Only PDF files are supported for upload
- The index is saved as `faiss_index.index` and `faiss_index.chunks` in the `rag 2/` folder
- Delete those files to re-index a new PDF
