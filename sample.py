# =====================================================
# COMPLETE RAG SYSTEM (GPU SAFE)
# =====================================================

# ----------- FORCE CPU ------------
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
torch.cuda.is_available = lambda: False

# ----------- IMPORTS ------------
import numpy as np
import pickle
import faiss
import pdfplumber
import fitz  # pymupdf
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# =====================================================
# 1. CONFIGURE GROQ
# =====================================================

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


# =====================================================
# 2. PDF TEXT EXTRACTION (pdfplumber + pymupdf fallback)
# =====================================================

def extract_text_from_pdf(pdf_path):
    try:
        full_text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    full_text += text + "\n"
        return full_text
    except Exception:
        doc = fitz.open(pdf_path)
        return "\n".join(page.get_text() for page in doc)


# =====================================================
# 3. CHUNKING WITH OVERLAP
# =====================================================

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


# =====================================================
# 4. LOAD EMBEDDING MODEL (CPU ONLY) - all-MiniLM
# =====================================================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


# =====================================================
# 5. BUILD FAISS INDEX
# =====================================================

def build_faiss_index(chunks):
    vectors = embedding_model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(np.array(vectors, dtype="float32"))
    return index, vectors


def save_index(index, chunks, path="faiss_index"):
    faiss.write_index(index, f"{path}.index")
    with open(f"{path}.chunks", "wb") as f:
        pickle.dump(chunks, f)


def load_index(path="faiss_index"):
    index = faiss.read_index(f"{path}.index")
    with open(f"{path}.chunks", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


# =====================================================
# 6. HYBRID SEARCH (FAISS semantic + BM25 keyword)
# =====================================================

def hybrid_search(query, index, chunks, top_k=5):
    # Semantic search
    vec = embedding_model.encode([query], convert_to_numpy=True)
    _, indices = index.search(np.array(vec, dtype="float32"), top_k)
    semantic_results = [chunks[i] for i in indices[0] if i < len(chunks)]

    # BM25 keyword search
    bm25 = BM25Okapi([c.split() for c in chunks])
    scores = bm25.get_scores(query.split())
    bm25_results = [chunks[i] for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]]

    # Merge and deduplicate
    seen = set()
    merged = []
    for chunk in semantic_results + bm25_results:
        if chunk not in seen:
            seen.add(chunk)
            merged.append(chunk)
    return merged[:top_k]


# =====================================================
# 7. GENERATE ANSWER USING GROQ
# =====================================================

def answer_question(query, index, chunks):
    context_chunks = hybrid_search(query, index, chunks)
    context = "\n".join(context_chunks)

    prompt = f"""You are a resume assistant.

Answer ONLY using the resume content below.
If the answer is not found in the resume, reply exactly:
"Not mentioned in the resume."

Resume:
{context}

Question:
{query}

Answer:
"""
    response = groq_client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


# =====================================================
# 8. MAIN EXECUTION
# =====================================================

if __name__ == "__main__":
    pdf_path = input("Enter path to your resume PDF: ").strip()

    if os.path.exists("faiss_index.index"):
        print("Loading existing index...")
        index, chunks = load_index()
    else:
        print("📄 Extracting text from resume...")
        resume_text = extract_text_from_pdf(pdf_path)

        print("✂️ Chunking text with overlap...")
        chunks = chunk_text(resume_text)

        print("🧠 Generating embeddings & building FAISS index...")
        index, _ = build_faiss_index(chunks)
        save_index(index, chunks)

    print("\n✅ RAG System Ready!")
    print("Type 'exit' to stop.\n")

    while True:
        query = input("Ask about the resume: ")
        if query.lower() == "exit":
            break

        answer = answer_question(query, index, chunks)
        print(f"\n💬 Answer:\n{answer}\n")
        print("-----------------------------------------\n")
