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
import fitz
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from groq import Groq
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template

load_dotenv()

app = Flask(__name__)
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

INDEX_PATH = "faiss_index"
index, chunks = None, []


# =====================================================
# CORE FUNCTIONS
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

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks

def build_faiss_index(chunks):
    vectors = embedding_model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    idx = faiss.IndexFlatL2(vectors.shape[1])
    idx.add(np.array(vectors, dtype="float32"))
    return idx

def save_index(idx, chunks):
    faiss.write_index(idx, f"{INDEX_PATH}.index")
    with open(f"{INDEX_PATH}.chunks", "wb") as f:
        pickle.dump(chunks, f)

def load_index():
    idx = faiss.read_index(f"{INDEX_PATH}.index")
    with open(f"{INDEX_PATH}.chunks", "rb") as f:
        c = pickle.load(f)
    return idx, c

def hybrid_search(query, idx, chunks, top_k=5):
    vec = embedding_model.encode([query], convert_to_numpy=True)
    _, indices = idx.search(np.array(vec, dtype="float32"), top_k)
    semantic_results = [chunks[i] for i in indices[0] if i < len(chunks)]

    bm25 = BM25Okapi([c.split() for c in chunks])
    scores = bm25.get_scores(query.split())
    bm25_results = [chunks[i] for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]]

    seen = set()
    merged = []
    for chunk in semantic_results + bm25_results:
        if chunk not in seen:
            seen.add(chunk)
            merged.append(chunk)
    return merged[:top_k]

def answer_question(query, idx, chunks):
    context = "\n".join(hybrid_search(query, idx, chunks))
    prompt = f"""You are a resume assistant.
Answer ONLY using the resume content below.
If the answer is not found, reply: "Not mentioned in the resume."

Resume:
{context}

Question: {query}
Answer:"""
    response = groq_client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


# =====================================================
# ROUTES
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    global index, chunks
    if "pdf" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["pdf"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Only PDF files allowed"}), 400

    path = os.path.join("uploads", file.filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(path)

    text = extract_text_from_pdf(path)
    chunks = chunk_text(text)
    index = build_faiss_index(chunks)
    save_index(index, chunks)

    return jsonify({"message": f"✅ PDF processed: {len(chunks)} chunks indexed."})

@app.route("/ask", methods=["POST"])
def ask():
    global index, chunks
    if index is None:
        if os.path.exists(f"{INDEX_PATH}.index"):
            index, chunks = load_index()
        else:
            return jsonify({"error": "Please upload a PDF first."}), 400

    query = request.json.get("question", "").strip()
    if not query:
        return jsonify({"error": "Empty question"}), 400

    answer = answer_question(query, index, chunks)
    return jsonify({"answer": answer})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
