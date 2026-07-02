# 📄 RAG Document Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Streamlit. Upload a PDF and ask questions about it — answers are grounded in the document, and the retrieved source chunks are shown for transparency.

## How it works

1. **Extract** — `pypdf` pulls text from the uploaded PDF
2. **Chunk** — text is split into ~500-word chunks with 50-word overlap
3. **Embed** — chunks are embedded with `sentence-transformers` (`all-MiniLM-L6-v2`)
4. **Index** — embeddings go into a FAISS index (normalized inner product ≈ cosine similarity)
5. **Retrieve** — the top-3 most relevant chunks are fetched for each question
6. **Generate** — Llama 3.1 8B (via the Groq API) answers using only the retrieved context

## Stack

Python · Streamlit · pypdf · sentence-transformers · FAISS · Groq (Llama 3.1)

## Run locally

```bash
pip install -r requirements.txt

# add your Groq key to .streamlit/secrets.toml:
# GROQ_API_KEY = "..."

streamlit run app.py
```

## Features

- Answers grounded strictly in the document — the model is instructed to say "I don't know" when the answer isn't in the retrieved context
- 📎 Source-chunk expander so you can verify where each answer came from
- Cached embedding model (`st.cache_resource`) for fast reloads
