import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

st.set_page_config(page_title="RAG Chatbot", page_icon="📄")
st.title("📄 RAG Document Chatbot")
st.write("Upload a PDF, then ask questions about it.")

@st.cache_resource 
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_embedder()

client = Groq(api_key=st.secrets["GROQ_API_KEY"])

def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text = text + page.extract_text() or ""
    return text

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    i=0
    while i < len(words):
        chunk = "".join(words[i : i+chunk_size])
        chunks.append(chunk)
        i = i + chunk_size - overlap
    return chunks

def build_index(chunks):
    embeddings = model.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings

def retrieve(question, chunks, index, k=3):
    q_vec = model.encode([question])
    q_vector = np.array(q_vec, dtype="float32")
    faiss.normalize_L2(q_vec)
    _, indices = index.search(q_vec,k)
    return [chunks[i] for i in indices[0]]

#UI

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with st.spinner("Reading and indexing your PDF..."):
        text = extract_text(uploaded_file)
        chunks = chunk_text(text)
        index, _ = build_index(chunks)
    st.success(f"Ready! Indexed {len(chunks)} chunks from your PDF.")

    question = st.text_input("Ask a question about your document:")

    if question:
        with st.spinner("Thinking..."):
            context_chunks = retrieve(question, chunks, index)
            context = "\n\n---\n\n".join(context_chunks)

            prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}
"""
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
            )
            answer = response.choices[0].message.content

        st.markdown("### Answer")
        st.write(answer)

        with st.expander("📎 Sources (chunks retrieved)"):
            for i, chunk in enumerate(context_chunks):
                st.markdown(f"**Chunk {i+1}:**")
                st.write(chunk)



