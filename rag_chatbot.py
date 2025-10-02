import streamlit as st
import pandas as pd
from PyPDF2 import PdfReader
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM
import torch

# ---- STREAMLIT SETUP ----
st.title("📊 Free Hugging Face RAG Chatbot (CSV/PDF Supported)")

# ---- LOAD MODELS ----

# Embedding model (encoder-only)
embed_model_name = "intfloat/e5-small"
embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
embed_model = AutoModel.from_pretrained(embed_model_name)

# Generation model (seq2seq)
gen_model_name = "google/flan-t5-small"
gen_tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
gen_model = AutoModelForSeq2SeqLM.from_pretrained(gen_model_name)

# ---- FUNCTIONS ----
def get_embeddings(texts):
    inputs = embed_tokenizer(texts, padding=True, truncation=True,  max_length=512, return_tensors="pt")
    with torch.no_grad():
        outputs = embed_model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.numpy()

def load_csv(file):
    df = pd.read_csv(file)
    texts = []
    for _, row in df.iterrows():
        texts.append(" ".join([str(v) for v in row.values]))
    return texts

def load_pdf(file):
    reader = PdfReader(file)
    texts = [page.extract_text() for page in reader.pages if page.extract_text()]
    return texts

def chunk_text(text_list, chunk_size=300):
    chunks = []
    for text in text_list:
        words = text.split()
        for i in range(0, len(words), chunk_size):
            chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

def build_faiss_index(chunks):
    embeddings = get_embeddings(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings

def generate_answer(context_text, question):
    prompt = f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer:"
    inputs = gen_tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = gen_model.generate(**inputs, max_new_tokens=150)
    answer = gen_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# ---- SESSION STATE ----
if "history" not in st.session_state:
    st.session_state.history = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index" not in st.session_state:
    st.session_state.index = None

# ---- FILE UPLOAD ----
uploaded_file = st.file_uploader("Upload a CSV or PDF file", type=["csv", "pdf"])

if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        docs = load_csv(uploaded_file)
    else:
        docs = load_pdf(uploaded_file)

    chunks = chunk_text(docs)
    index, embeddings = build_faiss_index(chunks)
    st.session_state.chunks = chunks
    st.session_state.index = index
    st.success("✅ File processed and indexed!")

# ---- USER CHAT INPUT ----
user_input = st.chat_input("Ask me something about your uploaded data...")

if user_input and st.session_state.index:
    query_vec = get_embeddings([user_input])
    D, I = st.session_state.index.search(np.array(query_vec), k=3)
    retrieved_docs = [st.session_state.chunks[i] for i in I[0]]
    context_text = "\n".join(retrieved_docs)

    answer = generate_answer(context_text, user_input)
    st.session_state.history.append({"user": user_input, "bot": answer})

# ---- DISPLAY CHAT HISTORY ----
for chat in st.session_state.history:
    st.chat_message("user").write(chat["user"])
    st.chat_message("assistant").write(chat["bot"])
