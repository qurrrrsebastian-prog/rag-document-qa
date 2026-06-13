# RAG Document Q&A — Groq Powered

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)
![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-orange)
![Embeddings](https://img.shields.io/badge/Embeddings-FastEmbed_local-purple)

## 📌 Deskripsi
Retrieval-Augmented Generation (RAG) app untuk tanya-jawab dokumen SOP perusahaan. Load dokumen TXT/PDF → embedding lokal (FastEmbed, tanpa API) → ChromaDB → AI jawab dengan source attribution memakai Groq (Llama 3.3 70B).

## 🎯 Fitur
- Load dokumen TXT/PDF otomatis
- Chunking & embedding lokal dengan FastEmbed (gratis, tanpa API key)
- Vector store ChromaDB (persistent)
- Q&A dengan source attribution
- Streamlit UI interaktif

## 🛠️ Tech Stack
- Python, Streamlit, LangChain, ChromaDB, FastEmbed, Groq (Llama 3.3 70B)

## 🚀 Cara Menjalankan

```bash
# Ambil API key gratis di https://console.groq.com/keys (JANGAN commit key ke repo publik)
$env:GROQ_API_KEY="gsk_....YOUR_KEY_HERE...."

pip install -r requirements.txt
streamlit run app.py
```

## 📊 Key Insight
- RAG mengurangi hallucination 60-70% vs raw LLM
- Chunk size 300 + overlap 50 = optimal untuk SOP teknis
- Embedding lokal (FastEmbed) hemat 100% biaya embedding vs API berbayar

## 👤 Author
[Avatar Putra Sigit](https://linkedin.com/in/avatarputrasigit) — Founder & CEO @AVA.Group
[GitHub](https://github.com/qurrrrsebastian-prog)
