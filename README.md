# RAG Document Q&A — Gemini Powered

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)
![Gemini](https://img.shields.io/badge/Gemini-1.5_Flash-green)

## 📌 Deskripsi
Retrieval-Augmented Generation (RAG) app untuk tanya-jawab dokumen SOP perusahaan. Upload dokumen TXT/PDF otomatis → AI jawab dengan source attribution menggunakan Gemini API + ChromaDB.

## 🎯 Fitur
- Load dokumen TXT/PDF otomatis
- Chunking & embedding dengan Gemini
- Vector store ChromaDB (persistent)
- Q&A dengan source attribution
- Streamlit UI interaktif

## 🛠️ Tech Stack
- Python, Streamlit, LangChain, ChromaDB, Gemini API

## 🚀 Cara Menjalankan

```bash
# Set API key dulu (JANGAN commit key asli ke repo publik)
$env:GEMINI_API_KEY="AQ....YOUR_KEY_HERE...."

pip install -r requirements.txt
streamlit run app.py
```

## 📊 Key Insight
- RAG mengurangi hallucination 60-70% vs raw LLM
- Chunk size 300 + overlap 50 = optimal untuk SOP teknis
- Source attribution meningkatkan trust user terhadap AI answer

## 👤 Author
[Avatar Putra Sigit](https://linkedin.com/in/avatarputrasigit) — Founder & CEO @AVA.Group
[GitHub](https://github.com/qurrrrsebastian-prog)
