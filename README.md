# Project #11 — RAG Document Q&A

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat&logo=chainlink&logoColor=white" />
  <img src="https://img.shields.io/badge/ChromaDB-333?style=flat" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat" />
</p>

> Retrieval-Augmented Generation untuk pencarian dokumen SOP perusahaan dengan source attribution. Upload dokumen PDF/DOCX, tanyakan apa saja, dapatkan jawaban dengan referensi sumber.

---

## Demo Langsung

[![Deploy to Streamlit Cloud](https://img.shields.io/badge/Deploy-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://share.streamlit.io/deploy?repository=qurrrrsebastian-prog/rag-document-qa)

**Tech Stack:** `LangChain` · `ChromaDB` · `Google Gemini API` · `Streamlit`

---

## Fitur

| Fitur | Status |
|-------|--------|
| Upload dokumen PDF/DOCX/TXT | ✅ |
| Chunking & embedding otomatis | ✅ |
| Semantic search dengan ChromaDB | ✅ |
| Source attribution (sumber kutipan) | ✅ |
| Chat history | ✅ |
| Tema gelap AVA purple | ✅ |

---

## Cara Menjalankan

```bash
# 1. Clone repo
git clone https://github.com/qurrrrsebastian-prog/rag-document-qa.git
cd rag-document-qa

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set API key (Windows PowerShell)
$env:GEMINI_API_KEY="your_api_key_here"

# 4. Jalankan
streamlit run app.py
```

## Deploy ke Streamlit Cloud (GRATIS)

1. Buka [share.streamlit.io](https://share.streamlit.io)
2. Login dengan akun GitHub
3. Klik **"New app"** → Pilih repo ini
4. Tambahkan secret: `GEMINI_API_KEY`
5. Klik **Deploy** → Dapat URL gratis!

---

## Struktur Project

```
rag-document-qa/
├── app.py              # Main Streamlit app
├── requirements.txt    # Dependencies
├── .streamlit/
│   └── config.toml    # AVA purple branding
├── .gitignore
└── LICENSE            # MIT License
```

---

**Dibuat oleh:** [Avatar Putra Sigit](https://github.com/qurrrrsebastian-prog) · Founder @AVA.Group
