# Document Q&A (RAG)

Upload PDF, DOCX or TXT files, ask a question, and get an answer that shows which source it came from.

A learning project from June 2026, built with AI assistance.

## What it does

- Splits documents into chunks and searches them by meaning.
- Shows a relevance score for each source.
- Document manager, chat history and export.

## Good to know

Answers can still be wrong, so check the source shown with each one.

## Run it

The AI features need a free [Groq](https://console.groq.com) API key in `GROQ_API_KEY`.

```bash
git clone https://github.com/qurrrrsebastian-prog/rag-document-qa.git
cd rag-document-qa
pip install -r requirements.txt
export GROQ_API_KEY="your_key"   # PowerShell: $env:GROQ_API_KEY="your_key"
streamlit run app.py
```

## Built with

Python, Streamlit, Groq (Llama 3.3 70B), LangChain, ChromaDB, FastEmbed, SQLite

MIT License · [Avatar Putra Sigit](https://github.com/qurrrrsebastian-prog)
