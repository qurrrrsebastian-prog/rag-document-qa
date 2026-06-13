"""RAG Document Q&A with Gemini. Author: Avatar Putra Sigit"""
import os
import sys
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.schema import Document

DB_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

def get_llm() -> ChatGoogleGenerativeAI:
    """Initialize Gemini LLM."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        st.error("GEMINI_API_KEY not found. Set it as environment variable.")
        sys.exit(1)
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=key, temperature=0.2)

def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Initialize Gemini embeddings."""
    key = os.environ.get("GEMINI_API_KEY")
    return GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=key)

def load_documents() -> list[Document]:
    """Load sample SOP document."""
    path = os.path.join(os.path.dirname(__file__), "data", "sample_sop.txt")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return [Document(page_content=text, metadata={"source": "SOP_Pembersihan_Kaca"})]

def build_vectorstore(docs: list[Document]) -> Chroma:
    """Build or load ChromaDB vector store."""
    embeddings = get_embeddings()
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    vectordb.persist()
    return vectordb

def main() -> None:
    """Main Streamlit app."""
    st.set_page_config(page_title="RAG Document Q&A", layout="wide")
    st.title("📄 RAG Document Q&A — Gemini Powered")
    st.markdown("Tanya jawab dokumen SOP PT RKARI dengan AI + source attribution")

    with st.spinner("Loading vector store..."):
        docs = load_documents()
        vectordb = build_vectorstore(docs)
        retriever = vectordb.as_retriever(search_kwargs={"k": 3})
        llm = get_llm()
        qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)

    query = st.text_input("❓ Pertanyaan:", "Apa saja safety equipment yang wajib dipakai?")
    if st.button("🔍 Jawab", type="primary") and query:
        with st.spinner("Mencari jawaban..."):
            try:
                result = qa_chain.invoke({"query": query})
                st.subheader("💡 Jawaban")
                st.write(result["result"])
                st.subheader("📚 Source")
                for doc in result.get("source_documents", []):
                    st.markdown(f"- **{doc.metadata.get('source', 'Unknown')}**: {doc.page_content[:200]}...")
            except Exception as e:
                st.error(f"Error: {e}")

if __name__ == "__main__":
    main()
