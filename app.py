"""RAG Document Q&A with Groq (Llama 3.3 70B) + FastEmbed. Author: Avatar Putra Sigit"""
import os
import sys
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

DB_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

def get_llm() -> ChatGroq:
    """Initialize Groq LLM."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        st.error("GROQ_API_KEY not found. Set it as environment variable.")
        sys.exit(1)
    return ChatGroq(model="llama-3.3-70b-versatile", api_key=key, temperature=0.2)

def get_embeddings() -> FastEmbedEmbeddings:
    """Initialize local FastEmbed embeddings (no API key needed)."""
    return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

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

def format_docs(docs) -> str:
    """Format documents for context."""
    return "\n\n".join(doc.page_content for doc in docs)

def main() -> None:
    """Main Streamlit app."""
    st.set_page_config(page_title="RAG Document Q&A", layout="wide")
    st.title("📄 RAG Document Q&A — Groq Powered")
    st.markdown("Tanya jawab dokumen SOP PT RKARI dengan AI + source attribution")

    with st.spinner("Loading vector store..."):
        docs = load_documents()
        vectordb = build_vectorstore(docs)
        retriever = vectordb.as_retriever(search_kwargs={"k": 3})
        llm = get_llm()

    # RAG Chain (LCEL - modern LangChain)
    template = """You are a helpful assistant. Use the following context to answer the question.
If you don't know the answer, say "I don't have enough information."

Context: {context}

Question: {question}

Answer:"""
    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    query = st.text_input("❓ Pertanyaan:", "Apa saja safety equipment yang wajib dipakai?")
    if st.button("🔍 Jawab", type="primary") and query:
        with st.spinner("Mencari jawaban..."):
            try:
                # Get answer
                answer = rag_chain.invoke(query)
                
                # Get source documents
                source_docs = retriever.invoke(query)
                
                st.subheader("💡 Jawaban")
                st.write(answer)
                
                st.subheader("📚 Source")
                for i, doc in enumerate(source_docs, 1):
                    with st.expander(f"Source {i}"):
                        st.markdown(f"**{doc.metadata.get('source', 'Unknown')}**: {doc.page_content[:200]}...")
            except Exception as e:
                st.error(f"Error: {e}")

if __name__ == "__main__":
    main()