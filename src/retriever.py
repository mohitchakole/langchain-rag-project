"""
This module loads support documents from data/, creates vector embeddings
with Ollama, and retrieves relevant policy chunks for customer questions.
"""

from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import PROJECT_ROOT, get_ollama_embed_model, get_ollama_url

DATA_DIR = PROJECT_ROOT / "data"
_retriever = None


def get_retriever():
    """
    Builds and caches a FAISS retriever from text files in the data/ folder.
    """
    global _retriever
    if _retriever is not None:
        return _retriever

    if not DATA_DIR.exists():
        return None

    loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    if not documents:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(
        model=get_ollama_embed_model(),
        base_url=get_ollama_url(),
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    _retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    return _retriever


def retrieve_context(query: str) -> str:
    """
    Finds the top matching document excerpts for a customer question.
    """
    retriever = get_retriever()
    if retriever is None:
        return "No company policy documents were found."

    docs = retriever.invoke(query)
    if not docs:
        return "No relevant policy details found."

    return "\n\n".join(doc.page_content for doc in docs)
