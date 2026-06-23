from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

print("Loading PDF...")

loader = PyPDFLoader(
    "data/Python_Study_Guide.pdf"
)

pages = loader.load()

print(f"Pages Loaded: {len(pages)}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(pages)

print(f"Chunks Created: {len(chunks)}")

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="pdf_collection"
)

print("✅ PDF Indexed Successfully")