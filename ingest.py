from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import *

print("Loading PDF...")

loader = PyPDFLoader("data/PhP.pdf")
documents = loader.load()

print("Splitting into chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

print("Creating embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

print("Building FAISS database...")

vector_db = FAISS.from_documents(
    chunks,
    embeddings
)

vector_db.save_local(VECTOR_DB_PATH)

print("✅ Vector Database Created Successfully!")