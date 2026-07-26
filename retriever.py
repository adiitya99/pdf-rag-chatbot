from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import *

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

db = FAISS.load_local(
    VECTOR_DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)


def retrieve_docs(query, k=3):
    docs = db.similarity_search(query, k=k)
    return docs