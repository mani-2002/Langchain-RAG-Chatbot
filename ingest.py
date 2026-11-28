import os, time
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

INDEX_NAME = "rag-bot"

load_dotenv(Path(__file__).resolve().with_name(".env"))
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)

docs = PyPDFDirectoryLoader("docs/").load()
chunks = RecursiveCharacterTextSplitter(
    chunk_size=800, chunk_overlap=100
).split_documents(docs)

embeddings = OllamaEmbeddings(model="nomic-embed-text")

PineconeVectorStore.from_documents(
    chunks,
    embeddings,
    index_name=INDEX_NAME,
    namespace="docs-v1",   # lets you re-index or separate datasets cleanly
)
print(f"Indexed {len(chunks)} chunks")