import os
from langchain_pinecone import PineconeVectorStore

vectorstore = PineconeVectorStore(
    index_name="rag-bot",
    embedding=embeddings,
    namespace="docs-v1",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})