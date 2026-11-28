import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv(Path(__file__).resolve().with_name(".env"))
assert os.environ.get("PINECONE_API_KEY"), "PINECONE_API_KEY missing - check your .env file"

llm = ChatOllama(model="llama3.2", temperature=0, num_ctx=8192)
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = PineconeVectorStore(
    index_name="rag-bot",
    embedding=embeddings,
    namespace="docs-v1",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's latest question as a standalone question "
               "using the chat history. Return ONLY the question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
rewriter = rewrite_prompt | llm | StrOutputParser()

answer_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer using ONLY the context below. "
     "If the answer isn't in the context, say you don't know.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
answer_chain = answer_prompt | llm | StrOutputParser()


def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata.get('source', '?')} p.{d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )


def main():
    history = []
    print("RAG chatbot ready. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        standalone = rewriter.invoke({"history": history, "question": q}) if history else q
        docs = retriever.invoke(standalone)
        print(f"[debug] searched for: {standalone} | chunks: {len(docs)}")

        print("Bot: ", end="", flush=True)
        full = ""
        for token in answer_chain.stream({
            "context": format_docs(docs),
            "history": history,
            "question": q,
        }):
            print(token, end="", flush=True)
            full += token
        print()

        history += [HumanMessage(q), AIMessage(full)]
        history = history[-8:]


if __name__ == "__main__":
    main()