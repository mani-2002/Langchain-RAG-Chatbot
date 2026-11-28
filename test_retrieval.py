from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

vs = PineconeVectorStore(
    index_name="rag-bot",
    embedding=OllamaEmbeddings(model="nomic-embed-text"),
    namespace="docs-v1",
)

tests = [
    ("What is the annual fee for the Plus card?", "credit_card"),
    ("What is the cash advance fee?", "credit_card"),
    ("How many days of annual leave do I get?", "handbook"),
    ("What are the mandatory in-office days?", "handbook"),
    ("How long must a password be?", "security"),
    ("How soon must I report a phishing email?", "security"),
]

hits = 0
for q, expected in tests:
    results = vs.similarity_search(q, k=4)
    sources = [d.metadata.get("source", "") for d in results]
    ok = any(expected in s for s in sources)
    hits += ok
    print(f"{'PASS' if ok else 'FAIL'}  {q}\n      -> {[s.split('/')[-1] for s in sources]}")

print(f"\nHit rate: {hits}/{len(tests)}")