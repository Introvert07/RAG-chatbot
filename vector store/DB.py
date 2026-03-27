from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

# Load API key
load_dotenv()

# -----------------------------
# 1. Documents
# -----------------------------
docs = [
    Document(
        page_content="Python is widely used in Artificial Intelligence.",
        metadata={"source": "AI_book"}
    ),
    Document(
        page_content="Pandas is used for data analysis in Python.",
        metadata={"source": "DataScience_book"}
    ),
    Document(
        page_content="Neural networks are used in deep learning.",
        metadata={"source": "DL_book"}
    ),
]

# -----------------------------
# 2. Embeddings
# -----------------------------
embedding_model = MistralAIEmbeddings()

# -----------------------------
# 3. Vector Store
# -----------------------------
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)

# -----------------------------
# 4. Similarity Search
# -----------------------------
query = "what is used for data analysis"

results = vectorstore.similarity_search(query, k=2)

print("\n--- Similarity Search ---\n")
for r in results:
    print("Content:", r.page_content)
    print("Metadata:", r.metadata)
    print("\n----------------\n")

# -----------------------------
# 5. Retriever
# -----------------------------
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

retrieved_docs = retriever.invoke("explain deep learning")

print("\n--- Retriever Output ---\n")
for d in retrieved_docs:
    print(d.page_content)