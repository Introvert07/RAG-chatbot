from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# -----------------------------
# 1. Load PDF
# -----------------------------
loader = PyPDFLoader("C:/Users/Lenovo/Desktop/RAG-project/deeplearning.pdf")
docs = loader.load()

# -----------------------------
# 2. Split text
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print("Chunks created:", len(chunks))

# -----------------------------
# 3. Embeddings (FIXED)
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# -----------------------------
# 4. Create Chroma DB
# -----------------------------
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma-db"
)

print("✅ Database created successfully!")