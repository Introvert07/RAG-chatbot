from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma   # ✅ updated import
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# -----------------------------
# 1. Embeddings (FIXED)
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# -----------------------------
# 2. Load Vector DB
# -----------------------------
vectorstore = Chroma(
    persist_directory="chroma-db",
    embedding_function=embedding_model
)

# -----------------------------
# 3. Retriever
# -----------------------------
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# -----------------------------
# 4. LLM (FIXED)
# -----------------------------
llm = ChatMistralAI(model="mistral-small")

# -----------------------------
# 5. Prompt Template (IMPORTANT)
# -----------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Answer ONLY from the given context."),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}")
])

print("✅ RAG system created")
print("Press 0 to exit\n")

# -----------------------------
# 6. Chat Loop
# -----------------------------
while True:
    query = input("You: ")

    if query == "0":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    response = llm.invoke(final_prompt)

    print(f"\nAI: {response.content}\n")