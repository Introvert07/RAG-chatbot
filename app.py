import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("📚 RAG Chatbot (Upload PDF & Ask Questions)")

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

# Initialize embeddings
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Initialize LLM
llm = ChatMistralAI(model="mistral-small")

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Answer ONLY from the given context."),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}")
])

if uploaded_file is not None:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully!")

    # Load PDF
    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()

    # Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # Create DB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="chroma-db"
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    st.subheader("Ask Questions")

    query = st.text_input("Enter your question:")

    if query:
        docs = retriever.invoke(query)

        context = "\n\n".join([doc.page_content for doc in docs])

        final_prompt = prompt.invoke({
            "context": context,
            "question": query
        })

        response = llm.invoke(final_prompt)

        st.write("### 🤖 Answer")
        st.write(response.content)

        with st.expander("📄 Retrieved Context"):
            st.write(context)

# Run command note
st.sidebar.markdown("""
### ▶️ Run App
```
streamlit run app.py
```
""")
