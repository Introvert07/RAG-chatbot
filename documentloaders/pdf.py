from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

loader = PyPDFLoader("documentloaders/rag.pdf")
docs = loader.load()

splitter = TokenTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
)

chunks = splitter.split_documents(docs)

print(chunks[0].page)