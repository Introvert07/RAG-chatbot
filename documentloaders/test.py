from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",
    chunk_size=500,      
    chunk_overlap=50
)

loader = TextLoader("C:/Users/Lenovo/Desktop/RAG-project/documentloaders/notes2.txt")

docs = loader.load()   

chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks))

for i in chunks:
    print(i.page_content)
    print("\n-----------------\n")