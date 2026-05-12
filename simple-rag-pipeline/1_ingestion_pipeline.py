import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

# hf_token =os.getenv("HF_KEY")
# print(hf_token)

# Load all .txt files from the docs directory

def load_documents(docs_path="docs"):
    print(f"Loading documents from {docs_path}...")
    
    # Check if docs directory exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your company files.")
    
    # Load all .txt files from the docs directory
    loader = DirectoryLoader(
        path = docs_path, 
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True
        )

    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")
    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your company documents.")

    for i, doc in enumerate(documents[:2]):  # Show first 2 documents
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")

    return documents

# split documents into smaller chunks with overlap

def split_documents(documents, chunk_size=1000, chunk_overlap=0):
    
    """Split documents into smaller chunks with overlap"""
    print("Splitting documents into chunks...")
    
    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    
    chunks = text_splitter.split_documents(documents)
    
    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" * 50)
        
        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")
    
    return chunks

# create and persist ChromaDB vector store

def create_vector_store(chunks, collection_name="db/chrome_db"):
    """Create and persist ChromaDB vector store"""
    print("Creating embeddings and storing in ChromaDB...")
    
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"}, huggingfacehub_api_token=HF_KEY) 
    
    
    vectorstore = chroma.from_documents(
        documents=chunks,
        embedding =embedding_model,
        persist_directory=persist_directory, 
        collection_metadata={"hnsw:space": "cosine"}
    )
    print(f"Vector store created and persisted at {persist_directory}.")
    
    return vectorstore

# main function to run the pipeline

def main():
    
    print("Starting the ingestion pipeline...")
    # Define Path and parameters
    doc_path = "docs"
    persist_directory = "db/chroma_db"
    embedding_model = os.getenv("EMBEDDING_MODEL")
    
    # check if vector store already exists
    if not os.path.exists(persist_directory):
        print(" Vector store already exists. No need to re-process documents.")
        
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = Chroma(
            persist_directory=persistent_directory,
            embedding_function=embedding_model, 
            collection_metadata={"hnsw:space": "cosine"}
        )
        print(f"Loaded existing vector store with {vectorstore._collection.count()} documents")
        return vectorstore
    
    print("Persistent directory does not exist. Initializing vector store...\n")
    
    # step 1: load documents
    
    documents = load_documents(doc_path)
    
    # step 2: split documents into chunks
    
    chunks = split_documents(documents)
    
    # step 3: create and persist vector store
    
    vectorstore = create_vector_store(chunks, persistent_directory)
    
    return vectorstore

if __name__ == "__main__":
    main()