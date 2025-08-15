from rag_pipeline import ChromaStore

PERSIST_DIR = "chroma_db"

def main():
    store = ChromaStore(persist_directory=PERSIST_DIR).load_or_create()
    print("✅ Vector store ready at:", store.persist_directory)

if __name__ == "__main__":
    main()
